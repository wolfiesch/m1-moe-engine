#import "pressure.h"

#include <dispatch/dispatch.h>
#include <errno.h>
#include <mach/mach.h>
#include <stdatomic.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>

enum { MAX_EVENTS = 2048, MAX_TIMELINE = 4096 };

/* Written by the dispatch handler, read by -poll; nothing else is shared. */
typedef struct {
    _Atomic int level;           /* q4_pressure_level */
    _Atomic unsigned long long events;
} os_state;

static uint64_t uptime_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

uint64_t q4_available_memory_bytes(void) {
    vm_statistics64_data_t vm = {0};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    mach_port_t host = mach_host_self();
    kern_return_t rc = host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &count);
    mach_port_deallocate(mach_task_self(), host);
    /* Older kernels can return shorter structs. Both counters are in rev 0,
     * and free_count already includes speculative pages. */
    if (rc != KERN_SUCCESS || count < HOST_VM_INFO64_REV0_COUNT) return 0;
    return ((uint64_t)vm.free_count + vm.inactive_count) * vm_page_size;
}

/* kern.memorystatus_vm_pressure_level: 1 normal, 2 warn, 4 critical. -1 if unreadable. */
static int os_level_now(void) {
    int v = 0;
    size_t n = sizeof v;
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &v, &n, NULL, 0) || n != sizeof v) return -1;
    return v >= 4 ? Q4_PRESSURE_CRITICAL : v >= 2 ? Q4_PRESSURE_WARN : Q4_PRESSURE_NORMAL;
}

static id os_level_json(int level) {
    return level < 0 ? (id)NSNull.null : @(q4_pressure_level_name((q4_pressure_level)level));
}

static id footprint_mib(void) {
    task_vm_info_data_t info = {0};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) != KERN_SUCCESS ||
        count < TASK_VM_INFO_REV1_COUNT) return NSNull.null;
    return @((double)info.phys_footprint / 1048576.0);
}

static double mib(uint64_t bytes) { return (double)bytes / 1048576.0; }

@implementation Q4PressureController {
    q4_bitcache *_cache;
    q4_pressure_policy _policy;
    q4_pressure_script _script;
    BOOL _scripted;
    NSString *_scriptText;
    os_state *_os;
    dispatch_source_t _source;
    uint64_t _t0;
    unsigned long long _tiles;
    size_t _active, _minActive, _maxActive;
    q4_pressure_level _level;
    double _levelSeconds[3], _levelSince;
    int _osLevelAtStart;
    NSMutableArray<NSDictionary *> *_events, *_timeline;
    uint64_t _eventsDropped, _timelineDropped;
    uint64_t _polls, _shrinks, _grows, _refused, _refusedLogged, _resizeNs, _maxResizeNs, _reclaimNs, _maxReclaimNs;
    int _lastRefusedErrno;
    size_t _lastRefusedTarget;
    uint64_t _slotPairBytes, _availableBytes;
    size_t _pendingSlots;
    uint64_t _approvalTile, _prepareNs;
}

- (instancetype)initWithCache:(q4_bitcache *)cache config:(q4_pressure_config)config
                       script:(const char *)script error:(NSError **)error {
    if (!(self = [super init])) return nil;
    char why[160] = {0};
    if (!cache || q4_pressure_config_check(&config, why, sizeof why)) {
        if (error) *error = [NSError errorWithDomain:@"Q4Pressure" code:EINVAL
                                            userInfo:@{NSLocalizedDescriptionKey: @(why[0] ? why : "pressure: no cache")}];
        return nil;
    }
    if (script) {
        if (q4_pressure_script_parse(script, &_script, why, sizeof why)) {
            if (error) *error = [NSError errorWithDomain:@"Q4Pressure" code:EINVAL
                                                userInfo:@{NSLocalizedDescriptionKey: @(why)}];
            return nil;
        }
        _scripted = YES;
        _scriptText = @(script);
    }
    _cache = cache;
    q4_pressure_policy_init(&_policy, &config, 0);
    _active = _minActive = _maxActive = _policy.cfg.startup_slots;
    _events = [NSMutableArray array];
    _timeline = [NSMutableArray array];
    _osLevelAtStart = os_level_now();
    const q4_bitcache_sizes sizes = q4_bitcache_get_sizes(cache);
    _slotPairBytes = sizes.low.slots ? (sizes.hi_bytes + sizes.low.slab_bytes) / sizes.low.slots : 0;
    if (!_scripted) {
        _os = calloc(1, sizeof *_os);
        if (!_os) return nil;
        atomic_store(&_os->level, _osLevelAtStart > 0 ? _osLevelAtStart : Q4_PRESSURE_NORMAL);
        os_state *state = _os;
        dispatch_queue_t queue = dispatch_queue_create("m1moe.pressure", DISPATCH_QUEUE_SERIAL);
        _source = dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
            DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL, queue);
        if (!_source) { free(_os); _os = NULL; return nil; }
        dispatch_source_t source = _source;
        dispatch_source_set_event_handler(_source, ^{
            const unsigned long data = dispatch_source_get_data(source);
            const int level = (data & DISPATCH_MEMORYPRESSURE_CRITICAL) ? Q4_PRESSURE_CRITICAL :
                              (data & DISPATCH_MEMORYPRESSURE_WARN) ? Q4_PRESSURE_WARN : Q4_PRESSURE_NORMAL;
            atomic_store(&state->level, level);
            atomic_fetch_add(&state->events, 1);
        });
        dispatch_source_set_cancel_handler(_source, ^{ free(state); });
        dispatch_resume(_source);
    }
    [self resetClock];
    return self;
}

- (void)dealloc {
    if (_source) dispatch_source_cancel(_source); /* the cancel handler frees the shared state */
}

- (size_t)activeSlots { return _active; }

- (double)elapsed { return (double)(uptime_ns() - _t0) / 1e9; }

- (void)resetClock {
    _t0 = uptime_ns();
    if (_pendingSlots) [self cancelGrowth];
    _tiles = 0;
    _levelSince = 0;
    [_timeline removeAllObjects];
    [_events removeAllObjects];
    _eventsDropped = _timelineDropped = 0;
    memset(_levelSeconds, 0, sizeof _levelSeconds);
    _policy.level_since_s = _policy.last_regrow_s = 0;
    _policy.next_sample_s = 0;
    _policy.previous_spare = _policy.growth_slots = 0;
    _script.next = 0;
    [self timelinePoint:@"clock_reset"];
}

- (void)timelinePoint:(NSString *)why {
    if (_timeline.count >= MAX_TIMELINE) { ++_timelineDropped; return; }
    [_timeline addObject:@{@"t_s": @([self elapsed]), @"tile": @(_tiles), @"why": why,
                           @"level": @(q4_pressure_level_name(_level)), @"active_slots": @(_active),
                           @"phys_footprint_mib": footprint_mib()}];
}

- (void)addEvent:(NSMutableDictionary *)e {
    if (_events.count >= MAX_EVENTS) { ++_eventsDropped; return; }
    e[@"t_s"] = @([self elapsed]);
    e[@"tile"] = @(_tiles);
    [_events addObject:e];
}

- (void)cancelGrowth {
    q4_bitcache_cancel_growth(_cache);
    [self addEvent:[@{@"kind": @"growth_cancelled", @"to_slots": @(_pendingSlots),
                      @"approval_tile": @(_approvalTile)} mutableCopy]];
    _pendingSlots = 0;
}

- (BOOL)allowsReadAhead {
    if (_level != Q4_PRESSURE_NORMAL || (_os && atomic_load(&_os->level) != Q4_PRESSURE_NORMAL))
        return NO;
    if (_scripted && _script.next < _script.count) {
        const q4_pressure_step step = _script.steps[_script.next];
        if (step.level != Q4_PRESSURE_NORMAL && (step.by_tile ? _tiles + 1 : [self elapsed]) >= step.at)
            return NO;
    }
    return os_level_now() == Q4_PRESSURE_NORMAL;
}

- (BOOL)canGrowTo:(size_t)target {
    q4_slab_capacity_stats st;
    q4_bitcache_capacity_stats(_cache, &st);
    _availableBytes = os_level_now() == Q4_PRESSURE_NORMAL ? q4_available_memory_bytes() : 0;
    return st.max_slot_bytes && _availableBytes >= Q4_GROWTH_RESERVE_BYTES &&
        target - _active <= (_availableBytes - Q4_GROWTH_RESERVE_BYTES) / st.max_slot_bytes;
}

- (BOOL)poll {
    ++_polls; ++_tiles;
    const double now = [self elapsed];
    q4_pressure_level observed = _level;
    NSString *source = @"os";
    if (_scripted) {
        q4_pressure_level next;
        if (q4_pressure_script_poll(&_script, now, _tiles, &next)) observed = next;
        source = @"script";
    } else {
        observed = (q4_pressure_level)atomic_load(&_os->level);
    }
    const q4_pressure_config *cfg = &_policy.cfg;
    if (_pendingSlots) {
        if (observed == Q4_PRESSURE_NORMAL && os_level_now() == Q4_PRESSURE_NORMAL &&
            (cfg->background_growth ? q4_available_memory_bytes() >= Q4_GROWTH_RESERVE_BYTES
                                    : [self canGrowTo:_pendingSlots]))
            return [self resizeTo:_pendingSlots wait:cfg->growth_tile != 0];
        [self cancelGrowth];
    }
    if (!cfg->growth_tile && observed == Q4_PRESSURE_NORMAL && _active >= cfg->startup_slots &&
        _active < _policy.cfg.capacity_slots && now >= _policy.next_sample_s) {
        q4_slab_capacity_stats st;
        q4_bitcache_capacity_stats(_cache, &st);
        /* Grow only under demand. Use the largest pair in a mixed pool, and
         * check the live OS level even if a scripted or delayed event says normal. */
        _availableBytes = st.live_slots == _active && os_level_now() == Q4_PRESSURE_NORMAL
            ? q4_available_memory_bytes() : 0;
        q4_pressure_sample(&_policy, now, _availableBytes, st.max_slot_bytes);
    }
    bool transition = false;
    const size_t target = q4_pressure_policy_target(&_policy, observed, now, _active, &transition);
    if (transition) {
        _levelSeconds[_level] += now - _levelSince;
        const q4_pressure_level from = _level;
        _level = observed;
        _levelSince = now;
        [self addEvent:[@{@"kind": @"level", @"source": source, @"from": @(q4_pressure_level_name(from)),
                          @"to": @(q4_pressure_level_name(observed)), @"os_level": os_level_json(os_level_now()),
                          @"os_events": _os ? @((unsigned long long)atomic_load(&_os->events)) : (id)NSNull.null,
                          @"active_slots": @(_active), @"phys_footprint_mib": footprint_mib()} mutableCopy]];
        [self timelinePoint:@"level"];
    }
    BOOL changed = NO;
    if (cfg->growth_tile && _tiles == cfg->growth_tile) {
        if (observed == Q4_PRESSURE_NORMAL && _active == cfg->startup_slots && [self canGrowTo:cfg->growth_slots]) {
            /* Both modes expose exactly the same capacity on the next poll.
             * Only background mode starts wiring before that safe point. */
            _approvalTile = _tiles;
            _pendingSlots = cfg->growth_slots;
            _prepareNs = 0;
            if (cfg->background_growth) changed = [self resizeTo:_pendingSlots wait:NO];
        } else {
            ++_refused;
            ++_refusedLogged;
            [self addEvent:[@{@"kind": @"growth_refused", @"from_slots": @(_active),
                              @"to_slots": @(cfg->growth_slots), @"growth_available_bytes": @(_availableBytes),
                              @"level": @(q4_pressure_level_name(observed))} mutableCopy]];
        }
    }
    if (target != _active) changed = [self resizeTo:target wait:NO];
    [self reclaim:NO];
    return changed;
}

- (BOOL)resizeTo:(size_t)target wait:(BOOL)wait {
    const id before = footprint_mib();
    q4_slab_resize_report rep = {0};
    const uint64_t begin = uptime_ns();
    int rc = 0;
    const BOOL expanding = target > _active && _active >= _policy.cfg.startup_slots;
    if (expanding) {
        if (!_pendingSlots) {
            _approvalTile = _tiles;
            _prepareNs = 0;
            _pendingSlots = target;
        }
        if (_policy.cfg.background_growth)
            rc = q4_bitcache_prepare_growth(_cache, target, wait);
        if (rc == EINPROGRESS || (!rc && _policy.cfg.growth_tile && !wait)) {
            _prepareNs += uptime_ns() - begin;
            return NO;
        }
        _pendingSlots = 0;
    }
    if (!rc) rc = q4_bitcache_resize(_cache, target, &rep);
    const uint64_t ns = uptime_ns() - begin + (expanding ? _prepareNs : 0);
    if (rc) {
        if (expanding) q4_bitcache_cancel_growth(_cache);
        ++_refused;
        if (rc == _lastRefusedErrno && target == _lastRefusedTarget) return NO; /* same refusal again: counted, not logged */
        _lastRefusedErrno = rc; _lastRefusedTarget = target; ++_refusedLogged;
        [self addEvent:[@{@"kind": @"resize_refused", @"from_slots": @(_active), @"to_slots": @(target),
                          @"errno": @(rc), @"error": @(strerror(rc)), @"level": @(q4_pressure_level_name(_level))} mutableCopy]];
        return NO;
    }
    _lastRefusedErrno = 0;
    _active = rep.to_slots;
    if (_active < _minActive) _minActive = _active;
    if (_active > _maxActive) _maxActive = _active;
    if (rep.to_slots < rep.from_slots) ++_shrinks; else ++_grows;
    _resizeNs += ns;
    if (ns > _maxResizeNs) _maxResizeNs = ns;
    [self addEvent:[@{@"kind": @"resize", @"direction": rep.to_slots < rep.from_slots ? @"shrink" : @"grow",
                      @"background": @(expanding && _policy.cfg.background_growth),
                      @"level": @(q4_pressure_level_name(_level)),
                      @"approval_tile": @(expanding ? _approvalTile : _tiles),
                      @"from_slots": @(rep.from_slots), @"to_slots": @(rep.to_slots),
                      @"evicted_slots": @(rep.evicted), @"relocated_slots": @(rep.relocated),
                      @"relocated_mib": @(mib(rep.relocated_bytes)), @"relocate_ms": @((double)rep.relocate_ns / 1e6),
                      @"resize_ms": @((double)ns / 1e6),
                      @"slots_delta_mib": @(mib((uint64_t)(rep.to_slots > rep.from_slots ? rep.to_slots - rep.from_slots
                                                                                          : rep.from_slots - rep.to_slots) * _slotPairBytes)),
                      @"growth_available_bytes": @(rep.to_slots > _policy.cfg.startup_slots && rep.to_slots > rep.from_slots ? _availableBytes : 0),
                      @"phys_footprint_mib_before": before, @"phys_footprint_mib_after": footprint_mib()} mutableCopy]];
    [self timelinePoint:@"resize"];
    return YES;
}

- (void)reclaim:(BOOL)wait {
    q4_slab_reclaim_report rr = {0};
    const uint64_t begin = uptime_ns();
    if (!q4_bitcache_reclaim(_cache, wait, &rr)) return;
    const uint64_t ns = uptime_ns() - begin;
    _reclaimNs += ns;
    if (ns > _maxReclaimNs) _maxReclaimNs = ns;
    [self addEvent:[@{@"kind": @"reclaim", @"flush": @(wait), @"level": @(q4_pressure_level_name(_level)),
                      @"range_mib": @(mib(rr.bytes)), @"dirty_mib_left": @(mib(rr.dirty_bytes)),
                      @"attempts": @(rr.attempts), @"verified": @(rr.verified), @"ms": @((double)ns / 1e6),
                      @"phys_footprint_mib": footprint_mib()} mutableCopy]];
    [self timelinePoint:@"reclaim"];
}

- (void)flush {
    if (_pendingSlots) {
        if (!_policy.cfg.growth_tile && os_level_now() == Q4_PRESSURE_NORMAL &&
            (!_os || atomic_load(&_os->level) == Q4_PRESSURE_NORMAL) &&
            (_policy.cfg.background_growth ? q4_available_memory_bytes() >= Q4_GROWTH_RESERVE_BYTES
                                          : [self canGrowTo:_pendingSlots]))
            [self resizeTo:_pendingSlots wait:YES];
        else [self cancelGrowth];
    }
    [self reclaim:YES];
    [self timelinePoint:@"flush"];
}

- (NSDictionary *)report {
    q4_slab_capacity_stats st;
    q4_bitcache_capacity_stats(_cache, &st);
    double seconds[3] = {_levelSeconds[0], _levelSeconds[1], _levelSeconds[2]};
    const double now = [self elapsed];
    seconds[_level] += now - _levelSince;
    const q4_pressure_config *c = &_policy.cfg;
    return @{
        @"mode": _scripted ? @"script" : @"os_memory_pressure",
        @"script": _scriptText ?: (id)NSNull.null,
        @"os_level_at_start": os_level_json(_osLevelAtStart),
        @"os_level_at_end": os_level_json(os_level_now()),
        @"config": @{@"capacity_slots": @(c->capacity_slots), @"floor_slots": @(c->floor_slots),
                     @"growth_tile": @(c->growth_tile), @"growth_slots": @(c->growth_slots),
                     @"startup_slots": @(c->startup_slots), @"growth_reserve_bytes": @(Q4_GROWTH_RESERVE_BYTES),
                     @"warn_fraction": @(c->warn_fraction), @"regrow_step": @(c->regrow_step),
                     @"regrow_interval_s": @(c->regrow_interval_s), @"slot_pair_bytes": @(_slotPairBytes)},
        @"events": _events, @"timeline": _timeline,
        @"events_dropped": @(_eventsDropped), @"timeline_dropped": @(_timelineDropped),
        @"totals": @{
            @"elapsed_s": @(now), @"polls": @(_polls), @"level": @(q4_pressure_level_name(_level)),
            @"seconds_normal": @(seconds[0]), @"seconds_warn": @(seconds[1]), @"seconds_critical": @(seconds[2]),
            @"active_slots": @(st.active_slots), @"capacity_slots": @(st.capacity_slots), @"min_active_slots": @(_minActive),
            @"max_active_slots": @(_maxActive), @"active_expert_bytes": @(st.active_low_bytes + st.active_high_bytes),
            @"live_slots": @(st.live_slots),
            @"shrinks": @(_shrinks), @"grows": @(_grows), @"resizes_refused": @(_refused), @"resizes_refused_logged": @(_refusedLogged),
            @"resize_total_ms": @((double)_resizeNs / 1e6), @"resize_max_ms": @((double)_maxResizeNs / 1e6),
            @"evicted_slots": @(st.evicted_slots), @"relocated_slots": @(st.relocated_slots),
            @"relocated_mib": @(mib(st.relocated_bytes)),
            @"reclaim_passes": @(st.reclaim_passes), @"reclaim_retries": @(st.reclaim_retries),
            @"reclaim_total_ms": @((double)_reclaimNs / 1e6), @"reclaim_max_ms": @((double)_maxReclaimNs / 1e6),
            @"bytes_released_mib": @(mib(st.reclaimed_bytes)), @"bytes_restored_mib": @(mib(st.restored_bytes)),
            @"bytes_pending_mib": @(mib(st.pending_bytes)), @"tail_dirty_mib": @(mib(st.tail_dirty_bytes)),
            @"phys_footprint_mib": footprint_mib(),
        },
    };
}

@end
