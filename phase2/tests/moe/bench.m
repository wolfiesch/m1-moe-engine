#import "support.h"
#include "seeded_check.h"
#include <inttypes.h>
#include <time.h>

enum { BANKS = 16, WARMUPS = 16, SAMPLES = 64, COMMAND_TIMEOUT_S = 5, TOTAL_TIMEOUT_S = 45 };

static uint32_t rng(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return *s = x;
}

static void fill_affine(id<MTLBuffer> buffer, q4_affine_view v, uint32_t *seed) {
    uint32_t *codes = contents_at(buffer, v.q.offset);
    _Float16 *scale = contents_at(buffer, v.scale.offset);
    _Float16 *bias = contents_at(buffer, v.bias.offset);
    for (size_t i = 0; i < v.q.bytes / sizeof(*codes); ++i) codes[i] = rng(seed);
    const float mid = ((1u << v.bits) - 1u) * 0.5f;
    for (size_t i = 0; i < v.scale.bytes / sizeof(*scale); ++i) {
        float s = (0.75f + (rng(seed) & 255) / 512.0f) / (v.bits == 4 ? 256.0f : 4096.0f);
        scale[i] = (_Float16)s;
        bias[i] = (_Float16)(-s * mid);
    }
}

static uint64_t weight_bytes(q4_affine_view v) { return v.q.bytes + v.scale.bytes + v.bias.bytes; }
static uint64_t projection_macs(q4_affine_view v) { return (uint64_t)v.rows * v.cols; }
static q4_u32 expert_id(q4_u32 bank, q4_u32 slot) { return (17 * bank + 29 * slot) % MOE_MAX_EXPERTS; }
static uint64_t now_ns(void) { return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW); }

static void check_bank_result(const q4_router_topk *top, q4_u32 missing, const float *out,
                              q4_u32 bank, q4_u32 hidden) {
    q4_u32 seen = 0;
    float sum = 0.0f;
    for (q4_u32 k = 0; k < Q4_ROUTER_K; ++k) {
        for (q4_u32 slot = 0; slot < Q4_ROUTER_K; ++slot)
            if (top->ids[k] == expert_id(bank, slot)) seen |= 1u << slot;
        sum += top->weights[k];
    }
    require(missing == 0 && seen == (1u << Q4_ROUTER_K) - 1 && fabsf(sum - 1.0f) <= 3e-7f,
            "bank %u routed incorrectly", bank);
    float maxabs = 0.0f;
    for (q4_u32 h = 0; h < hidden; ++h) {
        require(isfinite(out[h]), "bank %u computed a nonfinite output", bank);
        maxabs = fmaxf(maxabs, fabsf(out[h]));
    }
    require(maxabs > 0.0f, "bank %u did not compute a nonzero result", bank);
}

static void check_bank(const moe_workspace *w, id<MTLBuffer> space, id<MTLBuffer> output,
                       q4_u32 bank, q4_u32 hidden) {
    const q4_router_topk *top = contents_at(space, w->topk);
    const q4_u32 *missing = contents_at(space, w->missing);
    check_bank_result(top, *missing, output.contents, bank, hidden);
}

static const char *const stage_names[] = {"router_projection", "topk", "gate_up", "down", "combine"};

static void run_isolated(id<MTLCommandQueue> queue, M1MoE *moe, id<MTLBuffer> resident,
                         id<MTLBuffer> slab, id<MTLBuffer> table, const moe_buffers *b,
                         uint64_t deadline, const char *phase, unsigned iteration, q4_u32 bank,
                         const uint64_t *stage_bytes, const uint64_t *stage_macs) {
    for (moe_stage stage = MOE_STAGE_PROJECT; stage < MOE_STAGE_COUNT; ++stage) {
        uint64_t begin = now_ns();
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
        require(moe_encode_stage(moe, e, resident, slab, table, b, 1, stage),
                "MoE stage %s encode failed", stage_names[stage]);
        uint64_t before_submit = now_ns();
        require(before_submit < deadline, "benchmark exceeded overall timeout");
        finish_before(cmd, e, MIN(COMMAND_TIMEOUT_S * (uint64_t)NSEC_PER_SEC, deadline - before_submit));
        uint64_t elapsed = now_ns() - begin;
        if (phase) {
            double gpu_ns = (cmd.GPUEndTime - cmd.GPUStartTime) * 1e9;
            require(cmd.GPUStartTime > 0 && gpu_ns > 0, "Metal stage %s GPU timing unavailable", stage_names[stage]);
            printf("%s,%u,%u,%s,%.0f,%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",
                   phase, iteration, bank, stage_names[stage], gpu_ns, elapsed, stage_bytes[stage], stage_macs[stage]);
        }
    }
}

static id<MTLCommandBuffer> run_full(id<MTLCommandQueue> queue, M1MoE *moe, id<MTLBuffer> resident,
                                    id<MTLBuffer> slab, id<MTLBuffer> table,
                                    const moe_buffers *b, uint64_t deadline) {
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    require(moe_encode(moe, e, resident, slab, table, b, 1), "MoE encode failed");
    uint64_t before_submit = now_ns();
    require(before_submit < deadline, "benchmark exceeded overall timeout");
    finish_before(cmd, e, MIN(COMMAND_TIMEOUT_S * (uint64_t)NSEC_PER_SEC, deadline - before_submit));
    return cmd;
}

static void power_state(const char *phase) {
    NSProcessInfo *p = NSProcessInfo.processInfo;
    printf("power_state phase=%s thermal_state=%ld low_power=%d\n", phase, (long)p.thermalState, p.lowPowerModeEnabled);
}

#include "chain.h"

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        bool profile = argc == 3 && strcmp(argv[2], "profile") == 0;
        bool check = argc == 3 && !strcmp(argv[2], "check");
        bool chain = argc == 4 && !strcmp(argv[3], "chain");
        require(argc == 2 || profile || check || chain,
                "usage: moe-bench METALLIB [profile | check] | HALF2 SCALAR chain");
        uint64_t start = now_ns(), deadline = start + TOTAL_TIMEOUT_S * (uint64_t)NSEC_PER_SEC;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLLibrary> lib = load_library(device, argv[1]);
        id<MTLCommandQueue> queue = [device newCommandQueue];
        require(queue != nil, "Metal command queue unavailable");

        const moe_shape s = {2048, 512, 512, 256};
        NSUInteger resident_bytes = 0, slab_bytes = 0;
        moe_resident_views v = resident_layout(&resident_bytes, s);
        moe_expert_view packed[Q4_ROUTER_K];
        for (q4_u32 k = 0; k < Q4_ROUTER_K; ++k) packed[k] = expert_layout(&slab_bytes, s);
        M1MoE *moe = make_moe(device, lib, &v, s.intermediate);
        moe_workspace w = layout(moe, 1);
        id<MTLBuffer> resident[BANKS], slabs[BANKS], table[BANKS];
        id<MTLBuffer> input = buffer(device, s.hidden * sizeof(float));
        id<MTLBuffer> space = buffer(device, w.bytes);
        id<MTLBuffer> output = buffer(device, (chain ? CHAIN_STEPS : 1) * s.hidden * sizeof(float));
        moe_buffers b = {input, space, output, 0, 0, 0};
        uint32_t seed = 0x977AC4E3;
        float *x = input.contents;
        for (q4_u32 h = 0; h < s.hidden; ++h) x[h] = 0.05f + (rng(&seed) & 255) / 2560.0f;
        for (q4_u32 i = 0; i < (check ? 2 : BANKS); ++i) {
            resident[i] = buffer(device, resident_bytes);
            slabs[i] = buffer(device, slab_bytes);
            table[i] = buffer(device, s.experts * sizeof(moe_expert_view));
            moe_expert_view *maps = table[i].contents;
            memset(maps, 0, table[i].length);
            fill_affine(resident[i], v.router, &seed);
            fill_affine(resident[i], v.shared_gate, &seed);
            fill_affine(resident[i], v.shared_up, &seed);
            fill_affine(resident[i], v.shared_down, &seed);
            fill_affine(resident[i], v.shared_router, &seed);
            _Float16 *bias = contents_at(resident[i], v.router.bias.offset);
            for (q4_u32 k = 0; k < Q4_ROUTER_K; ++k) {
                q4_u32 id = expert_id(i, k);
                maps[id] = packed[k];
                require(moe_validate_expert(moe, &maps[id], slab_bytes), "invalid expert geometry");
                fill_affine(slabs[i], packed[k].gate_up, &seed);
                fill_affine(slabs[i], packed[k].down, &seed);
                // Separate the eight bank-resident IDs from the others by a wide
                // margin, without bypassing any router rows or the softmax.
                q4_u32 groups = s.hidden / Q4_GROUP_SIZE;
                for (q4_u32 g = 0; g < groups; ++g) {
                    size_t j = (size_t)id * groups + g;
                    bias[j] = (_Float16)((float)bias[j] + 0.125f);
                }
            }
        }

        if (check) {
            printf("seeded_check device=%s\n", device.name.UTF8String);
            for (q4_u32 bank = 0; bank < 2; ++bank) {
                run_full(queue, moe, resident[bank], slabs[bank], table[bank], &b, deadline);
                check_bank(&w, space, output, bank, s.hidden);
                check_seeded(resident[bank], slabs[bank], table[bank], &v, s, &b, &w, bank, "full");
                float full[s.hidden];
                memcpy(full, output.contents, sizeof full);
                memset(space.contents, 0, space.length);
                memset(output.contents, 0, output.length);
                run_isolated(queue, moe, resident[bank], slabs[bank], table[bank], &b, deadline,
                             NULL, 0, bank, NULL, NULL);
                check_seeded(resident[bank], slabs[bank], table[bank], &v, s, &b, &w, bank, "isolated");
                require(!memcmp(full, output.contents, sizeof full), "full and isolated outputs differ");
            }
            puts("status=seeded-correctness-passed");
            return 0;
        }

        uint64_t resident_weight_bytes = weight_bytes(v.router) + weight_bytes(v.shared_gate) + weight_bytes(v.shared_up)
                                       + weight_bytes(v.shared_down) + weight_bytes(v.shared_router);
        uint64_t expert_weight_bytes = 0;
        uint64_t macs = projection_macs(v.router) + projection_macs(v.shared_gate) + projection_macs(v.shared_up)
                      + projection_macs(v.shared_down) + projection_macs(v.shared_router);
        for (q4_u32 k = 0; k < Q4_ROUTER_K; ++k) {
            expert_weight_bytes += weight_bytes(packed[k].gate_up) + weight_bytes(packed[k].down);
            macs += projection_macs(packed[k].gate_up) + projection_macs(packed[k].down);
        }
        uint64_t bytes = resident_weight_bytes + expert_weight_bytes;
        if (chain) {
            M1MoE *scalar = make_moe(device, load_library(device, argv[2]), &v, s.intermediate);
            printf("device=%s apple9_or_newer=%d h=%u i=%u shared_i=%u experts=%u topk=%u router_bits=%u\n",
                   device.name.UTF8String, [device supportsFamily:MTLGPUFamilyApple9],
                   s.hidden, s.intermediate, s.shared_intermediate, s.experts, Q4_ROUTER_K, v.router.bits);
            run_chain(device, queue, scalar, moe,
                      (chain_buffers){resident, slabs, table, b, &w, s.hidden * sizeof(float)}, bytes, macs, start, deadline);
            return 0;
        }
        uint64_t stage_bytes[MOE_STAGE_COUNT] = {
            [MOE_STAGE_PROJECT] = weight_bytes(v.router) + weight_bytes(v.shared_router),
            [MOE_STAGE_GATE_UP] = weight_bytes(v.shared_gate) + weight_bytes(v.shared_up),
            [MOE_STAGE_DOWN] = weight_bytes(v.shared_down),
        };
        uint64_t stage_macs[MOE_STAGE_COUNT] = {
            [MOE_STAGE_PROJECT] = projection_macs(v.router) + projection_macs(v.shared_router),
            [MOE_STAGE_GATE_UP] = projection_macs(v.shared_gate) + projection_macs(v.shared_up),
            [MOE_STAGE_DOWN] = projection_macs(v.shared_down),
        };
        for (q4_u32 k = 0; k < Q4_ROUTER_K; ++k) {
            stage_bytes[MOE_STAGE_GATE_UP] += weight_bytes(packed[k].gate_up);
            stage_bytes[MOE_STAGE_DOWN] += weight_bytes(packed[k].down);
            stage_macs[MOE_STAGE_GATE_UP] += projection_macs(packed[k].gate_up);
            stage_macs[MOE_STAGE_DOWN] += projection_macs(packed[k].down);
        }
        printf("device=%s apple9_or_newer=%d scenario=1-token-cached-Q4-MoE-with-Q8-router h=%u i=%u shared_i=%u experts=%u topk=%u\n",
               device.name.UTF8String, [device supportsFamily:MTLGPUFamilyApple9],
               s.hidden, s.intermediate, s.shared_intermediate, s.experts, Q4_ROUTER_K);
        printf("banks=%d first_gpu_use=%d warmups=%d warm_rotating_samples=%d command_timeout_s=%d overall_timeout_s=%d\n",
               BANKS, BANKS, WARMUPS, SAMPLES, COMMAND_TIMEOUT_S, TOTAL_TIMEOUT_S);
        printf("resident_weight_bytes=%" PRIu64 " expert_weight_bytes=%" PRIu64 " working_set_weight_bytes=%" PRIu64 "\n",
               resident_weight_bytes, expert_weight_bytes, bytes * BANKS);
        puts("cache=first-GPU-use after CPU initialization, then rotating through independent banks; no cache flush");
        if (profile) {
            puts("scope=one-serialized-command-buffer-per-stage; includes GPU command overhead and different cache/scheduling from full MoE");
            puts("do-not-sum-stage-durations-as-full-MoE; weight_bytes covers packed weight planes only");
            puts("phase,iteration,bank,stage,gpu_ns,host_encode_submit_wait_ns,weight_bytes,projection_macs");
        } else {
            puts("scope=one-serialized-command-buffer/routing+shared+routed+combine; excludes provisioning and I/O");
            puts("byte_rate=logical Q+FP16-scale+FP16-bias planes/GPU duration; not measured DRAM traffic");
            puts("phase,iteration,bank,gpu_ns,host_encode_submit_wait_ns,weight_bytes,projection_macs,effective_weight_GB_s");
        }
        for (unsigned i = 0; i < BANKS + WARMUPS + SAMPLES; ++i) {
            @autoreleasepool {
                q4_u32 bank = i % BANKS;
                const char *phase = i < BANKS ? "first_gpu_use" : i < BANKS + WARMUPS ? "warmup" : "warm_rotating";
                if (i == 0 || i == BANKS || i == BANKS + WARMUPS) power_state(phase);
                if (profile) {
                    run_isolated(queue, moe, resident[bank], slabs[bank], table[bank], &b, deadline,
                                 phase, i, bank, stage_bytes, stage_macs);
                } else {
                    uint64_t begin = now_ns();
                    id<MTLCommandBuffer> cmd = run_full(queue, moe, resident[bank], slabs[bank], table[bank], &b, deadline);
                    uint64_t elapsed = now_ns() - begin;
                    double gpu_ns = (cmd.GPUEndTime - cmd.GPUStartTime) * 1e9;
                    require(cmd.GPUStartTime > 0 && gpu_ns > 0, "Metal GPU timing unavailable at sample %u", i);
                    printf("%s,%u,%u,%.0f,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%.6f\n",
                           phase, i, bank, gpu_ns, elapsed, bytes, macs, (double)bytes / gpu_ns);
                }
                if (i < BANKS) check_bank(&w, space, output, bank, s.hidden);
            }
        }
        power_state("end");
        printf("status=complete runtime_ns=%" PRIu64 "\n", now_ns() - start);
    }
    return 0;
}
