#import "chat_codec.h"
#include "chat.h"
#include "utf8.h"

static id fail(NSError **error, NSString *reason) {
    if (error) *error = [NSError errorWithDomain:@"WolfChatCodec" code:M1_EDATA
                                       userInfo:@{NSLocalizedDescriptionKey: reason}];
    return nil;
}

static BOOL named(id name) {
    if (![name isKindOfClass:NSString.class] || ![name length]) return NO;
    NSCharacterSet *invalid = [NSCharacterSet characterSetWithCharactersInString:@"<>\r\n"];
    return [name rangeOfCharacterFromSet:invalid].location == NSNotFound &&
        [name rangeOfCharacterFromSet:NSCharacterSet.whitespaceAndNewlineCharacterSet.invertedSet].location != NSNotFound;
}

static BOOL function(id entry) {
    return [entry isKindOfClass:NSDictionary.class] && [entry[@"type"] isEqual:@"function"] &&
        [entry[@"function"] isKindOfClass:NSDictionary.class] && named(entry[@"function"][@"name"]);
}

static BOOL textContent(id content) {
    if ([content isKindOfClass:NSString.class]) return YES;
    if (![content isKindOfClass:NSArray.class] || ![content count]) return NO;
    for (id part in content) {
        if (![part isKindOfClass:NSDictionary.class] || ![part[@"type"] isEqual:@"text"] ||
            ![part[@"text"] isKindOfClass:NSString.class]) return NO;
    }
    return YES;
}

// The template accepts looser inputs (including orphaned results). Require a
// complete OpenAI tool exchange before starting another generation.
static NSString *validate(NSDictionary *request) {
    if (![request isKindOfClass:NSDictionary.class]) return @"Expected a chat request";
    NSArray *messages = request[@"messages"], *tools = request[@"tools"];
    if (![messages isKindOfClass:NSArray.class] || !messages.count) return @"Expected nonempty messages";
    if (tools && ![tools isKindOfClass:NSArray.class]) return @"Expected a tools array";
    for (id tool in tools) {
        if (!function(tool)) return @"Invalid function tool";
        id params = tool[@"function"][@"parameters"];
        if (params && ![params isKindOfClass:NSDictionary.class]) return @"Invalid function parameters";
    }
    NSMutableSet *pending = [NSMutableSet set];
    for (id message in messages) {
        if (![message isKindOfClass:NSDictionary.class]) return @"Invalid message";
        id role = message[@"role"], calls = message[@"tool_calls"], content = message[@"content"];
        if ([role isEqual:@"tool"]) {
            id key = message[@"tool_call_id"];
            if (!key || ![pending containsObject:key]) return @"Unmatched tool_call_id";
            [pending removeObject:key];
        } else if (pending.count) return @"Missing tool result";
        if (calls && (![role isEqual:@"assistant"] || ![calls isKindOfClass:NSArray.class]))
            return @"Invalid assistant tool_calls";
        if (!textContent(content) && !([calls count] && (!content || content == NSNull.null)))
            return @"Expected text message content";
        for (id call in calls) {
            if (!function(call) || ![call[@"id"] isKindOfClass:NSString.class] || ![call[@"id"] length] ||
                [pending containsObject:call[@"id"]]) return @"Invalid or duplicate function call";
            id args = call[@"function"][@"arguments"];
            if ([args isKindOfClass:NSString.class]) {
                NSData *data = [args dataUsingEncoding:NSUTF8StringEncoding];
                args = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:NULL] : nil;
            }
            if (![args isKindOfClass:NSDictionary.class]) return @"Expected function arguments object";
            for (id key in args) if (!named(key)) return @"Invalid parameter name";
            [pending addObject:call[@"id"]];
        }
    }
    return pending.count ? @"Missing tool result" : nil;
}

// m1_parse_assistant_ids handles value semantics but intentionally skips junk
// between parameters. Check the complete envelope before accepting any call.
static BOOL validBody(NSString *body) {
    NSArray<NSString *> *lines = [[body stringByReplacingOccurrencesOfString:@"\r\n" withString:@"\n"]
                                  componentsSeparatedByString:@"\n"];
    NSUInteger n = lines.count;
    if (n < 4 || lines[0].length || lines.lastObject.length || ![lines[n-2] isEqual:@"</function>"] ||
        ![lines[1] hasPrefix:@"<function="] || ![lines[1] hasSuffix:@">"] || lines[1].length <= 11 ||
        !named([lines[1] substringWithRange:NSMakeRange(10, lines[1].length-11)])) return NO;
    NSMutableSet *seen = [NSMutableSet set];
    for (NSUInteger i = 2; i < n-2;) {
        NSString *tag = lines[i++];
        if (![tag hasPrefix:@"<parameter="] || ![tag hasSuffix:@">"] || tag.length <= 12) return NO;
        NSString *key = [tag substringWithRange:NSMakeRange(11, tag.length-12)];
        if (!named(key) || [seen containsObject:key]) return NO;
        [seen addObject:key];
        NSUInteger start = i;
        while (i < n-2 && ![lines[i] isEqual:@"</parameter>"]) {
            if ([lines[i] hasPrefix:@"<parameter="] || [lines[i] hasPrefix:@"</parameter>"] ||
                [lines[i] hasPrefix:@"<function="] || [lines[i] isEqual:@"</function>"]) return NO;
            ++i;
        }
        if (i == start || i == n-2) return NO;
        ++i;
    }
    return YES;
}

// A token can end in the middle of a scalar. Defer only that last scalar;
// strict UTF-8 conversion rejects malformed complete sequences, including WTF-8.
static NSUInteger completePrefix(const uint8_t *p, NSUInteger n) {
    if (!n || p[n-1] < 0x80) return n;
    NSUInteger i = n-1;
    while (i && n-i < 4 && (p[i] & 0xc0) == 0x80) --i;
    unsigned width = p[i] >= 0xf0 ? 4 : p[i] >= 0xe0 ? 3 : p[i] >= 0xc0 ? 2 : 1;
    return n-i < width ? i : n;
}

static NSString *utf8(const void *bytes, NSUInteger n) {
    if (!n) return @"";
    if (!m1_utf8_valid(bytes, n, false)) return nil;
    // Foundation strips a leading BOM. A token boundary is not a file
    // boundary: protect every initial U+FEFF, including repeated ones.
    if (n >= 3 && !memcmp(bytes, "\xef\xbb\xbf", 3)) {
        NSMutableData *prefixed = [NSMutableData dataWithBytes:" " length:1];
        [prefixed appendBytes:bytes length:n];
        return [[[NSString alloc] initWithData:prefixed encoding:NSUTF8StringEncoding] substringFromIndex:1];
    }
    return [[NSString alloc] initWithBytes:bytes length:n encoding:NSUTF8StringEncoding];
}

typedef enum { Visible, Thinking, Calling, BetweenCalls, Stopped } StreamState;

@implementation WolfChatCodec {
    m1_tok *_tok;
    int32_t _start, _think, _endThink, _call, _endCall, _end, _eot;
    StreamState _state;
    NSMutableData *_ids, *_pending;
    NSString *_failure;
}

- (instancetype)initWithDirectory:(NSString *)directory error:(NSError **)error {
    self = [super init];
    if (!self) return nil;
    char err[512] = {0};
    if (m1_tok_load(directory.fileSystemRepresentation, &_tok, err, sizeof err)) return fail(error, @(err));
    const char *names[] = {"<|im_start|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>", "<|endoftext|>"};
    int32_t *controls[] = {&_start, &_think, &_endThink, &_call, &_endCall, &_end, &_eot};
    for (size_t i = 0; i < sizeof names / sizeof *names; ++i) {
        *controls[i] = m1_tok_special_id(_tok, names[i], strlen(names[i]));
        if (*controls[i] < 0) return fail(error, @"Missing chat control token");
    }
    return self;
}

- (void)dealloc { m1_tok_free(_tok); }

- (NSData *)encodeRequest:(NSDictionary *)request error:(NSError **)error {
    _ids = _pending = nil;
    _systemPrefixTokens = 0;
    _failure = nil;
    _state = Visible;
    NSString *reason = validate(request);
    if (reason) return fail(error, reason);
    // Stable tool schema ordering keeps identical histories prefix-compatible.
    NSData *data = [NSJSONSerialization dataWithJSONObject:request options:NSJSONWritingSortedKeys error:error];
    if (!data) return nil;
    char err[512] = {0};
    m1_arena *arena = m1_arena_new();
    if (!arena) return fail(error, @"Cannot allocate chat arena");
    jv *root = jv_parse(arena, data.bytes, data.length, err, sizeof err);
    m1_chat_opts options = M1_CHAT_DEFAULTS;
    options.enable_thinking = 0;
    options.add_generation_prompt = true;
    m1_segs segments = {0};
    m1_ids ids = {0};
    uint8_t *labels = NULL;
    int rc = root ? m1_chat_encode(arena, jv_get(root, "messages"), jv_get(root, "tools"), &options,
                                   &segments, err, sizeof err) : M1_EDATA;
    if (!rc) rc = m1_chat_to_tokens(_tok, &segments, &ids, &labels, err, sizeof err);
    free(labels);
    m1_segs_free(&segments);
    m1_arena_free(arena);
    if (rc) {
        m1_ids_free(&ids);
        return fail(error, [NSString stringWithUTF8String:err] ?: @"Invalid chat request");
    }
    _ids = [NSMutableData data];
    // The template prepends one system turn with reasoning settings and tools.
    // Literal message text cannot encode a special start token.
    NSUInteger headers = 1;
    for (NSDictionary *message in request[@"messages"]) {
        NSString *role = message[@"role"];
        if (![role isEqual:@"system"] && ![role isEqual:@"developer"]) break;
        ++headers;
    }
    for (size_t i = 0; i < ids.n; ++i) {
        if (ids.v[i] != _start) continue;
        if (!headers) { _systemPrefixTokens = i; break; }
        --headers;
    }
    _pending = [NSMutableData data];
    return [NSData dataWithBytesNoCopy:ids.v length:ids.n * sizeof *ids.v freeWhenDone:YES];
}

- (NSString *)consumeTokens:(const uint32_t *)tokens count:(uint32_t)count {
    if (!_ids || _failure || !count) return @"";
    if (!tokens) { _failure = @"Missing token IDs"; return @""; }
    NSUInteger before = _ids.length / sizeof *tokens;
    [_ids appendBytes:tokens length:sizeof *tokens * count];
    NSString *delta = @"";
    for (uint32_t i = 0; i < count && !_failure; ++i) {
        int32_t t = (int32_t)tokens[i];
        if (_state == Stopped) { _failure = @"Data after stop token"; break; }
        if (tokens[i] < m1_tok_base_size(_tok)) {
            size_t len;
            const char *p = m1_tok_token_text(_tok, t, &len);
            [_pending appendBytes:p length:len];
            continue;
        }
        NSString *span = utf8(_pending.bytes, _pending.length);
        if (!span) { _failure = @"Invalid UTF-8 at control boundary"; break; }
        _pending.length = 0;
        if (_state == Visible) delta = span;
        if (_state == BetweenCalls && [span stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet].length) {
            _failure = @"Unexpected text after tool call";
        } else if (t == _think && before + i == 0) _state = Thinking;
        else if (t == _endThink && _state == Thinking) _state = Visible;
        else if (t == _call && (_state == Visible || _state == BetweenCalls)) _state = Calling;
        else if (t == _endCall && _state == Calling && validBody(span)) _state = BetweenCalls;
        else if ((t == _end || t == _eot) && (_state == Visible || _state == BetweenCalls)) {
            _state = Stopped;
            _ids.length -= sizeof *tokens;
        } else _failure = @"Invalid assistant control or tool markup";
    }
    if (!_failure && _state == Visible && _pending.length) {
        NSUInteger n = completePrefix(_pending.bytes, _pending.length);
        delta = utf8(_pending.bytes, n);
        if (!delta) _failure = @"Invalid UTF-8 in assistant text";
        else [_pending replaceBytesInRange:NSMakeRange(0, n) withBytes:NULL length:0];
    }
    return _failure ? @"" : delta;
}

- (NSDictionary *)finishWithError:(NSError **)error {
    NSData *ids = _ids;
    _ids = nil;
    if (!ids) return fail(error, @"No active chat request");
    if (_failure) return fail(error, _failure);
    if (_state == Calling || _state == Thinking) return fail(error, @"Incomplete assistant block");
    if (_pending.length) {
        NSString *tail = utf8(_pending.bytes, _pending.length);
        if (_state != BetweenCalls || !tail || [tail stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet].length)
            return fail(error, @"Incomplete UTF-8 or unexpected text after tool call");
    }
    char err[512] = {0};
    m1_buf buf = {0};
    int rc = m1_parse_assistant_ids(_tok, ids.bytes, ids.length / sizeof(int32_t), &buf, err, sizeof err);
    if (rc) { m1_buf_free(&buf); return fail(error, @(err)); }
    // Keep the template's parameter order and exact integer spelling when
    // replaying the OpenAI arguments string in the next request.
    m1_arena *arena = m1_arena_new();
    const jv *parsed = arena ? jv_parse(arena, buf.p, buf.len, err, sizeof err) : NULL;
    m1_buf_free(&buf);
    if (!parsed) { m1_arena_free(arena); return fail(error, @"Invalid assistant response"); }
    const jv *text = jv_get(parsed, "content"), *tools = jv_get(parsed, "tool_calls");
    NSMutableDictionary *message = [@{@"role": @"assistant", @"content": utf8(text->s, text->len)} mutableCopy];
    NSMutableArray *calls = [NSMutableArray array];
    for (size_t i = 0; i < tools->n; ++i) {
        const jv *call = tools->items[i], *name = jv_get(call, "name");
        m1_buf args = {0};
        int status = jv_dumps(jv_get(call, "arguments"), &args);
        NSString *json = status ? nil : utf8(args.p, args.len);
        NSData *data = [NSData dataWithBytesNoCopy:args.p length:args.len freeWhenDone:YES];
        if (!json || ![NSJSONSerialization JSONObjectWithData:data options:0 error:NULL]) {
            m1_arena_free(arena);
            return fail(error, @"Invalid tool arguments");
        }
        NSDictionary *fn = @{@"name": utf8(name->s, name->len), @"arguments": json};
        [calls addObject:@{@"id": [@"call_" stringByAppendingString:NSUUID.UUID.UUIDString], @"type": @"function", @"function": fn}];
    }
    m1_arena_free(arena);
    if (calls.count) message[@"tool_calls"] = calls;
    return message;
}
@end
