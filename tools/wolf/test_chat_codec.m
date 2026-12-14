#import "chat_codec.h"
#include "bpe.h"
#include <assert.h>

static m1_tok *tok;
static WolfChatCodec *codec;
static NSDictionary *user;

static NSData *encode(NSArray *messages) {
    NSError *error = nil;
    NSData *data = [codec encodeRequest:@{@"messages": messages} error:&error];
    assert(data.length && data.length % sizeof(uint32_t) == 0 && !error);
    return data;
}

static void badRequest(NSDictionary *request) {
    NSError *error = nil;
    assert(![codec encodeRequest:request error:&error] && error.localizedDescription.length);
}

static NSString *decode(NSData *ids) {
    m1_buf buf = {0};
    assert(!m1_tok_decode_bytes(tok, ids.bytes, ids.length / sizeof(uint32_t), &buf));
    NSString *s = [[NSString alloc] initWithBytes:buf.p length:buf.len encoding:NSUTF8StringEncoding];
    m1_buf_free(&buf);
    return s;
}

static NSData *tokens(NSString *text, BOOL special) {
    m1_ids ids = {0};
    NSData *bytes = [text dataUsingEncoding:NSUTF8StringEncoding];
    assert(!m1_tok_encode(tok, bytes.bytes, bytes.length, special, &ids, NULL, 0));
    return [NSData dataWithBytesNoCopy:ids.v length:sizeof *ids.v * ids.n freeWhenDone:YES];
}

static NSString *consume(NSData *ids, unsigned chunk) {
    const uint32_t *p = ids.bytes;
    uint32_t n = (uint32_t)(ids.length / sizeof *p);
    NSMutableString *s = [NSMutableString string];
    for (uint32_t i = 0; i < n; i += chunk) [s appendString:[codec consumeTokens:p+i count:MIN(chunk, n-i)]];
    return s;
}

static void badStream(NSData *ids) {
    encode(@[user]);
    consume(ids, 1);
    NSError *error = nil;
    assert(![codec finishWithError:&error] && error.localizedDescription.length);
}

static void testUTF8(void) {
    uint32_t bytes[256];
    for (int i = 0; i < 256; ++i) bytes[i] = UINT32_MAX;
    for (uint32_t i = 0; i < m1_tok_base_size(tok); ++i) {
        size_t n;
        const unsigned char *p = (const unsigned char *)m1_tok_token_text(tok, i, &n);
        if (n == 1) bytes[p[0]] = i;
    }
    NSString *text = @"Aå中\U00010348\ufeffe\u0301\0Z";
    NSData *utf = [text dataUsingEncoding:NSUTF8StringEncoding];
    encode(@[user]);
    NSMutableString *out = [NSMutableString string];
    for (NSUInteger i = 0; i < utf.length; ++i) {
        uint8_t byte = ((const uint8_t *)utf.bytes)[i];
        NSString *delta = [codec consumeTokens:&bytes[byte] count:1];
        [out appendString:delta];
        NSData *complete = [out dataUsingEncoding:NSUTF8StringEncoding];
        assert(complete.length <= i+1 && !memcmp(complete.bytes, utf.bytes, complete.length));
        if (i == 1 || i == 3 || i == 4 || (i >= 6 && i < 9)) assert(!delta.length);
        else if (i == 2 || i == 5 || i == 9) assert(delta.length);
    }
    assert([[out dataUsingEncoding:NSUTF8StringEncoding] isEqual:utf]);
    assert([[[codec finishWithError:NULL][@"content"] dataUsingEncoding:NSUTF8StringEncoding] isEqual:utf]);
    uint32_t cases[][4] = {{bytes[0xf0], bytes[0x90]}, {bytes[0xc0], bytes[0xaf]},
                           {bytes[0xed], bytes[0xa0], bytes[0x80]}, {bytes[0xf4], bytes[0x90], bytes[0x80], bytes[0x80]}};
    const size_t lengths[] = {2, 2, 3, 4};
    for (int i = 0; i < 4; ++i) badStream([NSData dataWithBytes:cases[i] length:lengths[i]*sizeof(uint32_t)]);
    uint32_t invalid = UINT32_MAX;
    badStream([NSData dataWithBytes:&invalid length:sizeof invalid]);
}

static void testToolHistory(void) {
    NSDictionary *tool = @{@"type": @"function", @"function": @{@"name": @"weather", @"parameters": @{@"type": @"object"}}};
    NSString *reply = @"<think>hidden</think>Looking up…<tool_call>\n<function=weather>\n"
        @"<parameter=city>\n東京\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\n"
        @"<tool_call>\n<function=weather>\n</function>\n</tool_call><|im_end|>";
    NSData *body = tokens(reply, YES);
    for (unsigned chunk = 1; chunk <= body.length / sizeof(uint32_t) + 1; ++chunk) {
        @autoreleasepool {
            NSDictionary *request = @{@"messages": @[user], @"tools": @[tool]};
            NSData *prompt = [codec encodeRequest:request error:NULL];
            assert([decode(prompt) containsString:@"# Tools"]);
            assert([consume(body, chunk) isEqual:@"Looking up…"]);
            NSUInteger toolPrefix = codec.systemPrefixTokens;
            assert(toolPrefix > 0 && [decode([prompt subdataWithRange:NSMakeRange(0, toolPrefix * sizeof(uint32_t))])
                hasSuffix:@"<|im_end|>\n"]);
            NSDictionary *message = [codec finishWithError:NULL];
            assert([message[@"role"] isEqual:@"assistant"] && [message[@"content"] isEqual:@"Looking up…"]);
            assert(!message[@"reasoning_content"]);
            NSArray *calls = message[@"tool_calls"];
            assert(calls.count == 2 && ![calls[0][@"id"] isEqual:calls[1][@"id"]]);
            assert([calls[0][@"type"] isEqual:@"function"] && [calls[0][@"function"][@"name"] isEqual:@"weather"]);
            NSData *args = [calls[0][@"function"][@"arguments"] dataUsingEncoding:NSUTF8StringEncoding];
            NSDictionary *expected = @{@"days": @3, @"city": @"東京"};
            assert([[NSJSONSerialization JSONObjectWithData:args options:0 error:NULL] isEqual:expected]);
            NSDictionary *a = @{@"role": @"tool", @"content": @"result-A", @"tool_call_id": calls[0][@"id"]};
            NSDictionary *b = @{@"role": @"tool", @"content": @"result-B", @"tool_call_id": calls[1][@"id"]};
            NSDictionary *next = @{@"messages": @[user, message, b, a], @"tools": @[tool]};
            NSData *continued = [codec encodeRequest:next error:NULL];
            assert(continued.length > prompt.length && !memcmp(continued.bytes, prompt.bytes, prompt.length));
            NSString *rendered = decode(continued);
            assert([rendered containsString:@"<parameter=city>\n東京\n</parameter>"]);
            assert([rendered rangeOfString:@"result-A"].location < [rendered rangeOfString:@"result-B"].location);
            assert([rendered hasSuffix:@"<|im_start|>assistant\n<think></think>"]);
            badRequest(@{@"messages": @[user, message, a]});
            badRequest(@{@"messages": @[user, message, a, a]});
            badRequest(@{@"messages": @[user, a]});
        }
    }
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        assert(argc == 2 && !m1_tok_load(argv[1], &tok, NULL, 0));
        codec = [[WolfChatCodec alloc] initWithDirectory:@(argv[1]) error:NULL];
        assert(codec);
        user = @{@"role": @"user", @"content": @"hello"};
        NSString *expected = @"<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            @"<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think></think>";
        assert([encode(@[user]) isEqual:tokens(expected, YES)]);
        NSDictionary *sys = @{@"role": @"system", @"content": @"keep <|im_start|> literal"};
        NSDictionary *dev = @{@"role": @"developer", @"content": @"reply briefly"};
        NSData *a = encode(@[sys, dev, user]);
        NSUInteger boundary = codec.systemPrefixTokens * sizeof(uint32_t);
        NSData *b = encode(@[sys, dev, @{@"role": @"user", @"content": @"different"}]);
        assert(boundary && boundary == codec.systemPrefixTokens * sizeof(uint32_t));
        assert(!memcmp(a.bytes, b.bytes, boundary));
        assert([decode([b subdataWithRange:NSMakeRange(boundary, b.length - boundary)]) hasPrefix:@"<|im_start|>user\n"]);
        encode(@[user]);
        assert(![codec consumeTokens:NULL count:0].length);
        NSString *literal = @"<think>literal</think><tool_call><|im_end|>";
        assert([consume(tokens(literal, NO), 1) isEqual:literal]);
        assert(!consume(tokens(@"<|endoftext|>", YES), 1).length);
        assert([[codec finishWithError:NULL][@"content"] isEqual:literal]);
        assert(![codec finishWithError:NULL]);
        testUTF8();
        testToolHistory();
        for (NSString *s in @[@"<think>unfinished", @"</think>", @"text<think>x</think>", @"<tool_call>",
             @"<tool_call>\n<function=x>\n</function>\n</tool_call>tail", @"<|im_end|>extra", @"<|im_start|>",
             @"<tool_call>\n<function=x>\n<parameter=p>\nvalue\n</function>\n</tool_call>",
             @"<tool_call>\n<function=x>\njunk\n</function>\n</tool_call>", @"<tool_call>bad</tool_call>",
             @"<tool_call>\n<function=x>\n<parameter=p>\na\n</parameter>\n<parameter=p>\nb\n</parameter>\n</function>\n</tool_call>"])
            badStream(tokens(s, YES));
        badRequest(@{@"messages": @[]});
        badRequest(@{@"messages": @[@{@"role": @"unknown", @"content": @"x"}]});
        badRequest(@{@"messages": @[user], @"tools": @[@{}]});
        badRequest(@{@"messages": @[@{@"role": @"user", @"content": @42}]});
        badRequest(@{@"messages": @[user, @{@"role": @"assistant", @"content": NSNull.null, @"tool_calls": @[
            @{@"type": @"function", @"id": @"x", @"function": @{@"name": @"weather", @"arguments": @"{"}}]},
            @{@"role": @"tool", @"tool_call_id": @"x", @"content": @"ok"}]});
        encode(@[user]);
        consume(tokens(@"<think>discard", YES), 2);
        encode(@[user]);
        assert([consume(tokens(@"fresh<|im_end|>", YES), 8) isEqual:@"fresh"]);
        assert([[codec finishWithError:NULL][@"content"] isEqual:@"fresh"]);
        m1_tok_free(tok);
        puts("WolfChatCodec CPU checks passed");
    }
    return 0;
}
