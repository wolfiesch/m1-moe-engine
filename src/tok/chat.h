#ifndef M1MOE_TOK_CHAT_H
#define M1MOE_TOK_CHAT_H

/* C port of Qwen4ChatEncoder (phase2/fixtures/common/tokenizer/encoding_qwen4.py): OpenAI-style messages + tools ->
 * ordered segments (scaffolding recognises control tokens, data never does) -> token IDs and per-token trainable
 * flags. The same segment rules the phase1 reference renderer used to lock the 20 prompt token sequences. */
#include "bpe.h"
#include "json.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *text;    /* arena-owned */
    size_t len;
    bool allow_special, trainable;
    const char *tag;     /* static provenance label */
} m1_seg;

typedef struct { m1_seg *v; size_t n, cap; } m1_segs;
void m1_segs_free(m1_segs *s);   /* frees the array; text lives in the caller's arena */

typedef struct {
    int enable_thinking;             /* -1 None, 0 False, 1 True */
    const char *reasoning_effort;    /* NULL = None; "xhigh" | "high" | "low" | "off" */
    int preserve_thinking;           /* -1 None (= True), 0, 1 */
    bool add_generation_prompt;
} m1_chat_opts;
extern const m1_chat_opts M1_CHAT_DEFAULTS;   /* encode()'s defaults: None / None / True / no generation prompt */

/* Qwen4ChatEncoder.encode(): messages (JSON array) and tools (JSON array or NULL). Segment text is allocated in
 * `arena`, which must outlive `out`. Python ValueError/TypeError/KeyError cases return M1_EDATA with a message. */
int m1_chat_encode(m1_arena *arena, const jv *messages, const jv *tools, const m1_chat_opts *opts, m1_segs *out,
                   char *err, size_t err_size);
int m1_chat_render_string(const m1_segs *segs, m1_buf *out);

/* to_tokens_and_labels(): ids plus one trainable flag per id (labels are ids where flag is set, -100 elsewhere). */
int m1_chat_to_tokens(const m1_tok *tok, const m1_segs *segs, m1_ids *ids, uint8_t **trainable,
                      char *err, size_t err_size);

/* phase1 eval_positions(): t such that token t+1 is trainable. Returns malloc'd array (*n entries). */
int m1_eval_positions(const uint8_t *trainable, size_t n_tokens, size_t **pos, size_t *n);
/* phase1 thin(): even spacing with Python round() (half-to-even), at most cap positions; in place, returns new n. */
size_t m1_thin_positions(size_t *pos, size_t n, size_t cap);

/* parse_assistant_response_ids(): decoded assistant body -> {"reasoning_content", "content", "tool_calls"} JSON
 * (json.dumps text appended to out). Boundaries are control IDs; incomplete blocks return M1_EDATA. */
int m1_parse_assistant_ids(const m1_tok *tok, const int32_t *ids, size_t n, m1_buf *out, char *err, size_t err_size);

#ifdef __cplusplus
}
#endif
#endif
