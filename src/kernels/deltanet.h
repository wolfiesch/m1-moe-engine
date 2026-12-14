#ifndef M1MOE_DELTANET_H
#define M1MOE_DELTANET_H

#include "../../include/q4_contract.h"

/* Model dimensions, shared by the host and Metal. Query/key heads are repeated
 * over consecutive value heads; each head is normalized independently. */
typedef struct {
    q4_u32 hidden, key_heads, value_heads, key_dim, value_dim, conv_width;
    q4_f32 rms_epsilon;
} q4_deltanet_shape;

/* Tokens per block of the wide-prefill convolution kernel (deltanet_conv_wide) and of the staged update kernel
 * (deltanet_update_staged, one 32-lane row of q and k per token and thread), and the threads of one threadgroup of
 * the staged update (four simdgroups, each owning four columns of both halves of the value row), shared by the
 * host and Metal. */
enum { Q4_DELTANET_CONV_TOKENS = 16, Q4_DELTANET_UPDATE_TOKENS = 8, Q4_DELTANET_UPDATE_THREADS = 128 };

#ifndef __METAL_VERSION__
#import <Metal/Metal.h>
@class Q4DenseAffine;

NS_ASSUME_NONNULL_BEGIN

enum { Q4_DELTANET_PREFIX_MAX_TOKENS = 8 };

typedef struct { __unsafe_unretained id<MTLBuffer> buffer; q4_affine_view view; } q4_deltanet_matrix;
typedef struct { __unsafe_unretained id<MTLBuffer> buffer; q4_tensor_view view; } q4_deltanet_raw;

typedef struct {
    q4_deltanet_matrix qkv, z, beta, alpha, out;
    q4_deltanet_raw conv, a_log, dt_bias, norm;
} q4_deltanet_weights;

typedef NS_ENUM(NSUInteger, Q4DeltaNetStage) {
    Q4DeltaNetQKV,            /* [T, 2 * key_heads * key_dim + value_heads * value_dim] */
    Q4DeltaNetZ,              /* [T, value_heads * value_dim] */
    Q4DeltaNetBetaLogits,     /* [T, value_heads] */
    Q4DeltaNetAlphaLogits,    /* [T, value_heads] */
    Q4DeltaNetBeforeNorm,     /* [T, value_heads, value_dim] */
    Q4DeltaNetAfterNorm,      /* [T, value_heads, value_dim], also the out projection input */
};

@interface Q4DeltaNet : NSObject
- (instancetype)init NS_UNAVAILABLE;
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                               library:(id<MTLLibrary>)library
                                 shape:(q4_deltanet_shape)shape
                                 error:(NSError * _Nullable * _Nullable)error NS_DESIGNATED_INITIALIZER;

/* Allocate one state per (layer, sequence). Zero the entire buffer before the
 * first call (e.g. with a blit fill); subsequent calls advance it in place.
 * FP32 layout: [value_heads, key_dim, value_dim] recurrent state followed by
 * [conv_width - 1, conv_channels] unactivated QKV history, oldest first. */
@property(nonatomic, readonly) NSUInteger stateBytes;
/* Per-row byte stride of the compact prefix input log (raw QKV if conv_width > 1,
 * post-L2 convolved QKV, and decay/beta gates). */
@property(nonatomic, readonly) NSUInteger prefixLogRowBytes;

/* Scratch may be reused between ordered calls. Ranges are byte offsets from
 * the workspace base, visible after encode completes, valid until next reuse.
 * Zero size means an invalid token count, unavailable range, or size overflow. */
- (NSUInteger)workspaceBytesForTokens:(q4_u32)tokens;
- (q4_range)workspaceRangeForStage:(Q4DeltaNetStage)stage tokens:(q4_u32)tokens;

/* Single unpadded sequence; input and output are dense FP32 [T, hidden]. Input
 * is the mixed, normalized hidden handed to linear_attn (not the HC streams).
 * State and workspace are separate from each other and from I/O, both at offset 0.
 * I/O offsets must be 4-byte aligned and can designate the same storage. Weight
 * byte ranges are relative to their own buffers; dense BF16 weights must start
 * at 4-byte aligned offsets. Weights must not overlap writable storage. The
 * caller retains resources and orders reuse and submissions on this device.
 * This method neither commits nor waits. On NO, do not submit the command
 * buffer: validation of the shared projection bindings may fail mid-encode. */
- (BOOL)encode:(id<MTLComputeCommandEncoder>)encoder
       weights:(const q4_deltanet_weights *)weights
         input:(id<MTLBuffer>)input inputOffset:(NSUInteger)inputOffset
        output:(id<MTLBuffer>)output outputOffset:(NSUInteger)outputOffset
         state:(id<MTLBuffer>)state workspace:(id<MTLBuffer>)workspace
        tokens:(q4_u32)tokens;

/* Optional device-only prefix input log for 1..Q4_DELTANET_PREFIX_MAX_TOKENS rows.
 * Row i (i = 0..tokens-2) at prefixOffset + i * prefixLogRowBytes stores the inputs
 * required by encodeRestore: to replay rows 0..keep-1 onto the pre-branch snapshot.
 * For T=1 no rows are written. Use separate storage and a 4-byte aligned offset.
 * A nil buffer with offset 0 selects the ordinary path at any valid width. */
- (BOOL)encode:(id<MTLComputeCommandEncoder>)encoder
       weights:(const q4_deltanet_weights *)weights
         input:(id<MTLBuffer>)input inputOffset:(NSUInteger)inputOffset
        output:(id<MTLBuffer>)output outputOffset:(NSUInteger)outputOffset
         state:(id<MTLBuffer>)state workspace:(id<MTLBuffer>)workspace
     prefixLog:(nullable id<MTLBuffer>)prefixLog prefixOffset:(NSUInteger)prefixOffset
        tokens:(q4_u32)tokens;

/* Replay keep (1..Q4_DELTANET_PREFIX_MAX_TOKENS-1) logged rows onto a pre-branch
 * snapshot into state (state may equal snapshot only when snapshotOffset == 0).
 * Writes only to state; disjoint layers require no barrier between calls. */
- (BOOL)encodeRestore:(id<MTLComputeCommandEncoder>)encoder
             snapshot:(id<MTLBuffer>)snapshot snapshotOffset:(NSUInteger)snapshotOffset
            prefixLog:(id<MTLBuffer>)prefixLog prefixOffset:(NSUInteger)prefixOffset
                state:(id<MTLBuffer>)state
                 keep:(q4_u32)keep;

/* Prefill variant for wide tiles: the same computation with qkv, z and out (and, for 128-wide heads, beta and
 * alpha stacked under qkv in one product) applied as GEMMs through dense, so their sums are reassociated relative
 * to encode:. Opens and closes its own encoders on the command buffer; the caller has none open. The stage ranges
 * of a wide call that stacks beta and alpha are not per-stage matrices: the QKV, BetaLogits and AlphaLogits
 * ranges together hold one row of channels + 2 * value_heads floats per token. */
- (BOOL)encodeWide:(id<MTLCommandBuffer>)commandBuffer dense:(Q4DenseAffine *)dense
           weights:(const q4_deltanet_weights *)weights
             input:(id<MTLBuffer>)input inputOffset:(NSUInteger)inputOffset
            output:(id<MTLBuffer>)output outputOffset:(NSUInteger)outputOffset
             state:(id<MTLBuffer>)state workspace:(id<MTLBuffer>)workspace
            tokens:(q4_u32)tokens;

/* encodeWide with the z product left to the caller. Needs the stacked 128-wide-head layout (-wideProjectsZ); the
 * caller first expands the layer's weights with -encodeWideExpand (z, then the other four; once per layer, before
 * any tile) and has the CPU or another unit write z = input . z_weights^T into `z` at zOffset:
 * [tokens, value_heads * value_dim] FP32, rows adjacent. `beforeNorm` is called with no encoder open, just before
 * the first command that reads z; make the GPU wait for the producer there. The dense scratch slot that holds the
 * z weights must keep them until the producer is done. */
- (BOOL)encodeWide:(id<MTLCommandBuffer>)commandBuffer dense:(Q4DenseAffine *)dense
           weights:(const q4_deltanet_weights *)weights
             input:(id<MTLBuffer>)input inputOffset:(NSUInteger)inputOffset
            output:(id<MTLBuffer>)output outputOffset:(NSUInteger)outputOffset
             state:(id<MTLBuffer>)state workspace:(id<MTLBuffer>)workspace
            tokens:(q4_u32)tokens
         externalZ:(id<MTLBuffer>)z zOffset:(NSUInteger)zOffset
        beforeNorm:(void (^)(id<MTLCommandBuffer>))beforeNorm;

/* Whether wide calls stack the weights (128-wide heads): slot -wideZSlot of the dense scratch then holds z. */
- (BOOL)wideProjectsZ;
@property (nonatomic, readonly) NSUInteger wideZSlot;

/* Expands the z weights (zOnly) or the other four (qkv, beta, alpha, out) into the dense scratch, stacked order, in an
 * encoder of its own. Call it twice per layer, z first, so the CPU can start on z while the rest expands. */
- (BOOL)encodeWideExpand:(id<MTLCommandBuffer>)commandBuffer dense:(Q4DenseAffine *)dense
                 weights:(const q4_deltanet_weights *)weights zOnly:(BOOL)zOnly;
@end

/* Session checkpoint at an interior position of one append. While armed on the calling thread, the next encode,
 * encodeWide or externalZ encodeWide also stores the layer's state as it stands after the first keep tokens of that
 * call (1 <= keep <= tokens) to buffer at offset, in the stateBytes layout: recurrent state, then convolution
 * history. The stores happen inside the ordinary convolution and update dispatches; the call's arithmetic, launch
 * geometry, output and final state are unchanged. The first armed encode specializes the capture kernels once.
 * Arm immediately before the matching encode and disarm with (nil, 0, 0) immediately after it; the scope is not
 * retained, so the buffer must outlive the arming. The buffer must be on the layer's device, separate from that
 * call's state, workspace, I/O, prefix log, z and weight buffers, with offset % 4 == 0 and stateBytes past offset;
 * an encode rejects (returns NO without encoding) an armed capture that does not fit, and an offset or keep
 * without a buffer. encodeRestore ignores the scope. */
void q4_deltanet_set_session_capture(id<MTLBuffer> _Nullable buffer, NSUInteger offset, uint32_t keep);

NS_ASSUME_NONNULL_END
#endif
#endif
