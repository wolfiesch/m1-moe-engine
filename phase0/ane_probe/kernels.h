// kernels.h -- ANE MIL program generators for the phase0 probe (kernels.m).
#ifndef PHASE0_ANE_KERNELS_H
#define PHASE0_ANE_KERNELS_H

#import <Foundation/Foundation.h>

typedef NS_ENUM(int, AKKind) {
    AKKindBakedConv = 0,  // 1x1 conv, weights baked into the compiled model (BLOBFILE)
    AKKindDynMatmul = 1,  // weights read from the packed input IOSurface, matmul (primary dynamic)
    AKKindDynConv = 2,    // weights read from the packed input IOSurface, conv with a dynamic weight tensor
    AKKindStateConv = 3,  // MIL `state` tensor + read_state feeding a conv weight (compile/load probe only)
};

// Short stable names used in JSON.
const char *AKKindName(AKKind kind);

// MIL text for one kernel.  `width` is the MIL column count S' (>= logical tokens; equals tokens
// for the exact geometry).  Input tensor:
//   baked : x   [1, ic, 1, width]               fp16, activations only
//   dynamic: x  [1, ic, 1, width + oc]          fp16, per channel row c: width activations then
//                                               oc weights with wt[c][o] = W[o][c]
// Output: y [1, oc, 1, width] fp16 with y[o][t] = sum_c W[o][c] * x[c][t].
// `nonce` is embedded in an op name so every compile has a unique text hash (cold compile).
NSString *AKMil(AKKind kind, int ic, int oc, int width, NSString *nonce);

// Weight blob for BLOBFILE(offset=64): 64 B file header + 64 B chunk header + fp16 data.
// `w` is [oc][ic] row-major, n = oc*ic fp16 values.
NSData *AKWeightBlob(const _Float16 *w, size_t n);

#endif
