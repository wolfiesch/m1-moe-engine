#import "../../../src/kernels/affine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { Rows = 7, Cols = 64, T = 8, Codes = Rows * Cols / 2, Meta = Rows * sizeof(_Float16) };

static void require(BOOL ok, const char *message) {
    if (!ok) {
        fprintf(stderr, "%s\n", message);
        exit(1);
    }
}

int main(int argc, const char **argv) {
    if (argc != 2) return 2;
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        NSError *error = nil;
        id<MTLLibrary> lib = [d newLibraryWithURL:url error:&error];
        id<MTLComputePipelineState> baseline = q4_affine_pipeline(d, lib, &error);
        id<MTLComputePipelineState> batch = q4_affine_batch_pipeline(d, lib, &error);
        require(d && lib && baseline && batch, error.localizedDescription.UTF8String ?: "Metal selector setup failed");
        id<MTLBuffer> weights = [d newBufferWithLength:Codes + 2 * Meta options:MTLResourceStorageModeShared];
        id<MTLBuffer> input = [d newBufferWithLength:T * Cols * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> expected = [d newBufferWithLength:T * Rows * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> control = [d newBufferWithLength:expected.length options:MTLResourceStorageModeShared];
        id<MTLBuffer> tile = [d newBufferWithLength:expected.length options:MTLResourceStorageModeShared];
        id<MTLBuffer> b1 = [d newBufferWithLength:Rows * sizeof(float) options:MTLResourceStorageModeShared];
        require(weights && input && expected && control && tile && b1, "Metal selector buffers unavailable");
        unsigned char *w = weights.contents;
        float *x = input.contents;
        for (unsigned i = 0; i < Codes; ++i) w[i] = (unsigned char)(i * 73 + i / 7);
        for (unsigned i = 0; i < Rows; ++i) {
            ((_Float16 *)(w + Codes))[i] = (_Float16)((i + 1) / 128.f);
            ((_Float16 *)(w + Codes + Meta))[i] = (_Float16)(-0.25f - i / 16.f);
        }
        for (unsigned i = 0; i < T * Cols; ++i) x[i] = ((int)(i % 29) - 15) / 19.f;
        memset(expected.contents, 0xa1, expected.length);
        memset(control.contents, 0xc7, control.length);
        memset(tile.contents, 0xfb, tile.length);
        const q4_affine_view v = {Rows, Cols, 4, Q4_GROUP_SIZE, {0, Codes}, {Codes, Meta}, {Codes + Meta, Meta}};
        id<MTLCommandQueue> queue = d.newCommandQueue;
        id<MTLCommandBuffer> cb = queue.commandBuffer;
        id<MTLComputeCommandEncoder> enc = cb.computeCommandEncoder;
        require(q4_affine_encode(enc, baseline, weights, v, input, 0, expected, 0, T, Q4_DTYPE_F32, Q4_DTYPE_F32),
                "Forced GEMV encoder failed");
        const BOOL previous = q4_affine_set_batch_enabled(NO);
        require(previous, "Initial encoding-thread mode must be enabled");
        require(!q4_affine_set_batch_enabled(NO), "Nested control scope lost the prior disabled mode");
        // An omitted batch PSO fails for T=8 when tiled dispatch is selected.
        require(q4_affine_encode_batched(enc, baseline, nil, weights, v, input, 0, control, 0, T, Q4_DTYPE_F32, Q4_DTYPE_F32),
                "Disabled selector still required a tiled pipeline");
        require(!q4_affine_set_batch_enabled(previous), "Restoration did not observe the prior disabled mode");
        require(!q4_affine_encode_batched(enc, baseline, nil, weights, v, input, 0, tile, 0, T, Q4_DTYPE_F32, Q4_DTYPE_F32),
                "Restored selector did not require the tiled pipeline");
        require(q4_affine_encode_batched(enc, baseline, batch, weights, v, input, 0, tile, 0, T, Q4_DTYPE_F32, Q4_DTYPE_F32),
                "Enabled selector could not encode a tile");
        require(q4_affine_encode_batched(enc, baseline, nil, weights, v, input, 0, b1, 0, 1, Q4_DTYPE_F32, Q4_DTYPE_F32),
                "Enabled selector changed B1 dispatch");
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        require(cb.status == MTLCommandBufferStatusCompleted, cb.error.localizedDescription.UTF8String ?: "GPU selector test failed");
        require(!memcmp(expected.contents, control.contents, expected.length), "Selector control differed from direct GEMV");
        require(!memcmp(expected.contents, tile.contents, expected.length), "Selector tiled result differed from direct GEMV");
        require(!memcmp(expected.contents, b1.contents, b1.length), "B1 changed after restoring the selector");
        puts("Affine encoder-thread scope restores correctly; forced GEMV, scoped control, restored tiles, and B1 match bitwise.");
    }
    return 0;
}
