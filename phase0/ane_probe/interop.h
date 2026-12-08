// interop.h -- frozen ANE <-> Metal handoff contract for the phase0 microprobe.
//
// ane.m owns main() and calls measureMetal() exactly once per numerically passing case.
// The Metal side implements measureMetal() in its own .m file and returns a JSON-serialisable
// NSDictionary (finite numbers only) that ane.m embeds verbatim as the case's "metal" object.
#ifndef PHASE0_ANE_INTEROP_H
#define PHASE0_ANE_INTEROP_H

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>

// Surface geometry (both surfaces are single-plane byte buffers, page-aligned base, alloc size a
// multiple of 64 KiB; map with IOSurfaceGetBaseAddress after IOSurfaceLock, or wrap zero-copy):
//
//   input : inC rows, each inputRowBytes long; row c starts at byte c * inputRowBytes.
//           x[c][t] (t < tokens) is an IEEE fp16 scalar at byte c * inputRowBytes + 2 * t.
//           Bytes after the first `tokens` scalars of a row are NOT yours: they are physical
//           zero padding and, in dynamic mode, packed fp16 weights W[c][0..outC) that the ANE reads
//           on every evaluation.  Touch only the logical scalars, and restore their original
//           values before returning; ane.m verifies the whole input surface is bit-identical on
//           return and re-checks the ANE numerics afterwards (violations fail the case).
//   output: outC rows, each outputRowBytes long; row o starts at byte o * outputRowBytes.
//           y[o][t] (t < tokens) is an IEEE fp16 scalar at byte o * outputRowBytes + 2 * t.
//           The ANE writes the whole row; bytes past `tokens` are physical padding.
//
// Row pitches are whatever the compiled ANE program requires (>= 2 * tokens), not necessarily
// 2 * tokens.  Do not assume tokens, inC or outC beyond what is passed.
//
// `evaluate` runs one synchronous ANE evaluation of the compiled model against exactly these two
// surfaces and returns YES on success.  It may be called any number of times, from the calling
// thread only, and not concurrently with itself.  The ANE reads input and writes output only
// while the block is executing; the Metal side is responsible for its own GPU->CPU/ANE and
// ANE->GPU visibility around each call (e.g. waitUntilCompleted before, wait after).
// All timings in the returned dictionary should be wall-clock and synchronised.
NSDictionary *measureMetal(IOSurfaceRef input, IOSurfaceRef output, NSUInteger inC, NSUInteger outC,
                           NSUInteger tokens, NSUInteger inputRowBytes, NSUInteger outputRowBytes,
                           BOOL (^evaluate)(void));

#endif
