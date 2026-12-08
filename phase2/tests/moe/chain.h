#ifndef M1MOE_TEST_MOE_CHAIN_H
#define M1MOE_TEST_MOE_CHAIN_H

enum { CHAIN_STEPS = 40, CHAIN_PAIRS = 2 * BANKS };

typedef struct {
    q4_router_topk top;
    q4_u32 missing;
} chain_trace;

typedef struct {
    id<MTLBuffer> __strong *resident, *slabs, *table;
    moe_buffers buffers;
    const moe_workspace *workspace;
    NSUInteger output_bytes;
} chain_buffers;

static id<MTLCommandBuffer> encode_chain(id<MTLCommandQueue> queue, M1MoE *moe,
                                         const chain_buffers *chain, q4_u32 start_bank,
                                         id<MTLBuffer> trace, uint64_t deadline) {
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = nil;
    moe_buffers b = chain->buffers;
    for (unsigned step = 0; step < CHAIN_STEPS; ++step) {
        q4_u32 bank = (start_bank + step) % BANKS;
        b.output_offset = step * chain->output_bytes;
        if (!e) e = [cmd computeCommandEncoder];
        require(moe_encode(moe, e, chain->resident[bank], chain->slabs[bank], chain->table[bank], &b, 1),
                "chain encode failed at step %u (bank %u)", step, bank);
        if (trace) {
            // Untimed proof: snapshot each route before the next call reuses workspace.
            [e endEncoding];
            e = nil;
            id<MTLBlitCommandEncoder> copy = [cmd blitCommandEncoder];
            require(copy != nil, "could not encode chain proof readback");
            NSUInteger offset = step * sizeof(chain_trace);
            [copy copyFromBuffer:b.workspace sourceOffset:chain->workspace->topk
                        toBuffer:trace destinationOffset:offset + offsetof(chain_trace, top) size:sizeof(q4_router_topk)];
            [copy copyFromBuffer:b.workspace sourceOffset:chain->workspace->missing
                        toBuffer:trace destinationOffset:offset + offsetof(chain_trace, missing) size:sizeof(q4_u32)];
            [copy endEncoding];
        } else if (step + 1 < CHAIN_STEPS) {
            // Full invocations share scratch; the encoder may not reorder across them.
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }
    uint64_t before_submit = now_ns();
    require(before_submit < deadline, "chain exceeded overall timeout");
    finish_before(cmd, e, MIN(COMMAND_TIMEOUT_S * (uint64_t)NSEC_PER_SEC, deadline - before_submit));
    return cmd;
}

static const char *const chain_variant[] = {"scalar-nibble", "half2"};

static void run_chain(id<MTLDevice> device, id<MTLCommandQueue> queue, M1MoE *scalar, M1MoE *half2,
                      chain_buffers chain, uint64_t bytes, uint64_t macs, uint64_t start, uint64_t deadline) {
    M1MoE *variants[] = {scalar, half2};
    NSUInteger output_bytes = chain.output_bytes;
    id<MTLBuffer> output = chain.buffers.output;
    id<MTLBuffer> trace = buffer(device, CHAIN_STEPS * sizeof(chain_trace));
    const char *out = output.contents;
    const chain_trace *routes = trace.contents;
    printf("scenario=seeded-q4-moe-submission-chain shape_h=%zu topk=%d banks=%d commands_per_pair=2 invocations_per_command=%d\n",
           output_bytes / sizeof(float), Q4_ROUTER_K, BANKS, CHAIN_STEPS);
    printf("warm_pairs=%d measured_pairs=%d command_timeout_s=%d overall_timeout_s=%d\n",
           CHAIN_PAIRS, CHAIN_PAIRS, COMMAND_TIMEOUT_S, TOTAL_TIMEOUT_S);
    puts("scope=synthetic submission cadence only; one command buffer with 40 complete serial invocations per variant, one completion wait");
    puts("dependencies=immutable repeated input, shared scratch with inter-invocation barrier, shared output buffer with distinct per-step ranges; not data-dependent layer decode");
    puts("order=both orders once per starting bank per phase; rotate over the same seeded weight banks, no cache flush or cold comparison");
    puts("timing=GPU command-buffer span and host encode+submit+wait; excludes provisioning, poison, proof, and checks");
    puts("byte_rate=40 times packed logical Q+FP16-scale+FP16-bias bytes divided by GPU span; not measured DRAM traffic");
    printf("logical_weight_bytes_per_invocation=%" PRIu64 " logical_weight_bytes_per_command=%" PRIu64
           " working_set_weight_bytes=%" PRIu64 "\n", bytes, bytes * CHAIN_STEPS, bytes * BANKS);

    char *expected = malloc(BANKS * output_bytes);
    require(expected != NULL, "chain reference allocation failed");
    power_state("chain_proof");
    for (unsigned variant = 0; variant < 2; ++variant) {
        memset(output.contents, 0xff, output.length);
        memset(trace.contents, 0xff, trace.length);
        encode_chain(queue, variants[variant], &chain, 0, trace, deadline);
        for (unsigned step = 0; step < CHAIN_STEPS; ++step) {
            q4_u32 bank = step % BANKS;
            const char *actual = out + step * output_bytes;
            char *reference = expected + bank * output_bytes;
            check_bank_result(&routes[step].top, routes[step].missing, (const float *)actual,
                              bank, (q4_u32)(output_bytes / sizeof(float)));
            if (variant == 0 && step < BANKS) {
                memcpy(reference, actual, output_bytes);
            } else {
                require(memcmp(reference, actual, output_bytes) == 0,
                        "chain proof %s differs from the scalar bank reference at step %u", chain_variant[variant], step);
            }
        }
        printf("chain_proof variant=%s steps=%d banks=%d routes=expected-topk-normalized miss=none output=finite-nonzero reference=bitwise\n",
               chain_variant[variant], CHAIN_STEPS, BANKS);
    }

    puts("phase,pair,start_bank,variant,order_slot,invocations,gpu_cb_ns,host_encode_submit_wait_cb_ns,gpu_ns_per_invocation,host_ns_per_invocation,logical_weight_bytes_per_cb,projection_macs_per_cb,effective_weight_GB_s");
    for (unsigned measured = 0; measured < 2; ++measured) {
        const char *phase = measured ? "chain_measured" : "chain_warmup";
        power_state(phase);
        for (unsigned pair = 0; pair < CHAIN_PAIRS; ++pair) {
            q4_u32 bank = pair % BANKS;
            for (unsigned slot = 0; slot < 2; ++slot) {
                @autoreleasepool {
                    unsigned variant = (pair / BANKS + bank + slot) & 1;
                    memset(output.contents, 0xff, output.length);
                    uint64_t begin = now_ns();
                    id<MTLCommandBuffer> cmd = encode_chain(queue, variants[variant], &chain, bank, nil, deadline);
                    uint64_t elapsed = now_ns() - begin;
                    double gpu_ns = (cmd.GPUEndTime - cmd.GPUStartTime) * 1e9;
                    require(cmd.GPUStartTime > 0 && gpu_ns > 0, "Metal chain timing unavailable at pair %u", pair);
                    // Every full result is externally observable; a missing write cannot match the proof.
                    for (unsigned step = 0; step < CHAIN_STEPS; ++step) {
                        const char *reference = expected + ((bank + step) % BANKS) * output_bytes;
                        require(memcmp(reference, out + step * output_bytes, output_bytes) == 0,
                                "%s pair %u %s step %u output differs from proof", phase, pair, chain_variant[variant], step);
                    }
                    printf("%s,%u,%u,%s,%u,%d,%.0f,%" PRIu64 ",%.3f,%.3f,%" PRIu64 ",%" PRIu64 ",%.6f\n",
                           phase, pair, bank, chain_variant[variant], slot, CHAIN_STEPS, gpu_ns, elapsed,
                           gpu_ns / CHAIN_STEPS, (double)elapsed / CHAIN_STEPS, bytes * CHAIN_STEPS, macs * CHAIN_STEPS,
                           (double)(bytes * CHAIN_STEPS) / gpu_ns);
                }
            }
        }
    }
    free(expected);
    power_state("chain_end");
    puts("status=chain-all-timed-outputs-checked");
    printf("status=complete runtime_ns=%" PRIu64 "\n", now_ns() - start);
}

#endif
