# Offline inference profiler plan

Given a checkpoint, hardware and workload, calculate how fast prefill and decode could run, what limits them and which optimization would save the most time.

**No full weight downloads.** From the first import through the final report, the profiler must work from metadata alone for the target, draft and lookup tables. Never download or cache their payloads. If metadata is insufficient, identify the missing information and mark the affected results as unknown. After import, the analysis must run offline without a GPU, inference engine or live trace.

**First sprint** covers sections 1 through 9. Start with a dense control, then Qwen4 on one Intel Arc Pro B70, then DFlash-2. Model extraction and hardware profiling can proceed independently. Both feed the performance calculation in section 6.

**Ready for a hardware run** means the reference cases produce reproducible reports, every byte and operation is accounted for, an independent checker can replay the schedules, and each remaining uncertainty has a specific measurement planned. Check an item only when a saved input and a repeatable check demonstrate it.

Defer weight staging, live B70 measurements and large trace captures to [PLAN2.md](PLAN2.md). Keep the model's logical work separate from the implementation choices of a specific Arcane build.

Run the [metadata workflow](docs/kernel-profiling.md#profile-a-checkpoint-offline) for the reference cases. The checks below apply to the modeled logical stages, fixed routes and candidate schedules. The 5% target measures the width of that interval. It does not establish B70 accuracy. Keep physical ceilings, actual dispatch and unobserved counters unknown until a matching build and device supply them.

## 1. Fix the workload and comparison rules

| Case | Inputs | Purpose |
| --- | --- | --- |
| Dense control | Llama 3 8B, FP16 weights, one B70 | Check dimensions, arithmetic and memory by hand |
| Reference | Qwen4-35B-A3B XeBit4, INT8 n-gram table in host RAM, one B70, drafting off | Establish the target-only result |
| Speculative | Reference plus DFlash-2 on the same B70, up to 7 proposals | Isolate draft, verification and rollback costs |
| Historical replay | [Arcane 1.6 single-B70 XeBit4 sweep][sweep], original code, math and prose prompts, 256 outputs each | Check the importer. The catalog assumes BF16 lookup. The receipt alone does not identify the table or draft revision. |

For the first three cases use text only, 4,096 prompt tokens, 128 generated tokens per request, one request, empty initial cache, FP16 KV and greedy decoding. Model the target weights as GPU-resident. Exclude loading and tokenization. Count the first output token in time to first token (TTFT), leaving 127 tokens for decode. Compare the two Qwen4 cases on identical inputs.

- [x] Pin checkpoint IDs and revisions, packed formats, lookup variant, draft model, hardware profile and profiler version. Record the metadata hashes. A shared model name or matching tensor count alone cannot establish checkpoint identity.
- [x] Save token IDs or the deterministic input scenario, prompt and output lengths, cache depth and reuse, batch, concurrency, sampling and stopping rules.
- [x] Record placement, usable memory, cache precision, active expert count, verification rules and quality mode independently. Keep the eight-expert, full-precision KV reference separate from runs with pruning, relaxed acceptance or compressed KV.
- [ ] For runtime comparisons record requested and effective context, per-slot limits, active slots, prefill chunk size, cache state and actual dispatch. Explicitly disable both MTP and DFlash-2 for target-only runs. Verify the resolved settings.
- [x] Show every effective default. Reject invalid combinations and record any adjustment needed to run a case.
- [x] Save one versioned workload that the browser, CLI and [SDK](docs/sdk.md) can replay. Give each variant a distinct ID linked to its baseline.

## 2. Reconstruct the model from metadata

- [x] Read configuration, index, packing manifest and headers. For remote shards and lookup tables, request only bounded metadata ranges. Check the returned range and length before reading. If the server ignores the range, cancel the response and accept a saved metadata file without retrying the full download.
- [x] Cache metadata by revision and verify its identity on reload. Rebuild the inventory with networking disabled. Log bytes fetched and cached. Test ignored ranges, oversized headers and insufficient space without writing a full shard.
- [x] Record every tensor's name, shard, offsets, stored and logical shapes, dtype, packing, role and shared storage.
- [x] Decode XeBit4 groups, scales, transforms and padding from the format description. Cross-check logical matrix dimensions against the architecture.
- [x] Reconcile file length with header, payload, alignment and auxiliary data. Detect missing shards, duplicate names, invalid offsets, overlaps and unexplained gaps.
- [x] Report checkpoint bytes, runtime allocations, active parameters and per-step reads separately. Count shared storage once and repeated uses each time.
- [x] Classify every tensor as active, shared, inactive for this workload or unresolved. Explicitly handle vision and unused prediction heads. Block a complete result if anything remains unresolved.
- [x] Match the pinned inventories below exactly. Cross-check each shard assignment against the index and each tensor name, shape and dtype against the available manifest. Header checks establish layout only.

| Pinned checkpoint | Tensors | Payload bytes | File bytes including headers |
| --- | ---: | ---: | ---: |
| [XeBit4, 6 shards](https://huggingface.co/SergiioB/Qwen4-35B-A3B-XeBit4/tree/f44c78a9f754dbbc2dc7d3dc88e6c47fc1a01918) | 1,702 | 21,561,705,496 | 21,561,937,144 |
| [DFlash-2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) | 81 | 790,317,568 | 790,326,352 |

The seven Safetensors headers including length fields total **240,432 bytes**. Configuration, index, manifest and lookup header are additional. Verify that the metadata path never needs the tensor payloads.

- [x] Validate the [INT8 table header][ple] and extent. For `ngram_int8_row128.bin`, expect `4,096 + 160,003,584 x 130 = 20,800,470,016` file bytes. BF16 has `160,003,584 x 128 x 2 = 40,960,917,504` payload bytes before GGUF overhead. Check row width, stride, head offsets and vocabulary ranges.
- [x] Resolve the table independently of the draft. [Arcane's loader][loader] prefers BF16 when both files exist unless explicitly overridden. Pin INT8 for the reference, reject incompatible tables and mark an unconfirmed pairing as unknown.

## 3. Generate and verify the operation graph

- [x] Derive the prefill, ordinary decode and speculative step graphs from model semantics. Keep runtime launch names optional. Reuse repeated layer and step descriptions so long contexts fit in the offline analyzer.
- [ ] Give each operation a stable ID, layer, inputs, outputs, shapes, precision, dependencies, lifetimes, scratch bytes, logical reads and writes, and work by instruction type. Count a multiply-add as two FLOPs.
- [x] Reproduce the 40 Qwen4 layers in order. Each of 10 groups has three Gated DeltaNet layers followed by one sparse attention layer.
- [x] Include embeddings, normalization, hyper-connections, gates, residuals, position handling, output projection, logits and token selection.
- [x] For the 30 recurrent layers, count projections, convolution, recurrent state reads and updates. Derive prefill and decode work separately.
- [x] For the 10 attention layers with sparse selection, count query and KV projections, pooled index updates, scoring, selection, attention and output. Track resident KV separately from selected reads. For a causal row with `t` visible tokens, select `4 x min(floor(t / 4), 512) + (t mod 4)` tokens. Sum rows individually across a chunk that crosses the threshold.
- [x] For each mixture-of-experts layer, include routing, 8 of 256 experts per token, the shared expert, dispatch, gather and reduction. Separate expert executions from distinct weight reads.
- [x] For n-gram embeddings, model 16 lookups of width 128, row selection, unpacking, convolution and transfers. Charge touched rows per step and the allocated table once at its location.
- [x] Include DFlash-2's five layers, 2,048-token window, features from target layers 19, 23, 27, 31 and 35, shared weights, draft state, proposals, verification, commit and rollback.
- [x] Separate the draft's BF16 checkpoint from [Arcane's in-memory representation][draft]. Account for load-time Q4, Q8 or BF16 matrices, retained tensors, shared scratch and per-slot state. Record the actual draft revision. The [lab harness][harness] names DBlaze-FT, so establish equivalence before combining it with the RadixArk reference.
- [x] Independently calculate one example of each layer type and one complete small model. Match shapes, work and bytes under the same counting rules.
- [x] Reject cycles, missing inputs, shape conflicts and missing operations. List uncovered work in any partial report and withhold the affected whole-model claims.

## 4. Account for input-dependent work

- [x] Accept explicit expert selections, sparse selections, lookup rows and draft outcomes. Otherwise save deterministic scenarios with stated assumptions. Reuse the same selections for matching committed positions across Qwen4 cases and record rejected positions separately.
- [x] Check two tokens routed to identical, half-overlapping and disjoint sets of 8 experts. Expect 16 routed executions and 8, 12 or 16 distinct experts per layer. Apply cache and scheduling limits before claiming reuse.
- [x] Track KV, convolution and recurrent state through prompt growth, window changes, rejection and the final partial step. Discard tentative state for rejected positions. Keep indexing costs after selected reads plateau.
- [x] Test drafting off and 7 proposals with accepted prefixes of 0, 3 and 7. With one correction or bonus token, commit 1, 4 and 8 tokens respectively. With only two slots left, commit 1, 2 and 2. Charge all attempted work.
- [x] Compare equal output lengths. Divide total committed decode tokens by total decode time, including all draft and verification work. Handle a one-token output as TTFT only.
- [x] Report sensitivity to prompt, routing, reuse, proposal count and acceptance separately. Keep a fixed-route result conditional on that route.
- [x] Test mixed slot lengths, early stops and partial verification batches. Count actual verification rows, padding and repeated tile work. Compare grouping rows across requests with processing each slot separately, including queue wait and per-user latency.

## 5. Build a reusable B70 hardware profile

- [x] Start with the B70 device template in [engine.js](engine.js) and existing [B70 Optimization Lab](https://github.com/steveseguin/b70-optimization-lab) measurements. Version usable VRAM, cache, local memory, supported instructions, throughput, bandwidth and latency.
- [x] Label each value as published, derived, measured or assumed. Record units, source revision, precision, shape, clocks, power settings and uncertainty where relevant. Keep runtime efficiency factors out of physical limits.
- [ ] Separate vector and XMX matrix throughput by shape and arithmetic precision. Model unpacking, conversion, reductions, tiling, register use, occupancy and launch costs. Packed weight width alone cannot establish compute throughput.
- [x] Separate logical operand bytes, runtime reads and writes, cache traffic and counter-measured DRAM bytes. Include packing, intermediate expert slots, reductions and scratch. Label rates derived from timestamps as effective bandwidth. Preserve missing counters and unsampled layers as unknown.
- [x] Account for shared execution units, read/write bandwidth and links. Concurrent work must fit their combined capacities.
- [x] Separate card properties from host RAM, PCIe, storage, driver and topology. Record which measurements to repeat when any of these change.
- [x] Swap the hardware profile without reading the checkpoint again. Verify identical logical work for a fixed scenario. Flag missing capacities and show which results depend on them.

## 6. Calculate ideal performance

For each phase and the full request, find a justified minimum time `L` and the time `U` of the fastest verified schedule found under the same assumptions. For `N` tokens, the modeled ideal rate lies between `N / U` and `N / L`. Use the prompt count for prefill and the committed decode count for decode.

- [x] Track live weights, KV, recurrent state, activations, draft buffers, scratch and in-flight transfers. Report peak simultaneous bytes per device and host, with the operation at each peak.
- [x] Distinguish reserved address space, committed pages and the active working set. Model cold and warm lookup pages separately from prompt reuse. Check peak staging space during loading separately from steady-state inference.
- [x] Reject placements that exceed usable memory. Evaluate offload as a separate placement with its own compute, storage and transfer costs.
- [ ] Calculate unavoidable traffic at each memory level using capacity, reuse and tensor lifetimes. Keep layout-specific intermediates and measured traffic separate.
- [x] Derive minimum times from dependencies and each shared resource. Take the largest valid bound where work can overlap. Add costs only where serialization is required.
- [x] Construct a schedule with operation start and end times, device, placement and resource use. Model transfers, waits and legal overlap explicitly.
- [x] Search valid fusion, tiling, layout, cache reuse, batching, recomputation, persistent kernels, placement and overlap choices. Skip a candidate when its proven minimum time exceeds the best feasible time. Record the search budget, winning schedule and reasons for exclusions.
- [x] Compare reusing expert routing work across projections, avoiding intermediate writes, combining verification rows and changing draft depth. Recompute accepted yield, launch count, traffic and critical path for each case. Keep the pinned runtime's eligibility checks separate from the ideal search.
- [x] Preserve the workload's numerical rules. Report changes to quantization, KV precision, sampling or output quality as separate comparisons. Identify equivalence claims requiring later output checks.
- [x] Verify that the time floor holds across every allowed implementation in the comparison. Label bounds valid only for a fixed graph or assumed capacity. Leave unjustified endpoints unknown.
- [x] Report the interval and its width `(U - L) / L` separately from uncertainty in hardware, routing and acceptance. Reject inconsistent bounds where `L > U`.
- [x] Target a width of at most 5% for deterministic reference cases. For a wider interval, report the actual width, limiting constraint and next measurement or calculation. A wider interval can justify a hardware run while the 5% goal stays open.

For example, 4.0 to 4.2 ms per token gives 238.1 to 250 tok/s and a 5% interval. This describes how tightly the modeled optimum is bounded. Real B70 accuracy requires independent measurements.

## 7. Report limits and rank optimizations

- [x] Report memory fit, prefill tok/s, TTFT, decode ms/token, per-user and aggregate tok/s, and end-to-end time. Include timing boundaries and token counts.
- [x] For serving data, separate requested, actual, cached and newly processed prompt tokens. Report aggregate output over wall time separately from steady decode. Preserve successful request count, errors, priming, TTFT and inter-token latency percentiles. Keep single requests, replicas and sharded models distinct.
- [x] Keep the physical ceiling, best modeled schedule, expected runtime and measured result in separate fields. Link each number to its assumptions and evidence.
- [x] Explain the bottleneck by operation, layer, device and resource. Reconcile elapsed time with concurrent work, transfers, waits and unaccounted time.
- [x] Recompute the full schedule for each proposed change and combination. Rank by end-to-end improvement. A faster operation outside the critical path can save zero time.
- [x] For each candidate, give affected operation IDs, proposed change, gain range, memory cost, dependencies, quality constraints and an experiment with pass and rejection criteria.
- [x] Recommend the best next change or the measurement most likely to change the ranking. Estimate remaining speedup against an actual runtime only when a comparable baseline exists.
- [x] Export versioned, machine-readable workload, tensor inventory, operation graph, hardware profile, schedule, report and opportunities. Use linked IDs across artifacts and extend the shared engine and SDK.
- [x] Replay the same saved case in the browser, CLI and SDK. Match values before display rounding, preserve unknowns and verify save/reload round trips.

## 8. Pass the offline checks

Change one variable at a time from the reference, then test combinations that could change the winning schedule. Run every row. Accept an error or partial result only for a case designed to test invalid inputs, unsupported work or infeasible placement.

| Test | Required result |
| --- | --- |
| Dense control | At 4,096 cached tokens, FP16 KV occupies exactly `32 x 2 x 8 x 128 x 4,096 x 2 = 536,870,912` bytes before allocator overhead. Verify projection and attention work independently. Repeat with a supported packed weight format and unchanged KV. |
| Qwen4, drafting off and on | Reproduce the inventory and layer order. After the first token, 127 decode tokens take 127 ordinary steps. Fixed yields of 1, 4 or 8 tokens per step require 127, 32 or 16 steps with final truncation. Also replay a mixed sequence. |
| Context | Test 128, 2,047, 2,048, 2,049, 8,192 and 131,072 prompt tokens. Check the draft window separately from [Qwen4's grouped selection][qsa]. At 2,051, 2,052 and 2,053 visible tokens, the last query attends to 2,051, 2,048 and 2,049 respectively. Retain all KV. |
| Concurrency | Simulate 1, 2, 4 and 8 requests with fixed routes. Reconcile per-user rates, aggregate output, KV and expert reuse. Include uneven arrivals and compare one multi-slot instance with independent replicas. |
| Arcane replay | The [pinned wide path][slots] uses dense attention and defaults to at most 2,048 tokens per slot. Verify a 4,096-token input cannot fit that default. Repeat with explicit room for input, output and draft scratch. Report any difference in attention semantics. |
| Wide verification | Check 8, 9, 64 and 65 rows against the [XeBit4 path][wide]. Only 9 through 64 pass its row guard. Verify the other conditions, including single GPU, verification scope, queue order and non-Lossless mode. FP16 KV alone cannot establish lossless execution. |
| Placement | Try INT8 and BF16 tables on host and GPU. Recompute storage and transfer costs. Reject placements that cannot fit. |
| Scheduling | Two independent 3 ms and 5 ms operations on separate resources finish in 5 ms. A dependency or exclusive use of one link gives 8 ms. Halving the independent 3 ms branch saves 0 ms. |
| Bad inputs | Detect a truncated header, missing shard, unsupported dtype, invalid route, cyclic graph, unknown capacity and insufficient memory. Never charge zero for unknown work. |
| Replay | Run twice with networking and GPU access disabled. Match numeric outputs and stable workload, inventory and graph IDs. |

- [x] **Prove metadata-only operation.** Start with an empty cache and no local weights. Allow only metadata requests and fail the test on any request for tensor or lookup payloads. Generate the dense and both Qwen4 reports, then reproduce them offline from the saved metadata. Verify the cache contains no payloads.
- [x] Pass the existing regression tests and SDK checks. Run `npm test` and `npm run audit:gold` for engine changes. Preserve planner behavior and evidence outside the profiler.
- [x] Cross-check counts against independent calculations. Verify compressed descriptions of repeated work against explicitly expanded small cases.
- [x] Complete the long-context case without allocating model-sized arrays or a full attention matrix. Stream long traces, report peak analyzer RAM and temporary disk use, and keep a compact replay file. Check large offsets beyond signed 32-bit range.
- [x] Replay the schedule with an independent checker. Reject early starts, overwritten live storage, missing transfers and oversubscribed resources.
- [x] Exhaustively enumerate small scheduling cases and verify `L <= known optimum <= U`. Deliberately corrupt a schedule and confirm the checker rejects it.
- [x] Remove all inference benchmark rows and rerun with the same hardware profile and scenario. The ideal bounds must stay unchanged.

## 9. Prepare the first hardware comparison

- [x] Freeze the offline predictions, input files, revisions, assumptions and units before evaluating held-out results. Separate hardware calibration data, importer examples and validation cases.
- [x] Match checkpoint, lookup format, cache precision, placement, device count, runtime settings, prompt, output, drafting and timing boundaries. List mismatches or unknowns. Keep historical replay separate from the 4,096-token reference.
- [x] Replay code, math and prose separately from `nd-arcane-1.6-qwen4-xebit4-1x` in [lab evidence](data/lab-evidence.json). Reconcile actual attempts, accepted tokens, steps and emitted tokens. Use recorded proposal counts even when a step proposes fewer than seven.
- [x] For matched cases, report the modeled rate interval divided by measured throughput. Investigate and preserve any result beating a claimed ceiling. Do not adjust the ceiling to fit it.
- [x] [Prepare runnable cases](docs/b70-validation.md) for the dense control and Qwen4 with drafting off and on. Pin the build, prompts or token IDs, sampling, warmup, repetitions, timing boundaries and output comparison criteria.
- [x] Separate unprofiled wall timing, tracing and counter collection. Link each result to the workload, checkpoint, build, run, phase, launch and logical operations.
- [x] Test import offline with a saved trace and synthetic counters. Reject duplicate records, mismatched time windows and incomplete identities. Leave missing counters unknown.
- [x] Rank the remaining measurements by how much each could change the predicted interval or optimization order. Give each a specific workload and expected observable result.

### Lab replay checks

Use these records to test accounting and ranking. Exclude them from independent validation. Preserve the original workload, build and quality labels.

- [x] **Token accounting.** The single-B70 lossless code sample has 72 prompt tokens and 256 outputs. Its 53 steps and 202 accepted proposals account for 255 decode tokens. The recorded 325 proposals include rejected work. Verify `255 / 0.73268 = 348.04 tok/s` to two decimals.
- [x] **Throughput versus latency.** In the [eight-slot XeBit4 comparison][eight], aggregate throughput rose from 520.25 to 530.40 tok/s while p95 step time went from 68.425 to 68.640 ms. Report both. Keep this Balanced FP16 case separate from Lossless.
- [x] **Prefix reuse.** In the [six-replica shared-prefix run][prefix], 702,464 prompt tokens include 534,573 cache hits. Recover 167,891 newly processed tokens. Keep 103,945.41 total and 24,843.26 uncached prompt tok/s separate. Use the [recorded timing rules][spans] and exclude cached tokens from fresh prefill work.
- [x] **Traffic.** Reproduce the [Packet72 example][traffic] with 21.504 MB of packed QKV weights and 32.768 MB of runtime reads. In [Wave 26Y][routing], include FP16 expert slot writes, rereads and output in addition to weight reads. Neither estimate establishes DRAM traffic.
- [x] **Overlap and quality.** In [Wave 28O][overlap], a profiled shared-expert step fell from 252.310 to 105.274 ms while unprofiled 4,096-token prefill improved by only 5.79 ms. Reject the combined change on its recorded generation failure. Retain the result and state what would justify retesting.

## 10. Broader offline coverage

These extensions can follow the first single-B70 trial.

- [x] Add GGUF alongside Safetensors. Check block sizes, mixed formats, sharded files and tied storage.
- [x] Cover DeepSeek V4.1 Flash attention, state, routing, expert offload and inter-device traffic.
- [x] Cover Muse Glimmer attention, cache, output head, draft assistant and host-backed context.
- [x] Cover Inkling 2 Mini repeated layers, shared weights, per-pass state, experts and drafting.
- [x] Simulate two-, four- and six-GPU tensor, expert, pipeline and data parallelism. Include uneven expert demand, replicated KV and draft weights, directional links, shared uplinks, host staging and offload. Distinguish six independent replicas from one six-card model.
- [x] Load a second hardware family without changing the model parser. Repeat the dense control and verify unsupported features are identified.
- [x] Replay a saved optimization proposal, simulated experiment result and revised ranking. Preserve workload, build and quality checks. Separate simulated results from measurements.

[sweep]: https://github.com/steveseguin/b70-optimization-lab/blob/11caa64e509d2c7e5ef02a199d4d535da36f434b/docs/release-notes/arcane-v1.6-sweep-receipts.json
[ple]: https://github.com/steveseguin/b70-optimization-lab/blob/11caa64e509d2c7e5ef02a199d4d535da36f434b/arcane/include/loaders/safetensors.hpp#L431-L490
[loader]: https://github.com/steveseguin/b70-optimization-lab/blob/11caa64e509d2c7e5ef02a199d4d535da36f434b/arcane/include/loaders/safetensors.hpp#L961-L967
[draft]: https://github.com/steveseguin/b70-optimization-lab/blob/11caa64e509d2c7e5ef02a199d4d535da36f434b/arcane/src/models/qwen4_dflash2.hpp#L1776-L1826
[harness]: https://github.com/steveseguin/b70-optimization-lab/blob/11caa64e509d2c7e5ef02a199d4d535da36f434b/arcane/benchmarks/bench_code_swarm.py#L43-L50
[qsa]: https://github.com/steveseguin/b70-optimization-lab/blob/11caa64e509d2c7e5ef02a199d4d535da36f434b/arcane/tests/test_shared_cpu.cpp#L762-L773
[slots]: https://github.com/steveseguin/b70-optimization-lab/blob/11caa64e509d2c7e5ef02a199d4d535da36f434b/arcane/src/models/qwen4_graph.hpp#L4299-L4331
[wide]: https://github.com/steveseguin/b70-optimization-lab/blob/11caa64e509d2c7e5ef02a199d4d535da36f434b/arcane/src/models/qwen4_graph.hpp#L6781-L6789
[eight]: https://github.com/steveseguin/b70-optimization-lab/blob/11caa64e509d2c7e5ef02a199d4d535da36f434b/results/code-swarm-wave27e.json#L227-L248
[prefix]: https://github.com/steveseguin/b70-optimization-lab/blob/11caa64e509d2c7e5ef02a199d4d535da36f434b/results/code-swarm-wave27e.json#L2262-L2351
[spans]: https://github.com/steveseguin/b70-optimization-lab/blob/11caa64e509d2c7e5ef02a199d4d535da36f434b/arcane/benchmarks/bench_code_swarm.py#L916-L941
[traffic]: https://github.com/steveseguin/b70-optimization-lab/blob/11caa64e509d2c7e5ef02a199d4d535da36f434b/archive/own-xpu-runtime-legacy/stage2/packet72-occupancy/BANDWIDTH.md
[routing]: https://github.com/steveseguin/b70-optimization-lab/blob/11caa64e509d2c7e5ef02a199d4d535da36f434b/results/code-swarm-wave26y.md#L13-L21
[overlap]: https://github.com/steveseguin/b70-optimization-lab/blob/11caa64e509d2c7e5ef02a199d4d535da36f434b/results/deepseek41-wave28o.json#L37-L58
