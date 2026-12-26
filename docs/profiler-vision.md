# Model + hardware ideal profiler: vision and handoff

**North star:** given a model checkpoint, selected hardware and inference workload, automatically calculate how fast that model could run with ideally optimized software, explain exactly what limits it, and tell an optimization agent where the largest remaining wins are. This must be useful **before** an inference engine exists or a GPU benchmark has been run.

The aim is not merely another average tokens/s estimator, a collection of kernel timings, or a history of failed experiments. It is a model-specific, hardware-specific account of the work that is necessary, the work that an implementation actually does, and the difference. The long-term goal is a nearly exact *ideal* profile, with its remaining uncertainty visible, not an arbitrary percentage of an observed runtime.

MLBottleneck owns the analytical model, hardware characterization, profiling adapters, optimization budgets and stable interchange format. Arcane/B70 Optimization Lab and other engines consume the result, supply evidence and test implementation-level optimizations. Do not tie the analytical model to Arcane's rapidly changing kernel names or require SYCL, CUDA, a particular compiler or any one serving engine.

## 1. Define the problem precisely

The two primary inputs are the **model** and **hardware**. Derive the architecture and physical tensor inventory automatically from a pinned checkpoint/config and weight headers whenever possible. In addition to those two inputs, normalize the workload and numerical contract: prompt length/content or routing distribution, output length, batch/concurrency, quantization and actual packed layouts, KV format, decoding algorithm, quality/oracle, device placement, clocks/power and residency assumptions. Supply understandable defaults and identify them explicitly; do not silently assume a favorable workload.

The same model and GPU do not have a single universal token rate. Prefill and autoregressive decode, one user and 64 users, dense and sparse routing, full and sliding attention, and different acceptance rates are distinct workloads. For a dynamic model, give conditional results or ranges and identify which data resolve them. A normal catalog selection should still return a useful initial profile without downloading weights or running inference; the detailed answer must identify fields not established by the metadata alone.

Three quantities must stay distinct:

1. **Physical/algorithmic ideal:** the minimum lawful time given the numerical contract, hardware constraints and allowed algorithmic transformations. An optimistic lower bound on time is an upper bound on speed, not proof it can be achieved.
2. **Constructive ideal target:** a feasible modeled schedule/implementation under explicitly stated assumptions, accounting for supported instructions, data movement, memory capacity, allocation, dependencies, resource conflicts and communication. Its predicted time brackets the modeled optimum from above if feasibility is established.
3. **Actual and expected runtime:** measured wall-time and device/host work for an exact engine build, or a calibrated forecast of that engine when no run is available.

A benchmark is **not** a prerequisite for (1). It validates assumptions, calibrates hardware and establishes the gap to (3). A fast benchmark is not a proof that it is optimal. Do not fit the physical bound to observed results, treat measured DRAM bytes as irreducible bytes, or count the same hardware twice.

For a fixed model/workload contract, report an interval `T_lower <= T_ideal <= T_upper` when both endpoints are justified. For N tokens, that gives `N/T_upper <= rate_ideal <= N/T_lower`. The current graph solver's exclusive modeled schedule is conditional on its supplied graph and capacity model; it does not establish that every such schedule is physically realizable. A near-exact ideal claim requires a tight interval and evidence for **both** ends, not just peak bandwidth divided by weight size. If a valid measured run beats the supposed upper speed bound, the assumptions or model are wrong: investigate, don't clamp or hide it.

## 2. Build the ideal profile automatically

| Stage | What the profiler must establish |
| --- | --- |
| Model inventory | Checkpoint revision and tensor names, shapes, repeated/shared/tied tensors, dtype/quant blocks, padding/metadata, skipped tensors, weights and KV/state bytes per device. Parse GGUF and safetensors/index headers without requiring full weights; retain catalog-only provenance when exact metadata is not available. |
| Logical execution | Per-phase operator DAG with semantic dependencies and tensor lifetimes; exact dimensions and counts for Q/K/V, projections, attention, normalization, activations, routing, experts, recurrence, embedding, output head, lookup tables and draft/verify/rollback. Expand real layer patterns, not a parameter-count approximation. |
| Dynamic execution | Separate always-active, shared, routed and conditional work; count distinct experts/pages, weight reuse across rows and steps, attention windows, recurrent state and paths. For stochastic routing or speculative decoding provide best/worst/representative or supplied trace-conditioned profiles; charge rejected proposals and draft compute/traffic, count emitted tokens only. |
| Hardware | Device topology, usable VRAM/RAM, registers, shared/local memory and cache sizes, supported arithmetic instructions and throughput by dtype/shape, read/write bandwidth and latency, occupancy/tile constraints, launch/submission, PCIe/fabric and host/disk transfer. Distinguish advertised peaks, independently calibrated capacities, and workload-specific measurements. Account for shared execution pipes/links. |
| Legal implementation choices | Explore valid fusion, recomputation, tiling, layout, reuse, concurrent work, persistent kernels, scheduling, placement, sharding and collective strategies. Permit exact/lossless alternatives by default; distinguish approximate/quantization/model changes and require an explicit quality contract. |
| Resource/schedule model | Count compulsory versus avoidable data movement across each memory level, using realistic cache capacity and liveness; compute arithmetic and vector work; enforce true dependencies and resource contention. Solve lower bounds and feasible schedules; search alternative graphs/layouts without double counting overlapping work or assuming perfect overlap unsupported by dependencies. |
| Report and rank | Explain time/throughput limits (prefill, decode, TTFT, per-request vs aggregate), residual interval/uncertainty, memory fit, bottleneck per operation/resource and end-to-end marginal gains from feasible changes. |

Do not equate an operation name with a necessary implementation. An ideal graph may eliminate a temporary, fuse two operations, or change their order without changing semantics. Likewise, do not assume that every tensor must be reread from VRAM every token when it fits in a faster cache, or that every weight byte can be cached if the required live set is too large. The graph and hardware must determine what is possible. Use a common resource model to keep compute, memory and communication ownership consistent.

### Required model coverage

Start with the current dense full-attention path as a regression oracle, then implement and validate the actual patterns used by the B70 lab, rather than adding many new catalog entries with generic approximations:

- Qwen4 35B-A3B: exact packed format, layer mix, routed/shared experts, lookup/PLE and DFlash2 verification where applicable.
- DeepSeek V4.1 Flash: architecture-specific attention/state, routing, expert placement/offload, cross-device traffic, and speculative or high-concurrency work.
- Muse Glimmer: actual attention patterns and cache, output head, draft assistant and verification; distinguish resident and host-backed context.
- Inkling 2 Mini: repeated/looped execution, shared weights versus repeated work, cache/state, routed experts and drafting.

These are priorities, not claims of current exact support. Derive each adapter from the pinned model files and implementation/reference evidence. Verify every count against a real checkpoint tensor inventory and independent reference shape/work calculation. Generalize adapters for future architectures; preserve an explicit unsupported/partial status instead of guessing.

## 3. Close the gap between theory and actual inference

The actual profiler is a separate, optional second arm. It should automate a reproducible run on a user-selected available host, capture phase-isolated events/counters, and bind the trace to the logical graph. It should work through portable trace/graph adapters, not infer semantic dependencies from queue order. The current Intel PTI path is a starting point; equivalent adapters for other vendors and CPU should use the same report.

Capture the same deterministic workloads with profiling disabled for baseline wall-clock timing, and separate timing and counter runs where measurement perturbs execution. Record exact workload, binary, checkpoint, hardware, profiler versions, raw trace hashes, token counts, quality results and phase boundaries. Distinguish time spent by the model, synchronization/communication, host gaps, runtime overhead and unaccounted time. Validate launch coverage, counters and units, dependency mappings, overlapping ranks, and trace-vs-wall-time reconciliation. Profiled elapsed time must never be passed off as unprofiled performance.

For each expensive operation or group, report:

- Necessary logical FLOPs/bytes and resource bounds, actual launches, measured FLOPs/bytes/time where available, and confidence/coverage.
- The size of the gap, plausible causes (avoidable traffic, low arithmetic utilization, tiling, launch gaps, synchronization, etc.), and realistic architectural constraints.
- Candidate change, quality/semantic contract, estimated **end-to-end** gain/recomputed critical path or schedule, memory/complexity trade-off, and a minimal falsifiable experiment with success and rejection criteria.

Example: if one operation occupies 20% of an actual serial step and can be made twice as fast at the same quality, the simple isolated limit is 1/(0.8+0.2/2) = 1.111x, not 2x, and dependencies or overlap can make the gain smaller. Recompute the combined effect rather than summing individual speedups. A failed experiment should retain its workload, artifact, evidence and reason so future agents do not futilely repeat it, but remembering failed trials is a secondary outcome, not the primary goal.

## 4. Definition of done for the 100% vision

"100%" means capability and evidence coverage, not claiming 100% GPU utilization or promising a provably optimal implementation for every arbitrary graph. Proposed engineering gates:

- [ ] **Automatic** end-to-end model metadata import, hardware characterization/selection and workload normalization produce a versioned offline ideal report without hand-curating kernel names, running the engine or requiring full model weights. Every relevant tensor and operator is accounted for, with explicit unknowns and numerical-contract assumptions.
- [ ] Detailed per-device prefill and decode graph covers dense, MoE, recurrent/looped, hybrid/sliding/MLA attention, lookup/PLE and speculative paths needed by the priority models; supports single/multi-GPU, TP/EP/PP, offload, competing resource demands and memory-fit constraints.
- [ ] The report has exact or verified per-tensor sizes and logical work, sound resource lower bounds, modeled feasible schedules and a transparent uncertainty budget. For supported deterministic reference workloads, aim for a modeled ideal interval no wider than 5% of its lower time bound; if it cannot be justified, report the actual interval instead. This is a proposed convergence target, not an achieved accuracy statistic.
- [ ] Test sensitivity over at least short/long context, single request/concurrency, multiple precisions, sharding/offload and speculative disabled/enabled. Reconcile all rates with the emitted-token denominator and distinguish acceptance-conditioned ceilings from end-to-end speculative economics.
- [ ] On a real B70 host, run matched prefill and decode with actual model checkpoints: priority at least one dense control and one complex lab target first. Validate automatic trace/graph attribution and real memory/compute evidence, unprofiled baseline, output-quality parity and repeatability. Account for every recorded launch, resource and wall-time gap or explicitly quantify missing coverage. No fabricated zero work or counters.
- [ ] Validate physical and constructive predictions against independent microbenchmarks plus multiple held-out optimized model runs; publish errors and exceptions without training on the validation set. A gap to the ceiling is an optimization opportunity, not by itself a forecast error. For modeled realizable schedules, require agreement with an actual implementation at matching conditions before calling them experimentally validated.
- [ ] Machine-readable results drive actual optimization handoffs: agents can choose the top opportunity, inspect its evidence, implement and test a candidate, ingest the results and see revised gaps, with no manual transcription of a browser chart or reliance on a particular runtime's source tree.
- [ ] User-facing browser/CLI/SDK use the same core analysis and expose provenance, unknowns and clearly labeled physical/constructive/expected/actual rates. Automated tests check accounting, dependency/resource correctness, counter failure modes, cross-model fixtures and report compatibility. GPU and browser integration tests are separate from CPU-only unit tests.

## 5. Stable handoff to other optimization agents

Keep the analytical component portable and the evidence reproducible. The future interchange should be versioned, documented and machine readable. Extend the existing SDK and report schemas rather than introduce a parallel ranking engine. In addition to the current plan/profile/graph format, plan for these artifacts:

| Artifact | Contents |
| --- | --- |
| workload manifest | canonical model/revision, hardware topology and capacities, precision/quality, input/phase/batch/speculation, placement, hashes, environment and assumptions |
| ideal report | logical per-op shapes/work and per-device inventory, constraints and graph, physical bounds and feasible schedules, rate intervals, memory/liveness, unsupported fields/evidence |
| actual report (optional) | baseline throughput/latency, trace + counter evidence, exact launch-to-logical mapping, measured vs ideal gaps and attribution coverage |
| opportunity list | ranked candidate IDs, affected graph nodes/resources, plausible marginal gain range and dependencies, evidence, quality constraints and concrete experiment/rollback criteria |
| experiment receipt | original candidate/workload IDs, source/build/checkpoint hashes, before/after raw counters and wall measurements, quality checks, result and whether to retain, discard or revisit |

The first two artifacts must be available without a runtime trace; actual measurement enriches them. The opportunity list should say which wins are inferred from the analytical model alone and which are established by matching real evidence. Never let a poorly optimized engine define the optimum. Store observations by exact workload, avoid contaminating global calibration, and expose uncertainty to the next agent.

B70 Lab should be able to request a report for any supported model/format/device arrangement, consume it as a work queue, return benchmark/quality receipts, and continue its own experiments independently. The profiler should not automatically mutate runtime repos, merge optimizations or run expensive lab jobs without the caller requesting that operation. The handoff is information and reproducible candidate experiments, not another competing inference runtime.

## 6. Current state and next implementation order (2026-12-26)

The [initial profiler PR #2](https://github.com/steveseguin/ml-bottleneck/pull/2) implements the model-only initial budget, dense logical graph, real timing capture/import, optional counter query, conditional dependency/resource solver, and local report viewers. See [kernel profiling](kernel-profiling.md) and [SDK](sdk.md). It is a foundation, **not the complete vision**.

Existing entry points:
- `model-ideal-profile.mjs` and `scripts/profile-model.mjs`: offline model + hardware report; detailed logical projection/FFN/attention graph is limited to supported ordinary dense gated full-attention single-resident-device target-only layouts. The broader planner works for catalog models, but does not yet derive their exact per-layer graphs.
- `kernel-profile.mjs`, `scripts/profile-kernels.mjs`, `kernel-counter-query.mjs`: real trace timing and separate measured traffic; same-traffic bandwidth scenarios are not compulsory-traffic bounds.
- `kernel-critical-path.mjs`: conditional supplied graph/resource bounds and hypothetical path recovery; automatic full-model semantic graph export remains to be built.
- `model-ideal.html` and `kernel-profiler.html`: local browser report views.

Verified at the initial model-only head: 150 CPU-only tests passed locally and [CI tests and gold audit passed](https://github.com/steveseguin/ml-bottleneck/actions/runs/51972320883). A public archived B70 microbenchmark trace excerpt was replayed to check fractional timing precision; it was **not a complete model profile**. No fresh live model trace, live counter capture or completed browser integration test has been verified by this PR. Do not claim this work has proven an ideal speed for Qwen4, DeepSeek, Muse or Inkling.

**Next engineer/agent:**
1. Inventory and verify checkpoint metadata, exact tensor byte accounting and logical graph for one real priority model (Qwen4 35B-A3B first), including its mixed layer/lookup/routed work. Cross-check dimensions and bytes against actual pinned metadata before changing the forecasting math. Add a deterministic golden workload and reference calculation.
2. Extend the graph to include dynamic routes, precise KV/state traffic, draft/verify and tensor/expert placement; report unknown dependencies/ops, residual work and interval coverage. Extend resource capacities with shape/dtype-aware microbench reference evidence and shared resource constraints.
3. Produce an end-to-end model-only ideal report for the selected B70 configuration before examining the runtime trace. Save the inputs, assumptions and predictions so subsequent measurement is an independent validation rather than circular calibration.
4. On an available B70 host, independently reproduce the workload with exact model and quality settings. Capture unprofiled baseline, native timing/metrics and true graph dependencies; bind to logical operations, identify the largest irreducible/avoidable gap, and give the lab one reproducible high-value candidate.
5. Iterate until the conditional interval is tight, then expand to the other priority families and multi-device layouts. Keep all regressions, failed experiments, and unsupported cases explicit.

The deliverable is ultimately a trustworthy answer to: **"Given this model and hardware, what is the fastest it could plausibly run, why, how close are we already, and what is the single best next optimization?"**
