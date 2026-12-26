# Actual kernel profiling and recovery budgets

MLBottleneck owns the model forecast and the profiling analysis separately from any inference engine. The existing planner predicts a model's expected rate, achievable tuning target and physical limit from its architecture and hardware. The new profiler collects actual device activity from the user's existing launcher, groups exact reported operation names and shapes, and ranks the time that could plausibly be saved on this specific workload. It does **not** change a global calibration constant, run a model in the browser, download weights or rewrite your inference engine.

For the long-term goal, definition of done and next-agent handoff, see [Model + hardware ideal profiler: vision and handoff](profiler-vision.md).

## Start with only model + hardware, no model run

Open [Model + hardware ideal profile](../model-ideal.html) or use the CLI with a regular SDK plan JSON:

```sh
node scripts/profile-model.mjs workload.json model-ideal-profile.json
```

The report automatically exposes the same catalog physics, logical target FLOPs/bytes, per-device physical memory/compute floors, expected/tuning/physical aggregate decode rates, and a compute-only optimistic prefill ceiling (planner work partition; excludes memory and communication). It works without model weights or GPU access. The physical speculative rate assumes maximum acceptance; actual speed still depends on accept rate, model/quantization, workload and placement. The report separately exposes modeled emitted yield, a fixed-yield verification-only ceiling, and (one resident device) a same-traffic route-aware ceiling charging the planner’s estimated distinct target expert reads and draft bytes. That scenario omits draft compute and runtime overhead; routing and acceptance are still modeled rather than measured.

For supported ordinary dense gated Llama 3/Qwen3 full-attention single-resident-device target-only setups, it additionally constructs an explicit projection/FFN/attention/last-token-logit logical shape graph. Uniform FP weights use their element widths; mixed quants apportion the planner's aggregate active packed bytes by logical matrix elements and are not exact per-tensor storage. This graph intentionally excludes unknown implementation costs/traffic (norms, activations, dequantization, extra memory reads and launch overhead, for example). It is a conditional fixed-graph idealized calculation, not a measured kernel profile. More complex MoE, recurrent/sliding/MLA, speculative, multimodal and sharded setups retain the underlying planner's broad physics budget and say that a detailed shape graph is not established. Don't silently pretend that a logical operator graph is an actual execution trace.

`options.capacityBasis: "sustained"` uses an explicitly supplied sustained bandwidth for the detailed graph when available; default is the hardware design peak. `options.computePrecision` may override its declared arithmetic precision. The main planner is unchanged. Use actual trace capture below to validate implementation overhead, refine uncertain model-specific work and prioritize real code changes.

## Capture on the GPU host (Intel Level Zero/OpenCL)

Use an existing Intel PTI [unitrace](https://github.com/intel/pti-gpu/tree/master/tools/unitrace) installation that supports `--chrome-kernel-logging`, `--output-dir-path` and `--verbose`. This uses native Level Zero device logging by default and does not require SYCL. No GPU software, drivers or privileges are installed or changed by the script. Use an isolated benchmark workload and a free GPU, not a production server. PTI reports `gpu_op` Chrome complete events; the trace can also contain device copies and barriers.

Create a local manifest with a normal SDK [PredictRequest](sdk.md), the phase, and a build/checkpoint identifier:

```json
{
  "request": {
    "model": "qwen4_35b_a3b",
    "hardware": {"template": "Intel Arc Pro B70", "count": 1},
    "quantization": "XeBit4",
    "runtime": "arcane",
    "strategy": "tensor",
    "promptTokens": 4096,
    "outputTokens": 128,
    "batchSize": 1,
    "kvCacheCompression": "none"
  },
  "phase": "decode",
  "buildId": "your-binary-and-checkpoint-hashes"
}
```

The following command launches **your existing** benchmark with unitrace and automatically imports every Chrome JSON trace in a new isolated directory. Replace PROGRAM ARG... with its actual executable and arguments; do not type the placeholder literally.

```sh
node scripts/profile-kernels.mjs capture --manifest workload.json --out capture-01 -- PROGRAM ARG...
```

Optionally give `--unitrace /path/to/unitrace` and `--timeout-s 600`. The launcher receives arguments directly (no shell). On POSIX the timeout/interruption signals the profiler process group; use a finite benchmark that does not detach children. Preserve the raw trace locally; the new directory must not already exist. A nonzero profiler/launcher exit, duplicate/empty trace, malformed input, or unsupported event format is a failure, not a reported successful measurement. Do not launch on hardware that other experiments are using.

A device trace normally includes loading, warmup, prefill, decode and teardown. To make a model-phase-specific budget, use a phase-isolated launcher or configure a `window: { "startUs": ..., "endUs": ... }` in the manifest, relative to the first positive-duration supported GPU event. The selected boundaries must not bisect device launches. Use `"phase": "mixed"` if you cannot isolate a phase; never label mixed traces decode. Use the same manifest and exact workload for unprofiled measurements. No automatic phase inference is claimed.

## Optional second capture: measured memory traffic

Pass `--counter-query` to collect a second, separate ComputeBasic query-mode run with the same launcher. It requires a current unitrace supporting `--metric-query --group ComputeBasic --result-dir --output-format json` and accessible counters on the GPU. It may slow the second run, and it intentionally does not change permissions, drivers, or the timing-only baseline. Use a deterministic phase-isolated workload (no relative time window). This runs the workload twice. A failed/unsupported query pass preserves the timing report and explicitly reports missing evidence.

The adapter joins only single complete per-launch query rows using the trace's local metric identity, device, process, exact name and global instance ID. Time-based samples, duplicate/missing/ambiguous IDs, multi-subdevice rows, unknown units and changed operation keys or counts across the arms are excluded rather than guessed. It does not fetch the URLs in the trace.

To automatically calculate a **same-traffic** bandwidth scenario from the actual measured bytes, include a measured bandwidth and provenance in the manifest:

```json
"counterBandwidthGBps": 400,
"counterBandwidthEvidence": "example only: replace with the sustained same-device memory bandwidth receipt"
```

Only complete groups with a uniform positive read+write byte count across every matched call get a bound from bytes / calibrated bandwidth. Varying or missing bytes remain unknown. The user can still supply separate verified compute/traffic bounds; explicit bounds take precedence. The measured bytes include traffic that a better implementation may eliminate, so this scenario is not the irreducible minimum or a claimed model speedup. It is a useful automatic memory-side screening estimate and must be checked against unprofiled end-to-end performance.

## Import an existing trace

```sh
node scripts/profile-kernels.mjs analyze --manifest workload.json --out analysis-01 /path/to/chrome_trace.json
```

Chrome complete events with categories `gpu_op`, `kernel`, `gpu_kernel`, `gpu_memcpy`, or `gpu_memset` and microsecond timestamps/durations are supported; other events are excluded. Unittrace records the Level Zero launch geometry in the event name. Other collectors may provide recognized grid/block/shape fields in args. Names and available shape metadata are preserved rather than heuristically conflated. Missing shape information is not inferred. For multiple imported traces **from the same invocation and shared host clock**, explicitly set `"aligned": true`. Do not combine different runs, clock origins or hosts in one budget. Device time summed across GPUs can exceed wall time; overlapping operations are not double-counted in the exclusive-time rank.

Open [Kernel profiler](../kernel-profiler.html) through the site or a local static server, and load the resulting `kernel-profile.json` to see ranked operations. No file is uploaded. The same JSON can be consumed by lab agents or a custom report. Repeat with separate manifests/directories for different models, contexts, batch sizes, quantizations, quality modes and speculative settings.

## Refine expected performance

- The report includes the existing SDK model forecast, measured device busy union, idle gaps, summed device time (which can overlap), exclusive operation time and call statistics. The **2× scenario** is a prioritization heuristic, not a promise of a kernel improvement.
- To add a matched, *unprofiled* benchmark rate, include its actual **aggregate** token count and measured wall time for precisely the phase/window of the trace:

```json
"measurement": {"phase": "decode", "tokens": 128, "wallMs": 1420, "unprofiled": true, "sameWindow": true}
```

These are illustrative values, not B70 evidence. Never use the profiler's process wall time (which includes loading, setup and profiling overhead), draft proposals as emitted tokens, or per-user tokens in a concurrent aggregate scenario. When trace device span differs materially (±20%) from the matched wall time or invalid events occur, the report still shows measured timings but refuses scenario tokens/s. Profile-based projections are labeled hypotheses and never overwrite the analytical physical/tuning ceiling; if a scenario or measurement exceeds that bound, reconcile the assumptions instead of fitting it away.

- For a **calibrated per-shape bound**, use the exact operation `key` emitted in the report, and provide a positive measured floor or a roofline from actual bytes, FLOPs and measured bandwidth/compute rates. A floor must describe the same operation, dimensions, precision and device(s), with trustworthy provenance for the supplied values. Bounds on a group spanning multiple devices must apply to all of its launches. For example:

```json
"bounds": [
  {
    "key": "[\"gpu_op\",\"example kernel with its exact reported shape\",{}]",
    "bytes": 1048576,
    "flops": 0,
    "bandwidthGBps": 400,
    "computeTFlops": 100,
    "evidence": "example only: replace with measured current-device bandwidth and shape work receipt"
  }
]
```

Or replace bytes/FLOPs/rates with `floorUs`. The floor is max(bytes/bandwidth, FLOPs/compute). It must not exceed any measured launch in that shape group; inconsistent or absent bounds are treated as unknown. The optional bound evidence is supplied separately, not synthesized from a kernel's name or invented counters. Coverage is reported, and the known-floor scenario only includes accounted exclusive GPU time. It deliberately leaves unmeasured host work, idle, barriers and overlap unclaimed. The profile does not solve dependencies, predict scheduling changes, or assert the physical limit has been reached. Independent end-to-end tests with the same quality/oracle remain necessary.

**Next step:** validate the optional query adapter on the exact installed B70 profiler stack and extend its measured-work data to XMX work/compute bounds when trustworthy counters become available. Do not treat missing samples as zero. The initial tests use documented-format synthetic query fixtures; no live B70 counter capture has been verified here.

## Full graph: a tighter conditional model-level ceiling

A real model profile alone cannot tell you the irreducible work or all dependencies after a hypothetical rewrite. The existing planner covers the architecture/hardware forecast, and `kernel-critical-path.mjs` adds a conditional dependency/resource bound. It computes:

- each node's lower duration: provably serial latency + max(work / capacity for its resources);
- the longest dependency path and the aggregate work/capacity floor of each shared resource (memory, compute, PCIe/links, host submission, etc.);
- the maximum of those lower bounds, plus an explicit modeled schedule reserving all named resources exclusively per node. When the two timings coincide, that is an exact answer **for this idealized fixed graph and resource model** only. The interval does not certify the physical optimum, because dependency structure, traffic, precision and resource allocation may change with an optimized implementation;
- if each node has measured duration, the change in the measured-duration longest path when an entire operation group reaches its floor. This handles alternate critical paths and does not add isolated speedups.

For capture, set `"includeLaunches": true` in the manifest. The resulting local report includes the exact source SHA256 identities under `provenance.traceSha256`, and each timed launch's `traceId`, `traceKey`, `traceOrdinal`, device lane, start and measured duration. These are machine-readable inputs for a runtime graph exporter or an agent mapping the model's actual work. The profiler deliberately does not infer semantic dependencies from a synthetic unitrace track or from the order of timestamps.

For a fixed workload, graph inputs must come from the matching runtime/model graph (including KV/speculation and tensor/pipeline placement), and resource capacities must be calibrated for the selected hardware or explicitly labeled theoretical peaks. Rates below use units **per microsecond**: GB/s × 1000 gives bytes/µs; TFLOP/s × 1,000,000 gives FLOPs/µs. Model simultaneous work on shared physical resources with the same resource ID; avoid assigning independent capacities to INT8/FP16 operations that use the same XMX pipe. Use separate device IDs and explicit common transfer resources.

After capture, specify a `dependencyGraph` in the manifest, then run the offline `analyze` command with the **same** raw trace(s). For illustration, this fabricated two-GPU graph would process one aggregate output token (replace all IDs, values and evidence with actual data):

```json
"dependencyGraph": {
  "schema": "mlbottleneck.dependency-graph.v1",
  "evidence": "same model, quantization, request, binary and trace; verified native dependencies",
  "tokens": 1,
  "traceSha256": ["copy exact trace SHA256 from the capture report"],
  "resources": [
    {"id":"gpu0.hbm","unit":"bytes","unitsPerUs":400000,"evidence":"illustrative calibrated bandwidth"},
    {"id":"gpu1.hbm","unit":"bytes","unitsPerUs":400000,"evidence":"illustrative calibrated bandwidth"},
    {"id":"pcie.shared","unit":"bytes","unitsPerUs":20000,"evidence":"illustrative calibrated link bandwidth"}
  ],
  "nodes": [
    {"id":"rank0","group":"matmul","dependencies":[],"demands":{"gpu0.hbm":1000000},"traceKey":"exact key from report","traceOrdinal":0},
    {"id":"rank1","group":"matmul","dependencies":[],"demands":{"gpu1.hbm":1400000},"traceKey":"a different exact key from report","traceOrdinal":0},
    {"id":"exchange","group":"link","dependencies":["rank0","rank1"],"demands":{"pcie.shared":16000},"serialUs":2,"traceKey":"exact exchange key from report","traceOrdinal":0}
  ]
}
```

The solver matches actual GPU launch durations and rejects ambiguous duplicate keys. Repeated operation shapes need the individual `traceId` or `traceOrdinal`. A host-only node can be marked `hostOnly: true` with explicit demands, dependencies and separately verified measuredUs; a genuine zero-work marker requires `zeroCost: true`. No unknown node has zero work silently. For model rate output, all captured GPU calls must map uniquely, the raw trace hashes must match, the phase must be isolated, and the graph's aggregate token count must match the unprofiled measurement if supplied. A graph with missing coverage still returns its **conditional mathematical bounds**, but no model-level rate.

The graph solver can also be used directly without a trace to evaluate a hypothetical dependency graph:

```js
import {solveKernelGraph} from './kernel-critical-path.mjs';
const result = solveKernelGraph(graph, {tokens: 1});
console.log(result.idealizedLowerTimeUs, result.exclusiveModeledScheduleUs);
```

This is the dependency/capacity solver, not an automatic parser for every model architecture or native runtime graph. The raw capture+launch export is the portable handoff. Model-specific graph export or a verified semantic dependency adapter is still needed for a defensible full-model bound. No global planner calibration is changed.

## Tests

`npm test` includes CPU-only tests of shape grouping, overlapped operations, phase windows, bound validation, missing metrics, model comparison and a simulated unitrace launcher. The tests do not need a GPU or download a model.
