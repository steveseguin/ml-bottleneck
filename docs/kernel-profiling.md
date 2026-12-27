# Profile a model or a running workload

For an end-to-end example, compare [measured Arcane stages with modeled work on six GPUs](../data/inference-results/README.md).

Use checkpoint headers to estimate inference work. For a running model, [capture a trace](#capture-on-the-gpu-host-intel-level-zeroopencl) to find which operations take the most time.

## Profile a checkpoint offline

For [DeepSeek V4.1 Flash 1214 on six B70s](../data/ideal-profiles/profiles/b70-ep6/6gpu/arcane/deepseek-v4-1-flash-1214/ud-iq2-xxs-mxfp8/PROFILE.md), use the standalone EP6 calculator. To [record and compare systems](../data/ideal-profiles/MEASURE.md), use the portable measurement tool with your inference runtime.

To replay a [B70 reference](../data/ideal-profiles/README.md), open [Checkpoint analysis](../model-ideal.html) and select **Replay a reference**. Each entry includes its own model, workload, GPU and rates. The browser loads local checkpoint headers and recalculates the schedule.

From the repository root, run `node scripts/ideal-profiles.mjs export NEW_DIRECTORY` to save full profiler reports. Use `node scripts/ideal-profiles.mjs check` to recompute the tables and verify the catalog. Run `npm run build:sdk` first after engine changes.

Open [Checkpoint analysis](../model-ideal.html), choose a model and GPU, and select **Profile checkpoint**. Save the report to replay it without contacting the model host. Serve the repository over localhost for local browser use.

From the repository root, collect pinned metadata once. Each output path must be new.

```sh
node scripts/profile-model.mjs --collect llama3_8b dense.json
node scripts/profile-model.mjs --collect qwen4_35b_a3b target.json
node scripts/profile-model.mjs --collect dflash2 draft.json
node scripts/profile-model.mjs --offline dense.json dense-report.json
node scripts/profile-model.mjs --offline target.json target-report.json
node scripts/profile-model.mjs --offline target-report.json replay.json
```

For DFlash-2, save the following as `options.json`. Each step uses the next accepted prefix in the repeating sequence. Zero means no accepted proposals. The target can still emit a correction.

```json
{"device":{"template":"Intel Arc Pro B70"},"workload":{"promptTokens":4096,"outputTokens":128,"batch":1,"draftTokens":7,"accepted":[3]}}
```

```sh
node scripts/profile-model.mjs --offline target.json draft-report.json options.json draft.json
node scripts/profile-model.mjs --lab data/lab-evidence.json
```

Use `--collect MODEL OUTPUT.json DIRECTORY` to read local headers when a remote host rejects byte ranges. The directory must match the pinned revision. For a local GGUF inventory, use `--gguf MODEL OUTPUT.json DIRECTORY PART1.gguf PART2.gguf` with all shards. The [Muse Glimmer 1.5 profiles](../data/ideal-profiles/MUSE.md) include the target and draft GGUF headers for offline scheduling. Other GGUFs support inventory only.

The reported interval covers the evaluated policies for fixed routes, acceptance, storage and resource assumptions. The low rate comes from the fastest scheduled candidate. The high rate uses the most optimistic time floor across feasible candidates. Check the recorded assumptions before comparing runs. Actual GPU speed requires an unprofiled measurement.

| Command after `node scripts/profile-model.mjs` | Purpose |
| --- | --- |
| `--lab-profile REPORT OUTPUT` | Replace the device assumptions in a B70 report with the saved lab estimates. |
| `--sensitivity REPORT OUTPUT [PROBES]` | Change one hardware assumption at a time. Positive percentages mean longer times. Supply a JSON array such as `[{"field":"bandwidth","value":500},{"field":"launchUs","value":1}]` for custom probes. |
| `--sweep REPORT VARIANTS OUTPUT` | Recalculate an array of scenarios with `name`, `workload` and optional `device` fields. |
| `--optimize REPORT CHOICES OUTPUT` | Compare placement and prefill chunking while holding the tokens, precision and routing fixed. For example, use `[{"chunk":512},{"chunk":1024,"placement":"gpu"}]`. Inspect `winner` and the candidate exclusions. |
| `--arrivals REPORT REQUESTS OUTPUT` | Compare serial and padded single-card batches. Supply an array of workload overrides with `arrivalUs` and actual output lengths. |
| `--prepare REPORT BUILD DEVICE OUTPUT` | Write token IDs and separate timing, trace and counter manifests for a launcher. Supply `tokenIds` for real prompts. Default IDs are synthetic. |
| `--compare REPORT RUN` | Supply an unprofiled arm from `--prepare` with elapsed `wallUs`, `qualityPassed` and resolved `observed` fields. |
| `--rank REPORT TRIALS` | Rerank using receipts with `candidate`, `workload`, `runId`, `build`, `kind` (simulated or measured), `beforeUs`, `afterUs` and `qualityPassed`. |

Use the arm's `expected` keys for the runtime's `observed` settings. Verify the prompt and routing decisions against the saved input before setting `promptMatched` and `scenarioMatched` in `observed`. A missing value leaves the comparison unmatched. Keep output checks, trace collection and unprofiled timing separate.

For trace and counter arms, use the launch list from the first import to assign logical operations. Copy the ordered `provenance.traceSha256` array to the manifest's `traceSha256`. Add `bindings` entries containing `traceId`, `traceKey` and the matching `operation` ID from the arm. Reimport the same trace to verify the mapping. Unmapped launches remain separate.

To model a particular machine, set `device.vram` and `device.hostBytes` in bytes, `bandwidth` and `link` in decimal GB/s, `matrix` and `vector` in trillions of operations per second, and `launchUs` and `linkUs` in microseconds. Use `links` for directional limits such as `0-1`, `host` and a shared `uplink`. For a measured stage, supply an entry in `device.shapeRates` with `group`, `unit` (matrix or vector), `minRows`, `maxRows`, `tflops` and `source`. Set `occupancy` only for a peak rate that still needs scaling.

### Test B70 assumptions

Choose **B70 lab estimates** in **Hardware rates**. For Qwen4, choose **Arcane Qwen4** to include runtime packing, allocated state, scratch and draft replay on one card. Run **Profile checkpoint** and select **Test hardware assumptions**. Compare the changes in time to first token, decode time and total time. A capacity change can make a workload infeasible.

The [lab profile](../sdk/b70-lab.mjs) uses streaming reads for memory bandwidth, empty device events for launch cost and pinned transfers for host-to-device copies. The report lists the source measurements and assumptions. Use [B70 validation](b70-validation.md) to compare frozen forecasts with runs on a prepared card.

## Use a catalog model

Open [Model + hardware ideal profile](../model-ideal.html) or use the CLI with a regular SDK plan JSON:

```sh
node scripts/profile-model.mjs workload.json model-ideal-profile.json
```

The catalog report includes prefill and decode estimates, projection and attention work, memory traffic and a breakdown by device. For speculation, compare the fixed acceptance scenario with the maximum possible yield. The verification estimate omits draft computation and runtime overhead.

For dense Llama 3 and Qwen3 on one device, the catalog can also build a logical shape graph. Mixed quantization uses the average packed bytes per active parameter. Use checkpoint analysis for tensor sizes. Set `options.capacityBasis` to `"sustained"` to use a supplied bandwidth measurement, and `options.computePrecision` to specify the arithmetic precision.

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

Pass `--counter-query` to run the same workload a second time with ComputeBasic counters. Use a deterministic workload that isolates one phase without a timestamp window. The GPU counters must be accessible and unitrace must support `--metric-query --group ComputeBasic --result-dir`. The launcher requests JSON on both runs when unitrace supports `--output-format`. The second run may be slower. If it fails, the report keeps the original timings and explains why counters are unavailable.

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

Set `"includeLaunches": true` in the manifest to export the trace hashes under `provenance.traceSha256` and each launch's ID, shape key, device lane, start and duration. For repeated shapes, copy `traceId` or `traceOrdinal` from the report. Ordinals start at zero for each shape across the entire capture, including launches before the selected window. If an older report counted launches from the window start, regenerate it from the same raw traces before using its ordinals.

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

To compare against a complete model, link each device launch to its logical operation. Check the trace window, input identity and output tokens before comparing rates.
