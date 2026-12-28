# ML Bottleneck engine SDK

The planner's physics engine — decode and prefill rooflines, memory fit, parallelism search, speculative-decoding model, and benchmark calibration — as a dependency-free JavaScript library. It is built from the exact `engine.js` that [mlbottleneck.com](https://mlbottleneck.com) runs, so a third-party page gets the same numbers as the site.

## Get it

| Channel | How |
| --- | --- |
| npm | `npm install @mlbottleneck/engine` → `import { createEngine } from '@mlbottleneck/engine'` (evidence: `import snapshot from '@mlbottleneck/engine/snapshot'`) |
| Script tag (UMD) | `<script src="https://mlbottleneck.com/dist/mlbottleneck-engine.umd.js"></script>` → `window.MLBottleneck` |
| ES module | `import { createEngine } from 'https://mlbottleneck.com/dist/mlbottleneck-engine.mjs'` |
| GitHub release | `sdk-v<version>` releases on the repo carry the tarball, both bundles, the TypeScript types, the evidence snapshot, and checksums |
| Node | download `dist/` (or the release tarball) and `import('./mlbottleneck-engine.mjs')` / `require('./mlbottleneck-engine.umd.js')` |

Benchmark evidence is optional: `dist/localmaxxing-snapshot.json` carries the gold rows the site calibrates against. Without it the engine still predicts from physics and reports `confidence: "uncalibrated"`.

## Desktop comparisons and Windows Xe-LPG

Version 0.15 adds a single-device profile for the Intel Core Ultra 7 265K integrated GPU. It uses 33 read and arithmetic samples on a 64 GiB PC. The 36.04 GB SYCL allocation ceiling shares system memory. A successful fit still depends on free physical memory and commit. The probe measured SIMD FP16 and FP32. Other arithmetic formats fall back to the planner's proxy rates.

```js
import {readFile} from 'node:fs/promises';
import {createEngine} from '@mlbottleneck/engine';
const engine = createEngine();
const hardware = 'Intel Core Ultra 7 265K (Xe-LPG)';
const plan = engine.predict({model:'qwen4_35b_a3b', hardware,
  quantization:'UD-Q4_K_XL', promptTokens:50, outputTokens:64, reservedTokens:32768});
console.log(plan.synthetic.residentKvGB, plan.decode, plan.xe1Reference);
const data = await readFile('arcane-measurement.json','utf8');
console.log(engine.compareDesktopMeasurement(data,hardware));
```

`reservedTokens` sets the minimum KV allocation. The input and reply lengths still control work. The default is their sum. An undersized reservation raises an error.

`plan.decode` is a runtime model. The 265K defaults to a llama.cpp projection. `xe1Reference` is separate evidence for a named model and format. Its short-run estimate divides 126 decode steps by their combined time on two fresh prompts. The validation uses a third prompt with 327–444 input tokens. Each run generated 64 tokens with FP16 KV, no draft and a 32K allocation. The estimates do not cover a full prompt window. The 265K results and [worker hashes](https://github.com/steveseguin/b70-optimization-lab/tree/main/arcane/tests/xe_lpg_265k) apply to private Windows builds. They do not establish support in the packaged worker.

In Desktop 0.13, open Advanced and save performance data from a completed local reply. The [browser comparison](https://mlbottleneck.com/checkpoints.html#desktop) and SDK accept a single `arcane.desktop.measurement.v1` file. The selected hardware is a comparison target. No file or prompt is uploaded. Anonymous models still report timings. Image requests, unknown or reused prefixes and unconfirmed execution settings get no forecast. A differing first-file size blocks the catalog projection. The two local Gemma conversions differ from the catalog by about 2 KB, so they can still show their own measured reference. Filenames and sizes do not authenticate weights.

Calibration keys now include effective MLA latent, RoPE, non-RoPE and value dimensions, layer mix, global heads and sparse-index geometry when applicable. Legacy records missing required dimensions remain readable but cannot qualify as exact matches.

## Offline profiling

Use the optional ESM profiler in Node 22 or a secure browser context. Save the report as JSON to keep the metadata and effective settings for offline replay.

```js
import { createEngine } from '@mlbottleneck/engine';
import { readCheckpoint, profileOffline } from '@mlbottleneck/engine/profiler';

const target = await readCheckpoint('qwen4_35b_a3b');
const engine = createEngine();
const report = await profileOffline(engine, { target, workload: { promptTokens: 4096 } });
const replay = await profileOffline(engine, report.input);
console.log(replay.status, replay.decode, replay.warnings);
```

To replay a [pinned reference](https://github.com/steveseguin/ml-bottleneck/tree/main/data/ideal-profiles), import `profileFromCatalog` from the profiler. Pass the catalog's `index.json`, a profile ID and a function that reads JSON relative to that directory. The catalog is distributed separately from the SDK.

```js
import { createEngine } from '@mlbottleneck/engine';
import { profileFromCatalog } from '@mlbottleneck/engine/profiler';
import { readFile } from 'node:fs/promises';

const read = async path => JSON.parse(await readFile('data/ideal-profiles/' + path, 'utf8'));
const index = await read('index.json');
const reference = index.profiles.find(p => p.case === 'three');
const result = await profileFromCatalog(createEngine(), index, reference.profileId, read);
console.log(result.decode.scheduledTokS);
```

To use the B70 lab measurements, import `b70LabProfile` and `sensitivityOffline` from the profiler. Set `device: b70LabProfile(engine)` in the request. For single-card Qwen4, set `workload.runtime` to `'arcane'` for the Arcane memory layout. Call `await sensitivityOffline(engine, report.input)` to compare the effect of individual hardware assumptions.

For stage-by-stage analysis pass `{ onStep: ({ step, graph, timeline }) => {} }` as the third argument. The report retains representative graphs and a compact sequence. The time bounds apply to the specified scenarios and candidate schedules. See the [profiling guide](https://github.com/steveseguin/ml-bottleneck/blob/main/docs/kernel-profiling.md) for the assumptions and CLI.

## 60-second example

```html
<script src="https://mlbottleneck.com/dist/mlbottleneck-engine.umd.js"></script>
<script>
  const engine = MLBottleneck.createEngine();
  const result = engine.predict({
    model: 'qwen3.8_27b',          // preset key, label, or Hugging Face id
    hardware: { template: 'RTX 3090', count: 2 },
    quantization: 'Q4_K_M',        // family ("q4") or format label
    runtime: 'llama_cpp',
    promptTokens: 4096,
    outputTokens: 512
  });
  console.log(result.decode.tokensPerSecond, 'tok/s decode');
  console.log(result.prefill.tokensPerSecond, 'tok/s prefill');
  console.log(result.fits ? 'fits in VRAM' : result.warnings.join(' '));
</script>
```

With evidence (calibrated expectation, peers, confidence):

```js
import { createEngine } from './mlbottleneck-engine.mjs';
const snapshot = await fetch('./localmaxxing-snapshot.json').then(r => r.json());
const engine = createEngine({ snapshot });
const { ceiling } = engine.predict({ model: 'qwen3.6_35b_a3b', hardware: 'AMD Strix Halo (Ryzen AI Max+ 395)', quantization: 'q4', runtime: 'llama_cpp' });
// ceiling.expectedTokensPerSecond  – engine rate × measured peer correction
// ceiling.optimizedTokensPerSecond – tuning target with dispatch and coordination costs
// ceiling.physicalTokensPerSecond  – zero-overhead bandwidth and compute limit
// ceiling.confidence               – 'strong' | 'directional' | 'uncalibrated'
```

## Find a setup for a Hugging Face model

Paste a repository ID, model page or GGUF file link. A catalog match works offline. For other models the SDK reads public metadata and configuration files, following a single declared base model for packed weights. It never downloads model weights.

```js
const { model, quantization } = await engine.loadHuggingFaceModel('https://huggingface.co/Qwen/Qwen3-14B');
const request = { model, quantization: quantization || 'Q4_K_M', promptTokens: 4096, outputTokens: 256 };
const goal = { targetTokS: 30, maxTTFTSeconds: 5, maxCards: 2 };
const { rows } = engine.recommendHardware(request, goal);
console.table(rows.filter(row => row.meetsTarget));
```

To search existing devices, pass `hardware` as in `predict`. Use `await engine.loadHuggingFaceHardware(username)` for a [public hardware list](https://huggingface.co/docs/hub/hardware) or `engine.hardwareFromProfile(profile)` for a profile object. Both return `hardware` and `unmatched`. Let the user select devices in the same machine before combining them. The Hub omits private hardware.

```js
const setup = { ...request, hardware: ['RTX 3090', 'RTX 4090'],
  speculation: { method: 'draft_model', tokens: 3, draftRatio: 0.05, acceptance: 0.72 } };
const plan = engine.recommendHardware(setup, { ...goal, includeCatalog: true });
console.table(plan.draftLayouts);
console.table(engine.simulateOptimizations(setup, 2).trials);
```

The search holds precision and workload fixed. A result must fit on every device and meet both per-user speed and first-token limits. Check `hostLookupGB` separately. Matching inventory comes first, then fewer devices and less total memory. Without inventory the search compares representative catalog devices at 1, 2, 4 or 8 cards up to `maxCards` (default 4). For custom hardware use `deviceIndices` into the expanded inventory to preserve your settings.

`simulateOptimizations` changes one stage at a time, retaining compute and memory overlap, topology and calibration. A stage with zero savings is hidden by other work or capped by the hardware. For single-user draft models and Qwen4 DFlash-2, `draftLayouts` compares a dedicated GPU with shared drafting on compatible cards. These experimental engine rates include a serial transfer in each direction (`linkLatencyUs` defaults to 30 per crossing). Check that the runtime supports the split and measure acceptance on your prompts.

### Search an inventory

In **Plan**, open **Prediction** and choose **Explore faster and cheaper setups**. In the SDK, pass up to eight devices and optional prices per card.

```js
const request = {
  model: 'qwen4_35b_a3b', hardware: { template: 'Intel Arc Pro B70', count: 2 },
  quantization: 'XeBit4', runtime: 'arcane', draftWorkload: 'code',
  speculation: { method: 'dflash', tokens: 7 }, promptTokens: 72, outputTokens: 256
};
const search = engine.exploreSetups(request, {
  targetTokS: 150, prices: { 'Intel Arc Pro B70': 949 },
  formats: ['XeBit4', 'IQ3_S', 'Q4_K_M'], extraCard: true, draftGPU: 'Intel Arc Pro B70'
});
console.log(search.fastest, search.cheapest, search.fewest);
console.table(search.engineering.experiments);
```

`cheapest` needs prices for every device in a qualifying layout. `fewest` uses card count. Check `truncated` before treating a search as exhaustive. Narrow `formats` or `caches` to stay within `maxCandidates` (12,000 by default). Check runtime support and quality before switching. Engineering estimates change one stage, weight precision or hardware arrangement from the original plan. `savedMs` is per token. A negative value means a slowdown.

### Measure local bandwidth

Open the [hardware profiler](https://mlbottleneck.com/profiler.html) or download it from **Plan > Hardware > Measure this computer**. Run it on the target machine, save the JSON, then import it under the same menu. Confirm the adapter before applying. The profiler keeps file contents and results on the machine.

```js
const measured = engine.applyHardwareProfile('RTX 4090', profile);
const local = { model: 'llama3_8b', hardware: measured.hardware };
console.log(engine.predict(local).ceiling);
if (measured.storageGBps) console.table(engine.compareStorage(local, { customGBps: measured.storageGBps }).tiers);
```

GPU copies set sustained bandwidth up to the specified peak. The host link uses the slower transfer direction. Browser staging, a single RAM copy thread and OS file caching can affect results. FP32 throughput is diagnostic only.

## Compare a model and its quantizations

Use `measureModel` to estimate a single request from the architecture alone. It calculates parameter storage, weight reads, KV cache allocation and traffic, and FLOPs without downloading weights or running inference. Pass a preset, or turn a Hugging Face config into a model with `engine.blueprintFromConfig(configJson, modelMetadata)`. Metadata is optional and can supply the parameter count.

```js
const request = {
  model: 'Qwen4-35B-A3B', hardware: 'Intel Arc Pro B70',
  quantization: 'XeBit4', speculation: { method: 'DFlash-2', tokens: 7 },
  promptTokens: 32768, outputTokens: 192
};
const { blueprint, reference, selected } = engine.measureModel(request);
console.log(blueprint.bf16, reference.fits, selected.ceiling);
console.table(engine.compareQuantizations(request, ['BF16', 'XeBit4', 'UD-Q4_K_XL']));
console.log(selected.arcane?.modes);
```

Without hardware, only `blueprint` is populated. With hardware, `reference` estimates a single user with BF16 weights, a 16-bit cache and no draft. `selected` is the ordinary prediction with your settings. Check `fits` before comparing rates. Host lookup storage is separate from device weights.

Use `engine.listQuantFormats(model)` to populate a picker. Checkpoint profiles include core and lookup sizes and a source link. An effective width such as `EXL2 3.75 bpw` includes packing overhead. `compareQuantizations` holds the selected parallelism strategy fixed and reports expected, optimized and physical decode rates in tokens per second per user. Omit the labels for a suggested list.

### Screen a new quant before writing a kernel

Use `scoreModel` without hardware to compare the bytes read per generated token. For a device estimate, compare a trial width against the format you already run.

```js
const workload = { model: 'Qwen/Qwen3-14B', promptTokens: 32768, outputTokens: 192 };
const score = engine.scoreModel({ ...workload, quantization: '3.75 bpw' });
console.log(score.tokensPerTB, score.checkpointGB, score.residentKvGB, score.kvCrossoverTokens);
const [trial] = engine.compareQuantizations({
  ...workload, hardware: 'Intel Arc Pro B70', runtime: 'llama_cpp', quantization: 'Q4_K_M'
}, ['3.75 bpw']);
console.log(trial.fits, trial.trafficSpeedup, trial.expectedDecodeTokS, trial.deltaMsPerToken);
```

The score is `1000 / (activeWeightReadGB + kvReadGB)` in tokens per decimal TB. Higher means less traffic. It uses one user, no draft and the selected cache precision halfway through generation. Storage includes inactive experts and the full requested cache. `kvCrossoverTokens` gives the first depth where cache reads reach active weight reads, or `null` if no crossover is known within the model context.

`predict` and each comparison row include the same `synthetic` fields. `trafficSpeedup` is the score ratio at equal bandwidth. Use the device forecast for speed. A positive `deltaMsPerToken` is how much extra time per emitted token the new kernel can add before losing its predicted advantage. Check fit first. The score does not measure quality or kernel support.

For offline models, `listModels()` marks entries calculated from published configs and tensor counts as `specStatus: 'derived'`. Follow `specSourceUrl` to the pinned configuration. Use the full repository ID to distinguish releases with the same name.

For a mixed format, set the effective packed widths of experts and shared tensors separately. Include scales in both widths. The fraction kept at higher precision applies to both groups.

```js
const trialPlan = {
  model: 'qwen4_35b_a3b', hardware: 'Intel Arc Pro B70',
  quantization: 'XeBit4', promptTokens: 4096, outputTokens: 128
};
const mixed = engine.simulateQuant(trialPlan, {
  bits: 3.75, sharedBits: 8, highPercent: 2.5, overheadMs: 0.3
});
console.log(mixed.fits, mixed.deviceWeightsGB, mixed.expectedDecodeTokS, mixed.gainPercent);
console.log(mixed.breakEvenMs, mixed.deltaMsPerToken);
```

`breakEvenMs` is the total budget for extra decode work. `deltaMsPerToken` is what remains after charging `overheadMs` once per output token. A negative balance means the new format needs another speedup. For dense models use `bits` alone. `highBits` defaults to 16. The estimate preserves lookup placement and uses the model's expert activation ratio.

### Check memory, transfers and images

```js
const plan = {
  model: 'qwen4_35b_a3b', quantization: 'GSQ-RCO IQ3_S',
  hardware: { template: 'Intel Arc Pro B70', count: 2 },
  strategy: 'tensor', runtime: 'llama_cpp', promptTokens: 32768, outputTokens: 256
};
const { kv, links } = engine.compareMemoryPaths(plan);
console.table(kv);
console.table(links);
console.table(engine.compareStorage(plan, {
  streamPercent: 0, hitPercent: 95, customGBps: 3.5, customIOPS: 20000
}).tiers);
const vision = engine.analyzeVision(plan, { width: 1920, height: 1080, count: 1 });
console.log(vision.estimate, vision.projectorGB);
console.table(vision.cases);
```

- `maxResidentTokens` counts prompt plus output, capped at the declared model limit. It budgets weights, draft and KV on each device. Reserve extra space for runtime buffers. A missing model limit returns `null`.
- `transferMode: 'p2p'` uses the configured GPU link. Use `'host'` to model two copies via RAM. Set `hardware.hostLinkGBps` to change the default 32 GB/s host link. Verify peer access separately.
- `readFloorSeconds` covers one sequential checkpoint read. Decode compares one user without drafting against a fully resident target. Set `streamPercent` to the share of active weight bytes staged each token and `hitPercent` to the PLE cache hit rate. Misses cost one random 4 KB read each. These scenarios assume no overlap and leave the main forecast unchanged.
- `vision.estimate` adds visual tokens to the request and estimates extra KV. Allow extra space for chat formatting and the encoder. `vision.cases` reports [B70 image measurements](https://neural.download/docs/release-notes/arcane-v1.6s-vit-gdn-receipts.json) on the listed setups. Check `processorUrl` for the default pixel budget.

For Qwen4 and Flash Next, pass `ple: await engine.inspectPleFile(file)` to `predict` or choose `pleFormat` directly. The reader checks up to 4 KB of a local single-table GGUF v3 split or [Arcane XE4NGR1 file](https://github.com/steveseguin/b70-optimization-lab/blob/main/arcane/include/loaders/safetensors.hpp). It checks dimensions against the model when applied. The [Qwen4](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) and [Flash Next](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) GSQ-RCO profiles use packed tensor sizes for the shared layers, output and selected experts. Inspect `synthetic.mixedReads` for the byte counts.

Use `layerLoop: { start: 7, count: 12, passes: 3 }` to run layers 7 through 18 three times total. Each pass gets separate KV and uses the same stored weights. The estimate averages layer costs and uses the layer order when known. Inkling 2 Mini already includes its three passes. For variable looping, try several pass counts.

### B70 lab results

With the snapshot loaded, `engine.listLabRuns({ model: 'qwen4_35b_a3b' })` returns one record per measured workload. Omit the filter for all models. Compare the same precision, mode, input length and batch size. Use `decodeTokS` for one user and `aggregateTokS` for the whole batch. Exclude unresolved quality checks and keep lossy modes separate. A low `tokensPerStep` points to draft acceptance. A high `stepMs` at similar acceptance points to time spent executing the step.

Open **Evidence** and choose **B70 analysis** to compare measured workloads with the SDK. In code, load the same evidence snapshot used for prediction.

```js
const study = engine.evaluateLab({
  groupBy: 'runtime', basis: 'expected', filter: { proxy: false },
  rankBy: 'priority', effort: { runtime: 2, weights: 4 }
});
console.table(study.groups);
console.table(study.opportunities.slice(0, 5).map(({ id, action, gainPercent, savedMs }) =>
  ({ id, action, gainPercent, savedMs })));
```

Errors are percentages of measured speed. Positive bias means the forecast was high. `observedRatio` spans the middle 80% of measured-to-predicted ratios in groups of at least ten. `modelMedian` gives each model one vote by taking the median of its absolute errors first. The 90% sign-test interval needs five models and assumes independent samples. Related models can share errors. Omit the filter to include Arcane and Inkling runs using a llama.cpp proxy.

Use `engine.evaluateLab({ xeProfiles: true })` for the experimental Xe2 profiles shown in B70 analysis. Compare `forecastTokensPerStep` and `forecastStepMs` with the observed values. For direct predictions, select `runtime: 'arcane'` on Arc B-series hardware or `'inkling_xe2'` for Inkling 2 Mini on one such card. With the evidence snapshot loaded, `draftWorkload` uses lossless draft counts from other models with the same method and window. Check `config.yieldModels` for the number of contributing models. Zero means a method default or explicit acceptance was used. Explicit acceptance takes precedence.

Each opportunity estimates the gain from doubling the speed of one stage, capped at the optimized target. Priority is percent gain times evidence weight divided by relative effort. For your own hardware, use `engine.rankOpportunities([{ id: 'trial', request: trialPlan, decodeTokS: 80 }])`. Omit the measured rate to start from expected speed. Verify output quality before acting on a ranking.

For [DeepSeek V4.1 Flash 1017](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF), use `quantization: 'UD-IQ2_XXS'` and `lookupPlacement: 'ram'` to budget 165.30 GB for the core and 135.17 GB for Engram before runtime overhead. On [six B70s](https://mlbottleneck.com/?model=deepseek_v4.1_flash&hardware=Intel%20Arc%20Pro%20B70&count=6&format=UD-IQ2_XXS&lookup=ram&strategy=expert&spec=dspark:3&batch=1#plan), `predict(request).measured.draftSweep` reports the lab's lossless FP16 KV runs by DSpark depth. Compare the three prompt classes separately. The earlier no-draft build is a reference. These summary runs have no individual prompt lengths and are separate from `listLabRuns()`.

Use `model: 'ternary_bonsai_2.5_27b'` with `quantization: 'PTQ1_0'` for the [5.99 GB ternary checkpoint](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF). Select MTP to include the optional draft layer. Check runtime kernel support before relying on the low-bit estimate.

With the evidence snapshot loaded, use `engine.planArcaneWorkload(request, { targetTokS: 300, workload: 'mix', mode: 'lossless' })` to compare measured B70 counts for the selected model, format and draft. The short-prompt suite is independent of the plan's input length. Use `mix` for sequential equal-length outputs, `all` to require every prompt to pass, or `code`, `math` or `prose` for a single prompt. An empty list means no matching measurements.

Load the evidence snapshot to get `selected.arcane` for supported B70 setups. Each row of `compareQuantizations` also has an `arcane` field. XeBit needs compatible Xe2 software. The stock forecast models equivalent weight traffic. The lab comparison reports the Arcane build, device count, strategy and cache for each run.

- `mode.short` gives the [three-prompt mean](https://neural.download/docs/release-notes/arcane-v1.6-sweep-receipts.json) and the code, math and prose samples. Prefill and decode are separate rates.
- `mode.atPrompt` uses [filled-context code runs](https://neural.download/docs/release-notes/arcane-v1.7e-128k-mla338-win344-receipts.json) with 192 output tokens. The source is `measured` at a tested input length or `interpolated` between two lengths using time per token. Outside the tested range it is `null`.
- Balanced and speed modes are lossy. Use `mode.lossy` to exclude them when comparing lossless paths.

## `predict(request)`

| Field | Type | Notes |
| --- | --- | --- |
| `model` | string \| object | Preset key (`listModels()`), or an architecture object: `{ totalParamsB, hiddenSize, numLayers, numHeads, numKVHeads?, intermediateSize?, isMoE?, numExperts?, activeExperts?, activeParamsB?, attentionMechanism?, useMTP? }`. Add `preset: 'qwen3_8b'` to start from a preset and override fields. |
| `hardware` | string \| object \| array | Template key(s) (`listHardware()`), `{ template, count }`, or a custom device `{ name, memoryGB, localBandwidthGBps, computeTFlops: { float16 }, networkBandwidthGBps? }`. Lookups are case/space-insensitive and accept unique partial names (`'H100 SXM 80GB'`). |
| `quantization` | string | Family `float32 | float16 | bfloat16 | int8 | fp8 | q6 | q5 | q4 | q3 | q2` or a format label (`Q4_K_M`, `UD-IQ4_XS`, `MXFP4`, `NVFP4`, `AWQ`, `Q8_0`, …) — formats carry their real bits-per-weight. Default `q4`. |
| `runtime` | string | `auto` (llama.cpp on consumer GPUs, vLLM on data-center NVIDIA, SGLang on Instinct/Gaudi/TPU, MLX on Macs), `llama_cpp`, `ollama`, `mlx`, `vllm`, `sglang`, `tensorrt_llm`, `exo`, `arcane`, `inkling_xe2`. |
| `draftWorkload` | string | `auto`, `code`, `math`, or `prose` for an Xe2 preview. |
| `strategy` | string | `auto` (search), `pipeline`, `tensor`, `data`, `expert`, `sequence`, `context`, `hybrid_tp_pp`, `hybrid_tp_dp`. |
| `batchSize` | number | Concurrent sequences. `decode.tokensPerSecond` is the aggregate across the batch; `decode.perUserTokensPerSecond` (and `msPerToken`) is what one sequence sees. |
| `promptTokens`, `outputTokens` | number | The workload. KV memory is sized for prompt + output; the decode rate is read at prompt + output/2. |
| `speculation` | object | `{ method: 'mtp' | 'dflash' | 'dspark' | 'eagle3' | 'draft_model' | 'ngram' | 'suffix', tokens?, acceptance?, draftRatio? }`. Omitted fields use the method's published defaults. Draft weights and draft KV count toward memory; gains shrink with batch size and context. |
| `kvCacheCompression` | string | `none` (FP16), `bf16_kv`, `q8_kv` (llama.cpp Q8_0), `fp8_kv` (vLLM FP8), `q4_kv` (llama.cpp Q4_0), or `int4_per_token_head` (vLLM INT4 with per-head scale storage). Compressed KV reads fewer bytes but the decode attention kernel pays a dequantization cost, so deep contexts do not get the full byte saving. |
| `cpuMoeLayers` | number | MoE only: pin this many layers' routed experts to system RAM (llama.cpp `--n-cpu-moe N`). Default: only what memory forces. |
| `lookupPlacement` | string | `ram` or `device` for n-gram and Engram lookup tables. Qwen4-35B-A3B defaults to host RAM. Other models default to the device. Host placement requires runtime support. Unified-memory systems keep a shared pool. Reserve `memory.hostLookupGB` plus expert offload and runtime headroom separately. |
| `usage` | object | `{ hoursPerDay, costPerKwh }` for the power/cost estimate. |
| `includeRaw` | boolean | Attach the full per-device engine output under `result.raw`. |

### Result

```ts
{
  fits: boolean,                         // every device holds its share of weights + KV
  strategy: { key, reasoning, auto },
  decode:  { tokensPerSecond, msPerToken, perUserTokensPerSecond, withoutSpeculation, speculationMultiplier },
  prefill: { tokensPerSecond, timeToFirstTokenSeconds },
  ceiling: { physicalTokensPerSecond,      // zero-overhead bandwidth/compute roofline
             latencyBoundTokensPerSecond,  // roofline plus the irreducible per-layer/per-token floor and coordination
             optimizedTokensPerSecond,     // tuning target including draft and verification traffic
             expectedTokensPerSecond,      // engine rate x peer correction (stock software)
             engineTokensPerSecond, correctionFactor, confidence, peers, verifiedPeers,
             calibrationScope, calibrationModels, draftAssumption },
  memory:  { checkpointWeightsGB, lookupTableGB, hostLookupGB, activeWeightGB, modelSizeGB, residentWeightsGB, kvCacheGB, availableGB },
  arcane: { quantization, deviceCount, strategy, speculation, modes } | null,
  measured: { draftSweep,                  // measured DSpark suite when available
              nearest,                     // closest stock measurement on this model + hardware template (community gold run or lab stock row), or null
              labTuned },                  // closest tuned neural.download lab run on the same machine (same template and device count), or null
           // each: { tokensPerSecond (per request), aggregateTokensPerSecond, concurrency, origin: 'community'|'lab', stack,
           //         model, hardware, deviceCount, runtime, quantization, depthTokens, kvCacheDtype, speculation, sameSetup, qualityStatus, qualityNote, baselineTokensPerSecond, url, note }
  bottleneck: 'memory' | 'compute' | 'runtime' | 'coordination' | ...,   // devices[].coreBinding adds 'attention' for deep contexts
  power:   { watts, tdpWatts, costPerDay, costPer1KTokens },
  devices: [{ name, template, residentWeightGB, kvCacheGB, hasOverflow, overflowMode,
              decodeTokensPerSecond, prefillTokensPerSecond, rooflineTokensPerSecond,
              decodeBreakdownMs: { weightRead, kvRead, compute, runtime, draft, coordination, total } }],
  warnings: string[],
  config:  { model, quantization, quantFormat, runtime, batchSize, promptTokens, outputTokens, speculation }
}
```

Use `expectedTokensPerSecond` for planning, `optimizedTokensPerSecond` for tuning and `physicalTokensPerSecond` for comparing hardware. The physical limit assumes peak bandwidth and compute with zero overhead. The tuning target includes dispatch and coordination. With speculative decoding, the physical limit assumes perfect draft overlap. The tuning target accounts for additional expert and draft reads and assumes full acceptance unless you specify an acceptance rate.

Benchmark speeds adjust only the expected rate. `calibrationScope` identifies matches on the same runtime, hardware, device count and batch size. `model` matches the model and precision, `hardware` takes the geometric mean of the engine estimate and the rate suggested by at least two comparable models at that precision, and `other-precision` can only reduce the estimate for the same model. With `none`, the estimate uses the engine alone. `calibrationModels` counts distinct models in the correction.

The snapshot contains community runs (`goldCases`) and [Intel Arc Pro lab results](https://neural.download/) (`labCases`). Use `measured.nearest` and `measured.labTuned` to show linked measurements alongside the estimates.

Measured runs report the cache type and whether the source compared outputs. A `tokens-matched` result applies to the checkpoint, settings and prompts in `qualityNote`. When a paired plain run exists, divide `tokensPerSecond` by `baselineTokensPerSecond` to compare speeds on that workload. `unchecked` marks a speed measurement without output-parity evidence. Runs with unresolved output consistency remain in the evidence table.

## Track your own optimizations

Use the same request as `predict`. Measure decode per user, keeping the workload name and token counts consistent across builds. The target is the SDK's optimized rate for that setup. A result above 100% beats that target.

```js
const run = engine.createBenchmark({
  model: 'qwen4_35b_a3b', hardware: 'Intel Arc Pro B70',
  quantization: 'XeBit4', runtime: 'llama_cpp', promptTokens: 4096, outputTokens: 128
}, {
  decodeTokS: 95, task: 'coding', build: 'build 12', notes: 'warm cache',
  ttftMs: 740, prefillTokS: 5900, peakGB: 22
});
console.log(run.targetPercent, run.suggestion);
```

Only `decodeTokS` is required for the measurement. Add `github` for a public GitHub link. Save the returned JSON file and choose **My runs > Import run or backup** in the browser, or publish a reviewed result from an authorized script.

For repeated measurements, pass distinct results for one setup to `engine.summarizeBenchmarks(runs)`. After three runs within the physical ceiling, `expectedRatio` gives the median measured speed divided by each run's expected speed. A ratio of 0.8 means the typical run reached 80% of its forecast.

```js
// Public write. Call only for a result the user chose to share.
const { owner } = await engine.publishBenchmark(run, accessToken);
const channel = await engine.getBenchmarkChannel(owner);
const matches = channel.runs.filter(r => JSON.stringify(r.setup) === JSON.stringify(run.setup));
```

Use a [Hugging Face OAuth](https://huggingface.co/docs/hub/oauth) access token with `openid profile contribute-repos`. Use the same OAuth app for future writes to its dataset. Keep tokens out of URLs, public scripts and files. Publishing creates or updates `<username>/mlbottleneck-runs`. Notes and likes are public in the dataset's Git history. Deleting a browser copy leaves the published record in place. Public results do not automatically change engine calibration.

### Choose the next experiment

Collect results with the same model, hardware, runtime, quantization, cache, workload and token counts. Keep one journal per user. Pass only earlier runs to the advisor.

```js
const request = {
  model: 'qwen4_35b_a3b', hardware: 'Intel Arc Pro B70', runtime: 'llama_cpp',
  quantization: 'XeBit4', promptTokens: 4096, outputTokens: 128
};
const runs = []; // Load the runs array from your journal backup.
const report = engine.adviseBenchmark(request, {
  decodeTokS: 95, task: 'coding', build: 'build 12', technique: 'graph capture'
}, { runs });
console.log(report.experiment.action, report.experiment.estimatedTokS);
runs.push(report.run);
const forecast = engine.predictPersonal(request, { runs, task: 'coding' });
console.log(forecast.source, forecast.predictedTokS, forecast.targetTokS);
```

The advisor applies the modeled benefit of doubling one stage to your measured speed, capped at the optimized target. Repeat the trial and verify output quality. Call `evaluateExperiment(report, after)` with the original advice and the new benchmark to measure prediction error. Use `compareBenchmarks(before, after)` to compare two saved configurations. Check `comparable` before attributing a gain to one change. Use `optimizationHistory(runs)` to summarize build transitions. For cross-model comparisons, record a baseline without a technique and then the named technique on the same build.

Personal speed uses the median of the last nine eligible exact matches, starting at three. To include trusted contributors, pass `channels` from `getBenchmarkChannel` alongside `runs`. Each author contributes one median. At least three authors must agree within a factor of 1.25 of the group median. Personal evidence takes priority. Lab references, duplicate IDs and observations above the physical ceiling are excluded. The original SDK target stays fixed.

### Compare a saved forecast with later runs

In the planner choose **Prediction**, **Save forecast** and enter a workload name. Use that name when saving runs in **Explain**. Open **My runs** to compare with the original target. Journal backups include saved forecasts.

```js
const original = engine.captureForecast(request, 'coding');
// Persist original before testing. Later, load it alongside the journal.
const { latest, points } = engine.compareForecast(original, runs);
console.log(latest?.vsExpectedPercent, latest?.targetPercent, points.length);
```

Only runs at or after the forecast with identical setup and workload count. Lab references are excluded. Check `aboveCeiling` before interpreting a win.

### Run a series of experiments

Pass a measurement function to the SDK. Your runner owns the hardware, checks the output and returns the measured speed per user. Return `null` when there is no approved change to test.

```js
async function tune(engine, request, measureBuild, signal) {
  return engine.runOptimizationLoop(request, async ({ index, experiment, signal }) => {
    const sample = await measureBuild({ index, suggestion: experiment?.action, signal });
    if (!sample?.qualityPassed) return null;
    return { decodeTokS: sample.decodeTokS, task: 'coding', build: sample.build };
  }, { maxRuns: 4, signal });
}
```

Keep the workload fixed and change one setting per trial. Each step returns the run, comparison and next experiment. `errorPercent` compares the new measurement to the previous trial estimate when one change is comparable. The loop stops at the target, on an invalid comparison or when no useful trial remains. It never publishes a run.

### Import benchmark output

For AI-assisted entry, open [Explain](https://mlbottleneck.com/#explain) and select **Copy AI prompt**. Paste it into your assistant with one benchmark log. Review the prepared run or paste the returned JSON block into Benchmark output. **Save run** keeps it in your browser. See the [WebMCP tools and measurement format](https://mlbottleneck.com/llms.txt).

The SDK also accepts a single JSON code block in Markdown. For `mlbottleneck.measurement.v1` pass the matching setup as the second argument to `importBenchmark`. The browser checks the optional plan ID. The SDK uses the setup you supply.

```js
const parsed = engine.parseBenchmark(output); // JSON, JSON lines or llama.cpp timings
const result = engine.importBenchmark(output, request); // Supply any missing plan fields.
console.log(result.warnings, result.run.decodeTokS);
const reference = engine.importBenchmark(engine.listLabRuns()[0]); // Requires the snapshot.
```

Select one generation-only row from llama-bench. Ollama durations are nanoseconds. For vLLM use time per output token and confirm the user count. Aggregate throughput cannot determine per-user speed on its own. Arcane and Inkling retain the recorded runtime and use a llama.cpp comparison estimate.

## Compare hardware prices

Pass current USD prices per card, keyed by `listHardware()` template. Set `workload` to a language model key from `listModels()` for text, or use an example (`dense`, `moe`, `large` or `vision`). The score is ideal single-user decode per $1,000 of GPUs, including all cards. Use `predict` to check expected performance.

```js
const offers = engine.rankHardwareValue({
  prices: { 'Intel Arc Pro B70': 949, 'RTX 5090': 1999 },
  workload: 'large', cards: 2, quantization: 'q4', promptTokens: 4096, kvCacheCompression: 'q8_kv'
});
console.table(offers.filter(row => row.fits));
```

Both shopping methods reserve 128 tokens for the reply. Set `kvCacheCompression` to `none` (FP16, default), `q8_kv` or `q4_kv` independently of weight precision.

Use `engine.shopHardware({ prices, workload: 'large', budgetUSD: 2500, maxCards: 4, rankBy: 'expected' })` to rank affordable setups. The default ranking is `ideal`. The search compares 1, 2, 4, 6 and 8 identical GPUs up to the card limit. Set `cards: 'auto'` in `rankHardwareValue` or `maxCards: 'auto'` in `shopHardware` to compare the smallest of those setups that fits each GPU model. Include room for the host and power supply when setting the GPU budget.

[GPU value](https://mlbottleneck.com/#value) defaults to the median of at least three US store lows. With an even count, it uses the lower middle offer so you can open the listing at that price. Expand the store count to compare prices per card. Choose US lows or Canada lows for models with fewer stores. Currency changes the display only.

The daily price check reads each retailer's product page. It requires matching GPU and VRAM, a price in the selected market, online stock and a purchase button. Prices expire after 36 hours. Check the store's shipping country, quantity and final total before buying. Run `npm run refresh:prices` to update the snapshot.

Each workload uses a fixed model, 128 output tokens and FP16 KV. Missing VRAM gives a null score. Image + text includes one 1024 x 1024 image's tokens and projector memory. It excludes image encoding time.

## Other methods

- `engine.sweep(request, { levels, maxContext })` recalculates expected, optimized and physical decode rates for each input length and concurrency, along with prefill and memory fit.
- `engine.listModels()` / `engine.listHardware()` — catalogs with sizes, MoE flags, and `supersededBy` for old releases.
- `engine.setEvidence(snapshot)` — load or replace benchmark evidence after creation.
- `engine.catalogs` — the raw `MODEL_PRESETS`, `DEVICE_TEMPLATES`, `FRAMEWORK_PROFILES`, `SPECULATION_METHODS`, `QUANT_FORMATS` tables.
- `engine.engine.*` — lower-level functions with the same signatures as `engine.js` (`calculateMetricsForConfig`, `findOptimalStrategy`, `getSpeculationPlan`, `buildExecutionPlan`, …) for integrations that need the per-device breakdowns.

## Deep links into the planner

Use [a Hugging Face model link](https://mlbottleneck.com/?hf=Qwen%2FQwen3-14B) to open hardware suggestions with the visitor's saved setup. Pass the model ID or page URL through `encodeURIComponent` as the `hf` parameter.

Any site can open the full planner pre-configured (no SDK needed):

```
https://mlbottleneck.com/?model=qwen3.8_27b&hardware=Intel%20Arc%20Pro%20B70&count=2&format=Q4_K_M&runtime=vllm&prompt=4096&output=512&spec=mtp:3#plan
```

`model` (preset key, label, or Hugging Face id), `hardware` (template name, case/space-insensitive), `count`, `quant` (family), `format` (exact quant label), `runtime`, `strategy`, `prompt`, `output`, `batch`, `spec` (`method[:draft tokens]`). Unknown values are ignored; anything recognized opens the prediction step.

## Versioning and releases

- `package.json` `version` is the SDK version; `engine.version` reports it.
- `npm test` rebuilds `dist/` from `engine.js` + `sdk/api.js` (and stamps the page's `engine.js?v=<hash>` cache key), so the committed bundle is always the one that passed the suite.
- Bump the version when the engine, catalogs, or API change; `.github/workflows/release-sdk.yml` then publishes a `sdk-v<version>` GitHub release with the bundles, types, evidence snapshot, and checksums, and `.github/workflows/publish-npm.yml` publishes `dist/` to npm as `@mlbottleneck/engine` (name set by `sdkName` in `package.json`). It authenticates with npm trusted publishing (OIDC: the package's Trusted Publisher on npmjs.com points at `steveseguin/ml-bottleneck`, workflow `publish-npm.yml`), falling back to an `NPM_TOKEN` secret; a 2FA-gated token fails with `EOTP`, in which case publish by hand from `dist/` with `npm publish --access public --otp=<code>`. The weekly evidence refresh updates `dist/localmaxxing-snapshot.json` in place without a release.

## Limits

- Predictions assume the runtime's mainstream kernels (flash attention on, weights resident unless the engine models expert offload or spill).
- Network-bound multi-node setups use the template's interconnect bandwidth; pass `networkBandwidthGBps` per device for real fabrics.
- The evidence snapshot is community-submitted (Localmaxxing); `confidence` tells you how much of it applies to your stack.

### Flash models and mixed quantization

Use `qwen3.8_flash_next`, `glm5.3_flash`, or `deepseek_v4.1_flash` as the model key. For the published Qwen GSQ-RCO checkpoint sizes:

```js
const result = engine.predict({
  model: 'qwen3.8_flash_next',
  hardware: { template: 'RTX 3090', count: 3 },
  runtime: 'llama_cpp',
  quantization: 'GSQ-RCO IQ3_S',
  lookupPlacement: 'ram'
});
// 83.6 GB checkpoint: 54.8 GB transformer weights + 28.8 GB host lookup tables.
console.log(result.memory, result.warnings);
```

The four profiles are `GSQ-RCO Q2_0`, `GSQ-RCO IQ2_XS`, `GSQ-RCO IQ3_XXS`, and `GSQ-RCO IQ3_S`. Sizes cover the text checkpoint; add 0.91 GB if loading the vision projector. [Checkpoint sizes and mmap instructions](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF).

`fits` checks device capacity, not available host RAM. Lookup transfer latency is not included in the speed estimate. Check `warnings` for model-specific sparse-attention approximations before planning long-context deployment. `engine.catalogs.RUNTIME_GUIDES` links specialized engines, including Strata, and keeps their published measurements separate from stock runtime predictions.
