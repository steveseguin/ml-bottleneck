# Validate a single B70

For Muse Glimmer 1.5 use the [single-card Muse runner](../data/ideal-profiles/MUSE.md). For Qwen4 and Llama use Node 22 or newer. Put the three [offline profiles](kernel-profiling.md#profile-a-checkpoint-offline) below in `reports/`. Keep these files unchanged for the entire comparison.

For the [Intel 230 W references](../data/ideal-profiles/README.md), run `node scripts/ideal-profiles.mjs export reports` from the repository root with a new directory. This uses local headers and the measured hardware probes.

| Filename | Checkpoint | Workload overrides |
| --- | --- | --- |
| `llama.report.json` | Llama 3 8B | Default FP16 control |
| `qwen.report.json` | Qwen4 XeBit4 | `{"runtime":"arcane","context":8192}` |
| `three.report.json` | Same Qwen4 and RadixArk DFlash-2 | `{"runtime":"arcane","context":8192,"draftTokens":7,"accepted":[3],"draftFormat":"Q4_0","draftHead":"shortlist","draftPrefillSkip":false}` |

Use 4,096 prompt tokens and 128 outputs. To use the B70 lab estimates, run `node scripts/profile-model.mjs --lab-profile INPUT.json reports/NAME.report.json` for each case. The harness uses the saved input IDs or a deterministic diagnostic sequence. An accepted prefix of three is a forecast. Keep actual acceptance separate.

## Check the inputs offline

Choose a new output directory for each command. These commands need no weights, GPU or network.

```sh
node scripts/validate-b70.mjs plan reports plan-01
node scripts/validate-b70.mjs simulate reports simulation-01
node scripts/validate-b70.mjs import reports replay-01 simulation-01
```

`plan` freezes workload IDs, report hashes, timing boundaries and order. `simulate` exercises token comparisons and receipt handling with synthetic data. `import` checks a saved run against exactly the same reports and preserves its measured or simulated label.

## Run on a prepared B70 host

Use an idle card, locally staged checkpoints, a [compatible Arcane build](https://github.com/steveseguin/b70-optimization-lab/blob/11caa64e509d2c7e5ef02a199d4d535da36f434b/arcane/tools/b70_engine.cpp#L2094-L2192) and a Python environment with PyTorch XPU, Transformers and Safetensors. Record the physical device ID and the actual builds in `host.json`. Use absolute checkpoint paths. The harness checks local header identities, records the Arcane executable hash and leaves checkpoint contents untouched. Verify payload digests separately on the host.

```json
{
  "deviceId": "B70 serial or PCI address",
  "card": 0,
  "build": "Arcane commit and compiler",
  "denseBuild": "PyTorch and Transformers versions",
  "arcane": "/opt/arcane/build/b70_engine",
  "python": "/opt/xpu/bin/python",
  "llama": "/models/Meta-Llama-3-8B",
  "qwen": "/models/Qwen4-35B-A3B-XeBit4",
  "draft": "/models/Qwen4-35B-A3B-Dflash2",
  "profile": "none"
}
```

Set `card` to the device index. Use a PCI address such as `0000:03:00.0` as `deviceId` to require an exact match in the Arcane startup log. A serial number serves as a recorded label. Set `arcaneSha256` to require a specific executable.

```sh
node scripts/validate-b70.mjs run reports validation-01 host.json
```

Each case starts with one warmup. The four timed repetitions per case use fresh processes and empty KV. Qwen4 runs in ABBA then BAAB order, with A as target-only. Both use Lossless, FP16 KV, explicit INT8 lookup and MTP off. Only B loads the specified draft. Timing excludes model loading. Prefill includes the first output and decode counts the remaining 127. The harness compares every output ID with the unchanged control's warmup.

Read `summary.json` for the raw timing spread and per-phase comparisons. Exit 1 indicates an input or execution failure. Exit 2 flags a rejected comparison, missing evidence or a measured result faster than the modeled ceiling. Stock Arcane reports aggregate acceptance and omits individual routes and lookup rows. Those runs retain raw throughput with `unmatched` status and no speedup claim.

For optional Intel PTI collection, change `profile` to `trace` or `counters` and set `unitrace` to its path. These separate launches follow wall timing. Counter mode adds a query replay. Full-process captures include setup and both phases, so the [kernel reports](kernel-profiling.md) mark them as mixed. Keep trace space available on the output volume.

## Use an instrumented launcher

To replace a built-in launcher, add an `adapters` entry such as `{"qwen":["/opt/lab/runner","--json"],"three":["/opt/lab/runner","--json"]}` to `host.json`. The executable receives the request JSON path as its final argument. The adapter must verify its own local checkpoint and hardware. Log diagnostics to stderr and write one JSON object to stdout.

Return `kind`, `id`, `buildId`, `deviceId`, `runId`, `reportSha256`, actual `tokenIds`, `outputIds`, `windows`, `prefillUs`, `decodeUs` and `observed`. Use request `expected` keys for resolved observations. Set `observed.scenarioMatched` only after checking the routing, lookup rows and proposed and accepted prefixes against the frozen scenario. Leave unavailable evidence absent.
