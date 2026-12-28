# ML Bottleneck

[![Visit MLBottleneck.com](https://img.shields.io/badge/Visit-MLBottleneck.com-blue)](https://mlbottleneck.com)

Estimate model fit, prefill and decode speed in the [browser planner](https://mlbottleneck.com) or from the [JavaScript SDK](docs/sdk.md). Compare devices, context sizes and parallelism strategies using the same engine.

The [checkpoint explorer](https://mlbottleneck.com/checkpoints.html) includes 102 verified GGUF variants across 25 models. It also reads [Arcane Desktop measurements](https://mlbottleneck.com/checkpoints.html#desktop) in your browser. The [Windows Xe-LPG results](https://mlbottleneck.com/checkpoints.html#xe1) compare short-run estimates with a separate, longer prompt on a Core Ultra 7 265K.

## ✨ Key Features

- 📈 **How it scales**: decode speed and prompt processing vs. input length (with the memory cliff marked) and combined vs. per-user throughput across concurrent requests — all from the same engine as the headline number
- 🧮 **Fixed-overhead decode physics** separates weight and KV reads from per-layer and per-token work.
- 🗺️ **Model Map**: layer strip showing exactly which layers, tensor slices, experts, or replicas live on each device
- ⏱️ **Per-token time waterfall**: where each decode millisecond goes (weight reads / KV reads / cross-device sync) — the widest band is the direction to optimize
- 🪜 **Ceiling ladder** shows the expected speed for your runtime, a tuning target and the hardware limit alongside comparable runs. Only the expected speed gets a benchmark correction.
- 🔀 **Speculative decoding, modeled honestly**: MTP, DFlash/DFlash2, DSpark, EAGLE-3, draft models, n-gram and suffix lookup — draft weights and KV count toward memory, verification cost grows with batch and context, and every estimate shows the with/without counterpart (calibrated on measured ×1.8–2.6 MTP gains and their collapse at 64 users)
- 🧩 **Expert offload and real quant sizes**: MoE models that don't fit stream experts from system RAM (`--n-cpu-moe` physics, not a generic "overflow"), and quant formats carry their true bits per weight (Q4_K_M ≠ UD-IQ4_XS ≠ NVFP4)
- 📦 **SDK**: the same engine as a dependency-free JS library (`dist/`, GitHub releases) for third-party sites and scripts
- 🧠 Model execution map showing attention, MoE routing, active experts, and MTP
- 🎯 Benchmark-calibrated token rate estimation (prefill and decode modeled separately, with honest computation-precision physics)
- 🔄 Pipeline, tensor, expert, data, and hybrid parallelism — plus AUTO strategy search
- 💾 Memory fit analysis with fp16 KV cache, GQA/MLA awareness, and overflow modeling
- 📏 Measured-evidence links (Localmaxxing snapshot) and clearly labeled prediction confidence
- 🖥️ Multi-device, heterogeneous hardware support
- 📱 Responsive design; runs entirely in your browser

## 🎮 Quick Start

1. Visit [MLBottleneck.com](https://mlbottleneck.com)
2. Or clone the repo and serve it with any static server (`index.html` loads `engine.js` and the benchmark snapshot from `data/` beside it)
3. Paste a Hugging Face model page into **Analyze model**, or choose a preset in **Plan**.
4. In **Hardware**, add your devices or import a public Hugging Face hardware list.
5. In the estimate, open **Find hardware for a speed target** to compare layouts. **Simulate faster kernels and drafting** shows which changes could save the most time.

[GPU value](https://mlbottleneck.com/#value) ranks setups by tokens per second per dollar. Choose **Speed** to see the fastest first. Both rankings support a budget and theoretical or expected speeds.

In [Explain](https://mlbottleneck.com/#explain), paste llama.cpp, Ollama or vLLM output and choose **Save run**. After three matching runs, Plan shows a personalized estimate.

[My runs](https://mlbottleneck.com/#runs) keeps your journal in this browser. Choose **Back up journal** before moving devices. Sign in with Hugging Face to share a selected result publicly.

In [Community runs](https://mlbottleneck.com/#community), filter by model and hardware or choose **Use my plan**. The timing chart estimates where decode time goes. **What to test first** shows the potential gain from halving one stage's time.

The [checkpoint explorer](https://mlbottleneck.com/checkpoints.html) compares verified tensor sizes, estimated traffic and KV at 32K to 128K. See [inventory and reproduction details](data/checkpoints/README.md) for model coverage and the separate measured B70 results.

Open the [offline model profiler](model-ideal.html) to estimate a schedule from checkpoint headers without downloading weights. The [profiling guide](docs/kernel-profiling.md) covers offline replay and device traces.

Open the KV and storage comparisons to check context limits, GPU transfers and the cost of reading from RAM or disk. For Qwen4 and Flash Next, choose the lookup precision or check a local PLE file under checkpoint settings. The browser reads only its header.

In **Models**, sort by **Synthetic score** to compare models at your selected precision and context. Higher tok/TB means fewer bytes read per generated token. To test a new quant, use **Compare weight formats on this hardware** and enter its effective bits per weight.

## 📦 Use the engine in your own site or script

The same physics + calibration ships as a dependency-free JS library (`dist/`), built from the `engine.js` the site runs:

```html
<script src="https://mlbottleneck.com/dist/mlbottleneck-engine.umd.js"></script>
<script>
  const engine = MLBottleneck.createEngine();
  const r = engine.predict({ model: 'qwen3.8_27b', hardware: { template: 'RTX 3090', count: 2 }, quantization: 'Q4_K_M', runtime: 'llama_cpp' });
  console.log(r.decode.tokensPerSecond, 'tok/s', r.fits ? 'fits' : r.warnings);
</script>
```

Or install it: `npm install @mlbottleneck/engine` ([npm](https://www.npmjs.com/package/@mlbottleneck/engine)). ESM, TypeScript types, and the benchmark evidence snapshot ship in the package, in `dist/`, and on every `sdk-v*` [GitHub release](https://github.com/steveseguin/ml-bottleneck/releases). See [docs/sdk.md](docs/sdk.md).

## 🛠️ Configuration Options

### 📐 Model Parameters
- Model Presets (architecture verified against the official config.json where marked):
  - Inkling 2 Mini (looped MoE), LFM2.5 24B A2B, LFM3 1.7B and Nemotron Nano 12B v2
  - Qwen4-35B-A3B (XeBit, GSQ-RCO and Unsloth formats), Qwen 3.8 Flash Next, Qwen 3.8 27B and Qwen 3.8 Max 2.4T-A95B, Qwen 3.6 / 3.5 / 3 families
  - Meta Muse Glimmer 30B (+ its 2.6B draft assistant), Llama 3.x / 4
  - DeepSeek V4.1 Flash, V4 Pro / Flash, V3.2, R1 and distills
  - Gemma 4 (31B, 26B-A4B, 12B, E4B, E2B), Gemma 3
  - Kimi K3 / K2.x, GLM-5.3 Flash / 5.x / 4.7 Flash, MiniMax M3 / M2.x
  - Ornith 1.5 / 1.0, NVIDIA Nemotron 3.5 Lightning and Nemotron 3
  - Mistral Medium 3.5, Mistral Small 4, Mistral/Mixtral classics
  - IBM Granite 4.1, LFM 2.5, gpt-oss, Phi, and more
  - Any public Hugging Face model via config import (head_dim, layer mix, MoE sizes, MTP, sliding windows are read from the config)
- Quantization Options:
  - Families: Q2 / Q3 / Q4 / Q5 / Q6, INT8, FP8, FP16, BF16, FP32
  - Exact formats with their real bits per weight: Q4_K_M, Q4_K_S, UD-IQ4_XS, IQ4_XS, Q5_K_M, Q6_K, Q8_0, MXFP4, NVFP4, AWQ / GPTQ / AutoRound INT4, FP8 (e4m3)

### 💻 Device Templates
- High-End GPUs:
  - NVIDIA H100
  - NVIDIA A100
  - RTX 4090/4070
  - RTX 5090
  - Mac Studio Ultra
- CPUs & Integrated:
  - Intel Xeon
  - AMD EPYC
  - Apple Silicon
  - AMD Integrated Graphics
- Storage Solutions:
  - NVMe CPU (Gen5)
  - NVMe 4xRAID GPU
  - Titan RTX + NVMe
- Consumer Devices:
  - Mac Mini M2
  - Raspberry Pi 5
  - Desktop PC

## 📊 Analysis Features

The analyzer provides comprehensive metrics for:
- Memory utilization percentage
- Local/Network bandwidth usage
- Compute utilization
- Token generation rate (per request and combined across concurrent requests)
- Decode and prompt-processing speed across input lengths, with time to first token
- Bottleneck identification
- System feasibility warnings

## 🔧 Technical Implementation

- 💯 Pure vanilla JavaScript
- 📈 Chart.js for visualizations
- 🎨 Modern CSS with variables
- 📱 Responsive design
- 🌐 Single HTML file deployment
- ☁️ CDN-loaded dependencies

## Check the lab measurements

The [weekly review](.github/workflows/monitor-evidence.yml) compares the [lab projection tables](https://github.com/steveseguin/b70-optimization-lab/tree/main/data/inference-results/kernel-coverage) with this catalog and recalculates the [265K measurements](https://github.com/steveseguin/b70-optimization-lab/tree/main/arcane/tests/xe_lpg_265k) against the shipped SDK. It flags differences for review. It never updates forecasts automatically.

To repeat these checks from this checkout with the lab next to it, run

```sh
python -B scripts/check_kernel_coverage.py ../b70-optimization-lab/data/inference-results/kernel-coverage
node scripts/check-xe1.mjs ../b70-optimization-lab/arcane/tests/xe_lpg_265k/measurements.json
```

The projection check compares the catalog digest, variants, tensor types and grouped counts. It needs only the published tables. The Xe1 check uses the first two short runs to estimate decode speed and keeps the third run separate for validation.

## 🤝 Contributing

Feel free to contribute to this project! Here's how:

1. 🍴 Fork the repository
2. 🔧 Create a feature branch
3. ✨ Make your improvements
4. 📝 Submit a pull request

Visit the [GitHub repository](https://github.com/steveseguin/ml-bottleneck) to get started!

## 👨‍💻 Author

Created by [Steve Seguin](https://github.com/steveseguin)

## 📄 License

MIT — see [LICENSE](LICENSE). The SDK on npm (`@mlbottleneck/engine`) ships under the same license.

## 🌟 Star History

[![Star History Chart](https://api.star-history.com/svg?repos=steveseguin/ml-bottleneck&type=Date)](https://star-history.com/#steveseguin/ml-bottleneck&Date)
