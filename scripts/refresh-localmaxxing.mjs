import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadApp } from '../tests/load-index-app.mjs';
import { parseLlamaBenchDecodeContext } from './llama-bench-context.mjs';

const API_ROOT = 'https://www.localmaxxing.com/api';
const PAGE_SIZE = 200;
const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
// The planner's device templates and presets give the physical compute
// ceiling a measured prefill rate must respect (loaded from the current
// index.html; the snapshot it carries is irrelevant here).
const plannerHooks = loadApp().hooks;

const MODEL_PRESET_RULES = [
  [/^qwen\/qwen4-35b-a3b(?:-fp8)?$/i, 'qwen4_35b_a3b'],
  [/^openbmb\/minicpm5-2b$/i, 'minicpm5_2b'],
  [/^qwen\/qwen3\.5-0\.8b(?:-base)?$/i, 'qwen3.5_0.8b'],
  [/^qwen\/qwen3\.5-2b(?:-base)?$/i, 'qwen3.5_2b'],
  [/^thinkingmachines\/inkling-2-mini$/i, 'inkling2_mini'],
  [/^liquidai\/lfm2-vl-1\.6b(?:-gguf)?$/i, 'lfm2_vl_1.6b'],
  [/^prism-ml\/ternary-bonsai-2\.5-27b(?:-gguf)?$/i, 'ternary_bonsai_2.5_27b'],
  [/^liquidai\/lfm3-1\.7b(?:-base)?$/i, 'lfm3_1.7b'],
  [/^liquidai\/lfm2\.5-24b-a2b(?:-base)?$/i, 'lfm2.5_24b_a2b'],
  [/^nvidia\/nvidia-nemotron-nano-12b-v2(?:-base)?$/i, 'nemotron_nano_12b_v2'],
  [/^qwen\/qwen3\.8-flash-next(?:-fp8)?$/i, 'qwen3.8_flash_next'],
  [/^zai-org\/glm-5\.3-flash(?:-fp8)?$/i, 'glm5.3_flash'],
  [/^deepseek-ai\/deepseek-v4\.1-flash(?:-1017)?(?:-fp8)?$/i, 'deepseek_v4.1_flash'],
  [/^poolside\/laguna-s-2\.1/i, 'laguna_s_2.1'],
  [/^poolside\/laguna-xs-2\.1/i, 'laguna_xs_2.1'],
  [/^qwen\/qwen3-1\.7b/i, 'qwen3_1.7b'],
  [/^qwen\/qwen3-0\.6b/i, 'qwen3_0.6b'],
  [/^qwen\/qwen3\.5-4b/i, 'qwen3.5_4b'],
  [/^liquidai\/lfm2\.5-1\.2b/i, 'lfm2.5_1.2b'],
  [/^liquidai\/lfm2\.5-350m/i, 'lfm2.5_350m'],
  [/^liquidai\/lfm2\.5-230m/i, 'lfm2.5_230m'],
  [/^liquidai\/lfm2-8b-a1b/i, 'lfm2.5_8b_a1b'],
  [/^mistralai\/ministral-3-3b/i, 'ministral_3_3b'],
  [/^nvidia\/nvidia-nemotron-nano-9b-v2/i, 'nemotron_nano_9b_v2'],
  [/^arcee-ai\/trinity-mini/i, 'trinity_mini'],
  // Fine-tunes and distills keep the base architecture.
  [/openreasoning-nemotron-7b/i, 'qwen2.5_7b'],
  [/acereason-nemotron-1\.1-7b/i, 'qwen2.5_7b'],
  [/deephermes-3-mistral-24b/i, 'mistral_small_24b'],
  [/^microsoft\/phi-4-reasoning/i, 'phi4_14b'],
  [/phi-4-mini-reasoning/i, 'phi4_mini_3.8b'],
  [/^qwen\/qwen3-coder-30b-a3b-instruct$/i, 'Qwen/Qwen3-Coder-30B-A3B-Instruct'],
  [/^meta-models\/muse-glimmer-1\.5-30b$/i, 'meta-models/Muse-Glimmer-1.5-30B'],
  [/^qwen\/qwen3-coder-30b-a3b/i, 'qwen3_30b_a3b'],
  [/ornstein3\.6-27b/i, 'qwen3.6_27b'],
  [/qwopus3\.5-27b/i, 'qwen3.5_27b'],
  [/qwythos-9b/i, 'qwen3.5_9b'],
  [/^qwen\/qwen3\.8-27b/i, 'qwen3.8_27b'],
  [/^qwen\/qwen3\.8-2\.4t/i, 'qwen3.8_2.4t_a95b'],
  [/^meta-models\/muse-glimmer-30b-assistant/i, 'muse_glimmer_assistant_2.6b'],
  [/^meta-models\/muse-glimmer-30b/i, 'muse_glimmer_30b'],
  [/ornith-1\.5-35b/i, 'ornith_1.5_35b_a3b'],
  [/ornith-1\.5-9b/i, 'ornith_1.5_9b'],
  [/ornith-1\.5-397b/i, 'ornith_1.5_397b_a17b'],
  [/nemotron-3\.5-lightning-30b/i, 'nemotron3.5_lightning_30b_a3b'],
  [/^liquidai\/lfm2\.5-2\.6b/i, 'lfm2.5_2.6b'],
  [/^mistralai\/mistral-medium-3\.5/i, 'mistral_medium_3.5_128b'],
  [/^mistralai\/mistral-small-4-119b/i, 'mistral_small_4_119b_a6b'],
  [/^ibm-granite\/granite-4\.1-8b/i, 'granite4.1_8b'],
  [/^moonshotai\/kimi-k3/i, 'kimi_k3'],
  [/gemma-4-26b-a4b/i, 'gemma4_26b_a4b'],
  [/gemma-4-31b/i, 'gemma4_31b'],
  [/gemma-4-12b/i, 'gemma4_12b'],
  [/gemma-4-e4b/i, 'gemma4_e4b'],
  [/gemma-4-e2b/i, 'gemma4_e2b'],
  [/ornith-1\.0-35b/i, 'ornith_1_35b_a3b'],
  [/ornith-1\.0-9b/i, 'ornith_1_9b'],
  [/minicpm5-1b/i, 'minicpm5_1b'],
  [/^liquidai\/lfm2-350m/i, 'lfm2_350m'],
  [/^google\/gemma-3-27b/i, 'gemma3_27b'],
  [/^google\/gemma-3-12b/i, 'gemma3_12b'],
  [/^google\/gemma-3-4b/i, 'gemma3_4b'],
  [/^google\/gemma-3-1b/i, 'gemma3_1b'],
  [/^0xsero\/deepseek-v4-flash-180b/i, 'deepseek_v4_flash_reap_180b'],
  [/^deepseek-ai\/deepseek-v4-pro/i, 'deepseek_v4_pro'],
  [/^deepseek-ai\/deepseek-v4-flash/i, 'deepseek_v4_flash'],
  [/^deepseek-ai\/deepseek-v3\.2/i, 'deepseek_v3.2'],
  [/deepseek-r1-distill-qwen-32b/i, 'deepseek_r1_distill_32b'],
  [/deepseek-r1-distill-qwen-14b/i, 'deepseek_r1_distill_14b'],
  [/deepseek-r1-distill-qwen-7b/i, 'deepseek_r1_distill_8b'],
  [/^qwen\/qwen3-coder-next/i, 'qwen3_coder_next'],
  [/^qwen\/qwen3\.6-27b/i, 'qwen3.6_27b'],
  [/^qwen\/qwen3\.6-35b-a3b/i, 'qwen3.6_35b_a3b'],
  [/^qwen\/qwen3\.5-122b-a10b/i, 'qwen3.5_122b_a10b'],
  [/^qwen\/qwen3\.5-35b-a3b/i, 'qwen3.5_35b_a3b'],
  [/^qwen\/qwen3\.5-27b/i, 'qwen3.5_27b'],
  [/^qwen\/qwen3\.5-9b/i, 'qwen3.5_9b'],
  [/^qwen\/qwen3-30b-a3b/i, 'qwen3_30b_a3b'],
  [/^qwen\/qwen3-8b/i, 'qwen3_8b'],
  [/^qwen\/qwen2\.5-72b/i, 'qwen2.5_72b'],
  [/^qwen\/qwen2\.5-32b/i, 'qwen2.5_32b'],
  [/^qwen\/qwen2\.5-14b/i, 'qwen2.5_14b'],
  [/^qwen\/qwen2\.5-7b/i, 'qwen2.5_7b'],
  [/^qwen\/qwen2\.5-3b/i, 'qwen2.5_3b'],
  [/^openai\/gpt-oss-120b/i, 'gpt_oss_120b'],
  [/^openai\/gpt-oss-20b/i, 'gpt_oss_20b'],
  [/glm-5\.2/i, 'glm5_2'],
  [/glm-5\.1/i, 'glm5_1'],
  [/^zai-org\/glm-4\.7-flash/i, 'glm4.7_flash'],
  [/^moonshotai\/kimi-k2\.7/i, 'kimi_k2.7_code'],
  [/^moonshotai\/kimi-k2\.6/i, 'kimi_k2.6'],
  [/^liquidai\/lfm2\.5-8b-a1b/i, 'lfm2.5_8b_a1b'],
  [/^moonshotai\/kimi-k2\.5/i, 'kimi_k2.5'],
  [/^minimaxai\/minimax-m3/i, 'minimax_m3'],
  [/^minimaxai\/minimax-m2\.7/i, 'minimax_m2.7'],
  [/^minimaxai\/minimax-m2\.5/i, 'minimax_m2.5'],
  [/^nvidia\/nvidia-nemotron-3-ultra-550b-a55b/i, 'nemotron3_ultra_550b_a55b'],
  [/^nvidia\/nvidia-nemotron-3-super-120b-a12b/i, 'nemotron3_super_120b_a12b'],
  [/^nvidia\/nvidia-nemotron-3-nano-30b-a3b/i, 'nemotron3_nano_30b_a3b'],
  [/^nvidia\/nvidia-nemotron-3-nano-4b/i, 'nemotron3_nano_4b'],
  [/^meta-llama\/meta-llama-3-8b/i, 'llama3_8b'],
  [/^meta-llama\/llama-3\.1-8b/i, 'llama3_8b'],
  [/^meta-llama\/llama-3\.3-70b/i, 'llama3.3_70b'],
  [/^meta-llama\/llama-3\.2-3b/i, 'llama3.2_3b'],
  [/^meta-llama\/llama-3\.2-1b/i, 'llama3.2_1b'],
  [/^microsoft\/phi-4$/i, 'phi4_14b'],
  [/^mistralai\/mistral-7b/i, 'mistral_7b']
];

// Hardware label -> device template. Specific patterns must precede general
// ones ("3090 Ti" before "3090"). Labels that combine two GPUs ("RTX 3060 +
// RTX 5060 Ti") are heterogeneous rigs the planner cannot attribute; they
// fall through unmatched on purpose.
const HARDWARE_RULES = [
  [/\+/, null],
  [/rtx\s*pro\s*6000.*max-?q/i, 'RTX PRO 6000 Blackwell Max-Q'],
  [/rtx\s*pro\s*6000.*blackwell/i, 'RTX PRO 6000 Blackwell'],
  [/rtx\s*pro\s*5000.*72\s*gb/i, 'RTX PRO 5000 Blackwell 72GB'],
  [/rtx\s*pro\s*5000/i, 'RTX PRO 5000 Blackwell'],
  [/rtx\s*pro\s*4500/i, 'RTX PRO 4500 Blackwell'],
  [/rtx\s*pro\s*4000/i, 'RTX PRO 4000 Blackwell'],
  [/rtx\s*a5000/i, 'RTX A5000'],
  [/rtx\s*5090/i, 'RTX 5090'],
  [/rtx\s*5080/i, 'RTX 5080'],
  [/rtx\s*5070\s*ti/i, 'RTX 5070 Ti'],
  [/rtx\s*5070/i, 'RTX 5070'],
  [/rtx\s*5060\s*ti/i, 'RTX 5060 Ti 16GB'],
  [/rtx\s*4090/i, 'RTX 4090'],
  [/rtx\s*4080\s*super/i, 'RTX 4080 Super'],
  [/rtx\s*4080/i, 'RTX 4080'],
  [/rtx\s*4070\s*ti\s*super/i, 'RTX 4070 Ti Super'],
  [/rtx\s*4070/i, 'RTX 4070'],
  [/rtx\s*4060/i, 'RTX 4060'],
  [/rtx\s*3090\s*ti/i, 'RTX 3090 Ti'],
  [/rtx\s*3090/i, 'RTX 3090'],
  [/rtx\s*3080\s*ti/i, 'RTX 3080 Ti'],
  [/rtx\s*3080/i, 'RTX 3080'],
  [/rtx\s*3070/i, 'RTX 3070'],
  [/rtx\s*3060\s*ti/i, 'RTX 3060 Ti'],
  [/rtx\s*3060/i, 'RTX 3060'],
  [/rtx\s*3050/i, 'RTX 3050'],
  [/rtx\s*2060/i, 'RTX 2060'],
  [/gtx\s*1060/i, 'GTX 1060'],
  [/tesla\s*v100|\bv100\b/i, 'Tesla V100 32GB'],
  [/h200/i, 'H200'],
  [/h100/i, 'H100'],
  [/a100/i, 'A100'],
  [/arc\s*pro\s*b70/i, 'Intel Arc Pro B70'],
  [/arc\s*pro\s*b65/i, 'Intel Arc Pro B65'],
  [/arc\s*pro\s*b60/i, 'Intel Arc Pro B60'],
  [/arc\s*(a|b)?\s*770/i, 'Intel Arc A770'],
  [/arc\s*b580/i, 'Intel Arc B580'],
  [/radeon\s*(ai\s*)?pro\s*r9700|\br9700\b/i, 'AMD Radeon AI PRO R9700'],
  [/rx\s*7900\s*xtx/i, 'RX 7900 XTX'],
  [/rx\s*7900\s*xt\b/i, 'RX 7900 XT'],
  [/rx\s*9070\s*xt/i, 'RX 9070 XT'],
  [/rx\s*9060\s*xt/i, 'RX 9060 XT'],
  [/rx\s*6700\s*xt/i, 'RX 6700 XT'],
  [/rx\s*7600\b/i, 'RX 7600'],
  [/rx\s*6600\b/i, 'RX 6600'],
  [/radeon\s*780m|7840hs|8745h|8845hs|7840u/i, 'AMD Radeon 780M (Ryzen 7840HS / 8745H)'],
  [/ryzen\s*ai\s*max\+?\s*395|strix\s*halo/i, 'AMD Strix Halo (Ryzen AI Max+ 395)'],
  [/ryzen\s*ai\s*max\+?\s*388/i, 'AMD Strix Halo (Ryzen AI Max+ 388)'],
  [/mi355x/i, 'AMD MI355X'],
  [/mi350x/i, 'AMD MI350X'],
  [/mi300x/i, 'AMD MI300X'],
  [/dgx\s*spark|\bgb10\b/i, 'NVIDIA DGX Spark (GB10)'],
  [/jetson.*thor|\bt5000\b/i, 'NVIDIA Jetson AGX Thor (T5000)'],
  [/m5\s*ultra/i, 'Mac M5 Ultra (512)'],
  [/\bm6\b/i, 'Mac M6 (32)'],
  [/m5\s*max/i, 'Mac M5 Max (128)'],
  [/m5\s*pro/i, 'Mac M5 Pro (64)'],
  [/m4\s*max/i, 'Mac M4 Max (128)'],
  [/m4\s*pro/i, 'Mac M4 Pro (48)'],
  [/m3\s*ultra/i, 'Mac M3 Ultra (512)'],
  [/m2\s*ultra/i, 'Mac M2 Ultra (192GB)'],
  [/m1\s*max/i, 'Mac M1 Max (64)']
];

const RUNTIME_KEYS = new Map([
  ['llama.cpp', 'llama_cpp'],
  ['vllm', 'vllm'],
  ['sglang', 'sglang'],
  ['ollama', 'ollama'],
  ['mlx', 'mlx'],
  ['tensorrt-llm', 'tensorrt_llm']
]);

function pickRule(value, rules) {
  const match = rules.find(([pattern]) => pattern.test(value || ''));
  return match ? (match[1] || null) : null;
}

function normalizeQuantization(value) {
  const quant = (value || '').toLowerCase();
  if (/xebit|gsq[-_ ]rco|bpw$/.test(quant)) {
    const format = plannerHooks.getQuantFormat(quant);
    if (format) return format.family;
  }
  if (/q6|iq6|6bit|6-bit/.test(quant)) return 'q6';
  if (/q5|iq5|5bit|5-bit/.test(quant)) return 'q5';
  if (/mxfp4|nvfp4|int4|4bit|4-bit|q4|iq4|awq|gptq|w4a16/.test(quant)) return 'q4';
  if (/q3|iq3|3bit|3-bit|3\.5bpw|3bpw/.test(quant)) return 'q3';
  if (/q2|iq2|iq1|2bit|2-bit|2\.\dbpw/.test(quant)) return 'q2';
  if (/q8|int8|w8a8|w8a16/.test(quant)) return 'int8';
  if (/fp8/.test(quant)) return 'fp8';
  if (/bf16|bfloat16/.test(quant)) return 'bfloat16';
  if (/fp16|float16|f16/.test(quant)) return 'float16';
  if (/fp32|float32|f32/.test(quant)) return 'float32';
  return null;
}

async function fetchJson(url) {
  const response = await fetch(url, {
    headers: { 'User-Agent': 'mlbottleneck.com calibration snapshot' }
  });
  if (!response.ok) throw new Error(`${response.status} ${response.statusText}: ${url}`);
  return response.json();
}

async function fetchArrayPages(pathname) {
  const rows = [];
  for (let offset = 0; ; offset += PAGE_SIZE) {
    const page = await fetchJson(`${API_ROOT}${pathname}${pathname.includes('?') ? '&' : '?'}limit=${PAGE_SIZE}&offset=${offset}`);
    const items = Array.isArray(page) ? page : (page.rows || page.benchmarks || []);
    rows.push(...items);
    if (items.length < PAGE_SIZE) break;
  }
  return rows;
}

function parseTags(value) {
  try {
    return Array.isArray(value) ? value : JSON.parse(value || '[]');
  } catch {
    return [];
  }
}

const blueprintKeys = new Map(Object.entries(plannerHooks.MODEL_PRESETS)
  .filter(([, preset]) => preset.revision)
  .map(([key, preset]) => [preset.hfId.toLowerCase(), key]));

function normalizeModel(model) {
  const tags = parseTags(model.tags);
  // Derived blueprints can populate the catalog without admitting their
  // community runs into the independently reviewed calibration corpus.
  const presetKey = pickRule(model.hfId, MODEL_PRESET_RULES) || blueprintKeys.get(model.hfId?.toLowerCase()) ||
    pickRule(model.baseModel?.hfId, MODEL_PRESET_RULES) || blueprintKeys.get(model.baseModel?.hfId?.toLowerCase()) || null;
  const preset = plannerHooks.MODEL_PRESETS[presetKey];
  const publisherCheckpoint = preset?.hfId?.toLowerCase() === model.hfId?.toLowerCase() && preset?.specStatus === 'verified';
  return {
    hfId: model.hfId,
    name: model.displayName,
    organization: model.organization || model.hfId?.split('/')[0] || '',
    family: model.family || '',
    paramsB: publisherCheckpoint ? preset.totalParamsB : (model.params || null),
    activeParamsB: (publisherCheckpoint && preset.activeParamsB) || model.activeParams || preset?.activeParamsB || null,
    isMoE: Boolean(model.isMoE || preset?.isMoE),
    modality: model.pipelineTag || 'text-generation',
    benchmarkCount: model._count?.benchmarkRuns || model.speedStats?.total || 0,
    bestTokS: model.speedStats?.maxTokS || null,
    medianTokS: model.speedStats?.medianTokS || null,
    baseHfId: model.baseModel?.hfId || null,
    format: tags.includes('gguf') ? 'GGUF' : (tags.includes('safetensors') ? 'Safetensors' : ''),
    presetKey
  };
}

function normalizeGoldCase(run) {
  const sourceHfId = run.model?.baseModel?.hfId || run.model?.hfId || '';
  const runHfId = run.model?.hfId || sourceHfId;
  // Prefer an explicitly modeled derivative over its base model. Falling
  // straight through to the base preset silently assigns the wrong resident
  // size and active-weight traffic to pruned/REAP/distilled checkpoints.
  const runPresetKey = pickRule(runHfId, MODEL_PRESET_RULES);
  const presetKey = runPresetKey || pickRule(sourceHfId, MODEL_PRESET_RULES);
  let hardwareTemplate = pickRule(run.hardwareGroupLabel || run.hardware?.gpuName || run.hardware?.chipVariant || '', HARDWARE_RULES);
  // Same label, two memory sizes: pick by the recorded VRAM.
  if (hardwareTemplate === 'RTX 5060 Ti 16GB' && Number(run.hardware?.vramGb) > 0 && Number(run.hardware?.vramGb) < 12) hardwareTemplate = 'RTX 5060 Ti 8GB';
  const runtimeKey = RUNTIME_KEYS.get((run.engine?.engineName || '').toLowerCase()) || null;
  const quantKey = normalizeQuantization(run.engine?.quantization);
  const command = run.engineFlags?.commandSnippet || '';
  const batchSize = run.batchSize || 1;
  const contextLength = run.contextLength || 2048;
  // contextLength is the configured window (n_ctx / max-model-len), not the
  // depth the run actually decoded at. promptTokens/outputTokens carry the
  // real workload so the engine can separate KV *allocation* (memory fit)
  // from KV *reads per token* (bandwidth).
  const promptTokens = Number.isFinite(run.promptTokens) ? run.promptTokens : null;
  const outputTokens = Number.isFinite(run.outputTokens) ? run.outputTokens : null;
  // Persist zero for independent tg, not null (which invokes the legacy
  // prompt-depth fallback). Ambiguous measurements stay visible for review.
  const { decodeDepthTokens, decodeMeasurementIssue } = parseLlamaBenchDecodeContext(command);
  // The structured kvCacheDtype flag is often missing while the command
  // line carries it (llama.cpp -ctk/-ctv, vLLM --kv-cache-dtype).
  // Expert offload: llama.cpp --n-cpu-moe N / -ncmoe N pin N layers' routed
  // experts to the CPU; --cpu-moe or -ot ...exps=CPU pins every layer's.
  const cpuMoeMatch = command.match(/(?:--n-cpu-moe|-ncmoe)[=\s]+(\d+)/);
  const cpuMoeLayers = cpuMoeMatch
    ? (parseInt(cpuMoeMatch[1], 10) > 0 ? parseInt(cpuMoeMatch[1], 10) : null)
    : (/--cpu-moe\b|(?:-ot|--override-tensor)[=\s]+"?[^"\s]*exps[^"\s]*=CPU/i.test(command) ? 'all' : null);
  const kvCacheDtype = plannerHooks.getEvidenceKVType({ kvCacheDtype: run.engineFlags?.kvCacheDtype, command });
  const lookupPlacement = /(?:per_layer_token_embd|ngram|engram)[^\n]{0,100}=CPU|cpu_offload["'\s:]+true/i.test(command) ? 'ram' : 'device';
  const backend = run.engine?.backend || null;
  // llama.cpp row split (-sm row) shards each matrix across GPUs, which
  // aggregates bandwidth like tensor parallelism instead of layer-splitting.
  const splitMatch = command.match(/(?:-sm|--split-mode)[=\s]+(row|tensor|layer|none)/i);
  const splitMode = splitMatch ? splitMatch[1].toLowerCase() : null;
  // An explicit tensor-split list (-ts 1/1) names how many GPUs actually
  // take part, which can be fewer than the host's GPU count.
  const tensorSplitMatch = command.match(/(?:-ts|--tensor-split)[=\s]+([0-9.]+(?:[\/,][0-9.]+)+)/);
  const tensorSplitDevices = tensorSplitMatch ? tensorSplitMatch[1].split(/[\/,]/).filter(v => parseFloat(v) > 0).length : null;
  // Speculative runs are not decode evidence: the planner models speculation
  // separately. Detect the structured flags, every 2026 CLI spelling
  // (--spec-type other than none, draft files, vLLM/SGLang/TRT configs), and
  // method names in the command or notes.
  const specTypeMatch = command.match(/--spec-type[=\s]+([a-z0-9,_-]+)/i);
  const notes = run.notes || '';
  const isSpeculative = Boolean(run.engineFlags?.specDecoding || run.engineFlags?.mtpEnabled ||
    run.engineFlags?.specDraftModel || run.engineFlags?.specModel || Number(run.engineFlags?.specAcceptedTokens) > 0 ||
    (run.engineFlags?.specMethod && !/^(none|off|disabled)$/i.test(run.engineFlags.specMethod))) ||
    (specTypeMatch && !/^none$/i.test(specTypeMatch[1])) ||
    /--speculative-config|--speculative-algorithm|speculative_config|(^|\s)-md\s|--model-draft|--draft-model|(^|\s)-hfd\s|--spec-draft|draft-mtp|dflash|dspark|eagle|ngram|--mtp\b|\smtp\s|speculative/i.test(command) ||
    /\b(dflash|dspark|eagle-?3?|mtp)\b[^.]{0,40}\b(on|enabled|active|draft|n-?max|accept)/i.test(notes) ||
    /speculative decod\w*\s+(on|enabled|active)|with (mtp|dflash|dspark|eagle)/i.test(notes) ||
    // MLX-side servers (oMLX, mtplx) exist to run the MTP head; an "-mtp"
    // checkpoint on them is a speculative run even when the command is terse.
    (/\bmtp\b|-mtp\b|mtp-/i.test(runHfId) && /omlx|mtplx|mlx/i.test(`${run.engine?.engineName || ''} ${command}`));
  // Pruned/modified variants (REAP, abliterated, distill-merges) have different
  // weights than the preset they would map to; using them as gold evidence
  // makes real runs "beat the physics ceiling".
  const variantText = `${runHfId} ${run.model?.displayName || ''} ${command}`;
  const preset = plannerHooks.MODEL_PRESETS[presetKey];
  const modified = /reap|prun|abliterat|experts?[-_ ]?(?:drop|remove)|depth[-_ ]?up/i;
  const isModifiedVariant = modified.test(variantText) && !modified.test(presetKey || '');
  const expertOverride = command.match(/\.expert_used_count=(?:int|u32|i32):(\d+)/i);
  if (expertOverride && Number(expertOverride[1]) !== preset?.activeExperts) return null;
  // "# Remote endpoint" rows record a served API, not a reproducible command,
  // and rows without a recognizable engine invocation cannot be re-run.
  const isRecordedEndpoint = command.trim().startsWith('#');
  const hasEngineInvocation = /llama|vllm|sglang|ollama|mlx|trtllm|trt-llm|exo/i.test(command);

  if (!presetKey || !hardwareTemplate || !runtimeKey || !quantKey) return null;
  // The command's model file must agree with the declared model: a run that
  // loads Qwen3.5-9B under a Qwen2.5-7B label is a different model.
  if (commandNamesDifferentModel(command, runHfId)) return null;
  if (batchSize !== 1 || isSpeculative || !command || !Number.isFinite(run.tokSOut)) return null;
  if (isModifiedVariant || isRecordedEndpoint || !hasEngineInvocation) return null;
  if (run.tokSOut <= 0 || run.tokSOut > 1000 || contextLength > 131072) return null;
  // Long-prompt capacity probes that report wall-clock output throughput
  // (prefill time folded into "tok/s") cannot be separated into phases
  // without a measured prefill rate; they are not decode evidence.
  const ttftMs = Number(run.ttftMs) || 0;
  if (promptTokens !== null && promptTokens >= 32768 && ttftMs >= 10000 && !run.tokSPrefill) return null;

  // Trust an explicit tensor-parallel degree in the command over the recorded
  // per-node GPU count (multi-node runs report gpuCount per node).
  const tpMatch = command.match(/(?:-tp|--tensor-parallel-size)[=\s]+(\d+)/);
  const tpDegree = tpMatch ? parseInt(tpMatch[1], 10) : 1;
  const deviceCount = tensorSplitDevices
    ? Math.max(1, tensorSplitDevices)
    : Math.max(1, run.hardware?.gpuCount || 1, tpDegree);

  // A fast dense-model run whose claimed quantization could not physically
  // fit the recorded memory means the quant label is wrong; genuine
  // heavy-offload dense runs decode slowly and are kept. (MoE models can
  // legitimately overflow, so they are handled by the cross-quant check in
  // chooseGoldCases instead.)
  const bytesPerParam = { q6: 0.83, q5: 0.72, q4: 0.6, q3: 0.5, q2: 0.42, int8: 1.06, fp8: 1.06, float16: 2.1, bfloat16: 2.1, float32: 4.2 }[quantKey] || 2.1;
  const claimedWeightGB = (run.model?.params || 0) * bytesPerParam;
  const recordedMemoryGB = run.hardware?.vramGb || run.hardware?.unifiedMemoryGb || 0;
  if (!run.model?.isMoE && recordedMemoryGB > 0 && claimedWeightGB > recordedMemoryGB * 1.5 && run.tokSOut > 5) return null;
  let reproducibility = 4;
  if (run.engine?.engineVersion) reproducibility += 1;
  if (run.tokSPrefill || run.ttftMs || run.peakVramGb) reproducibility += 1;
  if (/temp(?:erature)?[=\s:-]+0(?:\.0+)?\b|--temp\s+0\b/i.test(command)) reproducibility += 1;
  if (run.user?.verified) reproducibility += 1;

  return {
    id: run.id,
    hfId: run.model?.hfId || sourceHfId,
    presetKey,
    model: run.model?.displayName || sourceHfId.split('/').pop(),
    paramsB: run.model?.params || null,
    activeParamsB: run.model?.activeParams || null,
    hardwareTemplate,
    hardware: run.hardwareGroupLabel || run.hardware?.gpuName || hardwareTemplate,
    deviceCount,
    memoryGB: run.hardware?.vramGb || run.hardware?.unifiedMemoryGb || null,
    runtimeKey,
    engine: run.engine?.engineName || '',
    engineVersion: run.engine?.engineVersion || '',
    quantKey,
    quantization: run.engine?.quantization || '',
    contextLength,
    promptTokens,
    outputTokens,
    kvCacheDtype,
    backend,
    splitMode,
    cpuMoeLayers,
    lookupPlacement,
    decodeDepthTokens,
    decodeMeasurementIssue,
    batchSize,
    observedTokS: run.tokSOut,
    prefillTokS: plausiblePrefillRate(run, presetKey, hardwareTemplate, deviceCount, quantKey),
    ttftMs: run.ttftMs || null,
    peakVramGb: run.peakVramGb || null,
    reproducibility,
    verified: Boolean(run.user?.verified),
    verifiedRun: run.verifiedRun === true,
    createdAt: run.createdAt,
    command,
    source: `https://www.localmaxxing.com/en/leaderboard?hfId=${encodeURIComponent(run.model?.hfId || sourceHfId)}`
  };
}

// A prompt-processing rate above the device's dense tensor peak cannot be a
// measurement of prefill: llama-server reports prompt-cache hits and some
// clients fold cached prefixes into "prompt eval" rates. Keep the decode
// number, drop the prefill number.
function plausiblePrefillRate(run, presetKey, hardwareTemplate, deviceCount, quantKey) {
  const prefill = Number(run.tokSPrefill);
  if (!(prefill > 0)) return null;
  const preset = plannerHooks.MODEL_PRESETS?.[presetKey];
  const template = plannerHooks.DEVICE_TEMPLATES?.[hardwareTemplate];
  if (!preset || !template) return prefill;
  const activeParamsB = preset.activeParamsB || run.model?.activeParams || preset.totalParamsB;
  if (!(activeParamsB > 0)) return prefill;
  const compute = template.computeTFlops || {};
  // Weight-only quants compute in fp16; int8/fp8 runs may use the faster paths.
  const peakTflops = (['int8', 'fp8'].includes(quantKey)
    ? Math.max(compute.int8 || 0, compute.fp8 || 0, compute.float16 || 0, compute.bfloat16 || 0)
    : Math.max(compute.float16 || 0, compute.bfloat16 || 0)) * Math.max(1, deviceCount);
  if (!(peakTflops > 0)) return prefill;
  const impliedTflops = prefill * 2 * activeParamsB * 1e9 / 1e12;
  return impliedTflops <= peakTflops ? prefill : null;
}

// Size ("9b") and family-version ("qwen3.5") tokens from a model name.
function modelNameTokens(text) {
  const lower = String(text || '').toLowerCase();
  const size = lower.match(/(?<![a-z0-9.])(\d+(?:\.\d+)?)b(?![a-z0-9])/);
  const family = lower.match(/(qwen|gemma|llama|mistral|phi|deepseek|glm|kimi|minimax|nemotron|ornith|granite|lfm)[-_ ]?(\d+(?:\.\d+)?)/);
  return {
    sizeB: size ? parseFloat(size[1]) : null,
    family: family ? `${family[1]}${family[2]}` : null
  };
}

function commandNamesDifferentModel(command, hfId) {
  const fileMatch = String(command || '').match(/(?:-m|--model)[=\s]+"?([^"\s]+\.gguf)/i);
  if (!fileMatch) return false;
  const file = fileMatch[1].split(/[\/]/).pop();
  const fromFile = modelNameTokens(file);
  const fromId = modelNameTokens(String(hfId || '').split('/').pop());
  if (fromFile.family && fromId.family && fromFile.family !== fromId.family) return true;
  if (fromFile.sizeB && fromId.sizeB && Math.abs(fromFile.sizeB - fromId.sizeB) / Math.max(fromId.sizeB, 0.1) > 0.25) return true;
  return false;
}

function chooseGoldCases(runs) {
  let eligible = runs.map(normalizeGoldCase).filter(Boolean);

  // Cross-quant physics: a 16/32-bit run reads ~4x the bytes of its own
  // 4-bit sibling, so it cannot decode at nearly the same rate. A row that
  // does carries a mislabeled quantization string.
  const byGroup = new Map();
  for (const item of eligible) {
    const groupKey = [item.presetKey, item.hardwareTemplate, item.deviceCount, item.runtimeKey].join('|');
    if (!byGroup.has(groupKey)) byGroup.set(groupKey, []);
    byGroup.get(groupKey).push(item);
  }
  eligible = eligible.filter(item => {
    if (!['float16', 'bfloat16', 'float32'].includes(item.quantKey)) return true;
    const group = byGroup.get([item.presetKey, item.hardwareTemplate, item.deviceCount, item.runtimeKey].join('|')) || [];
    const q4Rates = group.filter(peer => peer.quantKey === 'q4').map(peer => peer.observedTokS).sort((a, b) => a - b);
    if (!q4Rates.length) return true;
    const medianQ4 = q4Rates[Math.floor(q4Rates.length / 2)];
    return item.observedTokS <= medianQ4 * 0.6;
  });

  const bySignature = new Map();
  for (const item of eligible) {
    const signature = [item.presetKey, item.hardwareTemplate, item.deviceCount, item.runtimeKey, item.quantKey].join('|');
    if (!bySignature.has(signature)) bySignature.set(signature, []);
    bySignature.get(signature).push(item);
  }

  const candidates = [...bySignature.values()]
    .flatMap(group => group
      .sort((a, b) => b.reproducibility - a.reproducibility || Number(b.verified) - Number(a.verified) || b.createdAt.localeCompare(a.createdAt))
      .slice(0, 3))
    .sort((a, b) => b.reproducibility - a.reproducibility || b.createdAt.localeCompare(a.createdAt));
  // Hardware diversity first: every template with evidence keeps its best
  // rows (a single M5 Pro or B70 row is worth more to calibration than the
  // twentieth 4090 row), then the remaining slots fill by reproducibility.
  const selected = [];
  const selectedIds = new Set();
  const perModel = new Map();
  const perHardware = new Map();
  const take = candidate => {
    selected.push(candidate);
    selectedIds.add(candidate.id);
    perModel.set(candidate.presetKey, (perModel.get(candidate.presetKey) || 0) + 1);
    perHardware.set(candidate.hardwareTemplate, (perHardware.get(candidate.hardwareTemplate) || 0) + 1);
  };
  // Round-robin across hardware templates (each round takes every template's
  // best remaining row) so a burst of runs on one rig cannot push another
  // rig's rows out between refreshes; per-preset cap keeps one model from
  // dominating.
  const CAP = 320;
  const PER_MODEL = 16;
  const queues = new Map();
  for (const candidate of candidates) {
    if (!queues.has(candidate.hardwareTemplate)) queues.set(candidate.hardwareTemplate, []);
    queues.get(candidate.hardwareTemplate).push(candidate);
  }
  let progressed = true;
  while (selected.length < CAP && progressed) {
    progressed = false;
    for (const queue of queues.values()) {
      while (queue.length) {
        const candidate = queue.shift();
        if (selectedIds.has(candidate.id)) continue;
        if ((perModel.get(candidate.presetKey) || 0) >= PER_MODEL) continue;
        take(candidate);
        progressed = true;
        break;
      }
      if (selected.length >= CAP) break;
    }
  }
  return selected;
}

// A catalog refresh can retain the published calibration while new benchmark
// measurements await review. Preserve its date and rows without reinterpretation.
const catalogOnly = process.argv.includes('--catalog-only');
let published = null;
if (catalogOnly) {
  const source = await readFile(path.join(repoRoot, 'data', 'localmaxxing-snapshot.js'), 'utf8');
  const payload = source.match(/Object\.freeze\(([\s\S]+)\);\s*$/);
  if (!payload) throw new Error('Cannot preserve calibration: snapshot payload missing.');
  published = JSON.parse(payload[1]);
  if (!Array.isArray(published.goldCases) || !published.generatedAt) throw new Error('Cannot preserve calibration: invalid published snapshot.');
}
const [rawModels, rawRuns] = await Promise.all([
  fetchArrayPages('/models'),
  catalogOnly ? Promise.resolve([]) : fetchArrayPages('/leaderboard')
]);

const models = rawModels
  .map(normalizeModel)
  .filter(model => model.hfId && model.name)
  .sort((a, b) => b.benchmarkCount - a.benchmarkCount || a.name.localeCompare(b.name));
const goldCases = catalogOnly ? published.goldCases : chooseGoldCases(rawRuns);
const generatedAt = new Date().toISOString();
const snapshot = {
  generatedAt,
  calibrationGeneratedAt: catalogOnly ? (published.calibrationGeneratedAt || published.generatedAt) : generatedAt,
  source: 'https://www.localmaxxing.com',
  stats: {
    models: models.length,
    benchmarkRunsScanned: catalogOnly ? published.stats.benchmarkRunsScanned : rawRuns.length,
    goldCases: goldCases.length
  },
  models,
  goldCases
};

await mkdir(path.join(repoRoot, 'data'), { recursive: true });
const output = `window.LOCALMAXXING_SNAPSHOT = Object.freeze(${JSON.stringify(snapshot, null, 2)});\n`;
await writeFile(path.join(repoRoot, 'data', 'localmaxxing-snapshot.js'), output, 'utf8');
const indexPath = path.join(repoRoot, 'index.html');
const indexSource = await readFile(indexPath, 'utf8');
const snapshotVersion = snapshot.generatedAt.replace(/\D/g, '').slice(0, 14);
const versionedIndex = indexSource.replace(
  /data\/localmaxxing-snapshot\.js(?:\?v=[^"']*)?/,
  `data/localmaxxing-snapshot.js?v=${snapshotVersion}`
);
if (versionedIndex === indexSource && !indexSource.includes(`data/localmaxxing-snapshot.js?v=${snapshotVersion}`)) {
  throw new Error('Could not update the snapshot cache key in index.html');
}
await writeFile(indexPath, versionedIndex, 'utf8');
console.log(`Localmaxxing snapshot: ${models.length} models, ${snapshot.stats.benchmarkRunsScanned} runs scanned, ${goldCases.length} gold cases${catalogOnly ? ' (published calibration preserved)' : ''}.`);
