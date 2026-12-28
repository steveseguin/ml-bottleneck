// ML Bottleneck inference engine — physics rooflines calibrated against
// measured community benchmarks. This file is the single source of truth
// for the planner (index.html loads it before the application script) and
// for the standalone SDK (scripts/build-sdk.mjs wraps it).
//
// Rules: no DOM, no globals from the page. Everything the engine needs comes
// in as arguments; `defaultDevices()` is the only bridge to the page's
// device roster, and `setEngineEvidence()` injects benchmark gold rows.
/* eslint-disable no-unused-vars */

// The page keeps its device roster in a global `devices` array; the SDK
// passes devices explicitly. Functions that default to "the active
// devices" resolve through this helper so they work in both worlds.
function defaultDevices() {
    try {
        return (typeof devices !== 'undefined' && Array.isArray(devices)) ? devices : [];
    } catch (error) {
        return [];
    }
}

// Benchmark evidence. Localmaxxing gold rows calibrate the engine (peer
// correction, optimized target). Lab rows (data/lab-evidence.json, the
// author's neural.download Intel lab) never calibrate it: they are shown
// beside a plan as measured references — stock / lab-baseline rows can be
// the nearest measured run, tuned rows show what a tuned stack reached.
const ENGINE_EVIDENCE = { goldCases: [], labCases: [] };
let goldValidationCache = null;
let labEvidenceCache = null;
let labValidationCache = null;

function setEngineEvidence(snapshot) {
    ENGINE_EVIDENCE.goldCases = Array.isArray(snapshot?.goldCases) ? snapshot.goldCases : [];
    ENGINE_EVIDENCE.labCases = Array.isArray(snapshot?.labCases) ? snapshot.labCases : [];
    goldValidationCache = null;
    labEvidenceCache = null;
    labValidationCache = null;
}

// Nominal storage bytes per weight for each quantization family. Real
// files carry block scales, mixed-precision tensors (k-quants keep
// attention/output at higher precision), and fp16 embeddings, so the
// engine multiplies these by getWeightStorageOverhead() — or, when the
// exact format is known, uses QUANT_FORMATS directly.
const DTYPE_SIZES = {
    'float32': 4,
    'bfloat16': 2,
    'float16': 2,
    'int8': 1,
    'fp8': 1,
    'q6': 0.75,   // Q6_K: 6.6 bits per weight in practice
    'q5': 0.625,  // Q5_K_M: ~5.7 bpw
    'q4': 0.5,    // Q4_K_M 4.9, Q4_0 4.6, IQ4_XS 4.4, NVFP4 4.5, AWQ/GPTQ ~4.5
    'q3': 0.42,   // Q3_K_M is ~4.0 bpw, IQ3_XXS 3.3; family default lands between
    'q2': 0.34    // Q2_K ~3.2 bpw, IQ2_M 2.8, UD-IQ2_XXS ~2.5
};


// Measured bits per weight of real checkpoints (whole file / total
// parameters, so scales, fp16 embeddings, and mixed tensors are
// included). Llama-3-8B-class numbers; large models sit a few percent
// lower. Matched against the quantization label in order.
const QUANT_FORMATS = [
    // Whole decoder widths, excluding the separate lookup table. The original
    // XeBit4 and the newer XeBit4.9 use different mixed-precision layouts.
    { pattern: /xebit3\.6m\b/i, family: 'q3', bitsPerWeight: 4.29, label: 'XeBit3.6m' },
    { pattern: /xebit3\b(?!\.\d)/i, family: 'q3', bitsPerWeight: 3.98, label: 'XeBit3' },
    { pattern: /xebit4\.3\b/i, family: 'q4', bitsPerWeight: 4.29, label: 'XeBit4.3' },
    { pattern: /xebit4\.9\b/i, family: 'q4', bitsPerWeight: 4.91, label: 'XeBit4.9' },
    { pattern: /xebit4\b(?!\.\d)/i, family: 'q4', bitsPerWeight: 4.92, label: 'XeBit4' },
    { pattern: /xebit6\.1\b/i, family: 'q6', bitsPerWeight: 6.11, label: 'XeBit6.1' },
    { pattern: /xebit8\.6\b/i, family: 'int8', bitsPerWeight: 8.56, label: 'XeBit8.6' },
    { pattern: /gsq[-_ ]rco.*iq2_s/i, family: 'q2', bitsPerWeight: 2.75, label: 'GSQ-RCO IQ2_S' },
    { pattern: /gsq[-_ ]rco.*q2_k_xl/i, family: 'q2', bitsPerWeight: 3, label: 'GSQ-RCO Q2_K_XL' },
    { pattern: /gsq[-_ ]rco.*q2_0/i, family: 'q2', bitsPerWeight: 2.4, label: 'GSQ-RCO Q2_0' },
    { pattern: /gsq[-_ ]rco.*iq2_xs/i, family: 'q2', bitsPerWeight: 2.5, label: 'GSQ-RCO IQ2_XS' },
    { pattern: /gsq[-_ ]rco.*iq3_xxs/i, family: 'q3', bitsPerWeight: 3.0, label: 'GSQ-RCO IQ3_XXS' },
    { pattern: /gsq[-_ ]rco.*iq3_s/i, family: 'q3', bitsPerWeight: 3.5, label: 'GSQ-RCO IQ3_S' },
    { pattern: /ud[-_ ]?iq1|iq1_[ms]|^iq1$/i, family: 'q2', bitsPerWeight: 1.9, label: 'IQ1' },
    { pattern: /ud[-_ ]?iq2_xxs|iq2_xxs/i, family: 'q2', bitsPerWeight: 2.2, label: 'IQ2_XXS' },
    { pattern: /iq2_xs/i, family: 'q2', bitsPerWeight: 2.4, label: 'IQ2_XS' },
    { pattern: /iq2_s|iq2_m/i, family: 'q2', bitsPerWeight: 2.8, label: 'IQ2_M' },
    { pattern: /ud[-_ ]?q2_k_xl/i, family: 'q2', bitsPerWeight: 3.0, label: 'UD-Q2_K_XL' },
    { pattern: /q2_k/i, family: 'q2', bitsPerWeight: 3.2, label: 'Q2_K' },
    { pattern: /iq3_xxs/i, family: 'q3', bitsPerWeight: 3.3, label: 'IQ3_XXS' },
    { pattern: /iq3_xs|iq3_s/i, family: 'q3', bitsPerWeight: 3.55, label: 'IQ3_S' },
    { pattern: /iq3_m/i, family: 'q3', bitsPerWeight: 3.8, label: 'IQ3_M' },
    { pattern: /q3_k_s/i, family: 'q3', bitsPerWeight: 3.65, label: 'Q3_K_S' },
    { pattern: /ud[-_ ]?q3_k_xl/i, family: 'q3', bitsPerWeight: 4.1, label: 'UD-Q3_K_XL' },
    { pattern: /q3_k_l/i, family: 'q3', bitsPerWeight: 4.3, label: 'Q3_K_L' },
    { pattern: /q3_k/i, family: 'q3', bitsPerWeight: 4.0, label: 'Q3_K_M' },
    { pattern: /ud[-_ ]?iq4_xs/i, family: 'q4', bitsPerWeight: 4.0, label: 'UD-IQ4_XS' },   // Unsloth dynamic mixes drop expert bits on big MoEs (GLM-5.2: 340 GB / 753B = 3.6)
    { pattern: /iq4_xs/i, family: 'q4', bitsPerWeight: 4.4, label: 'IQ4_XS' },
    { pattern: /iq4_nl/i, family: 'q4', bitsPerWeight: 4.7, label: 'IQ4_NL' },
    { pattern: /ud[-_ ]?q4_k_xl/i, family: 'q4', bitsPerWeight: 5.0, label: 'UD-Q4_K_XL' },
    { pattern: /q4_k_m/i, family: 'q4', bitsPerWeight: 4.9, label: 'Q4_K_M' },
    { pattern: /q4_k_s/i, family: 'q4', bitsPerWeight: 4.7, label: 'Q4_K_S' },
    { pattern: /q4_0|q4_1/i, family: 'q4', bitsPerWeight: 4.6, label: 'Q4_0' },
    { pattern: /mxfp4/i, family: 'q4', bitsPerWeight: 4.25, label: 'MXFP4' },
    { pattern: /nvfp4|fp4/i, family: 'q4', bitsPerWeight: 4.5, label: 'NVFP4' },
    { pattern: /awq|gptq|w4a16|int4|4[-_ ]?bit|autoround|exl2.*4\.|4\.\d+bpw/i, family: 'q4', bitsPerWeight: 4.3, label: 'INT4 (AWQ/GPTQ/AutoRound)' },
    { pattern: /ud[-_ ]?q5_k_xl/i, family: 'q5', bitsPerWeight: 5.9, label: 'UD-Q5_K_XL' },
    { pattern: /q5_k_m/i, family: 'q5', bitsPerWeight: 5.7, label: 'Q5_K_M' },
    { pattern: /q5_k_s|q5_0|q5_1/i, family: 'q5', bitsPerWeight: 5.5, label: 'Q5_K_S' },
    { pattern: /ud[-_ ]?q6_k_xl/i, family: 'q6', bitsPerWeight: 6.9, label: 'UD-Q6_K_XL' },
    { pattern: /q6_k/i, family: 'q6', bitsPerWeight: 6.6, label: 'Q6_K' },
    { pattern: /ud[-_ ]?q8_k_xl/i, family: 'int8', bitsPerWeight: 9.0, label: 'UD-Q8_K_XL' },
    { pattern: /q8_0|q8_k|int8|w8a8|w8a16|8[-_ ]?bit/i, family: 'int8', bitsPerWeight: 8.5, label: 'Q8_0 / INT8' },
    { pattern: /fp8|e4m3|e5m2/i, family: 'fp8', bitsPerWeight: 8.2, label: 'FP8' },
    { pattern: /bf16|bfloat16/i, family: 'bfloat16', bitsPerWeight: 16, label: 'BF16' },
    { pattern: /fp16|float16|f16/i, family: 'float16', bitsPerWeight: 16, label: 'FP16' },
    { pattern: /fp32|float32|f32/i, family: 'float32', bitsPerWeight: 32, label: 'FP32' }
];


function getQuantFormat(label, modelConfig = null) {
    const text = String(label || '').trim();
    if (!text) return null;
    // EXL2 and other mixed quantizers often report the effective width
    // directly. It includes packing, so don't add family overhead again.
    const width = text.match(/^(?:exl2[-_ ]*)?(\d+(?:\.\d+)?)\s*bpw$/i);
    if (width) {
        const bitsPerWeight = Number(width[1]);
        if (bitsPerWeight < 1 || bitsPerWeight > 8.5) return null;
        const family = bitsPerWeight >= 7 ? 'int8' : 'q' + Math.max(2, Math.floor(bitsPerWeight));
        return { label: text, family, bitsPerWeight };
    }
    // Keep distinct mixed checkpoints even when their generic family has one
    // label for several variants (e.g. IQ2_S and IQ2_M).
    const profiles = modelConfig?.quantProfiles || [];
    const name = text.toLowerCase();
    const exact = profiles.find(profile => profile.label.toLowerCase() === name ||
        (profile.inventoryHash ? profile.filenames.some(f => f.toLowerCase() === name) :
            name.replace(/(?:-mtp)?(?:-\d+-of-\d+)?\.gguf$/, '').endsWith('-' + profile.label.toLowerCase())));
    if (exact) return exact;
    const format = QUANT_FORMATS.find(format => format.pattern.test(text));
    // A family alias (e.g. another Q4 variant) is not a checkpoint identifier.
    return profiles.find(profile => !profile.inventoryHash && profile.label === format?.label) || format || null;
}

function getAvailableQuantFormats(modelConfig) {
    const profiles = modelConfig.quantProfiles || [];
    const formats = QUANT_FORMATS.filter(format =>
        !/^(GSQ-RCO|XeBit)/.test(format.label) && !profiles.some(profile => profile.label === format.label ||
            (profile.label === 'Q8_0' && format.label === 'Q8_0 / INT8')));
    return [...profiles, ...formats];
}

function isQuantSupportedForModel(format, modelConfig) {
    return !/^(GSQ-RCO|XeBit)/.test(format?.label || '') ||
        Boolean(modelConfig?.quantProfiles?.some(profile => profile.label === format.label));
}

function normalizeSpecMethod(method) {
    return /^dflash[-_ ]?2$/i.test(method) ? 'dflash' : method;
}

// PCIe bandwidth in GB/s per direction (theoretical max)
const PCIE_BANDWIDTH = {
    'pcie3': { x1: 1.0, x4: 4.0, x8: 8.0, x16: 16.0 },
    'pcie4': { x1: 2.0, x4: 8.0, x8: 16.0, x16: 32.0 },
    'pcie5': { x1: 4.0, x4: 16.0, x8: 32.0, x16: 64.0 }
};


// All interconnect types with bandwidth in GB/s
const INTERCONNECT_BANDWIDTH = {
    // PCIe Variants
    'pcie3_x1': 1, 'pcie3_x4': 4, 'pcie3_x8': 8, 'pcie3_x16': 16,
    'pcie4_x1': 2, 'pcie4_x4': 8, 'pcie4_x8': 16, 'pcie4_x16': 32,
    'pcie5_x1': 4, 'pcie5_x4': 16, 'pcie5_x8': 32, 'pcie5_x16': 64,
    'pcie6_x16': 128,
    // Thunderbolt
    'thunderbolt3': 5,       // TB3: 40 Gbps = ~5 GB/s usable
    'thunderbolt4': 5,       // TB4: 40 Gbps = ~5 GB/s usable
    'thunderbolt5': 10,      // TB5: 80 Gbps = ~10 GB/s usable
    'thunderbolt5_rdma': 40, // TB5 with RDMA enabled (~40 GB/s, used by EXO)
    // Oculink
    'oculink_x4': 8,         // Oculink PCIe 4.0 x4
    'oculink_x8': 16,        // Oculink PCIe 4.0 x8
    // USB4
    'usb4_40': 5,            // USB4 40 Gbps
    'usb4_80': 10,           // USB4 80 Gbps
    'usb4_120': 15,          // USB4 120 Gbps (asymmetric)
    // Ethernet / Network
    '1gbe': 0.125,           // 1 Gbps
    '10gbe': 1.25,           // 10 Gbps
    '25gbe': 3.125,          // 25 Gbps
    '40gbe': 5,              // 40 Gbps
    '100gbe': 12.5,          // 100 Gbps
    '200gbe': 25,            // 200 Gbps
    '400gbe': 50,            // 400 Gbps
    '800gbe': 100,           // 800 Gbps
    // InfiniBand
    'ib_fdr': 6.8,           // FDR 56 Gbps
    'ib_edr': 12.5,          // EDR 100 Gbps
    'ib_hdr': 25,            // HDR 200 Gbps
    'ib_ndr': 50,            // NDR 400 Gbps
    'ib_xdr': 100,           // XDR 800 Gbps
    // NVLink / Proprietary
    'nvlink3': 300,          // NVLink 3.0 (A100): 600 GB/s bidirectional
    'nvlink4': 450,          // NVLink 4.0 (H100): 900 GB/s bidirectional
    'nvlink5': 900,          // NVLink 5.0 (B200): 1.8 TB/s bidirectional
    'nvswitch': 450,         // Through NVSwitch
    'infinity_fabric': 100,  // AMD Infinity Fabric (approx)
    'ultrapath': 600,        // Intel Ultrapath Interconnect
    // Apple Specific
    'ultrafusion': 2500      // Apple UltraFusion (M1/M2/M3 Ultra)
};


// Common overflow bandwidth scenarios in GB/s
// Layers that spill to system RAM run on the CPU. Measured llama.cpp
// CPU decode reaches ~45-55% of DRAM peak for Q4/Q8 GEMVs, so the
// effective overflow rate is the DRAM figure times this factor.
const CPU_OFFLOAD_BANDWIDTH_EFFICIENCY = 0.5;


const OVERFLOW_BANDWIDTH = {
    'ddr5_7200': 115,      // Dual-channel DDR5-7200
    'ddr5_6400': 102,      // Dual-channel DDR5-6400
    'ddr5_5600': 90,       // Dual-channel DDR5-5600
    'ddr4_3200': 51,       // Dual-channel DDR4-3200
    'nvme_gen5': 14,       // PCIe 5.0 x4 NVMe
    'nvme_gen4': 7,        // PCIe 4.0 x4 NVMe
    'oculink': 8           // Oculink (PCIe 4.0 x4)
};


// Runtime profiles. Decode time per verified pass is modeled as
//   weight bytes / (peak bandwidth x bandwidthEfficiency)
// + KV bytes     / (peak bandwidth x kvReadEfficiency)
// + layers x perLayerOverheadUs + perTokenOverheadUs   (fixed, not proportional)
// + modeled collective/coordination latency.
// The fixed term is what makes a 3B-active MoE decode far slower than
// its byte count suggests and a 70B dense model closer to its roofline:
// kernel launches, routing, norms, sampling, and scheduler work cost
// the same microseconds whether the GEMV behind them is 1 MB or 1 GB.
// Efficiencies are calibrated against the gold-case corpus
// (npm run audit:gold) and the anchors in tests/integrity.test.mjs.
// Specialized engines are references, not calibrated framework profiles.
const RUNTIME_GUIDES = [
    { key: 'strata', label: 'Strata', url: 'https://github.com/Niko1221/Strata', description: 'Qwen Flash Next across VRAM, RAM and SSD. Published RTX 5070 + 64 GB RAM results: 53 tok/s IQ3_S, 94 tok/s Q2_0; different builds and quantization. NVIDIA/AMD; other backends experimental.', measured: [{ hardware: 'RTX 5070', hostMemoryGB: 64, quantization: 'GSQ-RCO IQ3_S', decodeTokS: 53, prefillTokS: 1620, build: '0.1.26' }, { hardware: 'RTX 5070', hostMemoryGB: 64, quantization: 'GSQ-RCO Q2_0', decodeTokS: 94, prefillTokS: 2650, build: '0.1.36' }] },
    { key: 'ktransformers', label: 'KTransformers', url: 'https://github.com/kvcache-ai/ktransformers', description: 'CPU/GPU MoE execution, including GLM 5.3 Flash. CPU instruction set, memory bandwidth and the exact model recipe determine the setup.' },
    { key: 'ik_llama', label: 'ik_llama.cpp', url: 'https://github.com/ikawrakow/ik_llama.cpp', description: 'Additional quant formats and optimized inference kernels. Check its supported architectures and quant-specific measurements.' },
    { key: 'tokenspeed', label: 'TokenSpeed', url: 'https://lightseek.org/tokenspeed/', description: 'Specialized serving kernels; Qwen publishes a Flash Next recipe. Check accelerator and checkpoint requirements before comparing rates.' }
];

const FRAMEWORK_PROFILES = {
    auto: {
        specDraftStepOverheadUs: 600,      // fixed cost per draft token (sampling, sync, launches) measured against paired spec/plain runs
        specBatchedDrafting: true,       // whether one draft pass serves every sequence in the batch
        label: 'AUTO',
        bandwidthEfficiency: 0.82,
        kvReadEfficiency: 0.88,
        perLayerOverheadUs: 42,
        perTokenOverheadUs: 250,
        prefillEfficiency: 0.66,
        prefillRampTokens: 1024,
        prefillRampFloor: 0.4,
        batchedComputeEfficiency: 0.48,
        batchRampSequences: 24,
        speculativeMultiplier: 1.45,
        batchingMultiplier: 1.18,
        pagedAttentionMultiplier: 1.07,
        flashAttentionMultiplier: 1.16
    },
    llama_cpp: {
        specDraftStepOverheadUs: 1500,      // fixed cost per draft token (sampling, sync, launches) measured against paired spec/plain runs
        specBatchedDrafting: false,       // whether one draft pass serves every sequence in the batch
        label: 'llama.cpp',
        bandwidthEfficiency: 0.78,
        backends: {
            // llama.cpp's Metal backend: weight streaming reaches ~65% of
            // peak and mul_mat_id (MoE) layers cost ~6x the CUDA launch
            // overhead (fit on community M1 Max-M5 Max rows).
            metal: { bandwidthEfficiency: 0.66, moeOverheadScale: 6 },
            // Intel SYCL: the MoE routing penalty does not grow with the
            // dispatch scale (fit on Arc Pro B70/B60 rows + lab baselines).
            sycl: { moeOverheadScale: 0.25, moePrefillScale: 0.5 }
        },
        kvReadEfficiency: 0.86,
        perLayerOverheadUs: 45,
        perTokenOverheadUs: 180,
        prefillEfficiency: 0.7,
        prefillRampTokens: 1536,
        prefillRampFloor: 0.4,
        batchedComputeEfficiency: 0.40,
        batchRampSequences: 32,
        speculativeMultiplier: 1.32,
        batchingMultiplier: 1.10,
        pagedAttentionMultiplier: 1.03,
        flashAttentionMultiplier: 1.08
    },
    mlx: {
        specVerifyReadsKvPerToken: true,   // no multi-query decode attention kernel: each drafted token re-reads the KV
        specDraftStepOverheadUs: 900,      // fixed cost per draft token (sampling, sync, launches) measured against paired spec/plain runs
        specBatchedDrafting: false,       // whether one draft pass serves every sequence in the batch
        label: 'MLX / MLX-LM',
        bandwidthEfficiency: 0.86,
        kvReadEfficiency: 0.82,
        perLayerOverheadUs: 110,
        perTokenOverheadUs: 500,
        prefillEfficiency: 0.4,
        prefillRampTokens: 1024,
        prefillRampFloor: 0.4,
        batchedComputeEfficiency: 0.34,
        batchRampSequences: 32,
        speculativeMultiplier: 1.22,
        batchingMultiplier: 1.08,
        pagedAttentionMultiplier: 1.00,
        flashAttentionMultiplier: 1.05
    },
    ollama: {
        specVerifyReadsKvPerToken: true,   // no multi-query decode attention kernel: each drafted token re-reads the KV
        specDraftStepOverheadUs: 1500,      // fixed cost per draft token (sampling, sync, launches) measured against paired spec/plain runs
        specBatchedDrafting: false,       // whether one draft pass serves every sequence in the batch
        label: 'Ollama',
        bandwidthEfficiency: 0.78,
        backends: {
            // llama.cpp's Metal backend: weight streaming reaches ~65% of
            // peak and mul_mat_id (MoE) layers cost ~6x the CUDA launch
            // overhead (fit on community M1 Max-M5 Max rows).
            metal: { bandwidthEfficiency: 0.66, moeOverheadScale: 6 },
            // Intel SYCL: the MoE routing penalty does not grow with the
            // dispatch scale (fit on Arc Pro B70/B60 rows + lab baselines).
            sycl: { moeOverheadScale: 0.25, moePrefillScale: 0.5 }
        },
        kvReadEfficiency: 0.86,
        perLayerOverheadUs: 52,
        perTokenOverheadUs: 450,
        prefillEfficiency: 0.62,
        prefillRampTokens: 1536,
        prefillRampFloor: 0.4,
        batchedComputeEfficiency: 0.36,
        batchRampSequences: 32,
        speculativeMultiplier: 1.18,
        batchingMultiplier: 1.05,
        pagedAttentionMultiplier: 1.00,
        flashAttentionMultiplier: 1.04
    },
    vllm: {
        specDraftStepOverheadUs: 250,      // fixed cost per draft token (sampling, sync, launches) measured against paired spec/plain runs
        specBatchedDrafting: true,       // whether one draft pass serves every sequence in the batch
        label: 'vLLM',
        bandwidthEfficiency: 0.84,
        backends: {
            // vLLM XPU on Intel Arc: MoE routing penalty fit on B70 rows; batched
            // GEMMs reach ~40% of the CUDA-class efficiency and the MTP draft
            // path costs ~3x its CUDA price. Two independent anchors: the
            // community Qwen3.8-27B GPTQ MTP ladder on one B70 (off 33.2, MTP1
            // 47.1, MTP2 52.2, MTP3/4 51.6 — gains plateau at x1.57) and the
            // lab's measured Qwen3.6-35B AutoRound aggregate sweep (one B70:
            // 823 tok/s at 32 users, 1039 at 64). At 0.40 the stock projection
            // lands on the sweep's graph-captured anchors (832/1056) instead of
            // overshooting a tuned measurement by 27% as 0.55 did; the tuned
            // stack's edge lives at small M (87.6 vs 65 stock at one user).
            sycl: { moeOverheadScale: 0.75, specDraftOverheadScale: 3, batchedComputeScale: 0.10 }
        },
        kvReadEfficiency: 0.90,
        perLayerOverheadUs: 45,
        perTokenOverheadUs: 600,
        prefillEfficiency: 0.58,
        prefillRampTokens: 512,
        prefillRampFloor: 0.4,
        batchedComputeEfficiency: 0.55,
        batchRampSequences: 16,
        speculativeMultiplier: 1.60,
        batchingMultiplier: 1.26,
        pagedAttentionMultiplier: 1.12,
        flashAttentionMultiplier: 1.18
    },
    sglang: {
        specDraftStepOverheadUs: 200,      // fixed cost per draft token (sampling, sync, launches) measured against paired spec/plain runs
        specBatchedDrafting: true,       // whether one draft pass serves every sequence in the batch
        label: 'SGLang',
        bandwidthEfficiency: 0.85,
        kvReadEfficiency: 0.90,
        perLayerOverheadUs: 24,
        perTokenOverheadUs: 450,
        prefillEfficiency: 0.6,
        prefillRampTokens: 512,
        prefillRampFloor: 0.4,
        batchedComputeEfficiency: 0.58,
        batchRampSequences: 16,
        speculativeMultiplier: 1.70,
        batchingMultiplier: 1.28,
        pagedAttentionMultiplier: 1.12,
        flashAttentionMultiplier: 1.20
    },
    tensorrt_llm: {
        specDraftStepOverheadUs: 150,      // fixed cost per draft token (sampling, sync, launches) measured against paired spec/plain runs
        specBatchedDrafting: true,       // whether one draft pass serves every sequence in the batch
        label: 'TensorRT-LLM',
        bandwidthEfficiency: 0.84,
        kvReadEfficiency: 0.90,
        perLayerOverheadUs: 18,
        perTokenOverheadUs: 350,
        prefillEfficiency: 0.6,
        prefillRampTokens: 512,
        prefillRampFloor: 0.4,
        batchedComputeEfficiency: 0.62,
        batchRampSequences: 16,
        speculativeMultiplier: 1.85,
        batchingMultiplier: 1.30,
        pagedAttentionMultiplier: 1.10,
        flashAttentionMultiplier: 1.16
    },
    exo: {
        specVerifyReadsKvPerToken: true,   // no multi-query decode attention kernel: each drafted token re-reads the KV
        specDraftStepOverheadUs: 2500,      // fixed cost per draft token (sampling, sync, launches) measured against paired spec/plain runs
        specBatchedDrafting: false,       // whether one draft pass serves every sequence in the batch
        label: 'EXO',
        bandwidthEfficiency: 0.80,
        kvReadEfficiency: 0.82,
        perLayerOverheadUs: 90,
        perTokenOverheadUs: 900,
        prefillEfficiency: 0.4,
        prefillRampTokens: 1024,
        prefillRampFloor: 0.4,
        batchedComputeEfficiency: 0.30,
        batchRampSequences: 32,
        speculativeMultiplier: 1.05,
        batchingMultiplier: 1.06,
        pagedAttentionMultiplier: 1.00,
        flashAttentionMultiplier: 1.02
    }
};


// Experimental Xe2 execution assumptions are separate from stock profiles so
// they cannot change other runtimes' latency floors or community calibration.
const XE_PROFILES = {
    arcane: { ...FRAMEWORK_PROFILES.auto, label:'Arcane', bandwidthEfficiency:.84,
        perLayerOverheadUs:18, perTokenOverheadUs:350, specDraftStepOverheadUs:150,
        batchedComputeEfficiency:.62, batchRampSequences:16, methods:['dflash','mtp'] },
    inkling_xe2: { ...FRAMEWORK_PROFILES.auto, label:'Inkling Xe2', bandwidthEfficiency:.82,
        perLayerOverheadUs:24, perTokenOverheadUs:450, specDraftStepOverheadUs:200,
        batchedComputeEfficiency:.48, batchRampSequences:24, methods:['dflash'] }
};

function xeRuntimeIssue(config, devices) {
    const runtime=config.runtimeFramework;
    if (!Object.hasOwn(XE_PROFILES,runtime)) return '';
    if (devices.some(d=>!plannerBackend(d).includes('sycl') || !/Arc (Pro )?B\d/i.test(d.template||d.name)))
        return 'Xe2 runtime estimates require Intel Arc B-series cards.';
    if (config.parallelismStrategy && !['auto','pipeline','tensor'].includes(config.parallelismStrategy))
        return 'Use automatic, pipeline or tensor placement for the Xe2 preview.';
    if (runtime==='inkling_xe2' && (config.modelPreset!=='inkling2_mini'||devices.length!==1))
        return 'Inkling Xe2 models Inkling 2 Mini on one card.';
    return '';
}

// Transfer draft yield, never speed, from other models. Give a model with
// many precision variants the same vote as one with a single run.
function draftWorkloadYield(config, method, tokens) {
    const byModel=new Map(), windows=new Map();
    if (!['math','code','prose'].includes(config.draftWorkload)) return null;
    for (const row of getLabEvidenceRows()) {
        if (row.mode!=='lossless' || row.qualityStatus==='unresolved' || row.presetKey===config.modelPreset ||
            row.runtimeKey!=='arcane' || row.speculation?.method!==method || row.speculation.tokens!==tokens) continue;
        const sample=row.samples?.find(s=>s.workload===config.draftWorkload);
        if (!(sample?.tokensPerStep>=1 && sample.tokensPerStep<=tokens+1)) continue;
        if (!byModel.has(row.presetKey)) byModel.set(row.presetKey,[]);
        byModel.get(row.presetKey).push(sample.tokensPerStep);
        if (sample.steps>0 && sample.proposed>0 && sample.proposed<=tokens*sample.steps) {
            if (!windows.has(row.presetKey)) windows.set(row.presetKey,[]);
            windows.get(row.presetKey).push(sample.proposed/sample.steps);
        }
    }
    return byModel.size ? {models:byModel.size,tokens:median(Array.from(byModel.values(),median)),
        proposed:median(Array.from(windows.values(),median))??tokens} : null;
}

// Per-layer launch/scheduling cost depends on how many small kernels a
// layer dispatches. Gated DeltaNet / KDA layers (conv + gate + recurrent
// scan + norms) and MoE routing (top-k, gather/scatter, grouped GEMMs)
// dispatch several times more kernels than a dense GQA block.
const LAYER_OVERHEAD_SCALES = {
    attention: {
        standard: 1.0,
        grouped_query: 1.0,
        multi_query: 1.0,
        mla: 1.25,
        sliding_window: 1.05,
        hybrid_linear: 2.0,
        hybrid_ssm: 1.35
    },
    moeExtra: 0.4,
    visionExtra: 0
};


// Speculative decoding methods as shipped in 2026 runtimes.
// kind: 'autoregressive' drafters run K sequential small passes
// (acceptance decays with position); 'block' drafters emit all K
// tokens in one parallel pass (DFlash/DSpark); 'lookup' drafters are
// free. Sizes are in units of ONE TARGET LAYER (dense-equivalent
// active params / layers), which is how these heads are built.
// Acceptance defaults come from published per-position measurements
// (Qwen 3.8 27B MTP: 1.88/2.56/3.11/3.56/3.90 tokens per step at
// K=1..5; DFlash2 4.8, DSpark 3.4-4.5, EAGLE-3 ~3 accepted on code).
const SPECULATION_METHODS = {
    mtp: {
        label: 'Native MTP head',
        kind: 'autoregressive',
        draftLayersOfTarget: 1,          // one NextN layer inside the checkpoint (MoE layer for MoE models)
        draftUsesTotalLayerWidth: true,  // DeepSeek/Qwen MTP layers carry the experts too
        reusesTargetHead: true,          // the target LM head is re-run per draft token
        kvLayers: 1,
        defaultTokens: 3,
        acceptance: 0.86,
        decay: 0.93,
        bufferGB: 0.4,
        bufferGBPerToken: 0.15,
        requiresModelField: 'useMTP',
        runtimes: { llama_cpp: '--spec-type draft-mtp (weights live in the MTP GGUF)', vllm: "--speculative-config method=mtp", sglang: 'NEXTN (--speculative-algorithm EAGLE, steps 1)', tensorrt_llm: 'MTP decoding config', ollama: 'automatic on the Apple MLX runner' }
    },
    eagle3: {
        label: 'EAGLE-3 head',
        kind: 'autoregressive',
        draftLayersOfTarget: 1,
        ownHead: true,                   // own embedding + LM head in memory
        headVocabFraction: 0.25,         // drafts project over a reduced vocabulary (FR-Spec style)
        kvLayers: 1,
        defaultTokens: 4,
        acceptance: 0.80,
        decay: 0.90,
        bufferGB: 0.3,
        bufferGBPerToken: 0.05,
        runtimes: { llama_cpp: '--spec-type draft-eagle3 -md <EAGLE-3 head>', vllm: "--speculative-config method=eagle3", sglang: '--speculative-algorithm EAGLE3', tensorrt_llm: 'Eagle3 decoding config' }
    },
    dflash: {
        label: 'DFlash / DFlash2 block draft',
        kind: 'block',
        draftLayersOfTarget: 5,          // five target-width layers, no own embed/head (Qwen 3.8 27B: ~2B)
        kvLayers: 5,
        kvWindow: 2048,                  // draft KV is a bounded window
        defaultTokens: 7,
        acceptance: 0.78,                // ~3.9 tokens/step on mixed chat; published code/math runs reach 4.8
        decay: 1.0,
        bufferGB: 0.3,
        bufferGBPerToken: 0.02,
        runtimes: { llama_cpp: '--spec-type draft-dflash -md <DFlash draft GGUF>', vllm: "--speculative-config method=dflash", sglang: '--speculative-algorithm DFLASH', tensorrt_llm: 'DFlash decoding config', ollama: 'Apple MLX runner (DFlash v1)' }
    },
    dspark: {
        label: 'DSpark block draft',
        kind: 'block',
        draftLayersOfTarget: 3.2,        // RadixArk Qwen 3.8 27B DSpark is 1.36B
        kvLayers: 5,
        kvWindow: 2048,
        defaultTokens: 7,
        acceptance: 0.78,
        decay: 1.0,
        bufferGB: 0.3,
        bufferGBPerToken: 0.02,
        runtimes: { llama_cpp: '--spec-type draft-dspark -md <DSpark draft GGUF>', vllm: "--speculative-config method=dspark", sglang: '--speculative-algorithm DSPARK' }
    },
    draft_model: {
        label: 'Separate draft model',
        kind: 'autoregressive-model',
        defaultDraftRatio: 0.05,         // draft params as a share of the target
        defaultTokens: 3,
        acceptance: 0.72,
        decay: 0.92,
        bufferGB: 0.2,
        bufferGBPerToken: 0.02,
        runtimes: { llama_cpp: '-md <draft GGUF> (--spec-type draft-simple)', vllm: "--speculative-config method=draft_model model=<draft>", sglang: '--speculative-algorithm STANDALONE', tensorrt_llm: 'DraftTarget decoding config', mlx: 'mlx_lm --draft-model', ollama: 'LM Studio / llama-server draft picker' }
    },
    ngram: {
        label: 'N-gram / prompt lookup',
        kind: 'lookup',
        defaultTokens: 4,
        acceptance: 0.35,
        decay: 1.0,
        lookupSeconds: 0.00015,
        runtimes: { llama_cpp: '--spec-type ngram-mod (or ngram-simple)', vllm: "--speculative-config method=ngram", sglang: '--speculative-algorithm NGRAM', tensorrt_llm: 'NGram decoding config' }
    },
    suffix: {
        label: 'Suffix decoding',
        kind: 'lookup',
        defaultTokens: 4,
        acceptance: 0.45,
        decay: 1.0,
        lookupSeconds: 0.0002,
        runtimes: { vllm: "--speculative-config method=suffix", tensorrt_llm: 'SA (suffix automaton) decoding config' }
    }
};

const DEFAULT_VOCAB_SIZE = 150000;

const SPEC_VERIFY_COMPUTE_EFFICIENCY = 0.6;


const PROFILE_MULTIPLIER_KEYS = [
    'kvCacheMultiplier',
    'attentionMemoryMultiplier',
    'activationMultiplier',
    'prefillAttentionMultiplier',
    'decodeAttentionMultiplier',
    'feedForwardMultiplier',
    'decodeWeightAccessMultiplier',
    'networkTrafficMultiplier'
];


const LEGACY_ARCHITECTURE_ALIASES = {
    dense_transformer: 'transformer',
    moe_transformer: 'transformer'
};


const ARCHITECTURE_PROFILES = {
    transformer: {
        label: 'Transformer',
        kvCacheMultiplier: 1,
        attentionMemoryMultiplier: 1,
        activationMultiplier: 1,
        prefillAttentionMultiplier: 1,
        decodeAttentionMultiplier: 1,
        feedForwardMultiplier: 1,
        decodeWeightAccessMultiplier: 1,
        networkTrafficMultiplier: 1
    },
    dense_transformer: {
        label: 'Dense Transformer',
        kvCacheMultiplier: 1,
        attentionMemoryMultiplier: 1,
        activationMultiplier: 1,
        prefillAttentionMultiplier: 1,
        decodeAttentionMultiplier: 1,
        feedForwardMultiplier: 1,
        decodeWeightAccessMultiplier: 1,
        networkTrafficMultiplier: 1
    },
    moe_transformer: {
        label: 'MoE Transformer',
        kvCacheMultiplier: 1,
        attentionMemoryMultiplier: 1,
        activationMultiplier: 1,
        prefillAttentionMultiplier: 1,
        decodeAttentionMultiplier: 1,
        feedForwardMultiplier: 1,
        decodeWeightAccessMultiplier: 1,
        networkTrafficMultiplier: 1
    },
    hybrid_ssm_transformer: {
        label: 'Hybrid SSM + Transformer',
        kvCacheMultiplier: 0.40,
        attentionMemoryMultiplier: 0.55,
        activationMultiplier: 0.85,
        prefillAttentionMultiplier: 0.75,
        decodeAttentionMultiplier: 0.45,
        feedForwardMultiplier: 0.82,
        decodeWeightAccessMultiplier: 0.78,
        networkTrafficMultiplier: 0.80
    },
    state_space: {
        label: 'State Space / Mamba-like',
        kvCacheMultiplier: 0.05,
        attentionMemoryMultiplier: 0.12,
        activationMultiplier: 0.72,
        prefillAttentionMultiplier: 0.18,
        decodeAttentionMultiplier: 0.08,
        feedForwardMultiplier: 0.78,
        decodeWeightAccessMultiplier: 0.68,
        networkTrafficMultiplier: 0.75
    },
    encoder_decoder: {
        label: 'Encoder-Decoder',
        kvCacheMultiplier: 1.15,
        attentionMemoryMultiplier: 1.15,
        activationMultiplier: 1.10,
        prefillAttentionMultiplier: 1.18,
        decodeAttentionMultiplier: 1.15,
        feedForwardMultiplier: 1.0,
        decodeWeightAccessMultiplier: 1.08,
        networkTrafficMultiplier: 1.10
    },
    multimodal_transformer: {
        label: 'Multimodal Transformer',
        kvCacheMultiplier: 1,
        attentionMemoryMultiplier: 1.08,
        activationMultiplier: 1.10,
        prefillAttentionMultiplier: 1.08,
        decodeAttentionMultiplier: 1.0,
        feedForwardMultiplier: 1.0,
        decodeWeightAccessMultiplier: 1.03,
        networkTrafficMultiplier: 1.05
    },
    diffusion_transformer: {
        label: 'Diffusion / DiT',
        kvCacheMultiplier: 0,
        attentionMemoryMultiplier: 0.25,
        activationMultiplier: 1.35,
        prefillAttentionMultiplier: 0.5,
        decodeAttentionMultiplier: 0.5,
        feedForwardMultiplier: 1.2,
        decodeWeightAccessMultiplier: 1,
        networkTrafficMultiplier: 1
    },
    audio_transformer: {
        label: 'Audio / Speech Transformer',
        kvCacheMultiplier: 0.8,
        attentionMemoryMultiplier: 0.75,
        activationMultiplier: 0.9,
        prefillAttentionMultiplier: 0.85,
        decodeAttentionMultiplier: 0.8,
        feedForwardMultiplier: 0.9,
        decodeWeightAccessMultiplier: 0.92,
        networkTrafficMultiplier: 0.90
    }
};


const ATTENTION_MECHANISM_PROFILES = {
    standard: {
        label: 'Standard Attention',
        kvCacheMultiplier: 1,
        attentionMemoryMultiplier: 1,
        activationMultiplier: 1,
        prefillAttentionMultiplier: 1,
        decodeAttentionMultiplier: 1,
        feedForwardMultiplier: 1,
        decodeWeightAccessMultiplier: 1,
        networkTrafficMultiplier: 1
    },
    grouped_query: {
        label: 'Grouped-Query Attention',
        // KV shrinkage comes from the explicit numKVHeads in the KV
        // formula; a multiplier here would double-count it.
        kvCacheMultiplier: 1,
        attentionMemoryMultiplier: 0.94,
        activationMultiplier: 0.98,
        prefillAttentionMultiplier: 0.98,
        decodeAttentionMultiplier: 0.92,
        feedForwardMultiplier: 1,
        decodeWeightAccessMultiplier: 1,
        networkTrafficMultiplier: 0.94
    },
    multi_query: {
        label: 'Multi-Query Attention',
        // Single-KV-head shrinkage is carried by numKVHeads = 1 in the
        // KV formula; a multiplier here would double-count it.
        kvCacheMultiplier: 1,
        attentionMemoryMultiplier: 0.88,
        activationMultiplier: 0.96,
        prefillAttentionMultiplier: 0.94,
        decodeAttentionMultiplier: 0.86,
        feedForwardMultiplier: 1,
        decodeWeightAccessMultiplier: 1,
        networkTrafficMultiplier: 0.90
    },
    mla: {
        label: 'MLA',
        kvCacheMultiplier: 0.18,
        attentionMemoryMultiplier: 0.46,
        activationMultiplier: 0.92,
        prefillAttentionMultiplier: 0.84,
        decodeAttentionMultiplier: 0.70,
        feedForwardMultiplier: 1,
        decodeWeightAccessMultiplier: 0.96,
        networkTrafficMultiplier: 0.80
    },
    hybrid_linear: {
        label: 'Hybrid Linear Attention',
        kvCacheMultiplier: 0.30,
        attentionMemoryMultiplier: 0.42,
        activationMultiplier: 0.86,
        prefillAttentionMultiplier: 0.62,
        decodeAttentionMultiplier: 0.34,
        feedForwardMultiplier: 1,
        decodeWeightAccessMultiplier: 0.82,
        networkTrafficMultiplier: 0.76
    },
    sliding_window: {
        label: 'Sliding Window Attention',
        // KV shrinkage is computed dynamically from the window size
        // and layer mix (getAttentionLayerMix); a static multiplier
        // cannot represent a saving that grows with context length.
        kvCacheMultiplier: 1,
        attentionMemoryMultiplier: 0.58,
        activationMultiplier: 0.94,
        prefillAttentionMultiplier: 0.70,
        decodeAttentionMultiplier: 0.78,
        feedForwardMultiplier: 1,
        decodeWeightAccessMultiplier: 1,
        networkTrafficMultiplier: 0.88
    },
    hybrid_ssm: {
        label: 'Hybrid SSM Attention',
        kvCacheMultiplier: 0.36,
        attentionMemoryMultiplier: 0.52,
        activationMultiplier: 0.86,
        prefillAttentionMultiplier: 0.74,
        decodeAttentionMultiplier: 0.44,
        feedForwardMultiplier: 0.84,
        decodeWeightAccessMultiplier: 0.78,
        networkTrafficMultiplier: 0.80
    }
};


// Model types for different workloads
const MODEL_TYPES = {
    'llm': {
        name: 'Large Language Model',
        metric: 'tokens/second',
        bottleneck: 'memory_bandwidth'
    },
    'image_gen': {
        name: 'Image Generation',
        metric: 'images/second',
        bottleneck: 'compute'
    }
};


// Text shards and their companion n-gram files, decimal GB. Keep the
// lookup file out of the estimate of bytes streamed per generated token.
const QWEN4_QUANT_PROFILES = [
    // Original XeBit4 with the BF16 PLE used by the Arcane v1.6 sweep.
    ['XeBit4', 'q4', 21.56, 40.96],
    ['XeBit3', 'q3', 17.44, 20.80],
    ['XeBit3.6m', 'q3', 18.78, 20.80],
    ['XeBit4.3', 'q4', 18.79, 20.80],
    ['XeBit4.9', 'q4', 21.47, 20.80],
    ['XeBit6.1', 'q6', 26.74, 20.80],
    ['XeBit8.6', 'int8', 37.47, 20.80],
    ['GSQ-RCO IQ2_S', 'q2', 13.39, 40.96, 2.75],
    ['GSQ-RCO Q2_K_XL', 'q2', 14.46, 40.96, 3.00],
    ['GSQ-RCO IQ3_XXS', 'q3', 15.54, 40.96, 3.25],
    ['GSQ-RCO IQ3_S', 'q3', 16.61, 40.96, 3.50],
    ['UD-IQ1_S', 'q2', 9.75, 11.52],
    ['UD-IQ1_M', 'q2', 10.83, 11.52],
    ['UD-IQ2_XXS', 'q2', 11.88, 11.52],
    ['UD-IQ2_XS', 'q2', 12.95, 11.52],
    ['UD-IQ2_S', 'q2', 14.02, 11.52],
    ['UD-IQ2_M', 'q2', 15.09, 11.52],
    ['UD-Q2_K_XL', 'q2', 16.16, 11.52],
    ['UD-IQ3_XXS', 'q3', 17.21, 11.52],
    ['UD-IQ3_S', 'q3', 18.29, 11.52],
    ['UD-Q3_K_XL', 'q3', 19.36, 11.52],
    ['UD-IQ4_XS', 'q4', 20.52, 11.52],
    ['UD-IQ4_NL', 'q4', 21.58, 11.52],
    ['UD-Q4_K_S', 'q4', 22.66, 11.52],
    ['UD-Q4_K_M', 'q4', 23.66, 11.52],
    ['UD-Q4_K_XL', 'q4', 24.72, 11.52],
    ['UD-Q5_K_S', 'q5', 25.90, 15.36],
    ['UD-Q5_K_M', 'q5', 27.02, 15.36],
    ['UD-Q5_K_XL', 'q5', 27.84, 15.36],
    ['UD-Q6_K', 'q6', 29.19, 21.76],
    ['UD-Q6_K_XL', 'q6', 30.45, 21.76],
    ['Q8_0', 'int8', 38.23, 21.76],
    ['UD-Q8_K_XL', 'int8', 40.53, 21.76]
].map(([label, family, coreGB, lookupGB, bits]) => {
    const xe = label.startsWith('XeBit');
    const sourceUrl = xe ? 'https://huggingface.co/SergiioB/Qwen4-35B-A3B-' + label
        : label.startsWith('GSQ') ? 'https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF'
        : 'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/' + label;
    // Unsloth's two BF16 text shards exclude the lookup and vision files.
    const coreParamsB = (36113704416 + 35736365888) / 2e9;
    const bitsPerWeight = bits || (xe ? getQuantFormat(label).bitsPerWeight : Math.round(coreGB * 8 / coreParamsB * 100) / 100);
    return { label, family, bitsPerWeight, coreGB, lookupGB, sourceUrl };
});

const MODEL_PRESETS = {
  'qwen4_35b_a3b': {
    label: 'Qwen4-35B-A3B', hfId: 'Qwen/Qwen4-35B-A3B',
    architectureType: 'multimodal_transformer',
    totalParamsB: 56.823261843, activeParamsB: 3, lookupParamsB: 20.480458752,
    ple: { rows: 160003584, width: 128, reads: 16 },
    lookupLabel: 'N-gram embeddings', lookupPlacement: 'ram', lookupMinBits: 4.5,
    vocabSize: 248320, hiddenSize: 2048, numLayers: 40,
    numHeads: 16, numKVHeads: 2, headDim: 256, intermediateSize: 512, moeIntermediateSize: 512,
    isMoE: true, numExperts: 256, activeExperts: 8, routingType: 'moe',
    attentionMechanism: 'hybrid_linear', fullAttentionLayers: 10,
    sparseAttention: { budget: 2048, groupSize: 4, heads: 4, headDim: 128 },
    useMTP: true, mtpModules: 1, hasVision: true, contextLength: 1048576,
    // https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2
    dflashDraft: { hfId: 'RadixArk/Qwen4-35B-A3B-Dflash2', paramsB: 0.395158784, bytesPerParam: 2,
        numLayers: 5, headDim: 128, numKVHeads: 2, slidingWindow: 2048, targetLayers: 5 },
    specStatus: 'verified', specSourceUrl: 'https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json',
    specNote: '35B core, 3B active per token. The full checkpoint includes n-gram embeddings, MTP and vision. Each group of four layers runs three Gated DeltaNet layers and one sparse attention layer.',
    performanceNote: 'Assumes sparse attention kernels. The index selects up to 2,048 tokens per query while the full KV cache stays resident.',
    quantProfiles: QWEN4_QUANT_PROFILES
  },
  'qwen3.8_flash_next': {
    label: 'Qwen 3.8 Flash Next 125B A6B + 51B lookup',
    hfId: 'Qwen/Qwen3.8-Flash-Next',
    totalParamsB: 180, activeParamsB: 6, lookupParamsB: 51.2,
    ple: { rows: 320001536, width: 160, reads: 16 },
    lookupMinBits: 4.5, lookupLabel: 'N-gram embeddings',
    vocabSize: 248320, hiddenSize: 2560, numLayers: 48,
    numHeads: 24, numKVHeads: 2, headDim: 256,
    intermediateSize: 640, moeIntermediateSize: 640,
    isMoE: true, numExperts: 512, activeExperts: 10, routingType: 'moe',
    attentionMechanism: 'hybrid_linear', fullAttentionLayers: 12,
    useMTP: true, mtpModules: 1, hasVision: true, contextLength: 262144,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json',
    specNote: '125B core + 51B lookup tables + 4B MTP. The lookup tables can live in host RAM with a compatible runtime; this is separate from CPU expert offload. 48 layers, 12 QSA layers, 512 experts / top 10. Native context 262K.',
    performanceNote: 'QSA sparse selection is approximated with full attention on 12 layers. Long-context speed is conservative; compare a measured run at your intended depth.',
    quantProfiles: [
      { id: 'gsq_q2_0', label: 'GSQ-RCO Q2_0', family: 'q2', bitsPerWeight: 2.40, coreGB: 37.6, lookupGB: 28.8 },
      { id: 'gsq_iq2_xs', label: 'GSQ-RCO IQ2_XS', family: 'q2', bitsPerWeight: 2.50, coreGB: 39.2, lookupGB: 28.8 },
      { id: 'gsq_iq3_xxs', label: 'GSQ-RCO IQ3_XXS', family: 'q3', bitsPerWeight: 3.00, coreGB: 47.0, lookupGB: 28.8 },
      { id: 'gsq_iq3_s', label: 'GSQ-RCO IQ3_S', family: 'q3', bitsPerWeight: 3.50, coreGB: 54.8, lookupGB: 28.8 }
    ],
    quantSourceUrl: 'https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF'
  },
  'glm5.3_flash': {
    label: 'GLM 5.3 Flash 320B A18B', hfId: 'zai-org/GLM-5.3-Flash',
    totalParamsB: 321.323, activeParamsB: 18,
    vocabSize: 154880, hiddenSize: 4096, numLayers: 45,
    numHeads: 64, numKVHeads: 64, headDim: 256,
    intermediateSize: 12288, moeIntermediateSize: 2048,
    isMoE: true, numExperts: 288, activeExperts: 8, routingType: 'moe',
    attentionMechanism: 'mla', fullAttentionLayers: 11,
    kvLoraRank: 512, qLoraRank: 1536, qkRopeHeadDim: 0, qkNopeHeadDim: 256, vHeadDim: 256,
    useMTP: true, mtpModules: 1, hasVision: true, contextLength: 1048576,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json',
    specNote: '45 layers: 34 KDA + 11 MLA; 288 routed experts / top 8, three initial dense layers. MLA stores 512 latent channels without a RoPE key. FP8 checkpoint includes higher-precision tensors.',
    performanceNote: 'Sparse index selection and KDA recurrent state are approximated. Use matched runtime measurements when planning long-context capacity.'
  },
  'deepseek_v4.1_flash': {
    label: 'DeepSeek V4.1 Flash 552B + 196B Engram', hfId: 'deepseek-ai/DeepSeek-V4.1-Flash',
    totalParamsB: 763.205, activeParamsB: 16, prefillActiveParamsB: 8,
    lookupParamsB: 196.614, lookupLabel: 'Engram lookup tables', lookupMinBits: 8,
    aliases: ['deepseek-ai/DeepSeek-V4.1-Flash-1017'],
    ple: { rows: 768022850, width: 256, reads: 48 },
    // Unsloth 1017. Shards 1-5 hold the core, shard 6 is Q5_K Engram.
    quantSourceUrl: 'https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF',
    quantProfiles: [{ label: 'UD-IQ2_XXS', family: 'q2', bitsPerWeight: 2.40, coreGB: 165.303443003,
        lookupGB: 135.172021792, packed: [156881387520, 7169949696, 542976000],
        // DSpark Q8_0 GGUF has three sparse layers with 3 of 128 experts.
        dspark: { numLayers: 3, headDim: 512, numKVHeads: 1, paramsB: 14.225,
            bytesPerParam: 7.97691424 / 14.225, activeGB: 0.75746848 + 7.21944576 * 3 / 128 } }],
    vocabSize: 129280, hiddenSize: 5120, numLayers: 40,
    numHeads: 64, numKVHeads: 1, headDim: 512,
    intermediateSize: 2304, moeIntermediateSize: 2304,
    isMoE: true, numExperts: 384, activeExperts: 6, routingType: 'moe',
    attentionMechanism: 'multi_query',
    useMTP: true, mtpModules: 3, hasVision: true, contextLength: 1048576,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json',
    specNote: '552B backbone + 196B Engram; complete checkpoint about 763B including auxiliary tensors. Causal encoder-decoder: 40 layers, 8B active in prefill / 16B in decode, 384 experts / top 6. Engram uses sparse lookup, not a full table read per token.',
    performanceNote: 'CED shared/compressed KV and sparse attention are approximated with full-context MQA. Memory and long-context speed are conservative estimates; use a runtime-specific measurement before sizing a deployment.'
  },
  'llama3_8b': {
    totalParamsB: 8,
    vocabSize: 128256,
    hiddenSize: 4096,
    numLayers: 32,
    numHeads: 32,
    numKVHeads: 8,
    intermediateSize: 14336
  },
  'llama3_70b': {
    totalParamsB: 70,
    vocabSize: 128256,
    hiddenSize: 8192,
    numLayers: 80,
    numHeads: 64,
    numKVHeads: 8,
    intermediateSize: 28672
  },
  'llama4_scout': {
    totalParamsB: 109,
    vocabSize: 202048,
    hiddenSize: 5120,
    numLayers: 48,
    numHeads: 40,
    numKVHeads: 8,
    isMoE: true,
    numExperts: 16,
    activeExperts: 1,
    activeParamsB: 17,
    contextLength: 10000000,
    hasVision: true
  },
  'llama4_maverick': {
    totalParamsB: 400,
    vocabSize: 202048,
    hiddenSize: 5120,
    numLayers: 48,
    numHeads: 40,
    numKVHeads: 8,
    isMoE: true,
    numExperts: 128,
    activeExperts: 1,
    activeParamsB: 17,
    contextLength: 1000000,
    hasVision: true
  },
  'muse_glimmer_30b': {
    label: 'Muse Glimmer 30B (Meta)',
    hfId: 'meta-models/Muse-Glimmer-30B',
    totalParamsB: 29.8,
    vocabSize: 202048,
    hiddenSize: 6656,
    numLayers: 52,
    numHeads: 32,
    numKVHeads: 2,
    headDim: 128,
    intermediateSize: 19968,
    routingType: 'dense',
    attentionMechanism: 'sliding_window',
    slidingWindow: 2048,
    fullAttentionLayers: 13,
    contextLength: 131072,
    hasVision: true,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/meta-models/Muse-Glimmer-30B/blob/main/config.json',
    specNote: 'Meta config (Aug 2026): 52 dense layers, 32 query / 2 KV heads at head_dim 128, three 2048-token sliding-window layers per full-attention layer (13 full, NoPE), 19968 FFN, vision encoder, 202K vocabulary. Apache-2.0; a 2.56B Muse Glimmer assistant draft model ships alongside for speculative decoding.'
  },
  'muse_glimmer_assistant_2.6b': {
    label: 'Muse Glimmer Assistant 2.6B (draft)',
    hfId: 'meta-models/Muse-Glimmer-30B-assistant',
    totalParamsB: 2.56,
    vocabSize: 202048,
    hiddenSize: 2048,
    numLayers: 28,
    numHeads: 16,
    numKVHeads: 2,
    headDim: 128,
    intermediateSize: 8192,
    routingType: 'dense',
    attentionMechanism: 'grouped_query',
    contextLength: 131072,
    specStatus: 'preview',
    specSourceUrl: 'https://huggingface.co/meta-models/Muse-Glimmer-30B-assistant',
    specNote: 'Meta ships this 2.56B model as the speculative-decoding assistant for Muse Glimmer 30B. The parameter count is from the model card; layer dimensions are planning proxies until the config is verified.'
  },
  'mistral_7b': {
    totalParamsB: 7,
    vocabSize: 32000,
    hiddenSize: 4096,
    numLayers: 32,
    numHeads: 32,
    numKVHeads: 8,
    intermediateSize: 14336
  },
  'mistral_small_3.1_24b': {
    totalParamsB: 24,
    vocabSize: 131072,
    hiddenSize: 5120,
    numLayers: 40,
    numHeads: 32,
    numKVHeads: 8,
    intermediateSize: 32768,
    maxPositionEmbeddings: 131072,
    hasVision: true,
    visionHiddenSize: 1024,
    visionNumLayers: 24,
    visionNumHeads: 16
  },
  'deepseek_v3_671b': {
    totalParamsB: 671,
    vocabSize: 129280,
    hiddenSize: 7168,
    numLayers: 61,
    numHeads: 128,
    numKVHeads: 128,
    isMoE: true,
    numExperts: 256,
    activeExperts: 8,
    activeParamsB: 37,
    routingType: 'moe',
    attentionMechanism: 'mla'
  },
  'phi3_14b': {
    label: 'Phi-3 Medium 14B (4K)',
    hfId: 'microsoft/Phi-3-medium-4k-instruct',
    totalParamsB: 13.96023808,
    vocabSize: 32064,
    hiddenSize: 5120,
    numLayers: 40,
    numHeads: 40,
    numKVHeads: 10,
    headDim: 128,
    intermediateSize: 17920,
    contextLength: 4096,
    attentionMechanism: 'sliding_window',
    slidingWindow: 2047,
    fullAttentionLayers: 0,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/microsoft/Phi-3-medium-4k-instruct/raw/main/config.json',
    specNote: 'Microsoft config and safetensors parameter count verified 2026-09-05. Medium uses 40 layers, 40 query and 10 KV heads, head_dim 128. Window and context follow this checkpoint.'
  },
  'phi3_3.8b': {
    label: 'Phi-3 Mini 3.8B (4K)',
    hfId: 'microsoft/Phi-3-mini-4k-instruct',
    totalParamsB: 3.821079552,
    vocabSize: 32064,
    hiddenSize: 3072,
    numLayers: 32,
    numHeads: 32,
    numKVHeads: 32,
    headDim: 96,
    intermediateSize: 8192,
    contextLength: 4096,
    attentionMechanism: 'sliding_window',
    slidingWindow: 2047,
    fullAttentionLayers: 0,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/microsoft/Phi-3-mini-4k-instruct/raw/main/config.json',
    specNote: 'Microsoft config and safetensors parameter count verified 2026-09-05. Mini uses 32 query and 32 KV heads (MHA), head_dim 96. Window and context follow this checkpoint.'
  },
  'mixtral_8x7b': {
    totalParamsB: 46.7,
    hiddenSize: 4096,
    numLayers: 32,
    numHeads: 32,
    numKVHeads: 8,
    isMoE: true,
    numExperts: 8,
    activeExperts: 2,
    activeParamsB: 12.9,
    contextLength: 32768
  },
  'mixtral_8x22b': {
    totalParamsB: 141,
    hiddenSize: 6144,
    numLayers: 56,
    numHeads: 48,
    numKVHeads: 8,
    isMoE: true,
    numExperts: 8,
    activeExperts: 2,
    activeParamsB: 39,
    contextLength: 65536
  },
  'gemma_7b': {
    totalParamsB: 8.537680896,
    vocabSize: 256000,
    hiddenSize: 3072,
    numLayers: 28,
    numHeads: 16,
    numKVHeads: 16,
    headDim: 256,
    intermediateSize: 24576,
    contextLength: 8192,
    attentionMechanism: 'standard',
    hfId: 'google/gemma-7b',
    specStatus: 'verified',
    specSourceUrl: 'https://github.com/google/gemma_pytorch/blob/main/gemma/config.py',
    specNote: 'Google reference config and Hugging Face safetensors count verified 2026-09-05: 28 layers, 16 query and 16 KV heads (MHA), explicit head_dim 256, 24576 FFN, 8192 context.'
  },
  'gemma_2b': {
    totalParamsB: 2.5,
    hiddenSize: 2048,
    numLayers: 18,
    numHeads: 8,
    numKVHeads: 1,
    intermediateSize: 16384
  },
  'gemma3_27b': {
    totalParamsB: 27,
    vocabSize: 262208,
    hiddenSize: 5376,
    numLayers: 62,
    numHeads: 32,
    numKVHeads: 16,
    headDim: 128,
    intermediateSize: 21504,
    contextLength: 128000,
    slidingWindow: 1024,
    fullAttentionLayers: 10,
    attentionMechanism: 'sliding_window',
    hasVision: true,
    visionHiddenSize: 1152,
    visionNumLayers: 27,
    visionNumHeads: 16,
    imageSize: 896,
    ropeScalingFactor: 8.0
  },
  'gemma4_31b': {
    label: 'Gemma 4 31B',
    hfId: 'google/gemma-4-31B-it',
    totalParamsB: 33,
    vocabSize: 262144,
    hiddenSize: 5376,
    numLayers: 60,
    fullAttentionLayers: 10,
    numHeads: 32,
    numKVHeads: 16,
    headDim: 256,
    intermediateSize: 21504,
    routingType: 'dense',
    attentionMechanism: 'sliding_window',
    slidingWindow: 1024,
    contextLength: 262144,
    hasVision: true,
    useMTP: true,
    mtpModules: 1,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/google/gemma-4-31B-it/blob/main/config.json',
    specNote: 'Google config: 60 layers, 32 attention heads, 16 KV heads, 10 full-attention layers, and 262K context.'
  },
  'gemma4_12b': {
    label: 'Gemma 4 12B',
    hfId: 'google/gemma-4-12B-it',
    totalParamsB: 12,
    vocabSize: 262144,
    hiddenSize: 3840,
    numLayers: 48,
    fullAttentionLayers: 8,
    numHeads: 16,
    numKVHeads: 8,
    headDim: 256,
    intermediateSize: 15360,
    routingType: 'dense',
    attentionMechanism: 'sliding_window',
    slidingWindow: 1024,
    contextLength: 262144,
    hasVision: true,
    useMTP: true,
    mtpModules: 1,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/google/gemma-4-12B-it/blob/main/config.json',
    specNote: 'Google unified config: 48 layers, 16 attention heads, 8 KV heads, 8 full-attention layers, and 262K context.'
  },
  'gemma4_26b_a4b': {
    label: 'Gemma 4 26B A4B',
    hfId: 'google/gemma-4-26B-A4B',
    totalParamsB: 25.2,
    vocabSize: 262144,
    hiddenSize: 2816,
    numLayers: 30,
    numHeads: 16,
    numKVHeads: 8,
    headDim: 256,
    intermediateSize: 2112,
    isMoE: true,
    numExperts: 128,
    activeExperts: 8,
    activeParamsB: 3.8,
    routingType: 'moe',
    attentionMechanism: 'sliding_window',
    slidingWindow: 1024,
    fullAttentionLayers: 5,
    contextLength: 262144,
    hasVision: true,
    useMTP: true,
    mtpModules: 1,
    visionHiddenSize: 1152,
    visionNumLayers: 27,
    visionNumHeads: 16,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/google/gemma-4-26B-A4B/blob/main/config.json',
    specNote: 'Google config: 30 layers, 128 experts with top-8 routing, 5 full-attention layers, and 262K context.'
  },
  'gemma4_e4b': {
    label: 'Gemma 4 E4B (8B resident)',
    hfId: 'google/gemma-4-E4B',
    totalParamsB: 8,
    vocabSize: 262144,
    hiddenSize: 2560,
    numLayers: 42,
    numHeads: 8,
    numKVHeads: 2,
    headDim: 256,
    intermediateSize: 10240,
    activeParamsB: 4.5,
    routingType: 'dense',
    attentionMechanism: 'sliding_window',
    slidingWindow: 512,
    fullAttentionLayers: 7,
    contextLength: 131072,
    hasVision: true,
    useMTP: true,
    mtpModules: 1,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/google/gemma-4-E4B/blob/main/config.json',
    specNote: 'Google config: 42 layers, 8 attention heads, 2 KV heads, 7 full-attention layers, and 128K context.'
  },
  'gemma4_e2b': {
    label: 'Gemma 4 E2B (5.1B resident)',
    hfId: 'google/gemma-4-E2B',
    totalParamsB: 5.1,
    vocabSize: 262144,
    hiddenSize: 1536,
    numLayers: 35,
    numHeads: 8,
    numKVHeads: 1,
    headDim: 256,
    intermediateSize: 6144,
    activeParamsB: 2.3,
    routingType: 'dense',
    attentionMechanism: 'sliding_window',
    slidingWindow: 512,
    fullAttentionLayers: 7,
    contextLength: 131072,
    hasVision: true,
    useMTP: true,
    mtpModules: 1,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/google/gemma-4-E2B/blob/main/config.json',
    specNote: 'Google config: 35 layers, 8 attention heads, 1 KV head, 7 full-attention layers, and 128K context.'
  },
  'ornith_1_9b': {
    label: 'Ornith 1.0 9B',
    hfId: 'deepreinforce-ai/Ornith-1.0-9B',
    totalParamsB: 9,
    vocabSize: 248320,
    hiddenSize: 4096,
    numLayers: 32,
    numHeads: 16,
    numKVHeads: 4,
    headDim: 256,
    intermediateSize: 12288,
    routingType: 'dense',
    attentionMechanism: 'hybrid_linear',
    contextLength: 262144
  },
  'ornith_1_35b_a3b': {
    label: 'Ornith 1.0 35B A3B',
    hfId: 'deepreinforce-ai/Ornith-1.0-35B',
    totalParamsB: 35,
    vocabSize: 248320,
    hiddenSize: 2048,
    numLayers: 40,
    numHeads: 16,
    numKVHeads: 2,
    headDim: 256,
    isMoE: true,
    numExperts: 256,
    activeExperts: 8,
    activeParamsB: 3,
    routingType: 'moe',
    attentionMechanism: 'hybrid_linear',
    contextLength: 262144
  },
  'ornith_1.5_35b_a3b': {
    label: 'Ornith 1.5 35B A3B',
    hfId: 'ornith-ai/Ornith-1.5-35B-A3B',
    totalParamsB: 35,
    vocabSize: 248320,
    hiddenSize: 2048,
    numLayers: 40,
    numHeads: 16,
    numKVHeads: 2,
    headDim: 256,
    isMoE: true,
    numExperts: 256,
    activeExperts: 8,
    activeParamsB: 3,
    moeIntermediateSize: 512,
    routingType: 'moe',
    attentionMechanism: 'hybrid_linear',
    fullAttentionInterval: 4,
    useMTP: true,
    mtpModules: 1,
    contextLength: 262144,
    hasVision: true,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/blob/main/config.json',
    specNote: 'Ornith config (Aug 2026, MIT): Qwen 3.5 MoE architecture. 40 layers (30 Gated DeltaNet + 10 full attention), 16 query / 2 KV heads at head_dim 256, 256 experts with top-8 routing plus a shared expert at 512 FFN, one MTP layer, vision encoder.'
  },
  'ornith_1.5_9b': {
    label: 'Ornith 1.5 9B',
    hfId: 'ornith-ai/Ornith-1.5-9B',
    totalParamsB: 9,
    vocabSize: 248320,
    hiddenSize: 4096,
    numLayers: 32,
    numHeads: 16,
    numKVHeads: 4,
    headDim: 256,
    intermediateSize: 12288,
    routingType: 'dense',
    attentionMechanism: 'hybrid_linear',
    fullAttentionInterval: 4,
    useMTP: true,
    mtpModules: 1,
    contextLength: 262144,
    hasVision: true,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/ornith-ai/Ornith-1.5-9B/blob/main/config.json',
    specNote: 'Ornith config (Aug 2026, MIT): Qwen 3.5 dense architecture. 32 layers (24 Gated DeltaNet + 8 full attention), 16 query / 4 KV heads at head_dim 256, 12288 FFN, one MTP layer, vision encoder.'
  },
  'ornith_1.5_397b_a17b': {
    label: 'Ornith 1.5 397B A17B',
    hfId: 'ornith-ai/Ornith-1.5-397B',
    totalParamsB: 397,
    vocabSize: 248320,
    hiddenSize: 4096,
    numLayers: 60,
    numHeads: 32,
    numKVHeads: 2,
    headDim: 256,
    isMoE: true,
    numExperts: 512,
    activeExperts: 10,
    activeParamsB: 17,
    moeIntermediateSize: 1024,
    routingType: 'moe',
    attentionMechanism: 'hybrid_linear',
    fullAttentionInterval: 4,
    useMTP: true,
    mtpModules: 1,
    contextLength: 262144,
    hasVision: true,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/ornith-ai/Ornith-1.5-397B/blob/main/config.json',
    specNote: 'Ornith config (Aug 2026, MIT): Qwen 3.5 397B MoE architecture. 60 layers (45 Gated DeltaNet + 15 full attention), 32 query / 2 KV heads at head_dim 256, 512 experts with top-10 routing plus a shared expert at 1024 FFN, one MTP layer, vision encoder. Active parameters follow the Qwen 3.5 397B-A17B base.'
  },
  'minicpm5_2b': {
    label: 'MiniCPM5 2B', hfId: 'openbmb/MiniCPM5-2B',
    totalParamsB: 2.51675648, vocabSize: 130560, hiddenSize: 2048, numLayers: 42,
    numHeads: 16, numKVHeads: 2, headDim: 128, intermediateSize: 6144,
    routingType: 'dense', attentionMechanism: 'grouped_query', contextLength: 131072,
    specStatus: 'verified', specSourceUrl: 'https://huggingface.co/openbmb/MiniCPM5-2B/blob/main/config.json',
    specNote: '42 dense layers with grouped-query attention, 16 query heads and 2 KV heads.'
  },
  'minicpm5_1b': {
    label: 'MiniCPM5 1B',
    hfId: 'openbmb/MiniCPM5-1B',
    totalParamsB: 1,
    hiddenSize: 1536,
    numLayers: 24,
    numHeads: 16,
    numKVHeads: 2,
    intermediateSize: 4608,
    contextLength: 131072
  },
  'lfm2_350m': {
    label: 'LFM2 350M',
    hfId: 'LiquidAI/LFM2-350M',
    totalParamsB: 0.35,
    hiddenSize: 1024,
    numLayers: 16,
    numHeads: 16,
    numKVHeads: 8,
    routingType: 'dense',
    attentionMechanism: 'hybrid_linear',
    contextLength: 128000
  },
  'yi_34b': {
    totalParamsB: 34,
    hiddenSize: 7168,
    numLayers: 60,
    numHeads: 56,
    numKVHeads: 8
  },
  'yi_large_200b': {
    totalParamsB: 200,
    hiddenSize: 12288,
    numLayers: 80,
    numHeads: 96,
    numKVHeads: 12
  },
  'falcon_40b': {
    totalParamsB: 40,
    hiddenSize: 8192,
    numLayers: 60,
    numHeads: 128,
    intermediateSize: 22016
  },
  'bloom_176b': {
    totalParamsB: 176,
    hiddenSize: 14336,
    numLayers: 70,
    numHeads: 112,
    intermediateSize: 57344
  },
  'gpt_neox_20b': {
    totalParamsB: 20,
    hiddenSize: 6144,
    numLayers: 44,
    numHeads: 64
  },
  'mpt_30b': {
    totalParamsB: 30,
    hiddenSize: 7168,
    numLayers: 48,
    numHeads: 64
  },
  'vicuna_13b': {
    totalParamsB: 13,
    hiddenSize: 5120,
    numLayers: 40,
    numHeads: 40
  },
  'large_model_400b': {
    totalParamsB: 400,
    hiddenSize: 16384,
    numLayers: 120,
    numHeads: 128
  },
  'very_large_model_1kb': {
    totalParamsB: 1000,
    hiddenSize: 32768,
    numLayers: 200,
    numHeads: 256
  },
  // DeepSeek Family
  'deepseek_r1': {
    totalParamsB: 671,
    vocabSize: 129280,
    hiddenSize: 7168,
    numLayers: 61,
    numHeads: 128,
    numKVHeads: 128,
    isMoE: true,
    numExperts: 256,
    activeExperts: 8,
    activeParamsB: 37,
    routingType: 'moe',
    attentionMechanism: 'mla'
  },
  'deepseek_v3.2': {
    label: 'DeepSeek V3.2 671B A37B',
    hfId: 'deepseek-ai/DeepSeek-V3.2',
    totalParamsB: 671,
    vocabSize: 129280,
    hiddenSize: 7168,
    numLayers: 61,
    numHeads: 128,
    numKVHeads: 128,
    intermediateSize: 2048,
    isMoE: true,
    numExperts: 256,
    activeExperts: 8,
    activeParamsB: 37,
    routingType: 'moe',
    attentionMechanism: 'mla',
    useMTP: true,
    mtpModules: 1,
    contextLength: 163840
  },
  'deepseek_v4_flash': {
    label: 'DeepSeek V4 Flash 284B A13B',
    hfId: 'deepseek-ai/DeepSeek-V4-Flash',
    totalParamsB: 284,
    vocabSize: 129280,
    hiddenSize: 4096,
    numLayers: 43,
    numHeads: 64,
    numKVHeads: 1,
    intermediateSize: 2048,
    isMoE: true,
    numExperts: 256,
    activeExperts: 6,
    activeParamsB: 13,
    routingType: 'moe',
    attentionMechanism: 'hybrid_linear',
    slidingWindow: 128,
    useMTP: true,
    mtpModules: 1,
    contextLength: 1048576
  },
  'deepseek_v4_flash_reap_180b': {
    label: 'DeepSeek V4 Flash REAP 180B A13B',
    hfId: '0xSero/DeepSeek-V4-Flash-180B',
    totalParamsB: 180,
    vocabSize: 129280,
    hiddenSize: 4096,
    numLayers: 43,
    numHeads: 64,
    numKVHeads: 1,
    intermediateSize: 2048,
    isMoE: true,
    numExperts: 160,
    activeExperts: 6,
    activeParamsB: 13,
    nativeBytesPerParam: 0.5722,
    routingType: 'moe',
    attentionMechanism: 'hybrid_linear',
    slidingWindow: 128,
    useMTP: true,
    mtpModules: 1,
    contextLength: 200000,
    specStatus: 'derived',
    specSourceUrl: 'https://huggingface.co/0xSero/DeepSeek-V4-Flash-180B',
    specNote: 'Community REAP-pruned derivative of DeepSeek V4 Flash. Its model card reports 180B parameters, 160 routed experts, mixed FP4/FP8 weights, about 103 GB on disk, and a validated 200K serving profile; it is not the official checkpoint.'
  },
  'deepseek_v4_pro': {
    label: 'DeepSeek V4 Pro 1.6T A49B',
    hfId: 'deepseek-ai/DeepSeek-V4-Pro',
    totalParamsB: 1600,
    vocabSize: 129280,
    hiddenSize: 7168,
    numLayers: 61,
    numHeads: 128,
    numKVHeads: 1,
    intermediateSize: 3072,
    isMoE: true,
    numExperts: 384,
    activeExperts: 6,
    activeParamsB: 49,
    routingType: 'moe',
    attentionMechanism: 'hybrid_linear',
    slidingWindow: 128,
    useMTP: true,
    mtpModules: 1,
    contextLength: 1048576
  },
  'deepseek_r1_distill_70b': {
    totalParamsB: 70,
    hiddenSize: 8192,
    numLayers: 80,
    numHeads: 64,
    numKVHeads: 8
  },
  'deepseek_r1_distill_32b': {
    totalParamsB: 32,
    hiddenSize: 5120,
    numLayers: 64,
    numHeads: 40,
    numKVHeads: 8
  },
  'deepseek_r1_distill_14b': {
    totalParamsB: 14,
    hiddenSize: 5120,
    numLayers: 48,
    numHeads: 40,
    numKVHeads: 8
  },
  'deepseek_r1_distill_8b': {
    // Key kept for saved plans; this is the Qwen2.5-7B-based distill (7.6B), not the Llama-8B one.
    label: 'DeepSeek R1 Distill Qwen 7B',
    hfId: 'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B',
    totalParamsB: 7.6,
    vocabSize: 152064,
    hiddenSize: 3584,
    numLayers: 28,
    numHeads: 28,
    numKVHeads: 4,
    intermediateSize: 18944,
    contextLength: 131072,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/blob/main/config.json',
    specNote: 'Qwen2.5-7B architecture (3584 hidden, 28 layers, 28 Q / 4 KV heads, 18944 FFN) verified against config.json.'
  },
  'deepseek_r1_distill_1.5b': {
    totalParamsB: 1.5,
    hiddenSize: 1536,
    numLayers: 28,
    numHeads: 12,
    numKVHeads: 2
  },
  // Qwen 2.5 Family
  'qwen2.5_72b': {
    totalParamsB: 72,
    vocabSize: 152064,
    hiddenSize: 8192,
    numLayers: 80,
    numHeads: 64,
    numKVHeads: 8,
    intermediateSize: 29568
  },
  'qwen2.5_32b': {
    totalParamsB: 32,
    vocabSize: 152064,
    hiddenSize: 5120,
    numLayers: 64,
    numHeads: 40,
    numKVHeads: 8
  },
  'qwen2.5_14b': {
    totalParamsB: 14,
    vocabSize: 152064,
    hiddenSize: 5120,
    numLayers: 48,
    numHeads: 40,
    numKVHeads: 8
  },
  'qwen2.5_7b': {
    totalParamsB: 7,
    vocabSize: 152064,
    hiddenSize: 3584,
    numLayers: 28,
    numHeads: 28,
    numKVHeads: 4
  },
  'qwen2.5_3b': {
    totalParamsB: 3,
    hiddenSize: 2048,
    numLayers: 36,
    numHeads: 16,
    numKVHeads: 2
  },
  'qwen2.5_coder_32b': {
    totalParamsB: 32,
    hiddenSize: 5120,
    numLayers: 64,
    numHeads: 40,
    numKVHeads: 8
  },
  'qwen3_8b': {
    label: 'Qwen 3 8B',
    hfId: 'Qwen/Qwen3-8B',
    totalParamsB: 8,
    vocabSize: 151936,
    hiddenSize: 4096,
    numLayers: 36,
    numHeads: 32,
    numKVHeads: 8,
    intermediateSize: 12288,
    headDim: 128,
    routingType: 'dense',
    attentionMechanism: 'grouped_query',
    contextLength: 128000
  },
  'qwen3_30b_a3b': {
    label: 'Qwen 3 30B A3B',
    hfId: 'Qwen/Qwen3-30B-A3B-Instruct-2507',
    totalParamsB: 30,
    vocabSize: 151936,
    hiddenSize: 2048,
    numLayers: 48,
    numHeads: 32,
    numKVHeads: 4,
    intermediateSize: 6144,
    moeIntermediateSize: 768,
    headDim: 128,
    isMoE: true,
    numExperts: 128,
    activeExperts: 8,
    activeParamsB: 3,
    routingType: 'moe',
    attentionMechanism: 'grouped_query',
    contextLength: 128000
  },
  'qwen3.5_9b': {
    label: 'Qwen 3.5 9B',
    totalParamsB: 9,
    vocabSize: 248320,
    hiddenSize: 4096,
    numLayers: 32,
    numHeads: 16,
    numKVHeads: 4,
    headDim: 256,
    intermediateSize: 12288,
    routingType: 'dense',
    attentionMechanism: 'hybrid_linear',
    fullAttentionInterval: 4,
    contextLength: 262144
  },
  'qwen3.5_27b': {
    label: 'Qwen 3.5 27B',
    hfId: 'Qwen/Qwen3.5-27B',
    totalParamsB: 27,
    vocabSize: 248320,
    hiddenSize: 5120,
    numLayers: 64,
    numHeads: 24,
    numKVHeads: 4,
    headDim: 256,
    intermediateSize: 17408,
    routingType: 'dense',
    attentionMechanism: 'hybrid_linear',
    fullAttentionInterval: 4,
    contextLength: 262144
  },
  'qwen3.5_35b_a3b': {
    label: 'Qwen 3.5 35B A3B',
    hfId: 'Qwen/Qwen3.5-35B-A3B',
    totalParamsB: 35,
    vocabSize: 248320,
    hiddenSize: 2048,
    numLayers: 40,
    numHeads: 16,
    numKVHeads: 2,
    headDim: 256,
    isMoE: true,
    numExperts: 256,
    activeExperts: 8,
    activeParamsB: 3,
    routingType: 'moe',
    attentionMechanism: 'hybrid_linear',
    fullAttentionInterval: 4,
    contextLength: 262144
  },
  'qwen3.5_122b_a10b': {
    label: 'Qwen 3.5 122B A10B',
    hfId: 'Qwen/Qwen3.5-122B-A10B',
    totalParamsB: 122,
    vocabSize: 248320,
    hiddenSize: 3072,
    numLayers: 48,
    numHeads: 32,
    numKVHeads: 2,
    headDim: 256,
    isMoE: true,
    numExperts: 256,
    activeExperts: 8,
    activeParamsB: 10,
    routingType: 'moe',
    attentionMechanism: 'hybrid_linear',
    fullAttentionInterval: 4,
    contextLength: 262144
  },
  'qwen3.5_397b_a17b': {
    label: 'Qwen 3.5 397B A17B',
    totalParamsB: 397,
    vocabSize: 248320,
    hiddenSize: 4096,
    numLayers: 60,
    numHeads: 32,
    numKVHeads: 2,
    headDim: 256,
    isMoE: true,
    numExperts: 512,
    activeExperts: 10,
    activeParamsB: 17,
    routingType: 'moe',
    attentionMechanism: 'hybrid_linear',
    fullAttentionInterval: 4,
    contextLength: 262144
  },
  'qwen3.6_35b_a3b': {
    label: 'Qwen 3.6 35B A3B',
    hfId: 'Qwen/Qwen3.6-35B-A3B',
    totalParamsB: 35,
    vocabSize: 248320,
    hiddenSize: 2048,
    numLayers: 40,
    numHeads: 16,
    numKVHeads: 2,
    headDim: 256,
    isMoE: true,
    numExperts: 256,
    activeExperts: 8,
    activeParamsB: 3,
    routingType: 'moe',
    attentionMechanism: 'hybrid_linear',
    fullAttentionInterval: 4,
    contextLength: 262144
  },
  'qwen3.6_27b': {
    label: 'Qwen 3.6 27B',
    hfId: 'Qwen/Qwen3.6-27B',
    totalParamsB: 28,
    vocabSize: 248320,
    hiddenSize: 5120,
    numLayers: 64,
    numHeads: 24,
    numKVHeads: 4,
    headDim: 256,
    intermediateSize: 17408,
    routingType: 'dense',
    attentionMechanism: 'hybrid_linear',
    fullAttentionInterval: 4,
    useMTP: true,
    mtpModules: 1,
    contextLength: 262144,
    hasVision: true
  },
  'qwen3.8_27b': {
    label: 'Qwen 3.8 27B',
    hfId: 'Qwen/Qwen3.8-27B',
    totalParamsB: 27.8,
    vocabSize: 248320,
    hiddenSize: 5120,
    numLayers: 64,
    numHeads: 24,
    numKVHeads: 4,
    headDim: 256,
    intermediateSize: 17408,
    routingType: 'dense',
    attentionMechanism: 'hybrid_linear',
    fullAttentionInterval: 4,
    useMTP: true,
    mtpModules: 1,
    contextLength: 262144,
    hasVision: true,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json',
    specNote: 'Qwen config (Aug 2026): 64 layers (48 Gated DeltaNet + 16 full attention), 24 query / 4 KV heads at head_dim 256, 17408 FFN, one MTP layer, vision encoder. Same text architecture as Qwen 3.6 27B; 27.8B parameters including vision and MTP.'
  },
  'qwen3.8_2.4t_a95b': {
    label: 'Qwen 3.8 Max 2.4T A95B',
    hfId: 'Qwen/Qwen3.8-2.4T-A95B',
    totalParamsB: 2446,
    vocabSize: 248320,
    hiddenSize: 8192,
    numLayers: 92,
    numHeads: 64,
    numKVHeads: 4,
    headDim: 256,
    isMoE: true,
    numExperts: 512,
    activeExperts: 10,
    activeParamsB: 95,
    moeIntermediateSize: 2048,
    routingType: 'moe',
    attentionMechanism: 'hybrid_linear',
    fullAttentionInterval: 4,
    useMTP: true,
    mtpModules: 1,
    contextLength: 262144,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/main/config.json',
    specNote: 'Qwen config (Aug 2026): 92 layers (69 Gated DeltaNet + 23 full attention), 64 query / 4 KV heads at head_dim 256, 512 experts with top-10 routing plus a shared expert, one MTP layer. 2.45T parameters, about 95B active; text only; restrictive Qwen3.8-Max license.'
  },
  'qwen3_coder_next': {
    label: 'Qwen 3 Coder Next 80B A3B',
    hfId: 'Qwen/Qwen3-Coder-Next',
    totalParamsB: 80,
    vocabSize: 151936,
    hiddenSize: 2048,
    numLayers: 48,
    numHeads: 16,
    numKVHeads: 2,
    headDim: 256,
    intermediateSize: 5120,
    isMoE: true,
    numExperts: 512,
    activeExperts: 10,
    activeParamsB: 3,
    routingType: 'moe',
    attentionMechanism: 'hybrid_linear',
    fullAttentionInterval: 4,
    contextLength: 262144
  },
  // Llama 3.2/3.3 Family
  'llama3.3_70b': {
    totalParamsB: 70,
    vocabSize: 128256,
    hiddenSize: 8192,
    numLayers: 80,
    numHeads: 64,
    numKVHeads: 8
  },
  'llama3.2_3b': {
    totalParamsB: 3,
    vocabSize: 128256,
    hiddenSize: 3072,
    numLayers: 28,
    numHeads: 24,
    numKVHeads: 8
  },
  'llama3.2_1b': {
    totalParamsB: 1,
    vocabSize: 128256,
    hiddenSize: 2048,
    numLayers: 16,
    numHeads: 32,
    numKVHeads: 8
  },
  'llama3.2_90b_vision': {
    totalParamsB: 90,
    hiddenSize: 8192,
    numLayers: 80,
    numHeads: 64,
    numKVHeads: 8,
    hasVision: true
  },
  'llama3.2_11b_vision': {
    totalParamsB: 11,
    hiddenSize: 4096,
    numLayers: 32,
    numHeads: 32,
    numKVHeads: 8,
    hasVision: true
  },
  // Mistral Large 2 and others
  'mistral_large_2_123b': {
    totalParamsB: 123,
    vocabSize: 32768,
    hiddenSize: 12288,
    numLayers: 88,
    numHeads: 96,
    numKVHeads: 8
  },
  'mistral_nemo_12b': {
    totalParamsB: 12,
    vocabSize: 131072,
    hiddenSize: 5120,
    numLayers: 40,
    numHeads: 32,
    numKVHeads: 8
  },
  'mistral_medium_3.5_128b': {
    label: 'Mistral Medium 3.5 128B',
    hfId: 'mistralai/Mistral-Medium-3.5-128B',
    totalParamsB: 128,
    vocabSize: 131072,
    hiddenSize: 12288,
    numLayers: 88,
    numHeads: 96,
    numKVHeads: 8,
    headDim: 128,
    intermediateSize: 28672,
    routingType: 'dense',
    attentionMechanism: 'grouped_query',
    contextLength: 262144,
    hasVision: true,
    nativeBytesPerParam: 1,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/mistralai/Mistral-Medium-3.5-128B/blob/main/config.json',
    specNote: 'Mistral config (Mar 2026): 88 dense layers, 96 query / 8 KV heads at head_dim 128, 28672 FFN, 262K context, Pixtral vision encoder. Ships as FP8 weights, so FP16/BF16 cannot be larger than the native 1 byte per parameter.'
  },
  'mistral_small_4_119b_a6b': {
    label: 'Mistral Small 4 119B A6B',
    hfId: 'mistralai/Mistral-Small-4-119B-2603',
    totalParamsB: 119,
    vocabSize: 131072,
    hiddenSize: 4096,
    numLayers: 36,
    numHeads: 32,
    numKVHeads: 32,
    headDim: 128,
    intermediateSize: 12288,
    isMoE: true,
    numExperts: 128,
    activeExperts: 4,
    activeParamsB: 6.5,
    moeIntermediateSize: 2048,
    routingType: 'moe',
    attentionMechanism: 'standard',
    contextLength: 1048576,
    hasVision: true,
    nativeBytesPerParam: 1,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/mistralai/Mistral-Small-4-119B-2603/blob/main/config.json',
    specNote: 'Mistral config (Jan 2026): 36 layers, 32 attention heads with full (non-grouped) KV, 128 routed experts with top-4 routing plus one shared expert at 2048 FFN, 1M context, Pixtral vision encoder. Active parameters (about 6.5B) are derived from the config; FP8 native weights.'
  },
  'granite4.1_8b': {
    label: 'Granite 4.1 8B',
    hfId: 'ibm-granite/granite-4.1-8b',
    totalParamsB: 8.4,
    vocabSize: 100352,
    hiddenSize: 4096,
    numLayers: 40,
    numHeads: 32,
    numKVHeads: 8,
    headDim: 128,
    intermediateSize: 12800,
    routingType: 'dense',
    attentionMechanism: 'grouped_query',
    contextLength: 131072,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/ibm-granite/granite-4.1-8b/blob/main/config.json',
    specNote: 'IBM config (Apr 2026): 40 dense layers, 32 query / 8 KV heads at head_dim 128, 12800 FFN, 128K context, tied 100K-token embeddings.'
  },
  // GLM-4
  'glm4_9b': {
    label: 'GLM 4 9B',
    totalParamsB: 9,
    hiddenSize: 4096,
    numLayers: 40,
    numHeads: 32,
    numKVHeads: 2,
    routingType: 'dense',
    attentionMechanism: 'grouped_query'
  },
  'glm4.7_flash': {
    label: 'GLM 4.7 Flash 30B A3B',
    hfId: 'zai-org/GLM-4.7-Flash',
    totalParamsB: 30,
    vocabSize: 154880,
    hiddenSize: 2048,
    numLayers: 47,
    numHeads: 20,
    numKVHeads: 20,
    intermediateSize: 10240,
    isMoE: true,
    numExperts: 64,
    activeExperts: 4,
    activeParamsB: 3,
    routingType: 'moe',
    attentionMechanism: 'mla',
    useMTP: true,
    mtpModules: 1,
    contextLength: 202752,
    kvLoraRank: 512,
    qLoraRank: 768
  },
  'glm5': {
    label: 'GLM 5 744B A40B',
    totalParamsB: 744,
    vocabSize: 154880,
    hiddenSize: 6144,
    numLayers: 78,
    numHeads: 64,
    numKVHeads: 64,
    intermediateSize: 12288,
    isMoE: true,
    numExperts: 256,
    activeExperts: 8,
    activeParamsB: 40,
    routingType: 'moe',
    attentionMechanism: 'mla',
    contextLength: 202752,
    kvLoraRank: 512,
    qLoraRank: 2048
  },
  'glm5_2': {
    label: 'GLM 5.2 753B A40B',
    hfId: 'zai-org/GLM-5.2',
    totalParamsB: 753,
    vocabSize: 154880,
    hiddenSize: 6144,
    numLayers: 78,
    numHeads: 64,
    numKVHeads: 64,
    intermediateSize: 12288,
    isMoE: true,
    numExperts: 256,
    activeExperts: 8,
    activeParamsB: 40,
    routingType: 'moe',
    attentionMechanism: 'mla',
    contextLength: 1048576,
    kvLoraRank: 512,
    qLoraRank: 2048
  },
  'glm5_1': {
    label: 'GLM 5.1 744B A40B',
    totalParamsB: 744,
    vocabSize: 154880,
    hiddenSize: 6144,
    numLayers: 78,
    numHeads: 64,
    numKVHeads: 64,
    intermediateSize: 12288,
    isMoE: true,
    numExperts: 256,
    activeExperts: 8,
    activeParamsB: 40,
    routingType: 'moe',
    attentionMechanism: 'mla',
    contextLength: 202752,
    kvLoraRank: 512,
    qLoraRank: 2048
  },
  // Command R+
  'command_r_plus_104b': {
    totalParamsB: 104,
    hiddenSize: 12288,
    numLayers: 64,
    numHeads: 96,
    numKVHeads: 8
  },
  // Image Generation Models
  'sdxl_base': {
    totalParamsB: 3.5,
    hiddenSize: 2048,
    numLayers: 70,
    numHeads: 20,
    isImageGen: true,
    imageSize: 1024,
    flopsPerImage: 2.5e12
  },
  'flux1_dev': {
    totalParamsB: 12,
    hiddenSize: 3072,
    numLayers: 57,
    numHeads: 24,
    isImageGen: true,
    imageSize: 1024,
    flopsPerImage: 12e12
  },
  'sd3_medium': {
    totalParamsB: 2,
    hiddenSize: 1536,
    numLayers: 24,
    numHeads: 24,
    isImageGen: true,
    imageSize: 1024,
    flopsPerImage: 4e12
  },
  // Gemma 3 Family
  'gemma3_12b': {
    totalParamsB: 12,
    vocabSize: 262208,
    hiddenSize: 3840,
    numLayers: 48,
    numHeads: 16,
    numKVHeads: 8,
    headDim: 256,
    intermediateSize: 15360,
    contextLength: 128000,
    slidingWindow: 1024,
    fullAttentionLayers: 8,
    attentionMechanism: 'sliding_window',
    hasVision: true
  },
  'gemma3_4b': {
    totalParamsB: 4,
    vocabSize: 262208,
    hiddenSize: 2560,
    numLayers: 34,
    numHeads: 8,
    numKVHeads: 4,
    headDim: 256,
    intermediateSize: 10240,
    contextLength: 128000,
    slidingWindow: 1024,
    fullAttentionLayers: 5,
    attentionMechanism: 'sliding_window',
    hasVision: true
  },
  'gemma3_1b': {
    totalParamsB: 1,
    vocabSize: 262144,
    hiddenSize: 1152,
    numLayers: 26,
    numHeads: 4,
    numKVHeads: 1,
    headDim: 256,
    intermediateSize: 6912,
    contextLength: 32768,
    slidingWindow: 512,
    fullAttentionLayers: 4,
    attentionMechanism: 'sliding_window'
  },
  // Gemma 2 Family
  'gemma2_27b': {
    totalParamsB: 27.22712832,
    hiddenSize: 4608,
    numLayers: 46,
    numHeads: 32,
    numKVHeads: 16,
    headDim: 128,
    intermediateSize: 36864,
    vocabSize: 256000,
    contextLength: 8192,
    attentionMechanism: 'sliding_window',
    slidingWindow: 4096,
    fullAttentionLayers: 23,
    hfId: 'google/gemma-2-27b',
    specStatus: 'verified',
    specSourceUrl: 'https://github.com/google/gemma_pytorch/blob/main/gemma/config.py',
    specNote: 'Google reference architecture verified 2026-09-05: alternating 4096-token sliding-window and full-attention layers, head_dim 128, 36864 FFN, 8192 context. Parameter count verified against the official Hugging Face safetensors metadata.'
  },
  'gemma2_9b': {
    totalParamsB: 9.241705984,
    hiddenSize: 3584,
    numLayers: 42,
    numHeads: 16,
    numKVHeads: 8,
    headDim: 256,
    intermediateSize: 14336,
    vocabSize: 256000,
    contextLength: 8192,
    attentionMechanism: 'sliding_window',
    slidingWindow: 4096,
    fullAttentionLayers: 21,
    hfId: 'google/gemma-2-9b',
    specStatus: 'verified',
    specSourceUrl: 'https://github.com/google/gemma_pytorch/blob/main/gemma/config.py',
    specNote: 'Google reference architecture verified 2026-09-05: alternating 4096-token sliding-window and full-attention layers, head_dim 256, 14336 FFN, 8192 context. Parameter count verified against the official Hugging Face safetensors metadata.'
  },
  'gemma2_2b': {
    totalParamsB: 2.614341888,
    hiddenSize: 2304,
    numLayers: 26,
    numHeads: 8,
    numKVHeads: 4,
    headDim: 256,
    intermediateSize: 9216,
    vocabSize: 256000,
    contextLength: 8192,
    attentionMechanism: 'sliding_window',
    slidingWindow: 4096,
    fullAttentionLayers: 13,
    hfId: 'google/gemma-2-2b',
    specStatus: 'verified',
    specSourceUrl: 'https://github.com/google/gemma_pytorch/blob/main/gemma/config.py',
    specNote: 'Google reference architecture verified 2026-09-05: alternating 4096-token sliding-window and full-attention layers, head_dim 256, 9216 FFN, 8192 context. Parameter count verified against the official Hugging Face safetensors metadata.'
  },
  // Phi-4 Family
  'phi4_14b': {
    totalParamsB: 14,
    vocabSize: 100352,
    hiddenSize: 5120,
    numLayers: 40,
    numHeads: 40,
    numKVHeads: 10,
    contextLength: 16000
  },
  'phi4_mini_3.8b': {
    totalParamsB: 3.8,
    vocabSize: 200064,
    hiddenSize: 3072,
    numLayers: 32,
    numHeads: 24,
    numKVHeads: 8,
    contextLength: 128000
  },
  'phi4_multimodal_5.6b': {
    totalParamsB: 5.6,
    hiddenSize: 3072,
    numLayers: 32,
    numHeads: 24,
    numKVHeads: 8,
    hasVision: true,
    hasAudio: true,
    contextLength: 128000
  },
  // Phi-3 Family
  'phi3_medium_14b': {
    label: 'Phi-3 Medium 14B (4K)',
    hfId: 'microsoft/Phi-3-medium-4k-instruct',
    totalParamsB: 13.96023808,
    vocabSize: 32064,
    hiddenSize: 5120,
    numLayers: 40,
    numHeads: 40,
    numKVHeads: 10,
    headDim: 128,
    intermediateSize: 17920,
    contextLength: 4096,
    attentionMechanism: 'sliding_window',
    slidingWindow: 2047,
    fullAttentionLayers: 0,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/microsoft/Phi-3-medium-4k-instruct/raw/main/config.json',
    specNote: 'Microsoft config and safetensors parameter count verified 2026-09-05. Medium uses 40 layers, 40 query and 10 KV heads, head_dim 128. Window and context follow this checkpoint.'
  },
  'phi3_small_7b': {
    totalParamsB: 7,
    hiddenSize: 4096,
    numLayers: 32,
    numHeads: 32,
    numKVHeads: 8
  },
  'phi3_mini_3.8b': {
    label: 'Phi-3 Mini 3.8B (128K)',
    hfId: 'microsoft/Phi-3-mini-128k-instruct',
    totalParamsB: 3.821079552,
    vocabSize: 32064,
    hiddenSize: 3072,
    numLayers: 32,
    numHeads: 32,
    numKVHeads: 32,
    headDim: 96,
    intermediateSize: 8192,
    contextLength: 131072,
    attentionMechanism: 'sliding_window',
    slidingWindow: 262144,
    fullAttentionLayers: 0,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/microsoft/Phi-3-mini-128k-instruct/raw/main/config.json',
    specNote: 'Microsoft config and safetensors parameter count verified 2026-09-05. Mini uses 32 query and 32 KV heads (MHA), head_dim 96. Window and context follow this checkpoint.'
  },
  // Mixtral 8x22B (MoE)
  // DBRX (Databricks MoE)
  'dbrx_132b': {
    totalParamsB: 132,
    hiddenSize: 6144,
    numLayers: 40,
    numHeads: 48,
    numKVHeads: 8,
    isMoE: true,
    numExperts: 16,
    activeExperts: 4,
    activeParamsB: 36
  },
  'gpt_oss_120b': {
    label: 'GPT-OSS 120B A5.1B',
    hfId: 'openai/gpt-oss-120b',
    totalParamsB: 117,
    vocabSize: 201088,
    hiddenSize: 2880,
    numLayers: 36,
    numHeads: 64,
    numKVHeads: 8,
    intermediateSize: 2880,
    isMoE: true,
    numExperts: 128,
    activeExperts: 4,
    nativeBytesPerParam: 0.56,
    activeParamsB: 5.1,
    routingType: 'moe',
    attentionMechanism: 'sliding_window',
    slidingWindow: 128,
    contextLength: 131072
  },
  'gpt_oss_20b': {
    label: 'GPT-OSS 20B A3.6B',
    hfId: 'openai/gpt-oss-20b',
    totalParamsB: 21,
    vocabSize: 201088,
    hiddenSize: 2880,
    numLayers: 24,
    numHeads: 64,
    numKVHeads: 8,
    intermediateSize: 2880,
    isMoE: true,
    numExperts: 32,
    activeExperts: 4,
    nativeBytesPerParam: 0.66,
    activeParamsB: 3.6,
    routingType: 'moe',
    attentionMechanism: 'sliding_window',
    slidingWindow: 128,
    contextLength: 131072
  },
  'inkling2_mini': {
    label: 'Inkling 2 Mini',
    hfId: 'thinkingmachines/Inkling-2-Mini',
    totalParamsB: 26.4, activeParamsB: 5.4, nativeBytesPerParam: 19.525870752 / 26.4,
    vocabSize: 201024, hiddenSize: 2304, numLayers: 48,
    uniqueLayers: 24, executedLoop: { start: 7, count: 12, passes: 3 },
    numHeads: 24, numKVHeads: 8, headDim: 128, moeIntermediateSize: 1152,
    isMoE: true, numExperts: 128, activeExperts: 8, routingType: 'moe',
    attentionMechanism: 'sliding_window', slidingWindow: 1024, fullAttentionLayers: 8,
    contextLength: 1048576, hasVision: true,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/config.json',
    specNote: 'The middle 12 of 24 weight layers run three times. Each token uses 48 layer passes and 5.4B effective active parameters. Eight passes attend the full context.'
  },
  'lfm2_vl_1.6b': {
    label: 'LFM2-VL 1.6B', hfId: 'LiquidAI/LFM2-VL-1.6B',
    totalParamsB: 1.584804, activeParamsB: 1.170340608,
    vocabSize: 65536, hiddenSize: 2048, numLayers: 16, numHeads: 32, numKVHeads: 8, headDim: 64,
    intermediateSize: 8192, routingType: 'dense', architectureType: 'hybrid_ssm_transformer',
    attentionMechanism: 'hybrid_ssm', fullAttentionLayers: 6,
    layerSchedule: 'llfllfllflflflfl'.split('').map(t => t === 'f' ? 'full' : 'linear'),
    contextLength: 128000, hasVision: true, specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/LiquidAI/LFM2-VL-1.6B/blob/main/config.json',
    specNote: 'Includes the vision encoder. Text decode reads the LFM2 1.2B backbone with six attention layers and ten short convolutions.'
  },
  'ternary_bonsai_2.5_27b': {
    label: 'Ternary Bonsai 2.5 27B', hfId: 'prism-ml/Ternary-Bonsai-2.5-27B-GGUF',
    totalParamsB: 26.895998464, activeParamsB: 25.624600064,
    vocabSize: 248320, hiddenSize: 5120, numLayers: 64, numHeads: 24, numKVHeads: 4, headDim: 256,
    intermediateSize: 17408, routingType: 'dense', attentionMechanism: 'hybrid_linear',
    fullAttentionInterval: 4, contextLength: 262144, useMTP: true, mtpModules: 1, hasVision: true,
    quantSourceUrl: 'https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF',
    quantProfiles: [{ label: 'PTQ1_0', family: 'q2', bitsPerWeight: 1.78, coreGB: 5.993834848, lookupGB: 0,
        packed: [0, 5426477056, 278118400],
        mtp: { numLayers: 1, headDim: 256, numKVHeads: 4, paramsB: 0.424699392, bytesPerParam: 0.238984096 / 0.424699392 } }],
    specStatus: 'verified', specSourceUrl: 'https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF',
    specNote: '64-layer Qwen3.8 backbone. PTQ1_0 uses a separate optional MTP block and vision projector.',
    performanceNote: 'PTQ1_0 needs a compatible ternary kernel. The generic low-bit estimate models bytes and compute only.'
  },
  'lfm3_1.7b': {
    label: 'LFM3 1.7B', hfId: 'LiquidAI/LFM3-1.7B',
    totalParamsB: 1.728801536, vocabSize: 128000, hiddenSize: 2048, numLayers: 24,
    numHeads: 16, numKVHeads: 4, headDim: 128, intermediateSize: 7680,
    routingType: 'dense', architectureType: 'hybrid_ssm_transformer', attentionMechanism: 'hybrid_ssm',
    fullAttentionLayers: 6, slidingAttentionLayers: 5, slidingWindow: 256, contextLength: 262144,
    specStatus: 'verified', specSourceUrl: 'https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/config.json',
    specNote: 'Six full attention layers, five 256-token sliding layers and thirteen short convolutions.'
  },
  'lfm2.5_24b_a2b': {
    label: 'LFM2.5 24B A2B', hfId: 'LiquidAI/LFM2.5-24B-A2B',
    totalParamsB: 23.97158528, activeParamsB: 2.45, vocabSize: 128000, hiddenSize: 2048, numLayers: 40,
    numHeads: 32, numKVHeads: 8, headDim: 64, intermediateSize: 11776, moeIntermediateSize: 1536,
    isMoE: true, numExperts: 64, activeExperts: 4, routingType: 'moe',
    architectureType: 'hybrid_ssm_transformer', attentionMechanism: 'hybrid_ssm',
    fullAttentionLayers: 10, contextLength: 131072, specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/LiquidAI/LFM2.5-24B-A2B/blob/main/config.json',
    specNote: 'Ten attention layers and thirty short convolutions. The first two blocks have dense feed-forward layers.'
  },
  'lfm2.5_8b_a1b': {
    label: 'LFM 2.5 8B A1B',
    hfId: 'LiquidAI/LFM2.5-8B-A1B',
    totalParamsB: 8.467856832,
    vocabSize: 128000,
    hiddenSize: 2048,
    numLayers: 24,
    numHeads: 32,
    numKVHeads: 8,
    headDim: 64,
    intermediateSize: 7168,
    isMoE: true,
    numExperts: 32,
    activeExperts: 4,
    activeParamsB: 1.5,
    fullAttentionLayers: 6,
    moeIntermediateSize: 1792,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/LiquidAI/LFM2.5-8B-A1B/blob/main/config.json',
    routingType: 'moe',
    attentionMechanism: 'hybrid_ssm',
    contextLength: 128000
  },
  // Poolside Laguna 2.1 (agentic coding MoE; sliding-window mix with 512-token windows)
  'laguna_s_2.1': {
    label: 'Laguna S 2.1 118B A8B',
    hfId: 'poolside/Laguna-S-2.1',
    totalParamsB: 117.6,
    activeParamsB: 8,
    vocabSize: 100352,
    hiddenSize: 3072,
    numLayers: 48,
    numHeads: 48,
    numKVHeads: 8,
    headDim: 128,
    intermediateSize: 12288,
    moeIntermediateSize: 1024,
    isMoE: true,
    numExperts: 256,
    activeExperts: 10,
    routingType: 'moe',
    attentionMechanism: 'sliding_window',
    slidingWindow: 512,
    fullAttentionLayers: 12,
    contextLength: 1048576,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/poolside/Laguna-S-2.1/blob/main/config.json',
    specNote: 'config.json: 48 layers (12 full-attention, 36 sliding-window 512), 48 Q / 8 KV heads at 128, 256 experts with 10 routed + 1 shared (1024 wide); 117.6B safetensors, model card says ~8B active. Verified 2026-08-23.'
  },
  'laguna_xs_2.1': {
    label: 'Laguna XS 2.1 33B A3B',
    hfId: 'poolside/Laguna-XS-2.1',
    totalParamsB: 33.4,
    activeParamsB: 3,
    vocabSize: 100352,
    hiddenSize: 2048,
    numLayers: 40,
    numHeads: 48,
    numKVHeads: 8,
    headDim: 128,
    intermediateSize: 8192,
    moeIntermediateSize: 512,
    isMoE: true,
    numExperts: 256,
    activeExperts: 8,
    routingType: 'moe',
    attentionMechanism: 'sliding_window',
    slidingWindow: 512,
    fullAttentionLayers: 10,
    contextLength: 262144,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/poolside/Laguna-XS-2.1/blob/main/config.json',
    specNote: 'config.json: 40 layers (10 full-attention, 30 sliding-window 512), 48 Q / 8 KV heads at 128, 256 experts with 8 routed + 1 shared (512 wide); 33.4B safetensors, model card says 3B active. Verified 2026-08-23.'
  },
  // Qwen 3 small dense
  'qwen3_1.7b': {
    label: 'Qwen 3 1.7B',
    hfId: 'Qwen/Qwen3-1.7B',
    totalParamsB: 2.03,
    vocabSize: 151936,
    hiddenSize: 2048,
    numLayers: 28,
    numHeads: 16,
    numKVHeads: 8,
    headDim: 128,
    intermediateSize: 6144,
    routingType: 'dense',
    attentionMechanism: 'grouped_query',
    contextLength: 40960,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/config.json',
    specNote: 'config.json: 28 layers, 16 Q / 8 KV heads at 128, 6144 FFN; 2.03B safetensors (tied embeddings). Verified 2026-08-23.'
  },
  'qwen3_0.6b': {
    label: 'Qwen 3 0.6B',
    hfId: 'Qwen/Qwen3-0.6B',
    totalParamsB: 0.75,
    vocabSize: 151936,
    hiddenSize: 1024,
    numLayers: 28,
    numHeads: 16,
    numKVHeads: 8,
    headDim: 128,
    intermediateSize: 3072,
    routingType: 'dense',
    attentionMechanism: 'grouped_query',
    contextLength: 40960,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json',
    specNote: 'config.json: 28 layers, 16 Q / 8 KV heads at 128, 3072 FFN; 0.75B safetensors. Verified 2026-08-23.'
  },
  'qwen3.5_0.8b': {
    label: 'Qwen 3.5 0.8B', hfId: 'Qwen/Qwen3.5-0.8B',
    totalParamsB: 0.873438784, activeParamsB: 0.752393024, vocabSize: 248320, hiddenSize: 1024, numLayers: 24,
    numHeads: 8, numKVHeads: 2, headDim: 256, intermediateSize: 3584,
    routingType: 'dense', attentionMechanism: 'hybrid_linear', fullAttentionInterval: 4,
    contextLength: 262144, useMTP: true, mtpModules: 1, hasVision: true,
    specStatus: 'verified', specSourceUrl: 'https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json',
    specNote: 'Six full attention layers, eighteen linear attention layers and one MTP head.'
  },
  'qwen3.5_2b': {
    label: 'Qwen 3.5 2B', hfId: 'Qwen/Qwen3.5-2B',
    totalParamsB: 2.274069824, activeParamsB: 1.881825088, vocabSize: 248320, hiddenSize: 2048, numLayers: 24,
    numHeads: 8, numKVHeads: 2, headDim: 256, intermediateSize: 6144,
    routingType: 'dense', attentionMechanism: 'hybrid_linear', fullAttentionInterval: 4,
    contextLength: 262144, useMTP: true, mtpModules: 1, hasVision: true,
    specStatus: 'verified', specSourceUrl: 'https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/config.json',
    specNote: 'Six full attention layers, eighteen linear attention layers and one MTP head.'
  },
  'qwen3.5_4b': {
    label: 'Qwen 3.5 4B',
    hfId: 'Qwen/Qwen3.5-4B',
    totalParamsB: 4.66,
    activeParamsB: 4.205751296,
    vocabSize: 248320,
    hiddenSize: 2560,
    numLayers: 32,
    numHeads: 16,
    numKVHeads: 4,
    headDim: 256,
    intermediateSize: 9216,
    routingType: 'dense',
    attentionMechanism: 'hybrid_linear',
    fullAttentionInterval: 4,
    contextLength: 262144,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json',
    useMTP: true, mtpModules: 1, hasVision: true,
    specNote: 'config.json (text_config): 32 layers with full attention every 4th (8 full, 24 Gated DeltaNet), 16 Q / 4 KV heads at 256, 9216 FFN; 4.66B safetensors. Verified 2026-08-23.'
  },
  // Liquid LFM2.5 small (short-conv hybrids: 6 attention layers, the rest gated short convolutions)
  'lfm2.5_1.2b': {
    label: 'LFM 2.5 1.2B',
    hfId: 'LiquidAI/LFM2.5-1.2B-Instruct',
    totalParamsB: 1.17,
    vocabSize: 65536,
    hiddenSize: 2048,
    numLayers: 16,
    numHeads: 32,
    numKVHeads: 8,
    headDim: 64,
    intermediateSize: 12288,
    routingType: 'dense',
    architectureType: 'hybrid_ssm_transformer',
    attentionMechanism: 'hybrid_ssm',
    fullAttentionLayers: 6,
    contextLength: 128000,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct/blob/main/config.json',
    specNote: 'config.json: 16 layers (6 full attention, 10 short-conv), 32 Q / 8 KV heads at 64; 1.17B safetensors. Verified 2026-08-23.'
  },
  'lfm2.5_350m': {
    label: 'LFM 2.5 350M',
    hfId: 'LiquidAI/LFM2.5-350M',
    totalParamsB: 0.354,
    vocabSize: 65536,
    hiddenSize: 1024,
    numLayers: 16,
    numHeads: 16,
    numKVHeads: 8,
    headDim: 64,
    intermediateSize: 6656,
    routingType: 'dense',
    architectureType: 'hybrid_ssm_transformer',
    attentionMechanism: 'hybrid_ssm',
    fullAttentionLayers: 6,
    contextLength: 128000,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/LiquidAI/LFM2.5-350M/blob/main/config.json',
    specNote: 'config.json: 16 layers (6 full attention, 10 short-conv), 16 Q / 8 KV heads at 64; 0.354B safetensors. Verified 2026-08-23.'
  },
  'lfm2.5_230m': {
    label: 'LFM 2.5 230M',
    hfId: 'LiquidAI/LFM2.5-230M',
    totalParamsB: 0.23,
    vocabSize: 65536,
    hiddenSize: 1024,
    numLayers: 14,
    numHeads: 16,
    numKVHeads: 8,
    headDim: 64,
    intermediateSize: 2560,
    routingType: 'dense',
    architectureType: 'hybrid_ssm_transformer',
    attentionMechanism: 'hybrid_ssm',
    fullAttentionLayers: 6,
    contextLength: 128000,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/LiquidAI/LFM2.5-230M/blob/main/config.json',
    specNote: 'config.json: 14 layers (6 full attention, 8 short-conv), 16 Q / 8 KV heads at 64; 0.23B safetensors. Verified 2026-08-23.'
  },
  // Mistral Ministral 3 (3B dense with a vision tower in the checkpoint)
  'ministral_3_3b': {
    label: 'Ministral 3 3B',
    hfId: 'mistralai/Ministral-3-3B-Instruct-2512',
    totalParamsB: 3.85,
    vocabSize: 131072,
    hiddenSize: 3072,
    numLayers: 26,
    numHeads: 32,
    numKVHeads: 8,
    headDim: 128,
    intermediateSize: 9216,
    routingType: 'dense',
    attentionMechanism: 'grouped_query',
    contextLength: 262144,
    hasVision: true,
    nativeBytesPerParam: 1.05,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512/blob/main/config.json',
    specNote: 'config.json: 26 layers, 32 Q / 8 KV heads at 128, 9216 FFN; 3.85B safetensors including the vision tower, shipped FP8 (3.0B FP8 + 0.8B BF16). Verified 2026-08-23.'
  },
  // NVIDIA Nemotron Nano 9B v2 (Mamba2 hybrid: 4 attention layers in 56)
  'nemotron_nano_12b_v2': {
    label: 'Nemotron Nano 12B v2', hfId: 'nvidia/NVIDIA-Nemotron-Nano-12B-v2',
    totalParamsB: 12.310001152, vocabSize: 131072, hiddenSize: 5120, numLayers: 62,
    numHeads: 40, numKVHeads: 8, headDim: 128, intermediateSize: 20480,
    routingType: 'dense', architectureType: 'hybrid_ssm_transformer', attentionMechanism: 'hybrid_ssm',
    fullAttentionLayers: 6, contextLength: 131072, specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-12B-v2/blob/main/config.json',
    specNote: 'Six attention layers in the 62-block Mamba2, attention and MLP stack.'
  },
  'nemotron_nano_9b_v2': {
    label: 'Nemotron Nano 9B v2',
    hfId: 'nvidia/NVIDIA-Nemotron-Nano-9B-v2',
    totalParamsB: 8.89,
    vocabSize: 131072,
    hiddenSize: 4480,
    numLayers: 56,
    numHeads: 40,
    numKVHeads: 8,
    headDim: 128,
    intermediateSize: 15680,
    routingType: 'dense',
    architectureType: 'hybrid_ssm_transformer',
    attentionMechanism: 'hybrid_ssm',
    fullAttentionLayers: 4,
    contextLength: 131072,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2/blob/main/config.json',
    specNote: 'config.json: 56 layers, hybrid_override_pattern with 4 attention (*) layers, Mamba2 (M) and MLP (-) for the rest; 40 Q / 8 KV heads at 128; 8.89B safetensors. Verified 2026-08-23.'
  },
  // Arcee Trinity Mini (26B MoE, 3B active; sliding-window mix with global attention every 4th layer)
  'trinity_mini': {
    label: 'Trinity Mini 26B A3B',
    hfId: 'arcee-ai/Trinity-Mini',
    totalParamsB: 26.1,
    activeParamsB: 3,
    vocabSize: 200192,
    hiddenSize: 2048,
    numLayers: 32,
    numHeads: 32,
    numKVHeads: 4,
    headDim: 128,
    intermediateSize: 6144,
    moeIntermediateSize: 1024,
    isMoE: true,
    numExperts: 128,
    activeExperts: 8,
    routingType: 'moe',
    attentionMechanism: 'sliding_window',
    slidingWindow: 2048,
    fullAttentionLayers: 8,
    contextLength: 131072,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/arcee-ai/Trinity-Mini/blob/main/config.json',
    specNote: 'config.json: 32 layers (global attention every 4th, 2048 sliding window elsewhere; 2 dense layers), 32 Q / 4 KV heads at 128, 128 experts with 8 routed + 1 shared; 26.1B safetensors, model card says 3B active. Verified 2026-08-23.'
  },
  'lfm2.5_2.6b': {
    label: 'LFM 2.5 2.6B',
    hfId: 'LiquidAI/LFM2.5-2.6B',
    totalParamsB: 2.6,
    vocabSize: 65536,
    hiddenSize: 2048,
    numLayers: 30,
    numHeads: 32,
    numKVHeads: 8,
    headDim: 64,
    intermediateSize: 10752,
    routingType: 'dense',
    architectureType: 'hybrid_ssm_transformer',
    attentionMechanism: 'hybrid_ssm',
    fullAttentionLayers: 6,
    contextLength: 131072,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/LiquidAI/LFM2.5-2.6B/blob/main/config.json',
    specNote: 'Liquid config (Jul 2026): 30 layers mixing gated short-convolution blocks with 6 grouped-query attention layers (32 query / 8 KV heads at head_dim 64), 10752 FFN, tied 128K-token embeddings, 128K context.'
  },
  // Arctic (Snowflake MoE)
  'arctic_480b': {
    totalParamsB: 480,
    hiddenSize: 7168,
    numLayers: 128,
    numHeads: 56,
    numKVHeads: 8,
    isMoE: true,
    numExperts: 128,
    activeExperts: 2,
    activeParamsB: 17
  },
  // Falcon 2 Family
  'falcon2_180b': {
    totalParamsB: 180,
    hiddenSize: 14848,
    numLayers: 80,
    numHeads: 232,
    numKVHeads: 8
  },
  'falcon2_11b': {
    totalParamsB: 11,
    hiddenSize: 4096,
    numLayers: 60,
    numHeads: 32,
    numKVHeads: 8,
    hasVision: true
  },
  // StarCoder 2
  'starcoder2_15b': {
    totalParamsB: 15,
    hiddenSize: 6144,
    numLayers: 40,
    numHeads: 48,
    numKVHeads: 4,
    contextLength: 16000
  },
  'starcoder2_7b': {
    totalParamsB: 7,
    hiddenSize: 4608,
    numLayers: 32,
    numHeads: 36,
    numKVHeads: 4,
    contextLength: 16000
  },
  'starcoder2_3b': {
    totalParamsB: 3,
    hiddenSize: 3072,
    numLayers: 30,
    numHeads: 24,
    numKVHeads: 2,
    contextLength: 16000
  },
  // Jamba (AI21 Mamba-Transformer Hybrid)
  'jamba_1.5_large_398b': {
    totalParamsB: 398,
    hiddenSize: 8192,
    numLayers: 88,
    numHeads: 64,
    numKVHeads: 8,
    isMoE: true,
    numExperts: 16,
    activeExperts: 2,
    activeParamsB: 94,
    contextLength: 256000,
    isMambaHybrid: true
  },
  'jamba_1.5_mini_52b': {
    totalParamsB: 52,
    hiddenSize: 4096,
    numLayers: 60,
    numHeads: 32,
    numKVHeads: 8,
    isMoE: true,
    numExperts: 16,
    activeExperts: 2,
    activeParamsB: 12,
    contextLength: 256000,
    isMambaHybrid: true
  },
  // OLMo (AI2 Open Models)
  'olmo2_13b': {
    totalParamsB: 13,
    hiddenSize: 5120,
    numLayers: 40,
    numHeads: 40,
    numKVHeads: 40
  },
  'olmo2_7b': {
    totalParamsB: 7,
    hiddenSize: 4096,
    numLayers: 32,
    numHeads: 32,
    numKVHeads: 32
  },
  // Mistral Small (24B)
  'mistral_small_24b': {
    totalParamsB: 24,
    vocabSize: 131072,
    hiddenSize: 5120,
    numLayers: 56,
    numHeads: 32,
    numKVHeads: 8
  },
  // Qwen3 MoE
  'qwen3_235b_moe': {
    label: 'Qwen 3 235B A22B',
    totalParamsB: 235,
    vocabSize: 151936,
    hiddenSize: 5120,
    numLayers: 94,
    numHeads: 64,
    numKVHeads: 4,
    isMoE: true,
    numExperts: 128,
    activeExperts: 8,
    activeParamsB: 22,
    routingType: 'moe',
    attentionMechanism: 'grouped_query'
  },
  // MiniMax M2 Family
  'minimax_m2': {
    label: 'MiniMax M2 230B A10B',
    totalParamsB: 230,
    vocabSize: 200064,
    hiddenSize: 3072,
    numLayers: 62,
    numHeads: 48,
    numKVHeads: 8,
    intermediateSize: 1536,
    isMoE: true,
    numExperts: 256,
    activeExperts: 8,
    activeParamsB: 10,
    routingType: 'moe',
    attentionMechanism: 'grouped_query',
    contextLength: 196608
  },
  'minimax_m2.5': {
    label: 'MiniMax M2.5 229B A10B',
    totalParamsB: 229,
    vocabSize: 200064,
    hiddenSize: 3072,
    numLayers: 62,
    numHeads: 48,
    numKVHeads: 8,
    intermediateSize: 1536,
    isMoE: true,
    numExperts: 256,
    activeExperts: 8,
    activeParamsB: 10,
    routingType: 'moe',
    attentionMechanism: 'grouped_query',
    contextLength: 196608
  },
  'minimax_m2.7': {
    label: 'MiniMax M2.7 229B A10B',
    hfId: 'MiniMaxAI/MiniMax-M2.7',
    totalParamsB: 229,
    vocabSize: 200064,
    hiddenSize: 3072,
    headDim: 128,
    numLayers: 62,
    numHeads: 48,
    numKVHeads: 8,
    intermediateSize: 1536,
    isMoE: true,
    numExperts: 256,
    activeExperts: 8,
    activeParamsB: 10,
    routingType: 'moe',
    attentionMechanism: 'grouped_query',
    useMTP: true,
    mtpModules: 3,
    contextLength: 204800
  },
  'minimax_m3': {
    label: 'MiniMax M3 428B A23B',
    hfId: 'MiniMaxAI/MiniMax-M3',
    totalParamsB: 428,
    vocabSize: 200064,
    hiddenSize: 6144,
    headDim: 128,
    numLayers: 60,
    numHeads: 64,
    numKVHeads: 4,
    intermediateSize: 3072,
    isMoE: true,
    numExperts: 128,
    activeExperts: 4,
    activeParamsB: 23,
    routingType: 'moe',
    architectureType: 'multimodal_transformer',
    attentionMechanism: 'hybrid_linear',
    hasVision: true,
    useMTP: true,
    mtpModules: 7,
    contextLength: 1048576
  },
  // NVIDIA Nemotron 3 Family
  'nemotron3_nano_4b': {
    label: 'Nemotron 3 Nano 4B',
    hfId: 'nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16',
    totalParamsB: 4,
    hiddenSize: 3136,
    numLayers: 42,
    numHeads: 40,
    numKVHeads: 8,
    headDim: 128,
    intermediateSize: 12544,
    architectureType: 'hybrid_ssm_transformer',
    attentionMechanism: 'hybrid_ssm',
    fullAttentionLayers: 4,
    contextLength: 262144
  },
  'nemotron3_nano_30b_a3b': {
    label: 'Nemotron 3 Nano 30B A3.5B',
    hfId: 'nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16',
    totalParamsB: 30,
    vocabSize: 131072,
    hiddenSize: 2688,
    numLayers: 52,
    numHeads: 32,
    numKVHeads: 2,
    headDim: 128,
    intermediateSize: 1856,
    isMoE: true,
    numExperts: 128,
    activeExperts: 6,
    activeParamsB: 3.5,
    routingType: 'moe',
    architectureType: 'hybrid_ssm_transformer',
    attentionMechanism: 'hybrid_ssm',
    fullAttentionLayers: 6,
    contextLength: 262144
  },
  'nemotron3.5_lightning_30b_a3b': {
    label: 'Nemotron 3.5 Lightning 30B A3B',
    hfId: 'nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16',
    totalParamsB: 30,
    vocabSize: 131072,
    hiddenSize: 2688,
    numLayers: 52,
    numHeads: 32,
    numKVHeads: 2,
    headDim: 128,
    intermediateSize: 1856,
    isMoE: true,
    numExperts: 128,
    activeExperts: 6,
    activeParamsB: 3,
    moeIntermediateSize: 1856,
    routingType: 'moe',
    architectureType: 'hybrid_ssm_transformer',
    attentionMechanism: 'hybrid_ssm',
    fullAttentionLayers: 6,
    useMTP: true,
    mtpModules: 1,
    contextLength: 262144,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/blob/main/config.json',
    specNote: 'NVIDIA config (Aug 2026): 52 hybrid Mamba-2 / MoE / attention layers, 32 query / 2 KV heads at head_dim 128, 128 routed experts with top-6 routing plus a 3712-wide shared expert, one MTP layer, 262K context. Also published as NVFP4.'
  },
  'nemotron3_super_120b_a12b': {
    label: 'Nemotron 3 Super 120B A12B',
    hfId: 'nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16',
    totalParamsB: 120,
    vocabSize: 131072,
    hiddenSize: 4096,
    numLayers: 88,
    numHeads: 32,
    numKVHeads: 2,
    headDim: 128,
    intermediateSize: 2688,
    isMoE: true,
    numExperts: 512,
    activeExperts: 22,
    activeParamsB: 12,
    routingType: 'moe',
    architectureType: 'hybrid_ssm_transformer',
    attentionMechanism: 'hybrid_ssm',
    fullAttentionLayers: 8,
    useMTP: true,
    mtpModules: 1,
    contextLength: 1048576
  },
  'nemotron3_ultra_550b_a55b': {
    label: 'Nemotron 3 Ultra 550B A55B',
    hfId: 'nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16',
    totalParamsB: 550,
    vocabSize: 131072,
    hiddenSize: 8192,
    numLayers: 108,
    numHeads: 64,
    numKVHeads: 2,
    headDim: 128,
    intermediateSize: 5120,
    isMoE: true,
    numExperts: 512,
    activeExperts: 22,
    activeParamsB: 55,
    routingType: 'moe',
    architectureType: 'hybrid_ssm_transformer',
    attentionMechanism: 'hybrid_ssm',
    fullAttentionLayers: 12,
    useMTP: true,
    mtpModules: 1,
    contextLength: 1048576
  },
  // Video Generation Models
  'sora_est': {
    totalParamsB: 3,
    hiddenSize: 2048,
    numLayers: 48,
    numHeads: 16,
    isVideoGen: true,
    flopsPerSecondVideo: 100e12
  },
  'runway_gen3': {
    totalParamsB: 2.5,
    hiddenSize: 1920,
    numLayers: 36,
    numHeads: 16,
    isVideoGen: true,
    flopsPerSecondVideo: 80e12
  },
  // Audio Models
  'whisper_large_v3': {
    totalParamsB: 1.5,
    hiddenSize: 1280,
    numLayers: 32,
    numHeads: 20,
    isAudioModel: true
  },
  'musicgen_large': {
    totalParamsB: 3.3,
    hiddenSize: 2048,
    numLayers: 48,
    numHeads: 32,
    isAudioModel: true
  },
  // EXO-supported models
  'kimi_k3': {
    label: 'Kimi K3 2.8T A104B',
    organization: 'Moonshot AI',
    hfId: 'moonshotai/Kimi-K3',
    apiModelId: 'kimi-k3',
    totalParamsB: 2800,
    vocabSize: 163840,
    hiddenSize: 7168,
    numLayers: 93,
    numHeads: 96,
    numKVHeads: 96,
    headDim: 128,
    intermediateSize: 33792,
    isMoE: true,
    numExperts: 896,
    activeExperts: 16,
    activeParamsB: 104,
    moeIntermediateSize: 3072,
    routingType: 'moe',
    architectureType: 'multimodal_transformer',
    attentionMechanism: 'hybrid_linear',
    hasHybridLinearAttention: true,
    fullAttentionInterval: 4,
    hasVision: true,
    modelType: 'multimodal-moe',
    contextLength: 1048576,
    nativeWeightFormat: 'MXFP4',
    nativeBytesPerParam: 0.56,
    specStatus: 'verified',
    specSourceUrl: 'https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json',
    specNote: 'Moonshot config (weights public Jul 2026): 93 layers mixing Kimi Delta Attention with full MLA every fourth layer (kv_lora_rank 512), 96 heads, 896 experts with top-16 routing plus 2 shared experts at 3072 FFN, 1M context, 27-layer vision tower, MXFP4 native weights. 2.8T total / 104B active follow the Moonshot announcement; the config-derived total is ambiguous because of MXFP4 packing.'
  },
  'kimi_k2': {
    label: 'Kimi K2 1T A32B',
    totalParamsB: 1000,
    vocabSize: 163840,
    hiddenSize: 7168,
    numLayers: 61,
    numHeads: 64,
    numKVHeads: 64,
    intermediateSize: 18432,
    isMoE: true,
    numExperts: 384,
    activeExperts: 8,
    activeParamsB: 32,
    routingType: 'moe',
    attentionMechanism: 'mla',
    contextLength: 128000
  },
  'kimi_k2.7_code': {
    label: 'Kimi K2.7 Code 1T A32B',
    hfId: 'moonshotai/Kimi-K2.7-Code',
    totalParamsB: 1000,
    vocabSize: 163840,
    hiddenSize: 7168,
    numLayers: 61,
    numHeads: 64,
    numKVHeads: 64,
    intermediateSize: 18432,
    isMoE: true,
    numExperts: 384,
    activeExperts: 8,
    activeParamsB: 32,
    routingType: 'moe',
    attentionMechanism: 'mla',
    contextLength: 262144
  },
  'kimi_k2.6': {
    label: 'Kimi K2.6 1T A32B',
    hfId: 'moonshotai/Kimi-K2.6',
    totalParamsB: 1000,
    vocabSize: 163840,
    hiddenSize: 7168,
    numLayers: 61,
    numHeads: 64,
    numKVHeads: 64,
    intermediateSize: 18432,
    isMoE: true,
    numExperts: 384,
    activeExperts: 8,
    activeParamsB: 32,
    routingType: 'moe',
    attentionMechanism: 'mla',
    contextLength: 262144
  },
  'kimi_k2.5': {
    label: 'Kimi K2.5 1T A32B',
    totalParamsB: 1000,
    vocabSize: 163840,
    hiddenSize: 7168,
    numLayers: 61,
    numHeads: 64,
    numKVHeads: 64,
    intermediateSize: 18432,
    isMoE: true,
    numExperts: 384,
    activeExperts: 8,
    activeParamsB: 32,
    routingType: 'moe',
    attentionMechanism: 'mla',
    contextLength: 262144,
    hasVision: true
  },
  'llava_1.5_7b': {
    totalParamsB: 7,
    hiddenSize: 4096,
    numLayers: 32,
    numHeads: 32,
    hasVision: true
  },
  'llava_1.5_13b': {
    totalParamsB: 13,
    hiddenSize: 5120,
    numLayers: 40,
    numHeads: 40,
    hasVision: true
  }
};

const XE1_265K = 'Intel Core Ultra 7 265K (Xe-LPG)';
// Windows, 32,768 reserved, one fresh request per process, 64 outputs,
// FP16 KV and no speculation. Prose and code only. Each row is first-file
// bytes, two [prompt tokens, prompt ms, decode steps, decode ms] tuples
// and one separate [prompt tokens, decode steps, decode ms] validation run.
// Source: b70-optimization-lab/arcane/tests/xe_lpg_265k/measurements.json
const XE1_RUNS = {
    'Qwen/Qwen4-35B-A3B': ['UD-Q4_K_XL',24719106144,[48,1445.33,63,6596.27],[50,1590.38,63,6607.61],[342,63,6711.72]],
    'google/gemma-4-E4B-it': ['Q8_0',8192951456,[34,1327.36,63,9901.31],[37,1498.71,63,10193.62],[327,63,8909.01]],
    'google/gemma-4-12B-it': ['Q8_0',12669645728,[34,3241.41,63,20953.79],[37,3666.35,63,20557.54],[327,63,22978.77]],
    'meta-models/Muse-Glimmer-1.5-30B': ['INT4-Q4_K',15686273440,[166,19813.36,63,21213.28],[168,19930.26,63,18283.57],[444,63,18781.45]]
};

// These observations have a different scope from a full-window forecast.
// Keep them separate from the generic score, expected speed and ceiling.
function xe1Reference(model,format,firstFileBytes) {
    if (!Object.hasOwn(XE1_RUNS,model)) return null;
    const [label,bytes,...rows]=XE1_RUNS[model];
    if (format!==label || (firstFileBytes!=null && firstFileBytes!==bytes)) return null;
    const [testTokens,testSteps,testMs]=rows.pop();
    const estimate=1000*(rows[0][2]+rows[1][2])/(rows[0][3]+rows[1][3]);
    const heldOut=1000*testSteps/testMs;
    const range=values=>values.map(v=>Number(v.toFixed(2))).sort((a,b)=>a-b);
    return {model,format,firstFileBytes:bytes,reservedTokens:32768,outputTokens:64,
        estimatedDecodeTokS:Number(estimate.toFixed(2)),validation:{promptTokens:testTokens,
            observedDecodeTokS:Number(heldOut.toFixed(2)),errorPercent:Number((100*(estimate/heldOut-1)).toFixed(2))},
        promptTokens:range(rows.map(r=>r[0])),
        prefillTokS:range(rows.map(r=>1000*r[0]/r[1])),
        decodeTokS:range(rows.map(r=>1000*r[2]/r[3]))};
}

const DEVICE_TEMPLATES = {
  // NVIDIA GPUs (High-End to Low-End)
  'B200': {
    name: 'NVIDIA B200',
    memoryGB: 180,
    localBandwidthGBps: 8000,
    networkBandwidthGBps: 900,
    computeTFlops: {
      'float32': 75,
      'float16': 4500,
      'bfloat16': 4500,
      'fp8': 9000,
      'int8': 9000,
      'q4': 9000
    },
    powerWatts: 1000,
    sourceUrl: 'https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory/latest/components.html',
    specStatus: 'verified',
    specNote: '180 GB HBM3e and up to 8 TB/s are NVIDIA HGX specifications; compute values use dense per-GPU headline rates.',
    type: 'GPU'
  },
  'B300': {
    name: 'NVIDIA B300 Blackwell Ultra',
    memoryGB: 288,
    localBandwidthGBps: 8000,
    networkBandwidthGBps: 900,
    computeTFlops: {
      'float32': 75,
      'float16': 4500,
      'bfloat16': 4500,
      'fp8': 9000,
      'int8': 9000,
      'q4': 13500
    },
    sourceUrl: 'https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory/latest/components.html',
    specStatus: 'verified',
    specNote: '288 GB HBM3e and up to 8 TB/s are NVIDIA HGX specifications; low-bit rates are dense per-GPU planning values.',
    type: 'GPU'
  },
  'H100': {
    name: 'NVIDIA H100 SXM 80GB',
    memoryGB: 80,
    localBandwidthGBps: 3350,
    networkBandwidthGBps: 450,
    computeTFlops: {
      'float32': 500,
      'float16': 989,
      'bfloat16': 989,
      'int8': 1979,
      'q4': 2500
    },
    sourceUrl: 'https://www.nvidia.com/en-us/data-center/h100/',
    specStatus: 'verified',
    specNote: 'This preset represents the 80 GB SXM model at 3.35 TB/s, not an unpublished 120 GB variant.',
    type: 'GPU'
  },
  'H200': {
    name: 'NVIDIA H200',
    memoryGB: 141,
    localBandwidthGBps: 4800,
    networkBandwidthGBps: 450,
    computeTFlops: {
      'float32': 500,
      'float16': 989,
      'bfloat16': 989,
      'int8': 1979,
      'q4': 2960
    },
    type: 'GPU'
  },
  'A100': {
    name: 'NVIDIA A100',
    memoryGB: 80,
    localBandwidthGBps: 1935,
    networkBandwidthGBps: 300,
    computeTFlops: {
      'float32': 19.5,
      'float16': 312,
      'bfloat16': 312,
      'int8': 624,
      'q4': 312
    },
    powerWatts: 300,
    sourceUrl: 'https://www.nvidia.com/en-us/data-center/a100/',
    specStatus: 'verified',
    specNote: 'Checked 2026-12-12. 80 GB PCIe card with NVLink bridge. NVIDIA specifies 19.5 FP32 TFLOPS and 156 TF32 TFLOPS. Tensor rates exclude sparsity. Q4 uses FP16 compute.',
    type: 'GPU'
  },
  'RTX 6000': {
    name: 'NVIDIA RTX 6000 Ada',
    memoryGB: 48,
    localBandwidthGBps: 960,
    networkBandwidthGBps: 100 / 8,
    computeTFlops: {
      'float32': 91.1,
      'float16': 364.2,
      'bfloat16': 364.2,
      'fp8': 728.5,
      'int8': 728.5,
      'q4': 728.5
    },
    sourceUrl: 'https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/proviz-print-rtx6000-datasheet-web-2504660.pdf',
    specStatus: 'verified',
    specNote: '48 GB and 960 GB/s are NVIDIA specifications; low-bit inference varies by kernel and quantization format.',
    type: 'GPU'
  },
  'RTX PRO 6000 Blackwell': {
    name: 'NVIDIA RTX PRO 6000 Blackwell',
    memoryGB: 96,
    localBandwidthGBps: 1792,
    networkBandwidthGBps: 64,
    pcieGeneration: 5,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 120,
      'float16': 500,     // dense FP16 tensor rate; NVIDIA's 1,000 / 4,000 headline figures include sparsity
      'bfloat16': 500,
      'int8': 1000,
      'fp8': 1000,
      'q4': 2000
    },
    type: 'GPU'
  },
  'RTX PRO 6000 Blackwell Max-Q': {
    name: 'NVIDIA RTX PRO 6000 Blackwell Max-Q',
    memoryGB: 96,
    localBandwidthGBps: 1792,
    networkBandwidthGBps: 64,
    pcieGeneration: 5,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 110,
      'float16': 440,     // dense; the 3,511 "AI TOPS" figure is sparse FP4
      'bfloat16': 440,
      'int8': 880,
      'fp8': 880,
      'q4': 1760
    },
    powerWatts: 300,      // same silicon as the 600 W Workstation card, clocked for 300 W
    sourceUrl: 'https://www.nvidia.com/en-sg/products/workstations/professional-desktop-gpus/rtx-pro-6000-max-q',
    specStatus: 'verified',
    specNote: '96 GB GDDR7 ECC and 110 TFLOPS FP32 are NVIDIA specifications; tensor rates are the dense halves of the sparse "AI TOPS" headline (verified 2026-08-26).',
    type: 'GPU'
  },
  'RTX PRO 5000 Blackwell 72GB': {
    name: 'NVIDIA RTX PRO 5000 Blackwell (72GB)',
    memoryGB: 72,
    localBandwidthGBps: 1344,
    networkBandwidthGBps: 64,
    pcieGeneration: 5,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 65,
      'float16': 258,     // dense; NVIDIA quotes 2,064 sparse FP4 "AI TOPS"
      'bfloat16': 258,
      'int8': 516,
      'fp8': 516,
      'q4': 1032
    },
    powerWatts: 300,
    sourceUrl: 'https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-5000/',
    specStatus: 'verified',
    specNote: '72 GB GDDR7 ECC on a 512-bit bus (1,344 GB/s), released 2025-12-22 with the same GB202 configuration as the 48 GB card. Tensor rates are the dense halves of the sparse AI TOPS headline (verified 2026-08-26).',
    type: 'GPU'
  },
  'RTX PRO 5000 Blackwell': {
    name: 'NVIDIA RTX PRO 5000 Blackwell (48GB)',
    memoryGB: 48,
    localBandwidthGBps: 1344,
    networkBandwidthGBps: 64,
    pcieGeneration: 5,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 65,
      'float16': 258,
      'bfloat16': 258,
      'int8': 516,
      'fp8': 516,
      'q4': 1032
    },
    powerWatts: 300,
    sourceUrl: 'https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-5000/',
    specStatus: 'verified',
    specNote: '48 GB GDDR7 ECC, 512-bit, 1,344 GB/s, 14,080 CUDA cores. Tensor rates are dense (verified 2026-08-26).',
    type: 'GPU'
  },
  'RTX PRO 4500 Blackwell': {
    name: 'NVIDIA RTX PRO 4500 Blackwell',
    memoryGB: 32,
    localBandwidthGBps: 896,
    networkBandwidthGBps: 64,
    pcieGeneration: 5,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 51,
      'float16': 203,
      'bfloat16': 203,
      'int8': 405,
      'fp8': 405,
      'q4': 808
    },
    powerWatts: 200,
    sourceUrl: 'https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-4500/',
    specStatus: 'verified',
    specNote: '32 GB GDDR7 ECC, 256-bit, 896 GB/s, 10,496 CUDA cores. Tensor rates are dense (verified 2026-08-26).',
    type: 'GPU'
  },
  'RTX PRO 4000 Blackwell': {
    name: 'NVIDIA RTX PRO 4000 Blackwell',
    memoryGB: 24,
    localBandwidthGBps: 672,
    networkBandwidthGBps: 64,
    pcieGeneration: 5,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 40,
      'float16': 161,
      'bfloat16': 161,
      'int8': 323,
      'fp8': 323,
      'q4': 645
    },
    powerWatts: 145,
    sourceUrl: 'https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-4000/',
    specStatus: 'verified',
    specNote: '24 GB GDDR7 ECC, 192-bit, 672 GB/s, 8,960 CUDA cores, single slot. Tensor rates are dense (verified 2026-08-26).',
    type: 'GPU'
  },
  'RTX 5090 SUPRIM SOC': {
    name: 'MSI GeForce RTX 5090 SUPRIM SOC',
    memoryGB: 32,
    localBandwidthGBps: 1792,
    networkBandwidthGBps: 64,
    pcieGeneration: 5,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 111.6,
      'float16': 223.3,
      'bfloat16': 223.3,
      'fp8': 446.5,
      'int8': 893.1,
      'q4': 1786.1
    },
    powerWatts: 600,
    sourceUrl: 'https://www.msi.com/Graphics-Card/GeForce-RTX-5090-32G-SUPRIM-SOC/Specification',
    specStatus: 'verified',
    specNote: 'Verified 2026-09-05: MSI Gaming-mode boost 2565 MHz, 21760 CUDA cores, 600 W, 1792 GB/s. Dense tensor peaks derived from NVIDIA Blackwell SM rates at this clock, with FP32 accumulation for FP16/BF16/FP8 and no sparsity.',
    type: 'GPU'
  },
  'RTX 5090': {
    name: 'NVIDIA RTX 5090',
    memoryGB: 32,
    localBandwidthGBps: 1792,    // GDDR7: 28 Gbps x 512-bit
    networkBandwidthGBps: 64,
    pcieGeneration: 5,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 104.8,
      'float16': 209.5,
      'bfloat16': 209.5,
      'fp8': 419,
      'int8': 838,
      'q4': 1676
    },
    powerWatts: 575,
    sourceUrl: 'https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf',
    specStatus: 'verified',
    specNote: 'NVIDIA Blackwell whitepaper tables 3-6, verified 2026-09-05. Dense FP16/BF16/FP8 tensor rates use FP32 accumulation; INT8 and FP4 exclude sparsity. FP32 is shader throughput.',
    type: 'GPU'
  },
  'RTX 5080': {
    name: 'NVIDIA RTX 5080',
    memoryGB: 16,
    localBandwidthGBps: 960,     // GDDR7: 30 Gbps x 256-bit
    networkBandwidthGBps: 64,
    pcieGeneration: 5,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 56.3,
      'float16': 112.6,
      'bfloat16': 112.6,
      'fp8': 225.1,
      'int8': 450.2,
      'q4': 900.4
    },
    powerWatts: 360,
    sourceUrl: 'https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf',
    specStatus: 'verified',
    specNote: 'NVIDIA Blackwell whitepaper tables 3-6, verified 2026-09-05. Dense FP16/BF16/FP8 tensor rates use FP32 accumulation; INT8 and FP4 exclude sparsity. FP32 is shader throughput.',
    type: 'GPU'
  },
  'RTX 5070 Ti': {
    name: 'NVIDIA RTX 5070 Ti',
    memoryGB: 16,
    localBandwidthGBps: 896,     // GDDR7
    networkBandwidthGBps: 64,
    pcieGeneration: 5,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 43.9,
      'float16': 87.9,
      'bfloat16': 87.9,
      'fp8': 175.8,
      'int8': 351.5,
      'q4': 703
    },
    powerWatts: 300,
    sourceUrl: 'https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf',
    specStatus: 'verified',
    specNote: 'NVIDIA Blackwell whitepaper tables 3-6, verified 2026-09-05. Dense FP16/BF16/FP8 tensor rates use FP32 accumulation; INT8 and FP4 exclude sparsity. FP32 is shader throughput.',
    type: 'GPU'
  },
  'RTX 5070': {
    name: 'NVIDIA RTX 5070',
    memoryGB: 12,
    localBandwidthGBps: 672,     // GDDR7
    networkBandwidthGBps: 64,
    pcieGeneration: 5,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 30.9,
      'float16': 61.7,
      'bfloat16': 61.7,
      'fp8': 123.5,
      'int8': 246.9,
      'q4': 493.9
    },
    powerWatts: 250,
    sourceUrl: 'https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf',
    specStatus: 'verified',
    specNote: 'NVIDIA Blackwell whitepaper tables 3-6, verified 2026-09-05. Dense FP16/BF16/FP8 tensor rates use FP32 accumulation; INT8 and FP4 exclude sparsity. FP32 is shader throughput.',
    type: 'GPU'
  },
  'RTX 5060 Ti 16GB': {
    name: 'NVIDIA RTX 5060 Ti 16GB',
    memoryGB: 16,
    localBandwidthGBps: 448,     // GDDR7: 28 Gbps x 128-bit
    networkBandwidthGBps: 32,
    pcieGeneration: 5,
    pcieLanes: 8,
    computeTFlops: {
      'float32': 23.7,
      'float16': 47.4,
      'bfloat16': 47.4,
      'fp8': 94.8,
      'int8': 189.6,
      'q4': 379.2
    },
    powerWatts: 180,
    sourceUrl: 'https://www.nvidia.com/en-us/geforce/graphics-cards/compare/',
    specStatus: 'verified',
    specNote: 'Verified 2026-09-05: NVIDIA 4608 CUDA cores at 2.57 GHz, 448 GB/s, 180 W. Dense tensor rates derived from the Blackwell SM ratios: FP16/BF16 2x shader FP32, FP8 4x (FP32 accumulation), INT8 8x, FP4 16x; no sparsity.',
    type: 'GPU'
  },
  'RTX 5060 Ti 8GB': {
    name: 'NVIDIA RTX 5060 Ti 8GB',
    memoryGB: 8,
    localBandwidthGBps: 448,     // GDDR7: 28 Gbps x 128-bit
    networkBandwidthGBps: 32,
    pcieGeneration: 5,
    pcieLanes: 8,
    computeTFlops: {
      'float32': 23.7,
      'float16': 47.4,
      'bfloat16': 47.4,
      'fp8': 94.8,
      'int8': 189.6,
      'q4': 379.2
    },
    powerWatts: 180,
    sourceUrl: 'https://www.nvidia.com/en-us/geforce/graphics-cards/compare/',
    specStatus: 'verified',
    specNote: 'Verified 2026-09-05: NVIDIA 4608 CUDA cores at 2.57 GHz, 448 GB/s, 180 W. Dense tensor rates derived from the Blackwell SM ratios: FP16/BF16 2x shader FP32, FP8 4x (FP32 accumulation), INT8 8x, FP4 16x; no sparsity.',
    type: 'GPU'
  },
  'DGX Spark': {
    name: 'DGX Spark (legacy alias)',
    memoryGB: 128,
    localBandwidthGBps: 273,
    networkBandwidthGBps: 200/8,
    computeTFlops: {
      'float32': 30,
      'float16': 120,
      'int8': 240,
      'q4': 480                          // dense NVFP4, matching the current DGX Spark template
    },
    hidden: true,
    type: 'GPU'
  },
  'RTX 4090': {
    name: 'NVIDIA RTX 4090',
    memoryGB: 24,
    localBandwidthGBps: 1008,
    networkBandwidthGBps: 32,
    pcieGeneration: 4,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 82.6,
      'float16': 165.2,
      'bfloat16': 165.2,
      'fp8': 330.3,
      'int8': 660.6,
      'q4': 165.2
    },
    powerWatts: 450,
    sourceUrl: 'https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf',
    specStatus: 'verified',
    specNote: 'Checked 2026-12-12. NVIDIA reference design. FP16, BF16 and FP8 use dense tensor rates with FP32 accumulation. Q4 uses FP16 compute.',
    type: 'GPU'
  },
  'RTX 4080 Super': {
    name: 'NVIDIA RTX 4080 Super',
    memoryGB: 16,
    localBandwidthGBps: 736,     // GDDR6X: 23 Gbps x 256-bit
    networkBandwidthGBps: 32,
    pcieGeneration: 4,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 52,
      'float16': 104,
      'bfloat16': 104,
      'int8': 208,
      'q4': 312
    },
    type: 'GPU'
  },
  'RTX 4080': {
    name: 'NVIDIA RTX 4080',
    memoryGB: 16,
    localBandwidthGBps: 717,     // GDDR6X: 22.4 Gbps x 256-bit
    networkBandwidthGBps: 32,
    pcieGeneration: 4,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 49,
      'float16': 98,
      'bfloat16': 98,
      'int8': 196,
      'q4': 294
    },
    type: 'GPU'
  },
  'RTX 4070 Ti Super': {
    name: 'NVIDIA RTX 4070 Ti Super',
    memoryGB: 16,
    localBandwidthGBps: 672,     // GDDR6X: 21 Gbps x 256-bit
    networkBandwidthGBps: 32,
    pcieGeneration: 4,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 44.1,
      'float16': 88.2,
      'bfloat16': 88.2,
      'fp8': 176.4,
      'int8': 352.8,
      'q4': 88.2 // Weight-only Q4 dequantizes to FP16; Ada has no native FP4.
    },
    powerWatts: 285,
    sourceUrl: 'https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4070-family/',
    specStatus: 'verified',
    specNote: 'Verified 2026-09-05: 16 GB, 672 GB/s, 285 W, 8448 CUDA cores at 2.61 GHz. Dense tensor rates derived from Ada SM ratios: FP16/BF16 2x and FP8 4x shader FP32 with FP32 accumulation; INT8 8x, without sparsity. Q4 uses FP16 compute.',
    type: 'GPU'
  },
  'Titan RTX + NVMe Gen3': {
    name: 'Titan RTX + NVMe Gen3',
    memoryGB: 4000,
    localBandwidthGBps: 3.5,
    networkBandwidthGBps: 1 / 8,
    computeTFlops: {
      'float32': 16.3,
      'float16': 32.6,
      'int8': 65.2,
      'q4': 98
    },
    type: 'GPU/NVMe'
  },
  'RTX 4070': {
    name: 'RTX 4070',
    memoryGB: 12,
    localBandwidthGBps: 504,
    networkBandwidthGBps: 32,
    computeTFlops: {
      'float32': 29.1,
      'float16': 58.3,
      'bfloat16': 58.3,
      'fp8': 116.6,
      'int8': 233.2,
      'q4': 58.3
    },
    powerWatts: 200,
    sourceUrl: 'https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf',
    specStatus: 'verified',
    specNote: 'Checked 2026-12-12. NVIDIA reference design. FP16, BF16 and FP8 use dense tensor rates with FP32 accumulation. Q4 uses FP16 compute.',
    type: 'GPU'
  },
  'RTX 4060': {
    name: 'NVIDIA RTX 4060 8GB',
    memoryGB: 8,
    localBandwidthGBps: 272,
    networkBandwidthGBps: 16,
    computeTFlops: {
      'float32': 15,
      'float16': 30,
      'bfloat16': 30,
      'int8': 60,
      'q4': 90
    },
    type: 'GPU'
  },
  'RTX 4060 Mobile': {
    name: 'NVIDIA RTX 4060 Mobile 8GB',
    memoryGB: 8,
    localBandwidthGBps: 168,
    networkBandwidthGBps: 8,
    computeTFlops: {
      'float32': 10,
      'float16': 20,
      'bfloat16': 20,
      'int8': 40,
      'q4': 60
    },
    type: 'Mobile GPU'
  },
  'RTX 3090 Ti': {
    name: 'NVIDIA RTX 3090 Ti 24GB',
    memoryGB: 24,
    localBandwidthGBps: 1008,
    networkBandwidthGBps: 32,
    pcieGeneration: 4,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 40,
      'float16': 160,
      'bfloat16': 160,
      'int8': 320,
      'q4': 320
    },
    powerWatts: 450,
    sourceUrl: 'https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3090-3090ti/',
    specStatus: 'verified',
    specNote: 'Ampere: FP16/BF16 are dense tensor-core rates (4x FP32), which is what the dequantized prefill GEMMs run at; INT8 is 2x that. No FP8 units.',
    type: 'GPU'
  },
  'RTX 3090': {
    name: 'NVIDIA RTX 3090 24GB',
    memoryGB: 24,
    localBandwidthGBps: 936,
    networkBandwidthGBps: 32,
    pcieGeneration: 4,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 35.6,
      'float16': 142,
      'bfloat16': 142,
      'int8': 284,
      'q4': 284
    },
    powerWatts: 350,
    sourceUrl: 'https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3090-3090ti/',
    specStatus: 'verified',
    specNote: 'Ampere: FP16/BF16 are dense tensor-core rates (4x FP32), which is what the dequantized prefill GEMMs run at; INT8 is 2x that. No FP8 units.',
    type: 'GPU'
  },
  'RTX 3080 Ti': {
    name: 'NVIDIA RTX 3080 Ti 12GB',
    memoryGB: 12,
    localBandwidthGBps: 912,
    networkBandwidthGBps: 32,
    pcieGeneration: 4,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 34,
      'float16': 136,
      'bfloat16': 136,
      'int8': 272,
      'q4': 272
    },
    powerWatts: 350,
    sourceUrl: 'https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3080-3080ti/',
    specStatus: 'verified',
    specNote: 'Ampere: FP16/BF16 are dense tensor-core rates (4x FP32), which is what the dequantized prefill GEMMs run at; INT8 is 2x that. No FP8 units.',
    type: 'GPU'
  },
  'RTX 3080': {
    name: 'NVIDIA RTX 3080 10GB',
    memoryGB: 10,
    localBandwidthGBps: 760,
    networkBandwidthGBps: 32,
    pcieGeneration: 4,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 29.8,
      'float16': 119,
      'bfloat16': 119,
      'int8': 238,
      'q4': 238
    },
    powerWatts: 320,
    sourceUrl: 'https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3080-3080ti/',
    specStatus: 'verified',
    specNote: 'Ampere: FP16/BF16 are dense tensor-core rates (4x FP32), which is what the dequantized prefill GEMMs run at; INT8 is 2x that. No FP8 units.',
    type: 'GPU'
  },
  'RTX 3070': {
    name: 'NVIDIA RTX 3070 8GB',
    memoryGB: 8,
    localBandwidthGBps: 448,
    networkBandwidthGBps: 32,
    pcieGeneration: 4,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 20.3,
      'float16': 81,
      'bfloat16': 81,
      'int8': 163,
      'q4': 163
    },
    powerWatts: 220,
    sourceUrl: 'https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3070-3070ti/',
    specStatus: 'verified',
    specNote: 'Ampere: FP16/BF16 are dense tensor-core rates (4x FP32), which is what the dequantized prefill GEMMs run at; INT8 is 2x that. No FP8 units.',
    type: 'GPU'
  },
  'RTX 3060': {
    name: 'NVIDIA RTX 3060 12GB',
    memoryGB: 12,
    localBandwidthGBps: 360,
    networkBandwidthGBps: 16,
    pcieGeneration: 4,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 12.7,
      'float16': 51,
      'bfloat16': 51,
      'int8': 102,
      'q4': 102
    },
    powerWatts: 170,
    sourceUrl: 'https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3060-3060ti/',
    specStatus: 'verified',
    specNote: 'Ampere: FP16/BF16 are dense tensor-core rates (4x FP32), which is what the dequantized prefill GEMMs run at; INT8 is 2x that. No FP8 units.',
    type: 'GPU'
  },
  'RTX 3060 Ti': {
    name: 'NVIDIA RTX 3060 Ti 8GB',
    memoryGB: 8,
    localBandwidthGBps: 448,
    networkBandwidthGBps: 32,
    pcieGeneration: 4,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 16.2,
      'float16': 65,
      'bfloat16': 65,
      'int8': 130,
      'q4': 130
    },
    powerWatts: 200,
    sourceUrl: 'https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3060-3060ti/',
    specStatus: 'verified',
    specNote: '8 GB GDDR6 at 448 GB/s; Ampere dense tensor FP16 = 4x FP32.',
    type: 'GPU'
  },
  'RTX A5000': {
    name: 'NVIDIA RTX A5000 24GB',
    memoryGB: 24,
    localBandwidthGBps: 768,
    networkBandwidthGBps: 32,
    pcieGeneration: 4,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 27.8,
      'float16': 111,
      'bfloat16': 111,
      'int8': 222,
      'q4': 222
    },
    powerWatts: 230,
    sourceUrl: 'https://www.nvidia.com/en-us/design-visualization/rtx-a5000/',
    specStatus: 'verified',
    specNote: '24 GB GDDR6 ECC at 768 GB/s; 111 dense tensor FP16 TFLOPS (222 with sparsity).',
    type: 'GPU'
  },
  'Tesla V100 32GB': {
    name: 'NVIDIA Tesla V100 32GB (SXM2)',
    memoryGB: 32,
    localBandwidthGBps: 900,
    networkBandwidthGBps: 32,
    pcieGeneration: 3,
    pcieLanes: 16,
    prefillEfficiencyScale: 0.15,   // Volta lacks the flash-attention and MMQ paths llama.cpp uses for quantized prefill
    computeTFlops: {
      'float32': 15.7,
      'float16': 125,
      'bfloat16': 125,
      'int8': 125,
      'q4': 125
    },
    powerWatts: 300,
    sourceUrl: 'https://www.nvidia.com/en-us/data-center/v100/',
    specStatus: 'verified',
    specNote: 'Volta: 900 GB/s HBM2, 125 tensor FP16 TFLOPS. No INT8/BF16 tensor paths, so lower precisions are planned at the FP16 rate.',
    type: 'GPU'
  },
  'RX 6700 XT': {
    name: 'AMD RX 6700 XT 12GB',
    memoryGB: 12,
    localBandwidthGBps: 384,
    networkBandwidthGBps: 32,
    pcieGeneration: 4,
    pcieLanes: 16,
    kernelOverheadScale: 1.5,   // ROCm/Vulkan dispatch overhead relative to CUDA (fit on R9700 runs)
    computeTFlops: {
      'float32': 13.2,
      'float16': 26.4,
      'bfloat16': 26.4,
      'int8': 52.8,
      'q4': 52.8
    },
    powerWatts: 230,
    sourceUrl: 'https://www.amd.com/en/products/graphics/desktops/radeon/6000-series/amd-radeon-rx-6700-xt.html',
    specStatus: 'verified',
    specNote: 'RDNA 2: 12 GB GDDR6 at 384 GB/s; no matrix cores, FP16 is 2x FP32 packed math.',
    type: 'GPU'
  },
  'RX 9060 XT': {
    name: 'AMD RX 9060 XT 16GB',
    memoryGB: 16,
    localBandwidthGBps: 320,
    networkBandwidthGBps: 64,
    pcieGeneration: 5,
    pcieLanes: 16,
    kernelOverheadScale: 1.5,   // ROCm/Vulkan dispatch overhead relative to CUDA (fit on R9700 runs)
    prefillEfficiencyScale: 0.45,   // RDNA4: same prefill maturity as the R9700
    computeTFlops: {
      'float32': 25.6,
      'float16': 103,
      'bfloat16': 103,
      'fp8': 205,
      'int8': 205,
      'q4': 410
    },
    powerWatts: 160,
    sourceUrl: 'https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9060xt.html',
    specStatus: 'verified',
    specNote: 'Checked 2026-12-12. AMD dense matrix peaks without sparsity. BF16 uses the FP16 matrix rate. Q4 lists the INT4 peak.',
    type: 'GPU'
  },
  'AMD Radeon 780M (Ryzen 7840HS / 8745H)': {
    name: 'AMD Radeon 780M iGPU (Ryzen 7840HS / 8745H)',
    memoryGB: 16,
    localBandwidthGBps: 90,             // dual-channel DDR5-5600 shared with the CPU
    networkBandwidthGBps: 8,
    kernelOverheadScale: 1.5,   // ROCm/Vulkan dispatch overhead relative to CUDA (fit on R9700 runs)
    prefillEfficiencyScale: 0.2,   // shared-memory iGPU prefill (fit on 7 community pp rates)
    computeTFlops: {
      'float32': 8.6,
      'float16': 17,
      'bfloat16': 17,
      'int8': 34,
      'q4': 34
    },
    powerWatts: 54,
    sourceUrl: 'https://www.amd.com/en/products/processors/laptop/ryzen/7000-series/amd-ryzen-7-7840hs.html',
    specStatus: 'verified',
    specNote: 'RDNA 3 12-CU iGPU sharing system LPDDR5/DDR5; 16 GB is the usual allocation, raise memory to match the system. Bandwidth is the dual-channel DDR5-5600 peak.',
    type: 'CPU/Integrated GPU'
  },
  'Mac M4 Pro (48)': {
    backend: 'metal',
    name: 'Mac M4 Pro (48GB)',
    memoryGB: 48,
    localBandwidthGBps: 273,
    networkBandwidthGBps: 80 / 8,   // Thunderbolt 5
    computeTFlops: {
      'float32': 9.2,
      'bfloat16': 18,
      'float16': 18,
      'int8': 36,
      'q4': 54
    },
    powerWatts: 80,
    sourceUrl: 'https://www.apple.com/mac-mini/specs/',
    specStatus: 'verified',
    specNote: 'M4 Pro: 273 GB/s unified memory (24/48/64 GB configurations); 20-core GPU.',
    type: 'CPU/Integrated GPU'
  },
  'Mac M1 Max (64)': {
    backend: 'metal',
    name: 'Mac M1 Max (64GB)',
    memoryGB: 64,
    localBandwidthGBps: 400,
    networkBandwidthGBps: 40 / 8,   // Thunderbolt 4
    computeTFlops: {
      'float32': 10.4,
      'bfloat16': 21,
      'float16': 21,
      'int8': 42,
      'q4': 63
    },
    powerWatts: 90,
    sourceUrl: 'https://www.apple.com/newsroom/2021/10/introducing-m1-pro-and-m1-max-the-most-powerful-chips-apple-has-ever-built/',
    specStatus: 'verified',
    specNote: 'M1 Max: 400 GB/s unified memory (32/64 GB); 32-core GPU at 10.4 FP32 TFLOPS.',
    type: 'CPU/Integrated GPU'
  },
  'RTX 3050': {
    name: 'NVIDIA RTX 3050 8GB',
    memoryGB: 8,
    localBandwidthGBps: 224,
    networkBandwidthGBps: 16,
    pcieGeneration: 4,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 9.1,
      'float16': 36,
      'bfloat16': 36,
      'int8': 73,
      'q4': 73
    },
    powerWatts: 130,
    sourceUrl: 'https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3050/',
    specStatus: 'verified',
    specNote: 'Ampere: FP16/BF16 are dense tensor-core rates (4x FP32), which is what the dequantized prefill GEMMs run at; INT8 is 2x that. No FP8 units.',
    type: 'GPU'
  },
  'RTX 2060': {
    name: 'NVIDIA RTX 2060 6GB',
    memoryGB: 6,
    localBandwidthGBps: 336,
    networkBandwidthGBps: 16,
    pcieGeneration: 3,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 6.5,
      'float16': 52,
      'bfloat16': 52,
      'int8': 103,
      'q4': 103
    },
    powerWatts: 160,
    sourceUrl: 'https://www.nvidia.com/en-us/geforce/graphics-cards/rtx-2060/',
    specStatus: 'verified',
    specNote: 'Turing: 51.6 dense tensor FP16 TFLOPS (no sparsity on Turing); BF16 is not native and is planned at the FP16 rate.',
    type: 'GPU'
  },
  'GTX 1650': {
    name: 'NVIDIA GTX 1650 4GB',
    memoryGB: 4,
    localBandwidthGBps: 128,
    networkBandwidthGBps: 16,
    computeTFlops: {
      'float32': 3,
      'float16': 6,
      'bfloat16': 3,
      'int8': 12,
      'q4': 18
    },
    type: 'GPU'
  },
  'GTX 1060': {
    name: 'NVIDIA GTX 1060 6GB',
    memoryGB: 6,
    localBandwidthGBps: 192,
    networkBandwidthGBps: 16,
    computeTFlops: {
      'float32': 4.4,
      'float16': 4.4,     // Pascal (GP106) has no usable fp16 rate (1/64 of fp32); kernels run fp32 / dp4a int8
      'bfloat16': 4.4,
      'int8': 17.6,
      'q4': 17.6
    },
    specStatus: 'verified',
    specNote: 'GP106: 192 GB/s, 4.4 FP32 TFLOPS, dp4a INT8 17.6 TOPS; FP16 is crippled on consumer Pascal, so prefill runs at the FP32 rate. Community rows on the 3 GB SKU use their recorded memory.',
    type: 'GPU'
  },
  'GT 730': {
    name: 'NVIDIA GT 730 2GB',
    memoryGB: 2,
    localBandwidthGBps: 40,
    networkBandwidthGBps: 5,
    computeTFlops: {
      'float32': 0.3,
      'float16': 0.6,
      'bfloat16': 0.3,
      'int8': 1.2,
      'q4': 1.8
    },
    type: 'GPU'
  },
  
  // AMD GPUs and CPUs
  'AMD MI300X': {
    name: 'AMD MI300X',
    memoryGB: 192,
    localBandwidthGBps: 5200,
    networkBandwidthGBps: 400 / 8,
    pcieGeneration: 5,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 380,
      'float16': 760,
      'bfloat16': 760,
      'int8': 1520,
      'q4': 2280
    },
    type: 'GPU'
  },
  'AMD MI355X': {
    name: 'AMD MI355X',
    memoryGB: 288,
    localBandwidthGBps: 8000,
    networkBandwidthGBps: 153,
    pcieGeneration: 5,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 157.3,
      'float16': 2500,
      'bfloat16': 2500,
      'fp8': 5000,
      'int8': 5000,
      'q4': 10100
    },
    powerWatts: 1400,
    sourceUrl: 'https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html',
    specStatus: 'verified',
    specNote: 'AMD dense matrix rates: 2.5 PFLOPS FP16/BF16, 5 PFLOPS FP8, and 10.1 PFLOPS MXFP4.',
    type: 'GPU'
  },
  'AMD MI350X': {
    name: 'AMD Instinct MI350X 288GB',
    memoryGB: 288,
    localBandwidthGBps: 8000,
    networkBandwidthGBps: 153,
    pcieGeneration: 5,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 144.2,
      'float16': 2300,
      'bfloat16': 2300,
      'fp8': 4600,
      'int8': 4600,
      'q4': 9200
    },
    powerWatts: 1000,
    sourceUrl: 'https://www.amd.com/en/products/accelerators/instinct/mi350/mi350x.html',
    type: 'GPU'
  },
  'AMD Radeon AI PRO R9700': {
    name: 'AMD Radeon AI PRO R9700 32GB',
    memoryGB: 32,
    localBandwidthGBps: 640,
    // ROCm/Vulkan dispatch and MoE kernels cost ~1.5x the per-layer fixed
    // time of the CUDA path (fit against 48 community runs, npm run audit:gold).
    kernelOverheadScale: 1.5,
    networkBandwidthGBps: 64,
    pcieGeneration: 5,
    pcieLanes: 16,
    prefillEfficiencyScale: 0.45,   // RDNA4 WMMA prefill paths reach ~45% of the CUDA-class efficiency (fit on 29 community pp rates)
    computeTFlops: {
      'float32': 47.8,
      'float16': 191,
      'bfloat16': 191,
      'fp8': 383,
      'int8': 383,
      'q4': 766
    },
    powerWatts: 300,
    sourceUrl: 'https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html',
    specStatus: 'verified',
    specNote: 'AMD specifications checked 2026-10-12: 32 GB GDDR6, 640 GB/s, 191 dense FP16 matrix TFLOPS, 383 FP8/INT8, 300 W, PCIe 5.0 x16.',
    type: 'GPU'
  },
  'RX 7900 XTX': {
    name: 'AMD RX 7900 XTX',
    memoryGB: 24,
    localBandwidthGBps: 960,     // GDDR6: 20 Gbps x 384-bit
    kernelOverheadScale: 1.5,   // ROCm/Vulkan dispatch overhead relative to CUDA (fit on R9700 runs)
    networkBandwidthGBps: 32,
    pcieGeneration: 4,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 61.4,
      'float16': 123,
      'bfloat16': 123,
      'int8': 123,
      'q4': 246
    },
    powerWatts: 355,
    sourceUrl: 'https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xtx.html',
    specStatus: 'verified',
    specNote: 'Checked 2026-12-12. AMD dense matrix peaks without sparsity. BF16 uses the FP16 matrix rate. Q4 lists the INT4 peak.',
    type: 'GPU'
  },
  'RX 7900 XT': {
    name: 'AMD RX 7900 XT',
    memoryGB: 20,
    localBandwidthGBps: 800,     // GDDR6: 20 Gbps x 320-bit
    kernelOverheadScale: 1.5,   // ROCm/Vulkan dispatch overhead relative to CUDA (fit on R9700 runs)
    networkBandwidthGBps: 32,
    pcieGeneration: 4,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 51.6,
      'float16': 103,
      'bfloat16': 103,
      'int8': 103,
      'q4': 206
    },
    powerWatts: 315,
    sourceUrl: 'https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xt.html',
    specStatus: 'verified',
    specNote: 'Checked 2026-12-12. AMD dense matrix peaks without sparsity. BF16 uses the FP16 matrix rate. Q4 lists the INT4 peak.',
    type: 'GPU'
  },
  'RX 9070 XT': {
    name: 'AMD RX 9070 XT',
    memoryGB: 16,
    localBandwidthGBps: 640,
    kernelOverheadScale: 1.5,   // ROCm/Vulkan dispatch overhead relative to CUDA (fit on R9700 runs)
    networkBandwidthGBps: 64,
    pcieGeneration: 5,
    pcieLanes: 16,
    prefillEfficiencyScale: 0.45,   // RDNA4: same prefill maturity as the R9700
    computeTFlops: {
      'float32': 48.7,
      'float16': 195,
      'bfloat16': 195,
      'fp8': 389,
      'int8': 389,
      'q4': 779
    },
    powerWatts: 304,
    sourceUrl: 'https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070xt.html',
    specStatus: 'verified',
    specNote: 'Checked 2026-12-12. AMD dense matrix peaks without sparsity. BF16 uses the FP16 matrix rate. Q4 lists the INT4 peak.',
    type: 'GPU'
  },
  'Threadripper Pro 7995WX': {
    name: 'AMD Threadripper Pro 7995WX',
    memoryGB: 1024,
    localBandwidthGBps: 300,
    networkBandwidthGBps: 100 / 8,
    computeTFlops: {
      'float32': 8,
      'float16': 16,
      'bfloat16': 16,
      'int8': 32,
      'q4': 48
    },
    type: 'CPU'
  },
  'AMD EPYC CPU (High-End)': {
    name: 'AMD EPYC CPU (High-End)',
    memoryGB: 256,
    localBandwidthGBps: 90,
    networkBandwidthGBps: 25/8,
    computeTFlops: {
      'float32': 2.5,
      'bfloat16': 5,
      'float16': 5,
      'int8': 10,
      'q4': 15
    },
    type: 'CPU'
  },
  'RX 7600': {
    name: 'AMD RX 7600 8GB',
    memoryGB: 8,
    localBandwidthGBps: 288,
    kernelOverheadScale: 1.5,   // ROCm/Vulkan dispatch overhead relative to CUDA (fit on R9700 runs)
    networkBandwidthGBps: 16,
    computeTFlops: {
      'float32': 21.7,
      'float16': 43.5,
      'bfloat16': 43.5,
      'int8': 43.5,
      'q4': 87
    },
    powerWatts: 165,
    sourceUrl: 'https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7600.html',
    specStatus: 'verified',
    specNote: 'Checked 2026-12-12. AMD dense matrix peaks without sparsity. BF16 uses the FP16 matrix rate. Q4 lists the INT4 peak.',
    type: 'GPU'
  },
  'RX 6600': {
    name: 'AMD RX 6600 8GB',
    memoryGB: 8,
    localBandwidthGBps: 224,
    kernelOverheadScale: 1.5,   // ROCm/Vulkan dispatch overhead relative to CUDA (fit on R9700 runs)
    networkBandwidthGBps: 16,
    computeTFlops: {
      'float32': 8.93,
      'float16': 17.86,
      'bfloat16': 17.86,
      'int8': 35.72,
      'q4': 35.72
    },
    powerWatts: 132,
    sourceUrl: 'https://www.amd.com/en/products/graphics/desktops/radeon/6000-series/amd-radeon-rx-6600.html',
    specStatus: 'verified',
    specNote: 'Checked 2026-12-12. RDNA 2 uses packed FP16. BF16 falls back to FP16, and the low-bit planning rate assumes packed INT8 at twice FP16.',
    type: 'GPU'
  },
  'RX 580': {
    name: 'AMD RX 580 8GB',
    memoryGB: 8,
    localBandwidthGBps: 256,
    kernelOverheadScale: 1.5,   // ROCm/Vulkan dispatch overhead relative to CUDA (fit on R9700 runs)
    networkBandwidthGBps: 16,
    computeTFlops: {
      'float32': 6.2,
      'float16': 12.4,
      'bfloat16': 6.2,
      'int8': 24.8,
      'q4': 37
    },
    type: 'GPU'
  },
  'AMD Ryzen Integrated Graphics': {
    name: 'AMD Ryzen Integrated Graphics',
    memoryGB: 16,
    localBandwidthGBps: 50,
    networkBandwidthGBps: 2.5 / 8.0,
    computeTFlops: {
      'float32': 0.5,
      'bfloat16': 1.0,
      'float16': 1.0,
      'int8': 2.0,
      'q4': 3.0
    },
    type: 'Integrated GPU'
  },
  'AMD Strix Halo (Ryzen AI Max+ 395)': {
    name: 'AMD Strix Halo (Ryzen AI Max+ 395)',
    memoryGB: 128,
    localBandwidthGBps: 256,            // 256-bit LPDDR5X ~256 GB/s
    kernelOverheadScale: 1.5,   // ROCm/Vulkan dispatch overhead relative to CUDA (fit on R9700 runs)
    networkBandwidthGBps: 10 / 8,
    pcieGeneration: 5,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 14,                     // RDNA 3.5 40 CUs
      'float16': 28,
      'bfloat16': 28,
      'int8': 56,
      'q4': 84
    },
    npuTops: 50,                         // XDNA 2 NPU
    type: 'APU'
  },
  'AMD Strix Halo (Ryzen AI Max+ 388)': {
    name: 'AMD Strix Halo (Ryzen AI Max+ 388)',
    memoryGB: 96,
    localBandwidthGBps: 256,
    kernelOverheadScale: 1.5,   // ROCm/Vulkan dispatch overhead relative to CUDA (fit on R9700 runs)
    networkBandwidthGBps: 10 / 8,
    pcieGeneration: 5,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 14,
      'float16': 28,
      'bfloat16': 28,
      'int8': 56,
      'q4': 84
    },
    npuTops: 50,
    type: 'APU'
  },
  'AMD Strix Point (Ryzen AI 9 HX 370)': {
    name: 'AMD Strix Point (Ryzen AI 9 HX 370)',
    memoryGB: 64,
    localBandwidthGBps: 120,            // LPDDR5X-7500
    kernelOverheadScale: 1.5,   // ROCm/Vulkan dispatch overhead relative to CUDA (fit on R9700 runs)
    networkBandwidthGBps: 2.5 / 8,
    computeTFlops: {
      'float32': 5,                      // RDNA 3.5 16 CUs
      'float16': 10,
      'bfloat16': 10,
      'int8': 20,
      'q4': 30
    },
    npuTops: 50,
    type: 'APU'
  },

  // Intel
  'Intel Arc Pro B70': {
    backend: 'sycl',
    labUrl: 'https://neural.download/',
    labLabel: 'neural.download lab',
    labNote: 'Measured recipes and benchmarks for Intel Arc Pro B-series cards (community lab)',
    name: 'Intel Arc Pro B70 32GB',
    memoryGB: 32,
    localBandwidthGBps: 608,
    // SYCL/XPU stacks (llama.cpp SYCL, vLLM XPU) carry ~2x the per-layer
    // fixed time of the CUDA path (fit against 25 community runs).
    kernelOverheadScale: 2,
    networkBandwidthGBps: 64,
    pcieGeneration: 5,
    pcieLanes: 16,
    // 45.88 was the Xe *vector* FP16 rate; the XMX *matrix* rate is 4x that
    // and is what prompt processing actually runs on. Measured SYCL prefill
    // already exceeded the old ceiling (Llama-3.1-8B pp512 3,400 tok/s implies
    // 54 TFLOPS), which silently dropped those rows from the gold evidence.
    // SYCL prompt-processing kernels reach ~60% of the CUDA-class
    // efficiency the runtime profile assumes (fit on the Arc Pro gold
    // rows that carry prefillTokS). vLLM XPU needs no penalty.
    prefillEfficiencyScale: { llama_cpp: 0.6, ollama: 0.6, default: 1 },
    computeTFlops: {
      'float32': 22.94,
      'float16': 183.5,
      'bfloat16': 183.5,
      'int8': 367,        // Intel ARK, dense (not sparsity)
      'fp8': 183.5,       // no FP8 datapath on Xe2 XMX: converts up to FP16
      'q4': 734           // 2x INT8; Intel publishes no INT4 figure
    },
    powerWatts: 230,
    sourceUrl: 'https://www.intel.com/content/www/us/en/products/sku/245797/intel-arc-pro-b70-graphics/specifications.html',
    specStatus: 'verified',
    specNote: 'Memory, bandwidth, TDP, PCIe, FP32 and INT8 are Intel ARK specifications. Intel publishes no FP16 figure; 183.5 TFLOPS is the XMX matrix rate derived from 32 Xe cores x 2,048 FP16 ops/clock x 2.8 GHz, which reproduces the official 367 INT8 TOPS at the matching 4,096 ops/clock. Xe2 XMX has no FP8 datapath, so fp8 mirrors the FP16 rate. Intel reference card 230 W; partner range 160-290 W (checked 2026-10-12).',
    type: 'GPU'
  },
  'Intel Arc Pro B65': {
    backend: 'sycl',
    labUrl: 'https://neural.download/',
    labLabel: 'neural.download lab',
    labNote: 'Measured recipes and benchmarks for Intel Arc Pro B-series cards (community lab)',
    name: 'Intel Arc Pro B65 32GB',
    memoryGB: 32,
    localBandwidthGBps: 608,
    kernelOverheadScale: 2,   // SYCL/XPU dispatch overhead relative to CUDA (fit on Arc Pro B70 runs)
    networkBandwidthGBps: 64,
    pcieGeneration: 5,
    pcieLanes: 16,
    // SYCL prompt-processing kernels reach ~60% of the CUDA-class
    // efficiency the runtime profile assumes (fit on the Arc Pro gold
    // rows that carry prefillTokS). vLLM XPU needs no penalty.
    prefillEfficiencyScale: { llama_cpp: 0.6, ollama: 0.6, default: 1 },
    computeTFlops: {
      'float32': 12.28,
      'float16': 98.3,     // XMX matrix rate; 24.56 was the Xe vector rate
      'bfloat16': 98.3,
      'int8': 197,         // Intel ARK, dense
      'fp8': 98.3,         // no FP8 datapath on Xe2 XMX
      'q4': 394
    },
    powerWatts: 200,
    sourceUrl: 'https://www.intel.com/content/www/us/en/products/sku/245796/intel-arc-pro-b65-graphics/specifications.html',
    specStatus: 'verified',
    specNote: 'Memory, bandwidth, TDP, PCIe, FP32 and INT8 are Intel ARK specifications. Intel publishes no FP16 figure; 98.3 TFLOPS is the XMX matrix rate derived from 20 Xe cores x 2,048 FP16 ops/clock x 2.4 GHz, which reproduces the official 197 INT8 TOPS at the matching 4,096 ops/clock. Xe2 XMX has no FP8 datapath, so fp8 mirrors the FP16 rate (verified 2026-08-26). Same compute configuration as the B60 on the B70 memory system, and PCIe 5.0 x16 rather than x8.',
    type: 'GPU'
  },
  'Intel Arc Pro B60': {
    backend: 'sycl',
    labUrl: 'https://neural.download/',
    labLabel: 'neural.download lab',
    labNote: 'Measured recipes and benchmarks for Intel Arc Pro B-series cards (community lab)',
    name: 'Intel Arc Pro B60 24GB',
    memoryGB: 24,
    localBandwidthGBps: 456,
    kernelOverheadScale: 2,   // SYCL/XPU dispatch overhead relative to CUDA (fit on Arc Pro B70 runs)
    networkBandwidthGBps: 32,
    pcieGeneration: 5,
    pcieLanes: 8,
    // SYCL prompt-processing kernels reach ~60% of the CUDA-class
    // efficiency the runtime profile assumes (fit on the Arc Pro gold
    // rows that carry prefillTokS). vLLM XPU needs no penalty.
    prefillEfficiencyScale: { llama_cpp: 0.6, ollama: 0.6, default: 1 },
    computeTFlops: {
      'float32': 12.28,
      'float16': 98.3,     // XMX matrix rate; 24.56 was the Xe vector rate
      'bfloat16': 98.3,
      'int8': 197,         // Intel ARK, dense
      'fp8': 98.3,         // no FP8 datapath on Xe2 XMX
      'q4': 394
    },
    powerWatts: 200,
    sourceUrl: 'https://www.intel.com/content/www/us/en/products/sku/243916/intel-arc-pro-b60-graphics/specifications.html',
    specStatus: 'verified',
    specNote: 'Memory, bandwidth, TDP, PCIe, FP32 and INT8 are Intel ARK specifications. Intel publishes no FP16 figure; 98.3 TFLOPS is the XMX matrix rate derived from 20 Xe cores x 2,048 FP16 ops/clock x 2.4 GHz, which reproduces the official 197 INT8 TOPS at the matching 4,096 ops/clock. Xe2 XMX has no FP8 datapath, so fp8 mirrors the FP16 rate (verified 2026-08-26). The Maxsun 48 GB Dual board carries two of these GPUs behind a bifurcated x8+x8 slot and must be planned as two 24 GB devices, not one 48 GB pool.',
    type: 'GPU'
  },
  'Intel Arc Pro B50': {
    backend: 'sycl',
    name: 'Intel Arc Pro B50 16GB',
    memoryGB: 16,
    localBandwidthGBps: 224,
    kernelOverheadScale: 2,   // SYCL/XPU dispatch overhead relative to CUDA (fit on Arc Pro B70 runs)
    networkBandwidthGBps: 32,
    pcieGeneration: 5,
    pcieLanes: 8,
    // SYCL prompt-processing kernels reach ~60% of the CUDA-class
    // efficiency the runtime profile assumes (fit on the Arc Pro gold
    // rows that carry prefillTokS). vLLM XPU needs no penalty.
    prefillEfficiencyScale: { llama_cpp: 0.6, ollama: 0.6, default: 1 },
    computeTFlops: {
      'float32': 10.65,
      'float16': 85.2,     // XMX matrix rate; 21.3 was the Xe vector rate
      'bfloat16': 85.2,
      'int8': 170,         // Intel ARK, dense
      'fp8': 85.2,         // no FP8 datapath on Xe2 XMX
      'q4': 340
    },
    powerWatts: 70,
    sourceUrl: 'https://www.intel.com/content/www/us/en/products/sku/242615/intel-arc-pro-b50-graphics/specifications.html',
    specStatus: 'verified',
    specNote: 'Memory, bandwidth, TDP, PCIe, FP32 and INT8 are Intel ARK specifications. Intel publishes no FP16 figure; 85.2 TFLOPS is the XMX matrix rate derived from 16 Xe cores x 2,048 FP16 ops/clock x 2.6 GHz, which reproduces the official 170 INT8 TOPS at the matching 4,096 ops/clock. Xe2 XMX has no FP8 datapath, so fp8 mirrors the FP16 rate (verified 2026-08-26).',
    type: 'GPU'
  },
  'Intel Arc B580': {
    backend: 'sycl',
    name: 'Intel Arc B580 12GB',
    memoryGB: 12,
    localBandwidthGBps: 456,            // GDDR6 19 Gbps x 192-bit
    kernelOverheadScale: 2,   // SYCL/XPU dispatch overhead relative to CUDA (fit on Arc Pro B70 runs)
    networkBandwidthGBps: 16,
    pcieGeneration: 4,
    pcieLanes: 8,
    computeTFlops: {
      'float32': 13.67,
      'float16': 116.5,
      'bfloat16': 116.5,
      'fp8': 116.5,
      'int8': 233,
      'q4': 466
    },
    powerWatts: 190,
    sourceUrl: 'https://www.intel.com/content/www/us/en/products/sku/241598/intel-arc-b580-graphics/specifications.html',
    specStatus: 'verified',
    specNote: 'Checked 2026-12-12. Intel lists 233 INT8 TOPS and PCIe 4.0 x8. XMX FP16 and BF16 are estimated at half INT8, INT4 at twice INT8. FP8 uses FP16. FP32 uses 20 Xe cores at the 2.67 GHz graphics clock.',
    type: 'GPU'
  },
  // Windows 265K, 8086:7d67, 64 GiB host. 33 samples across three
  // processes. These are SIMD rates and a shared allocation ceiling.
  [XE1_265K]: {
    backend: 'sycl',
    name: 'Intel Core Ultra 7 265K · Xe-LPG iGPU (shared)',
    memoryGB: 36.039991296,
    localBandwidthGBps: 75.7736,
    sustainedBandwidthGBps: 73.3841,
    computeTFlops: { float32: 1.92738, float16: 3.73475 },
    type: 'GPU',
    unifiedMemory: true
  },
  'Intel Arc A770': {
    backend: 'sycl',
    name: 'Intel Arc A770 16GB',
    memoryGB: 16,
    localBandwidthGBps: 560,            // GDDR6 17.5 Gbps x 256-bit
    kernelOverheadScale: 2,   // SYCL/XPU dispatch overhead relative to CUDA (fit on Arc Pro B70 runs)
    networkBandwidthGBps: 32,
    pcieGeneration: 4,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 20,
      'float16': 40,
      'bfloat16': 40,
      'int8': 80,
      'q4': 120
    },
    type: 'GPU'
  },
  'Intel Arc A750': {
    backend: 'sycl',
    name: 'Intel Arc A750 8GB',
    memoryGB: 8,
    localBandwidthGBps: 512,
    kernelOverheadScale: 2,   // SYCL/XPU dispatch overhead relative to CUDA (fit on Arc Pro B70 runs)
    networkBandwidthGBps: 32,
    pcieGeneration: 4,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 17,
      'float16': 34,
      'bfloat16': 34,
      'int8': 68,
      'q4': 102
    },
    type: 'GPU'
  },

  // NVIDIA DGX / AI PCs
  'NVIDIA DGX Spark (GB10)': {
    name: 'NVIDIA DGX Spark (GB10)',
    memoryGB: 128,
    localBandwidthGBps: 273,            // LPDDR5X-8533 on a 256-bit bus (docs.nvidia.com/dgx/dgx-spark/hardware.html)
    networkBandwidthGBps: 200 / 8,      // built-in ConnectX-7 200Gb cluster link
    // DENSE rates. NVIDIA's headline "1 PFLOP FP4" is with sparsity; dense is
    // half of it, and the rest of the ladder follows Blackwell's 2x steps.
    // Derived from 48 SMs x 1024 FP16 FLOP/clk x ~2.45 GHz = ~120 TFLOPS dense
    // FP16, which matches The Register's measured ~125 TFLOPS dense BF16.
    computeTFlops: {
      'float32': 30,                     // 6,144 CUDA cores x 2 x ~2.45 GHz
      'float16': 120,
      'bfloat16': 120,
      'int8': 240,
      'fp8': 240,
      'q4': 480                          // dense NVFP4; the 1 PFLOP figure is sparse
    },
    // GB10 is consumer-class Blackwell (sm_121): no tcgen05/TMEM, so the
    // datacenter attention kernels (FA3, FlashInfer sm_100 paths) do not run
    // and prompt processing lands well under the CUDA-class efficiency.
    // Fit on the llama.cpp bench suite (b7941: gpt-oss-120b pp2048 2,444 tok/s,
    // gpt-oss-20b 4,506, Qwen3-30B-A3B q8 2,987, Qwen3.8-27B q4 837) -> median
    // 1.02x. The Ollama blog's prompt rates are excluded: llama3.3-70b at
    // 1,911 tok/s implies 267 TFLOPS on a 120 TFLOPS dense part, i.e. cache hits.
    prefillEfficiencyScale: 0.7,
    powerWatts: 140,                     // GB10 SoC TDP (240 W system PSU)
    sourceUrl: 'https://www.nvidia.com/en-us/products/workstations/dgx-spark/',
    specStatus: 'verified',
    specNote: '128 GB unified memory and 273 GB/s are NVIDIA specifications. Tensor rates are dense: the marketed 1 PFLOP FP4 includes sparsity, and NVIDIA publishes no FP16 figure, so 120 TFLOPS is derived from the 48-SM Blackwell GPU at its ~2.45 GHz boost clock (verified 2026-08-26).',
    type: 'AI PC'
  },
  'NVIDIA Jetson AGX Thor (T5000)': {
    name: 'NVIDIA Jetson AGX Thor (T5000)',
    memoryGB: 128,
    localBandwidthGBps: 273,            // 256-bit LPDDR5X, same memory system as GB10
    networkBandwidthGBps: 25 / 8,
    // NVIDIA markets "2,070 TFLOPS FP4 (sparse)", which would put a 130 W
    // embedded module above every workstation card per watt and give this
    // 2,560-core part (~20 Blackwell SMs) twice the FP16 of the 48-SM GB10 at
    // the same power. It cannot be a dense GEMM rate. Derived instead from the
    // architecture (~20 SMs x 1024 FP16 FLOP/clk x ~2 GHz = ~40 TFLOPS), which
    // also reproduces the measured llama.cpp prefill (jetsonhacks b6767:
    // gpt-oss-120b pp 938 tok/s, gpt-oss-20b 1,861, Qwen3-30B-A3B q8 1,534).
    computeTFlops: {
      'float32': 8,
      'float16': 40,
      'bfloat16': 40,
      'int8': 80,
      'fp8': 80,
      'q4': 160
    },
    powerWatts: 130,                     // configurable 40-130 W
    sourceUrl: 'https://developer.nvidia.com/blog/introducing-nvidia-jetson-thor-the-ultimate-platform-for-physical-ai/',
    specStatus: 'derived',
    specNote: '128 GB LPDDR5X at 273 GB/s and 2,560 Blackwell CUDA cores (sm_110) are NVIDIA specifications. Tensor rates are derived from the SM count rather than the 2,070 TFLOPS sparse-FP4 headline, which is inconsistent with both the core count and measured prefill by 5-7x. Decode still runs ~1.3x optimistic against the three published llama.cpp rows, likely the 40-130 W thermal envelope (derived 2026-08-26).',
    type: 'AI PC'
  },
  'NVIDIA DGX Station (GB300)': {
    name: 'NVIDIA DGX Station GB300 (252GB HBM)',
    memoryGB: 252,
    localBandwidthGBps: 7100,
    networkBandwidthGBps: 800 / 8,
    computeTFlops: {
      'float32': 80,
      'float16': 2500,     // dense; NVIDIA's 5 PFLOPS FP16 / 10 PFLOPS FP8 headline figures include sparsity
      'bfloat16': 2500,
      'fp8': 5000,
      'int8': 330,         // Blackwell Ultra cut the INT8 tensor rate
      'q4': 15000          // dense NVFP4 per the product page footnote (20 PFLOPS sparse)
    },
    hostMemoryGB: 496,
    hostMemoryBandwidthGBps: 396,
    nvlinkC2CGBps: 900,
    powerWatts: 1600,
    sourceUrl: 'https://www.nvidia.com/en-us/products/workstations/dgx-station/',
    specStatus: 'verified',
    specNote: 'The fast tier is 252 GB HBM3e at 7.1 TB/s (7 of 8 stacks enabled; the GTC announcement quoted 288 GB / 8 TB/s). An additional 496 GB CPU tier runs at 396 GB/s and is not counted as HBM. Tensor rates are dense: the page footnotes that its Tensor Core specs include sparsity unless noted (verified 2026-08-26).',
    type: 'AI Workstation'
  },

  // Cloud / Inference Accelerators
  'Groq LPU Rack (Llama 70B)': {
    name: 'Groq LPU Rack (576 chips)',
    memoryGB: 576,                       // ~1GB per chip
    localBandwidthGBps: 46080,           // 80 TB/s per chip x 576
    networkBandwidthGBps: 100,
    computeTFlops: {
      'float32': 450,
      'float16': 900,
      'bfloat16': 900,
      'int8': 1800,
      'q4': 2700
    },
    type: 'LPU Rack'
  },
  'Cerebras CS-3 (WSE-3)': {
    name: 'Cerebras CS-3 (WSE-3)',
    memoryGB: 44,                        // 44GB on-chip SRAM
    localBandwidthGBps: 21000,           // 21 PB/s on-chip
    networkBandwidthGBps: 2400 / 8,      // 12x 200G links
    computeTFlops: {
      'float32': 125,
      'float16': 250,
      'bfloat16': 250,
      'int8': 500,
      'q4': 750
    },
    type: 'Wafer Scale'
  },
  'AWS Inferentia2 (inf2.xlarge)': {
    name: 'AWS Inferentia2 (inf2.xlarge)',
    memoryGB: 32,
    localBandwidthGBps: 820,
    networkBandwidthGBps: 25 / 8,
    computeTFlops: {
      'float32': 47,
      'float16': 190,
      'bfloat16': 190,
      'int8': 380,
      'q4': 570
    },
    type: 'Cloud Accelerator'
  },
  'AWS Trainium2 (trn2.xlarge)': {
    name: 'AWS Trainium2 (per chip)',
    memoryGB: 96,
    localBandwidthGBps: 2900,
    networkBandwidthGBps: 100 / 8,
    computeTFlops: {
      'float32': 81,
      'float16': 650,
      'bfloat16': 650,
      'fp8': 1300,
      'int8': 1300,
      'q4': 2600
    },
    sourceUrl: 'https://aws.amazon.com/ec2/instance-types/trn2/',
    specStatus: 'verified',
    specNote: 'Per-chip values: 96 GiB HBM, 2.9 TB/s, and up to 1.3 PFLOPS dense FP8. Other precisions are planning conversions.',
    type: 'Cloud Accelerator'
  },
  'AWS Trainium3': {
    name: 'AWS Trainium3 (per chip)',
    memoryGB: 144,
    localBandwidthGBps: 4900,
    networkBandwidthGBps: 1000,
    computeTFlops: {
      'float32': 157.5,
      'float16': 1260,
      'bfloat16': 1260,
      'fp8': 2520,
      'int8': 2520,
      'q4': 5040
    },
    sourceUrl: 'https://aws.amazon.com/about-aws/whats-new/2025/12/amazon-ec2-trn3-ultraservers/',
    specStatus: 'verified',
    specNote: 'AWS confirms 144 GB HBM3e, 4.9 TB/s, 2.52 PFLOPS FP8, and 2 TB/s bidirectional NeuronLink-v4 per chip; non-FP8 rates are planning conversions.',
    type: 'Cloud Accelerator'
  },
  'Google TPU v5e': {
    name: 'Google TPU v5e',
    memoryGB: 16,
    localBandwidthGBps: 820,
    networkBandwidthGBps: 50 / 8,
    computeTFlops: {
      'float32': 98,
      'float16': 197,
      'bfloat16': 197,
      'int8': 394,
      'q4': 591
    },
    type: 'TPU'
  },
  'Google TPU v5p': {
    name: 'Google TPU v5p',
    memoryGB: 95,
    localBandwidthGBps: 2765,
    networkBandwidthGBps: 100 / 8,
    computeTFlops: {
      'float32': 230,
      'float16': 459,
      'bfloat16': 459,
      'int8': 918,
      'q4': 1377
    },
    type: 'TPU'
  },
  'Google TPU v6e (Trillium)': {
    name: 'Google TPU v6e (Trillium)',
    memoryGB: 32,
    localBandwidthGBps: 1638,
    networkBandwidthGBps: 400,
    computeTFlops: {
      'float32': 229.5,
      'float16': 918,
      'bfloat16': 918,
      'fp8': 918,
      'int8': 1836,
      'q4': 2754
    },
    sourceUrl: 'https://docs.cloud.google.com/tpu/docs/tpu7x',
    specStatus: 'verified',
    specNote: 'Per-chip Google Cloud specification; ICI is 800 GB/s bidirectional.',
    type: 'TPU'
  },
  'Google TPU7x (Ironwood)': {
    name: 'Google TPU7x (Ironwood)',
    memoryGB: 192,
    localBandwidthGBps: 7380,
    networkBandwidthGBps: 600,
    computeTFlops: {
      'float32': 576.75,
      'float16': 2307,
      'bfloat16': 2307,
      'fp8': 4614,
      'int8': 4614,
      'q4': 9228
    },
    sourceUrl: 'https://docs.cloud.google.com/tpu/docs/tpu7x',
    specStatus: 'verified',
    specNote: 'Per-chip Google Cloud specification; ICI is 1,200 GB/s bidirectional. Q4 is a planning conversion, not a native published rate.',
    type: 'TPU'
  },

  // Apple
  'Mac M3 Ultra (512)': {
    backend: 'metal',
    name: 'Mac M3 Ultra (512GB)',
    memoryGB: 512,
    localBandwidthGBps: 819,
    networkBandwidthGBps: 80 / 8,   // Thunderbolt 5
    computeTFlops: {
      'float32': 35,
      'bfloat16': 70,
      'float16': 70,
      'int8': 140,
      'q4': 210
    },
    type: 'CPU/Integrated GPU'
  },
  'Mac M2 Ultra (192GB)': {
    backend: 'metal',
    name: 'Mac M2 Ultra (192GB)',
    memoryGB: 192,
    localBandwidthGBps: 800,
    networkBandwidthGBps: 40/8,
    computeTFlops: {
      'float32': 16,
      'bfloat16': 32,
      'float16': 32,
      'int8': 64,
      'q4': 96
    },
    type: 'CPU/Integrated GPU'
  },
  'Mac M4 Max (128)': {
    backend: 'metal',
    name: 'Mac M4 Max (128)',
    memoryGB: 128,
    localBandwidthGBps: 546,
    networkBandwidthGBps: 80 / 8,   // Thunderbolt 5
    computeTFlops: {
      'float32': 18,
      'bfloat16': 35,
      'float16': 35,
      'int8': 70,
      'q4': 105
    },
    type: 'CPU/Integrated GPU'
  },
  'Mac M5 Pro (64)': {
    backend: 'metal',
    name: 'Apple M5 Pro (64GB)',
    memoryGB: 64,
    localBandwidthGBps: 307,
    networkBandwidthGBps: 80 / 8,   // Thunderbolt 5
    computeTFlops: {
      'float32': 12,
      'bfloat16': 60,
      'float16': 60,      // Neural Accelerator in each of the 20 GPU cores: Apple claims >4x M4 Pro's peak AI compute
      'int8': 60,
      'q4': 60
    },
    kernelOverheadScale: 0.6,       // M5 GPU dispatch is ~40% cheaper than M3/M4-class Metal (fit on 11 community MLX rows: 35B-A3B 134 tok/s, gpt-oss-20b 137 tok/s)
    prefillEfficiencyScale: { llama_cpp: 0.8, ollama: 0.8, default: 1 },   // llama.cpp's Metal backend does not reach the M5 Neural Accelerators MLX uses (fit on community pp rates)
    powerWatts: 80,
    sourceUrl: 'https://www.apple.com/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows/',
    specStatus: 'derived',
    specNote: 'Apple confirms 64 GB and 307 GB/s. Apple publishes no tensor TFLOPS; 60 TFLOPS is derived from the >4x-M4-Pro claim and measured prefill rates.',
    type: 'CPU/Integrated GPU'
  },
  'Mac M5 Max (128)': {
    backend: 'metal',
    name: 'Apple M5 Max (128GB)',
    memoryGB: 128,
    localBandwidthGBps: 614,
    networkBandwidthGBps: 80 / 8,
    computeTFlops: {
      'float32': 24,
      'bfloat16': 120,
      'float16': 120,     // Neural Accelerator in each of the 40 GPU cores: Apple claims >4x M4 Max's peak AI compute (~140); measured MLX prefill implies ~120-140
      'int8': 120,
      'q4': 120
    },
    kernelOverheadScale: 0.6,       // M5 GPU dispatch is ~40% cheaper than M3/M4-class Metal (fit on 11 community MLX rows: 35B-A3B 134 tok/s, gpt-oss-20b 137 tok/s)
    prefillEfficiencyScale: { llama_cpp: 0.8, ollama: 0.8, default: 1 },   // llama.cpp's Metal backend does not reach the M5 Neural Accelerators MLX uses (fit on community pp rates)
    sourceUrl: 'https://www.apple.com/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows/',
    specStatus: 'derived',
    specNote: 'Apple confirms 128 GB and 614 GB/s. Apple publishes no tensor TFLOPS; 120 TFLOPS is derived from the >4x-M4-Max claim and measured MLX prefill rates (gemma-3 4B: 3,400 tok/s at 256 tokens).',
    type: 'CPU/Integrated GPU'
  },
  'Mac M5 Ultra (256)': {
    backend: 'metal',
    name: 'Apple M5 Ultra (256GB)',
    memoryGB: 256,
    localBandwidthGBps: 1200,
    networkBandwidthGBps: 80 / 8,   // Thunderbolt 5
    computeTFlops: {
      'float32': 48,
      'bfloat16': 240,
      'float16': 240,     // 80 GPU cores, each with a Neural Accelerator: 2x the 40-core M5 Max
      'int8': 240,
      'q4': 240           // no FP4 matmul path on Apple silicon: 4-bit weights dequantize to FP16
    },
    kernelOverheadScale: 0.6,       // M5-generation Metal dispatch (fit on the M5 Pro/Max community rows)
    prefillEfficiencyScale: { llama_cpp: 0.8, ollama: 0.8, default: 1 },   // llama.cpp's Metal backend does not reach the Neural Accelerators MLX uses
    sourceUrl: 'https://www.apple.com/newsroom/2026/08/apple-introduces-m6-and-m5-ultra-for-a-big-leap-in-performance-and-ai-compute/',
    specStatus: 'verified',
    specNote: 'Announced 2026-08-25, ships 2026-09-22. Apple confirms 1.2 TB/s (50% over M3 Ultra) and 96/256/512 GB options on the 36-core CPU / 80-core GPU part; a 30-core CPU / 64-core GPU variant ships with 96 GB. Apple publishes no tensor TFLOPS: 240 is the 40-core M5 Max figure doubled, the same derivation the calibrated M5 templates use. FP8/FP4 are storage formats on Metal 4.1, not hardware matmul paths.',
    type: 'CPU/Integrated GPU'
  },
  'Mac M5 Ultra (512)': {
    backend: 'metal',
    name: 'Apple M5 Ultra (512GB)',
    memoryGB: 512,
    localBandwidthGBps: 1200,
    networkBandwidthGBps: 80 / 8,   // Thunderbolt 5
    computeTFlops: {
      'float32': 48,
      'bfloat16': 240,
      'float16': 240,
      'int8': 240,
      'q4': 240           // no FP4 matmul path on Apple silicon
    },
    kernelOverheadScale: 0.6,
    prefillEfficiencyScale: { llama_cpp: 0.8, ollama: 0.8, default: 1 },
    sourceUrl: 'https://www.apple.com/newsroom/2026/08/apple-introduces-m6-and-m5-ultra-for-a-big-leap-in-performance-and-ai-compute/',
    specStatus: 'verified',
    specNote: 'Announced 2026-08-25; the 512 GB configuration follows in late October 2026. Quad-die UltraFusion, 1.2 TB/s, 80-core GPU. Tensor peak derived as 2x the M5 Max (Apple publishes none). FP8/FP4 are storage formats on Metal 4.1, not hardware matmul paths.',
    type: 'CPU/Integrated GPU'
  },
  'Mac M6 (32)': {
    backend: 'metal',
    name: 'Apple M6 (32GB)',
    memoryGB: 32,
    localBandwidthGBps: 170,
    networkBandwidthGBps: 80 / 8,   // Thunderbolt 5
    computeTFlops: {
      'float32': 7.2,
      'bfloat16': 36,
      'float16': 36,      // 12 GPU cores at the M5 generation's per-core rate
      'int8': 36,
      'q4': 36            // no FP4 matmul path on Apple silicon
    },
    kernelOverheadScale: 0.6,
    prefillEfficiencyScale: { llama_cpp: 0.8, ollama: 0.8, default: 1 },
    sourceUrl: 'https://www.apple.com/newsroom/2026/08/apple-unveils-a-more-powerful-mac-mini-featuring-the-all-new-m6-and-m5-pro/',
    specStatus: 'verified',
    specNote: 'Announced 2026-08-25, ships 2026-09-22 in the Mac mini. Apple lists 170 GB/s for the 24 GB and 32 GB configurations and 153 GB/s for the 16 GB one. First 2 nm Apple chip, 12 CPU / 12 GPU cores. Tensor peak derived at the M5 generation per-core rate (Apple publishes none); Apple claims 4.8x M4 prompt processing, and M6 has 1.2x the M5 core count.',
    type: 'CPU/Integrated GPU'
  },
  'Mac Mini M2 (10G Ethernet)': {
    backend: 'metal',
    name: 'Mac Mini M2 (10G)',
    memoryGB: 16,
    localBandwidthGBps: 68,
    networkBandwidthGBps: 10/8,
    computeTFlops: {
      'float32': 2,
      'bfloat16': 4,
      'float16': 4,
      'int8': 8,
      'q4': 12
    },
    type: 'CPU/Integrated GPU'
  },
  
  // Intel
  'Intel Gaudi3': {
    name: 'Intel Gaudi 3',
    memoryGB: 128,
    localBandwidthGBps: 3700,
    networkBandwidthGBps: 400 / 8,
    computeTFlops: {
      'float32': 320,
      'float16': 640,
      'bfloat16': 640,
      'int8': 1280,
      'q4': 1920
    },
    sourceUrl: 'https://newsroom.intel.com/artificial-intelligence/vision-2024-gaudi-3-ai-accelerator',
    specStatus: 'verified',
    specNote: '128 GB HBM2e and 3.7 TB/s are Intel specifications; precision conversions are planner-normalized.',
    type: 'AI Accelerator'
  },
  'Intel Xeon CPU (High-End)': {
    name: 'Intel Xeon CPU (High-End)',
    memoryGB: 256,
    localBandwidthGBps: 80,
    networkBandwidthGBps: 25/8,
    computeTFlops: {
      'float32': 2,
      'bfloat16': 4,
      'float16': 4,
      'int8': 8,
      'q4': 12
    },
    type: 'CPU'
  },
  'Arc A770': {
    backend: 'sycl',
    name: 'Intel Arc A770 16GB',
    memoryGB: 16,
    localBandwidthGBps: 560,
    kernelOverheadScale: 2,   // SYCL/XPU dispatch overhead relative to CUDA (fit on Arc Pro B70 runs)
    networkBandwidthGBps: 16,
    computeTFlops: {
      'float32': 8.5,
      'float16': 17,
      'bfloat16': 17,
      'int8': 34,
      'q4': 51
    },
    type: 'GPU'
  },
  'Arc A380': {
    backend: 'sycl',
    name: 'Intel Arc A380 6GB',
    memoryGB: 6,
    localBandwidthGBps: 192,
    kernelOverheadScale: 2,   // SYCL/XPU dispatch overhead relative to CUDA (fit on Arc Pro B70 runs)
    networkBandwidthGBps: 8,
    computeTFlops: {
      'float32': 3.2,
      'float16': 6.4,
      'bfloat16': 6.4,
      'int8': 12.8,
      'q4': 19.2
    },
    type: 'GPU'
  },
  
  // Google
  // Cerebras
  'Cerebras WSE-3': {
    name: 'Cerebras WSE-3 (legacy alias)',
    memoryGB: 44,
    localBandwidthGBps: 21000,
    networkBandwidthGBps: 2400 / 8,
    computeTFlops: {
      'float32': 125,
      'float16': 250,
      'bfloat16': 250,
      'int8': 500,
      'q4': 750
    },
    hidden: true,
    type: 'Wafer-Scale AI'
  },
  
  // AWS
  'AWS Inferentia2': {
    name: 'AWS Inferentia2',
    memoryGB: 32,
    localBandwidthGBps: 1000,
    networkBandwidthGBps: 100 / 8,
    computeTFlops: {
      'float32': 180,
      'float16': 360,
      'bfloat16': 360, 
      'int8': 720,
      'q4': 1080
    },
    type: 'AI Accelerator'
  },
  
  // Groq
  'Groq LPU-1': {
    name: 'Groq LPU-1',
    memoryGB: 80,
    localBandwidthGBps: 2500,
    networkBandwidthGBps: 200 / 8,
    computeTFlops: {
      'float32': 300,
      'float16': 600,
      'bfloat16': 600,
      'int8': 1200,
      'q4': 1800
    },
    type: 'AI Accelerator'
  },
  
  // NVMe/Storage Solutions
  'NVMe 4xRAID 5090 (Gen5)': {
    name: 'NVMe 4xRAID GPU (Gen5)',
    memoryGB: 8000,
    localBandwidthGBps: 32,
    networkBandwidthGBps: 40 / 8,
    computeTFlops: {
      'float32': 105,
      'float16': 210,
      'int8': 420,
      'q4': 630
    },
    type: 'GPU/NVMe'
  },
  'NVMe CPU (Gen5)': {
    name: 'NVMe CPU (Gen5)',
    memoryGB: 2000,
    localBandwidthGBps: 14,
    networkBandwidthGBps: 40 / 8,
    computeTFlops: {
      'float32': 2,
      'float16': 4,
      'int8': 8,
      'q4': 12
    },
    type: 'CPU/NVMe'
  },
  'NVMe 8xRAID CPU (Gen5)': {
    name: '8× 4TB NVMe RAID (Gen5)',
    memoryGB: 32000,
    // 8 drives at ~14.5 GB/s Gen5 x4 sequential reads; RAID striping and
    // host overhead cap the sustained aggregate below the raw 116 GB/s.
    localBandwidthGBps: 95,
    networkBandwidthGBps: 40 / 8,
    computeTFlops: {
      'float32': 4,
      'float16': 8,
      'int8': 16,
      'q4': 24
    },
    type: 'CPU/NVMe'
  },
  
  // Other devices
  'Rockchip 3588': {
    name: 'RK3588',
    memoryGB: 32,
    localBandwidthGBps: 38.4,
    networkBandwidthGBps: 2.5/8,
    computeTFlops: {
      'float16': 0.9,
      'int8': 1.8,
      'q4': 6
    },
    type: 'SBC'
  },
  'Raspberry Pi 5 (5G Ethernet)': {
    name: 'Raspberry Pi 5 (5G)',
    memoryGB: 8,
    localBandwidthGBps: 34,
    networkBandwidthGBps: 5 / 8.0,
    computeTFlops: {
      'float32': 0.1,
      'bfloat16': 0.2,
      'float16': 0.2,
      'int8': 0.4,
      'q4': 0.6
    },
    type: 'CPU/Integrated GPU'
  },
  'Desktop PC (2.5G Ethernet)': {
    name: 'Desktop PC (2.5G)',
    memoryGB: 32,
    localBandwidthGBps: 50,
    networkBandwidthGBps: 2.5 / 8.0,
    computeTFlops: {
      'float32': 1,
      'float16': 2,
      'int8': 4,
      'q4': 6
    },
    type: 'CPU/Integrated GPU'
  },
  
  // Custom
  // System RAM Overflow Targets
  'DDR5-7200 System RAM': {
    name: 'DDR5-7200 System RAM',
    memoryGB: 128,
    localBandwidthGBps: 115,     // Dual-channel DDR5-7200
    networkBandwidthGBps: 0,
    pcieGeneration: 0,
    pcieLanes: 0,
    computeTFlops: {
      'float32': 0,
      'float16': 0,
      'bfloat16': 0,
      'int8': 0,
      'q4': 0
    },
    type: 'System RAM'
  },
  'DDR5-6400 System RAM': {
    name: 'DDR5-6400 System RAM',
    memoryGB: 128,
    localBandwidthGBps: 102,     // Dual-channel DDR5-6400
    networkBandwidthGBps: 0,
    pcieGeneration: 0,
    pcieLanes: 0,
    computeTFlops: {
      'float32': 0,
      'float16': 0,
      'bfloat16': 0,
      'int8': 0,
      'q4': 0
    },
    type: 'System RAM'
  },
  'DDR5-5600 System RAM': {
    name: 'DDR5-5600 System RAM',
    memoryGB: 64,
    localBandwidthGBps: 90,      // Dual-channel DDR5-5600
    networkBandwidthGBps: 0,
    pcieGeneration: 0,
    pcieLanes: 0,
    computeTFlops: {
      'float32': 0,
      'float16': 0,
      'bfloat16': 0,
      'int8': 0,
      'q4': 0
    },
    type: 'System RAM'
  },
  'Custom': {
    name: 'Custom Device',
    memoryGB: 192,
    localBandwidthGBps: 50,
    networkBandwidthGBps: 2.5 / 8,
    pcieGeneration: 4,
    pcieLanes: 16,
    computeTFlops: {
      'float32': 2,
      'float16': 4,
      'bfloat16': 4,
      'int8': 8,
      'q4': 12
    },
    type: 'Custom'
  }
};

const DEFAULT_PROMPT_TOKENS = 16384;

const DEFAULT_OUTPUT_TOKENS = 4096;


function parsePositiveTokenValue(value, fallback) {
    const parsed = parseFloat(value);
    return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}


function normalizeTokenLengths(modelConfig = {}) {
    const hasPromptTokens = hasModelOverrideValue(modelConfig.promptTokens);
    const hasOutputTokens = hasModelOverrideValue(modelConfig.outputTokens);
    const legacySeqLength = parsePositiveTokenValue(modelConfig.seqLength, null);

    if (!hasPromptTokens && !hasOutputTokens) {
        const seqLength = legacySeqLength || (DEFAULT_PROMPT_TOKENS + DEFAULT_OUTPUT_TOKENS);
        return {
            promptTokens: seqLength,
            outputTokens: 1,
            seqLength
        };
    }

    const outputTokens = parsePositiveTokenValue(
        modelConfig.outputTokens,
        hasPromptTokens ? DEFAULT_OUTPUT_TOKENS : Math.max(1, Math.min(DEFAULT_OUTPUT_TOKENS, legacySeqLength || DEFAULT_OUTPUT_TOKENS))
    );
    const promptFallback = legacySeqLength
        ? Math.max(1, legacySeqLength - outputTokens)
        : DEFAULT_PROMPT_TOKENS;
    const promptTokens = parsePositiveTokenValue(modelConfig.promptTokens, promptFallback);
    const reserved = Number.isSafeInteger(modelConfig.reservedTokens) ? modelConfig.reservedTokens : 0;
    const seqLength = Math.max(1, promptTokens + outputTokens, reserved);

    return { promptTokens, outputTokens, seqLength };
}


function getAverageDecodeContextLength(modelConfig) {
    const tokenLengths = normalizeTokenLengths(modelConfig);
    return Math.max(1, tokenLengths.promptTokens + (tokenLengths.outputTokens / 2));
}


function hasModelOverrideValue(value) {
    return value !== undefined && value !== null && value !== '';
}


function mergeModelConfig(baseConfig = {}, overrideConfig = {}) {
    const merged = { ...baseConfig };
    Object.entries(overrideConfig).forEach(([key, value]) => {
        if (hasModelOverrideValue(value)) {
            merged[key] = value;
        }
    });
    return merged;
}


function resolveArchitectureType(value) {
    const normalizedValue = LEGACY_ARCHITECTURE_ALIASES[value] || value;
    return ARCHITECTURE_PROFILES[normalizedValue] ? normalizedValue : 'transformer';
}


function inferArchitectureType(modelConfig) {
    if (modelConfig.architectureType && ARCHITECTURE_PROFILES[modelConfig.architectureType]) {
        return resolveArchitectureType(modelConfig.architectureType);
    }

    if (modelConfig.isImageGen) return 'diffusion_transformer';
    if (modelConfig.isAudioModel) return 'audio_transformer';
    if (modelConfig.isMambaHybrid) return 'hybrid_ssm_transformer';
    if (modelConfig.isStateSpaceModel) return 'state_space';
    if (modelConfig.isEncoderDecoder) return 'encoder_decoder';
    if (modelConfig.hasVision || modelConfig.hasAudio) return 'multimodal_transformer';

    return 'transformer';
}


function isMoEModel(modelConfig) {
    return Boolean(
        modelConfig.isMoE ||
        (modelConfig.numExperts && modelConfig.numExperts > 1) ||
        (modelConfig.activeParamsB && modelConfig.totalParamsB && modelConfig.activeParamsB < modelConfig.totalParamsB)
    );
}


function inferRoutingType(modelConfig) {
    if (modelConfig.routingType === 'dense' || modelConfig.routingType === 'moe') {
        return modelConfig.routingType;
    }

    if (modelConfig.architectureType === 'dense_transformer') return 'dense';
    if (modelConfig.architectureType === 'moe_transformer') return 'moe';

    return isMoEModel(modelConfig) ? 'moe' : 'dense';
}


function inferAttentionMechanism(modelConfig) {
    if (modelConfig.attentionMechanism && modelConfig.attentionMechanism !== 'auto' && ATTENTION_MECHANISM_PROFILES[modelConfig.attentionMechanism]) {
        return modelConfig.attentionMechanism;
    }

    if (modelConfig.isMambaHybrid) return 'standard';
    if (modelConfig.hasHybridLinearAttention || modelConfig.fullAttentionInterval || (Array.isArray(modelConfig.layerTypes) && modelConfig.layerTypes.some(type => type === 'linear_attention'))) {
        return 'hybrid_linear';
    }
    if (modelConfig.isMLA || modelConfig.kvLoraRank || modelConfig.qLoraRank) {
        return 'mla';
    }

    const numHeads = modelConfig.numHeads || 1;
    const kvHeads = modelConfig.numKVHeads || numHeads;
    if (kvHeads === 1) return 'multi_query';
    if (kvHeads < numHeads) return 'grouped_query';

    return 'standard';
}


// The input layer range is 1-based. Expand the execution schedule once.
// Resident weights stay shared. KV state is separate for each pass.
function expandLayerLoop(config, loop) {
    if (!loop) return config;
    const { start, count, passes } = loop;
    const unique = config.uniqueLayers || config.numLayers;
    if (![start, count, passes].every(n => Number.isSafeInteger(n) && n > 0) ||
        start + count - 1 > unique || passes > 64) throw new Error('Choose a layer range inside the model and 1 to 64 passes.');
    if ((passes === 1 && !config.executedLoop) || (config.executedLoop?.start === start &&
        config.executedLoop.count === count && config.executedLoop.passes === passes)) return config;
    const layers = unique + count * (passes - 1);
    const ratio = layers / config.numLayers;
    const head = (config.vocabSize || 0) * config.hiddenSize / 1e9;
    const scale = value => value > head ? head + (value - head) * ratio : value * ratio;
    const mix = getAttentionLayerMix(config);
    const expanded = { ...config, uniqueLayers: unique, numLayers: layers, executedLoop: { start, count, passes },
        baseActiveParamsB: config.activeParamsB, activeParamsB: scale(config.activeParamsB) };
    if (config.prefillActiveParamsB) expanded.prefillActiveParamsB = config.prefillActiveParamsB * ratio;
    if (mix) {
        // Use the published layer order where available. Otherwise distribute
        // each class evenly, preserving its count for a full-stack repeat.
        const total = n => Math.round(unique * n / config.numLayers);
        const selected = n => Math.floor((start + count - 1) * n / unique) - Math.floor((start - 1) * n / unique);
        const schedule = config.layerSchedule;
        const repeat = (n, key) => total(n) + (passes - 1) * (schedule?.length === unique
            ? schedule.slice(start - 1, start - 1 + count).filter(type => type === key).length : selected(total(n)));
        const windowOnly = mix.windowLayers && !mix.fullLayers && !Number.isFinite(config.slidingAttentionLayers) &&
            ['hybrid_linear', 'hybrid_ssm', 'state_space'].includes(config.attentionMechanism);
        expanded.fullAttentionLayers = windowOnly ? repeat(mix.windowLayers, 'window') : repeat(mix.fullLayers, 'full');
        if (Number.isFinite(config.slidingAttentionLayers)) expanded.slidingAttentionLayers = repeat(mix.windowLayers, 'window');
    }
    return expanded;
}

function normalizeModelConfig(modelConfig) {
    const tokenLengths = normalizeTokenLengths(modelConfig);
    const architectureType = inferArchitectureType(modelConfig);
    const routingType = inferRoutingType(modelConfig);
    const isMoE = routingType === 'moe';
    const numHeads = modelConfig.numHeads || 1;
    const numExperts = modelConfig.numExperts || (isMoE ? 8 : 1);
    const activeExperts = modelConfig.activeExperts || (isMoE ? Math.min(2, numExperts) : 1);
    const inferredActiveParamsB = isMoE
        ? Math.max(0.1, modelConfig.totalParamsB * (activeExperts / numExperts))
        : modelConfig.totalParamsB;
    const attentionMechanism = inferAttentionMechanism(modelConfig);

    return {
        ...modelConfig,
        ...tokenLengths,
        architectureType,
        routingType,
        attentionMechanism,
        isMoE,
        numExperts,
        activeExperts,
        numKVHeads: modelConfig.numKVHeads || numHeads,
        headDim: getHeadDim(modelConfig),
        intermediateSize: modelConfig.intermediateSize || (4 * modelConfig.hiddenSize),
        // Honor an explicit activeParamsB for dense models too:
        // per-layer-embedding designs (Gemma E-series) read fewer
        // bytes per token than they keep resident.
        activeParamsB: modelConfig.activeParamsB || (isMoE ? inferredActiveParamsB : modelConfig.totalParamsB)
    };
}


// The same pinned catalog is loaded by the page and bundled into the SDK.
// The full repository ID is the key so similarly named releases stay distinct.
function registerModelBlueprints(rows) {
    for (const row of rows) {
        const { hfId, revision } = row;
        if (Object.hasOwn(MODEL_PRESETS, hfId)) continue;
        MODEL_PRESETS[hfId] = {
            ...row, label: hfId, isMoE: Boolean(row.isMoE), routingType: row.isMoE ? 'moe' : 'dense',
            architectureType: row.architectureType || 'transformer',
            specStatus: 'derived',
            specSourceUrl: 'https://huggingface.co/' + hfId + '/blob/' + revision + '/config.json',
            specNote: 'Derived from the published configuration and tensor count. Active weights and speed are estimates.'
        };
    }
}

// The generated catalog adds exact formats only to the matching preset.
// Retain curated ordering, source-specific overrides and other checkpoints.
function registerCheckpointProfiles(rows) {
    for (const {key, profile} of rows) {
        const model = MODEL_PRESETS[key];
        const profiles = model.quantProfiles ||= [];
        const existing = profiles.find(item => item.label === profile.label);
        if (existing) Object.assign(existing, profile);
        else profiles.push(profile);
    }
}

// Accept a model page, file link or Hub ID. Never fetch a user-supplied URL.
// File links identify a format. Architecture comes from the catalog or main.
function parseHubReference(value) {
    const path = String(value || '').trim().replace(/^(?:https?:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)\//i, '').split(/[?#]/)[0];
    const match = path.match(/^([\w-]+\/[\w-][\w.-]*)(?:\/(.*))?$/);
    if (!match || /^(spaces|datasets|api|settings)\//i.test(path) || match[1].includes('..')) {
        throw new Error('Enter a Hugging Face model page or org/model ID.');
    }
    return { id: match[1], file: match[2]?.split('/').pop() || '' };
}

async function loadHuggingFaceModel(value, fetcher = globalThis.fetch) {
    const { id, file } = parseHubReference(value);
    // Checkpoint repositories may have hundreds of files but just one base
    // architecture. Only select a format when the link identifies it.
    const source = 'https://huggingface.co/' + id.toLowerCase();
    const belongs = url => url && (url.toLowerCase() === source || url.toLowerCase().startsWith(source + '/'));
    const checkpoint = Object.entries(MODEL_PRESETS).find(([, m]) =>
        belongs(m.quantSourceUrl) || m.quantProfiles?.some(f => belongs(f.sourceUrl)));
    if (checkpoint) {
        const [key, preset] = checkpoint;
        const model = { ...JSON.parse(JSON.stringify(preset)), modelPreset: key };
        const profiles = model.quantProfiles.filter(f => belongs(f.sourceUrl || model.quantSourceUrl));
        const stem = file.toLowerCase().replace(/(?:-\d+-of-\d+)?\.gguf$/, '').replace(/ptq1_0-mtp$/, 'ptq1_0');
        const matches = profiles.filter(f => {
            if (f.inventoryHash) {
                const pin = String(value).match(/\/(?:blob|resolve)\/([0-9a-f]{40})\//i);
                return (!pin || f.sourceUrl.includes('/'+pin[1]+'/')) && f.filenames.includes(file);
            }
            const label = f.label.toLowerCase().replace(/^gsq-rco /, '');
            return stem === label || stem.endsWith('-' + label);
        });
        const format = matches.length === 1 ? matches[0] : profiles.length === 1 && /^XeBit/.test(profiles[0].label) ? profiles[0] : null;
        return { id, model, quantization: format?.label || null };
    }
    async function resolve(repo, allowParent) {
        const key = Object.keys(MODEL_PRESETS).find(k => MODEL_PRESETS[k].hfId?.toLowerCase() === repo.toLowerCase() ||
            MODEL_PRESETS[k].aliases?.some(alias => alias.toLowerCase() === repo.toLowerCase()));
        if (key) return { ...JSON.parse(JSON.stringify(MODEL_PRESETS[key])), modelPreset: key };
        const root = 'https://huggingface.co/';
        const [info, config] = await Promise.all([
            fetcher(root + 'api/models/' + repo),
            fetcher(root + repo + '/resolve/main/config.json')
        ]);
        const metadata = info.ok ? await info.json() : {};
        const raw = config.ok ? await config.json() : metadata.config || {};
        const base = metadata.cardData?.base_model;
        const parent = Array.isArray(base) ? (base.length === 1 ? base[0] : null) : base;
        // Packed tensor counts can describe storage words instead of parameters.
        const packed = /^(awq|gptq|bitsandbytes|compressed-tensors|mlx)$/i.test(raw.quantization_config?.quant_method) || /(?:^|[-_])(gguf|gptq|awq|mlx)(?:$|[-_])/i.test(repo);
        if (allowParent && parent && (packed || (!config.ok && metadata.gguf))) {
            return resolve(parseHubReference(parent).id, false);
        }
        if (!config.ok && !info.ok) {
            throw new Error([info.status, config.status].includes(401) || [info.status, config.status].includes(403)
                ? 'This model is gated or private. Try a public base model.' : 'Model not found. Check the Hugging Face ID.');
        }
        if (packed && !raw.num_parameters && !raw.n_params) {
            throw new Error('Choose the original base model, then select the weight format in the plan.');
        }
        return parseHuggingFaceModelMetadata(packed ? { ...metadata, safetensors: null } : metadata, raw, repo);
    }
    const model = await resolve(id, true);
    const fileFormat = /\.gguf$/i.test(file) ? getQuantFormat(file, model) : null;
    // Only a matching checkpoint repository may select its verified format.
    const collision = model.quantProfiles?.some(f => f.inventoryHash && f.label === fileFormat?.label);
    const supported=fileFormat && isQuantSupportedForModel(fileFormat, model);
    const sidecar=/(mmproj|vision|dflash|draft|imatrix|mtp)/i.test(file);
    return {id,model,quantization: supported && !sidecar ? (collision ? fileFormat.family : fileFormat.label) : null};
}

function hardwareFromProfile(profile) {
    const hardware = [], unmatched = [];
    // The Hub reports type, vendor and SKU separately. Only match complete
    // model names, never a partial match such as "4090" on a laptop SKU.
    const normalize = value => String(value).toLowerCase().replace(/\s*\(\d+(?:gb)?\)$/i, '')
        .replace(/\b(nvidia|geforce|amd|radeon|intel|apple|mac|instinct)\b/g, '').replace(/[^a-z0-9]/g, '');
    const entries = Object.entries(DEVICE_TEMPLATES).filter(([key, d]) => key !== 'Custom' && !d.hidden);
    for (const item of Array.isArray(profile?.hardwareItems) ? profile.hardwareItems : []) {
        if (!Array.isArray(item?.sku) || item.sku.length !== 3) continue;
        const [type, vendor, sku] = item.sku;
        const name = vendor === '-' ? sku : vendor + ' ' + sku;
        const count = Number(item.num ?? 1), memoryGB = Number(item.mem);
        const model = normalize(sku);
        const matches = entries.filter(([key, device]) => {
            const aliases = [key, device.name];
            if (key.startsWith('AMD Strix Halo') || key === 'NVIDIA DGX Spark (GB10)') {
                aliases.push(key.split('(')[1].slice(0,-1));
            }
            if (!model || !aliases.some(label => label && normalize(label) === model)) return false;
            if (/^cpu$/i.test(type)) return /^CPU/.test(device.type);
            if (/^(nvidia|amd|intel)$/i.test(vendor)) {
                const expected = { nvidia: 'cuda', amd: 'rocm', intel: 'sycl' }[vendor.toLowerCase()];
                if (plannerBackend({ ...device, template: key }) !== expected) return false;
            }
            if (/apple/i.test(vendor)) return device.backend === 'metal';
            return /GPU|AI PC|APU/.test(device.type);
        });
        const exact = matches.filter(([, d]) => d.memoryGB === memoryGB);
        const match = exact.length === 1 ? exact[0] : matches.length === 1 ? matches[0] : null;
        if (!match || !Number.isSafeInteger(count) || count < 1 || count > 256 || !(memoryGB > 0 && Number.isFinite(memoryGB))) {
            unmatched.push(name);
            continue;
        }
        hardware.push({ template: match[0], memoryGB, count, isPrimary: Boolean(item.isPrimary) });
    }
    hardware.sort((a, b) => Number(b.isPrimary) - Number(a.isPrimary));
    return { hardware, unmatched };
}

async function loadHuggingFaceHardware(value, fetcher = globalThis.fetch) {
    const user = String(value || '').trim().replace(/^(?:https?:\/\/)?huggingface\.co\//i, '').replace(/^@|\/$/g, '');
    if (!/^[\w-]+$/.test(user)) throw new Error('Enter a Hugging Face username or profile URL.');
    const response = await fetcher('https://huggingface.co/api/users/' + user + '/overview');
    if (!response.ok) throw new Error('Could not read this public Hugging Face profile. Check the username.');
    const profile = await response.json();
    if (!Array.isArray(profile.hardwareItems) || !profile.hardwareItems.length) {
        throw new Error('No public hardware listed. Add your devices manually below.');
    }
    return hardwareFromProfile(profile);
}

function parseHuggingFaceModelMetadata(apiInfo = {}, rawConfig = {}, hfId = '') {
    let config = rawConfig && Object.keys(rawConfig).length ? rawConfig : (apiInfo.config || {});
    if (config.llm_config && typeof config.llm_config === 'object') config = { ...config, ...config.llm_config };
    if (config.text_config && typeof config.text_config === 'object') config = { ...config, ...config.text_config };
    if (config.language_config && typeof config.language_config === 'object') config = { ...config, ...config.language_config };

    // Known Qwen4 checkpoints include a large n-gram table and auxiliary
    // heads. Subtracting only inactive experts would count them in every pass.
    const id = hfId || apiInfo.id || apiInfo.modelId || '';
    const qwen = MODEL_PRESETS.qwen4_35b_a3b;
    if (id.toLowerCase() === qwen.hfId.toLowerCase() ||
        (!id && config.model_type === 'qwen4_moe_text' && config.hidden_size === qwen.hiddenSize &&
            config.num_hidden_layers === qwen.numLayers && config.num_experts === qwen.numExperts &&
            config.num_experts_per_tok === qwen.activeExperts && config.ngram_vocab_size_base === 10000000)) {
        return normalizeModelConfig({ ...qwen, modelPreset: 'qwen4_35b_a3b' });
    }

    if (/^deepseek-ai\/deepseek-v4\.1-flash(?:-1017)?$/i.test(id)) {
        return normalizeModelConfig({ ...MODEL_PRESETS['deepseek_v4.1_flash'], modelPreset: 'deepseek_v4.1_flash' });
    }
    if (id.toLowerCase() === MODEL_PRESETS.inkling2_mini.hfId.toLowerCase() ||
        (!id && config.model_type === 'inkling2_loop_text' && config.num_hidden_layers === 24 && config.hidden_size === 2304 &&
            config.loop_config?.core_start === 6 && config.loop_config.core_end === 18 &&
            config.loop_config.num_passes === 3 && !config.loop_config.is_varloop)) {
        return normalizeModelConfig({ ...MODEL_PRESETS.inkling2_mini, modelPreset: 'inkling2_mini' });
    }
    if (id.toLowerCase() === MODEL_PRESETS['qwen3.8_flash_next'].hfId.toLowerCase()) {
        return normalizeModelConfig({ ...MODEL_PRESETS['qwen3.8_flash_next'], modelPreset: 'qwen3.8_flash_next' });
    }
    const firstNumber = (...values) => {
        const match = values.find(value => Number.isFinite(Number(value)) && Number(value) > 0);
        return match === undefined ? undefined : Number(match);
    };
    const hiddenSize = firstNumber(config.hidden_size, config.d_model, config.n_embd, config.dim);
    const numLayers = firstNumber(config.num_hidden_layers, config.n_layer, config.num_layers, config.n_layers,
        config.layers_block_type?.length, config.layer_types?.length);
    const numHeads = firstNumber(config.num_attention_heads, config.n_head, config.num_heads, config.n_heads);
    const numKVHeads = firstNumber(config.num_key_value_heads, config.n_kv_heads, config.num_kv_heads, numHeads);
    const intermediateSize = firstNumber(config.intermediate_size, config.ffn_dim, config.n_inner, config.hidden_dim, hiddenSize ? hiddenSize * 4 : undefined);
    const numExperts = firstNumber(config.num_local_experts, config.num_experts, config.n_routed_experts, config.moe_num_experts, 1);
    const activeExperts = firstNumber(config.num_experts_per_tok, config.num_selected_experts, config.num_experts_per_token, config.moe_top_k, config.top_k_experts, 1);
    const headDim = firstNumber(config.head_dim, config.attention_head_dim, hiddenSize && numHeads ? hiddenSize / numHeads : undefined);
    const moeIntermediateSize = firstNumber(config.moe_intermediate_size, config.expert_intermediate_size);
    const sharedExperts = firstNumber(config.n_shared_experts, config.num_shared_experts, config.shared_expert_count) || 0;
    const sharedExpertSize = firstNumber(config.shared_expert_intermediate_size, config.moe_shared_expert_intermediate_size, moeIntermediateSize);
    const kvLoraRank = firstNumber(config.kv_lora_rank);
    const qLoraRank = firstNumber(config.q_lora_rank);
    const qkRopeHeadDim = firstNumber(config.qk_rope_head_dim);
    const safetensorTotal = firstNumber(apiInfo.safetensors?.total);
    const declaredParams = firstNumber(config.num_parameters, config.n_params, apiInfo.numParameters);
    let totalParams = safetensorTotal || declaredParams;

    // Layer mix: explicit per-layer types (Qwen 3.5+, Gemma 3/4, LFM2,
    // Nemotron-H) or an interval (Qwen3-Next style full_attention_interval).
    const nemotron = config.model_type === 'nemotron_h';
    const blocks = config.layer_types || config.layers_block_type;
    let layerTypes = Array.isArray(blocks) ? blocks.map(value => String(value).toLowerCase()) : [];
    // Nemotron-H describes individual blocks. An MoE block does not also
    // have attention, and the two-projection ReLU experts have no gate matrix.
    if (nemotron && !layerTypes.length && typeof config.hybrid_override_pattern === 'string') {
        const codes = { M: 'mamba', E: 'moe', '*': 'attention', '-': 'mlp' };
        layerTypes = Array.from(config.hybrid_override_pattern, letter => codes[letter]);
        if (layerTypes.length !== numLayers || layerTypes.includes(undefined)) layerTypes = [];
    }
    if (!layerTypes.length && Array.isArray(config.full_attn_idxs) && numLayers) {
        const full = new Set(config.full_attn_idxs);
        layerTypes = Array.from({ length: numLayers }, (_, layer) => full.has(layer) ? 'full_attention' : 'conv');
    }
    const countTypes = pattern => layerTypes.filter(value => pattern.test(value)).length;
    const fullLayerCount = layerTypes.length ? countTypes(/^(full|global|attention$|self_attention$)/) : null;
    const slidingLayerCount = layerTypes.length ? countTypes(/sliding|local/) : 0;
    const linearLayerCount = layerTypes.length ? countTypes(/linear|mamba|ssm|conv|recurrent|delta|kda|gdn/) : 0;
    const fullAttentionInterval = firstNumber(config.full_attention_interval, config.attn_layer_period);
    const slidingWindowPattern = firstNumber(config.sliding_window_pattern);
    const slidingWindow = config.use_sliding_window === false ? undefined : firstNumber(config.sliding_window, config.window_size);
    let attentionMechanism = 'auto';
    let fullAttentionLayers;
    if (kvLoraRank) {
        attentionMechanism = 'mla';
        if (linearLayerCount > 0 && fullLayerCount !== null) fullAttentionLayers = fullLayerCount;
    } else if (linearLayerCount > 0 && fullLayerCount !== null) {
        attentionMechanism = countTypes(/mamba|ssm/) ? 'hybrid_ssm' : 'hybrid_linear';
        fullAttentionLayers = fullLayerCount;
    } else if (fullAttentionInterval && fullAttentionInterval > 1) {
        attentionMechanism = 'hybrid_linear';
    } else if (slidingWindow && layerTypes.length && fullLayerCount + slidingLayerCount === layerTypes.length) {
        attentionMechanism = 'sliding_window';
        fullAttentionLayers = fullLayerCount;
    } else if (slidingWindow && !layerTypes.length && slidingWindowPattern) {
        attentionMechanism = 'sliding_window';
        // Gemma: every Nth layer is global, starting at layer N (1-based).
        fullAttentionLayers = Math.floor(numLayers / slidingWindowPattern);
    } else if (slidingWindow && slidingWindow < (firstNumber(config.max_position_embeddings) || Infinity)) {
        attentionMechanism = 'sliding_window';
        // A plain sliding-window config (Mistral/Phi-3) windows every
        // layer. Do not inherit the engine's mixed-attention fallback.
        if (!layerTypes.length) fullAttentionLayers = 0;
    }

    if (!totalParams && hiddenSize && numLayers && numHeads && intermediateSize) {
        const attentionParams = hiddenSize * (numHeads * headDim) * 2 + hiddenSize * (numKVHeads * headDim) * 2;
        const feedForwardParams = numExperts > 1 && moeIntermediateSize
            ? 3 * hiddenSize * (moeIntermediateSize * numExperts + sharedExpertSize * sharedExperts)
            : 3 * hiddenSize * intermediateSize * Math.max(1, numExperts);
        const embeddingParams = (firstNumber(config.vocab_size, config.padded_vocab_size) || 0) * hiddenSize;
        totalParams = numLayers * (attentionParams + feedForwardParams) + embeddingParams;
    }

    if (!totalParams || !hiddenSize || !numLayers || !numHeads) {
        throw new Error('The public config does not expose enough architecture metadata to build this model.');
    }

    const isMoE = numExperts > 1;
    // Active parameters: every parameter except the experts that a
    // token does not route through.
    let activeParamsB;
    if (isMoE && moeIntermediateSize && (!nemotron || countTypes(/^moe$/))) {
        const moeLayers = countTypes(/^moe$/) || numLayers - (firstNumber(config.first_k_dense_replace, config.num_dense_layers) || 0);
        const expertWidth = nemotron ? firstNumber(config.moe_latent_size, hiddenSize) : hiddenSize;
        const routedPerLayer = (nemotron ? 2 : 3) * expertWidth * moeIntermediateSize;
        const inactiveParams = moeLayers * routedPerLayer * Math.max(0, numExperts - Math.min(activeExperts, numExperts));
        activeParamsB = Math.max(0.1, (totalParams - inactiveParams) / 1e9);
    }
    // Qwen3.5 checkpoints can include a vision tower and an unused MTP
    // block. Count the actual decoder matrices instead of charging those
    // auxiliary weights on every token. Q and its output gate share a
    // projection. Gated DeltaNet projects Q,K,V,Z,A,B and its output.
    let prefillActiveParamsB;
    if (['qwen3_5_text', 'qwen3_5_moe_text'].includes(config.model_type) &&
        config.attn_output_gate === true && fullLayerCount + linearLayerCount === numLayers &&
        linearLayerCount && config.vocab_size && !config.mlp_only_layers?.length) {
        const keys = config.linear_num_key_heads * config.linear_key_head_dim;
        const values = config.linear_num_value_heads * config.linear_value_head_dim;
        const gdn = 2 * keys + 3 * values + 2 * config.linear_num_value_heads;
        const attention = (3 * numHeads + 2 * numKVHeads) * headDim;
        const ffn = isMoE ? 3 * (activeExperts * moeIntermediateSize + config.shared_expert_intermediate_size) + numExperts
            : 3 * intermediateSize;
        const matrices = hiddenSize * (fullLayerCount * attention + linearLayerCount * gdn + numLayers * ffn);
        const decode = matrices + hiddenSize * config.vocab_size;
        if (matrices > 0 && decode <= totalParams) {
            prefillActiveParamsB = matrices / 1e9;
            activeParamsB = decode / 1e9;
        }
    }
    const mtpLayers = firstNumber(config.num_nextn_predict_layers, config.mtp_num_hidden_layers, config.num_mtp_layers);
    const contextLength = firstNumber(config.max_position_embeddings, config.max_sequence_length, config.seq_length, config.n_positions);
    // Fixed loops use zero-based, half-open bounds in the config.
    const loop = config.loop_config;
    const defaultLayerLoop = loop && !loop.is_varloop && Number.isInteger(loop.core_start) && loop.core_start >= 0 &&
        Number.isInteger(loop.core_end) && loop.core_end > loop.core_start && loop.core_end <= numLayers &&
        Number.isInteger(loop.num_passes) && loop.num_passes > 1 && loop.num_passes <= 64
        ? { start: loop.core_start + 1, count: loop.core_end - loop.core_start, passes: loop.num_passes } : undefined;
    const hasVision = Boolean(rawConfig?.vision_config || apiInfo?.config?.vision_config || /vision|vl|conditionalgeneration/i.test(String((config.architectures || [])[0] || '')));
    return normalizeModelConfig({
        hfId: hfId || apiInfo.id || apiInfo.modelId || '',
        label: apiInfo.id || apiInfo.modelId || hfId || 'Imported model',
        totalParamsB: totalParams / 1e9,
        vocabSize: firstNumber(config.vocab_size, config.padded_vocab_size),
        hiddenSize,
        numLayers,
        numHeads,
        numKVHeads,
        headDim,
        globalHeadDim: firstNumber(config.global_head_dim),
        globalNumKVHeads: firstNumber(config.num_global_key_value_heads),
        intermediateSize,
        moeIntermediateSize,
        numExperts,
        activeExperts: Math.min(activeExperts, numExperts),
        activeParamsB,
        prefillActiveParamsB,
        routingType: isMoE ? 'moe' : 'dense',
        architectureType: attentionMechanism === 'hybrid_ssm' ? 'hybrid_ssm_transformer' : 'transformer',
        attentionMechanism,
        fullAttentionLayers,
        slidingAttentionLayers: linearLayerCount && slidingLayerCount ? slidingLayerCount : undefined,
        fullAttentionInterval: attentionMechanism === 'hybrid_linear' && fullAttentionLayers === undefined ? fullAttentionInterval : undefined,
        slidingWindow: attentionMechanism === 'sliding_window' || (attentionMechanism === 'hybrid_linear' && slidingWindow && slidingWindow < 4096) ? slidingWindow : undefined,
        kvLoraRank,
        qLoraRank,
        qkRopeHeadDim,
        qkNopeHeadDim: firstNumber(config.qk_nope_head_dim),
        vHeadDim: firstNumber(config.v_head_dim),
        useMTP: Boolean(mtpLayers && mtpLayers > 0),
        mtpModules: mtpLayers || undefined,
        contextLength,
        maxSeqLength: contextLength,
        hasVision, defaultLayerLoop,
        layerSchedule: layerTypes.length === numLayers ? layerTypes.map(t => /^(full|global|attention$|self_attention$)/.test(t) ? 'full' : /sliding|local/.test(t) ? 'window' : 'linear') : undefined,
        isMoE,
        modelType: config.model_type || '',
        architectures: config.architectures || []
    });
}

function getArchitectureProfile(modelConfig) {
    const normalizedConfig = normalizeModelConfig(modelConfig);
    const baseProfile = ARCHITECTURE_PROFILES[normalizedConfig.architectureType] || ARCHITECTURE_PROFILES.transformer;
    const attentionProfile = ATTENTION_MECHANISM_PROFILES[normalizedConfig.attentionMechanism] || ATTENTION_MECHANISM_PROFILES.standard;
    const multipliers = PROFILE_MULTIPLIER_KEYS.reduce((result, key) => {
        result[key] = (baseProfile[key] || 1) * (attentionProfile[key] || 1);
        return result;
    }, {});
    return {
        key: normalizedConfig.architectureType,
        attentionKey: normalizedConfig.attentionMechanism,
        routingKey: normalizedConfig.routingType,
        familyLabel: baseProfile.label,
        attentionLabel: attentionProfile.label,
        label: `${baseProfile.label} • ${attentionProfile.label} • ${normalizedConfig.routingType === 'moe' ? 'MoE' : 'Dense'}`,
        ...multipliers
    };
}


function getKVHeads(modelConfig) {
    return modelConfig.numKVHeads || modelConfig.numHeads || 1;
}


// head_dim is decoupled from hidden/heads in most 2025+ designs
// (Qwen 3.5+: 256, Gemma 3/4: 256, Muse Glimmer: 128 on a 6656
// hidden). Deriving it from hidden/heads mis-sizes the KV cache by up
// to 2x, so an explicit value always wins.
function getHeadDim(modelConfig) {
    const explicit = parseFloat(modelConfig?.headDim);
    if (Number.isFinite(explicit) && explicit > 0) return explicit;
    const hiddenSize = Math.max(parseFloat(modelConfig?.hiddenSize) || 1, 1);
    const numHeads = Math.max(parseFloat(modelConfig?.numHeads) || 1, 1);
    return hiddenSize / numHeads;
}


// Which layers keep a per-token KV cache, and over how many tokens.
// - full layers attend the whole context;
// - sliding-window layers attend at most `windowSize` tokens;
// - linear-attention / SSM layers keep a fixed-size state (no KV).
// Returns null when the preset carries no explicit layer mix, in which
// case the attention-profile multipliers are used as a fallback.
function getAttentionLayerMix(modelConfig) {
    const numLayers = Math.max(1, Math.round(parseFloat(modelConfig.numLayers) || 1));
    const mechanism = modelConfig.attentionMechanism;
    const explicitFull = parseFloat(modelConfig.fullAttentionLayers);
    const interval = parseFloat(modelConfig.fullAttentionInterval);
    const windowSize = parseFloat(modelConfig.slidingWindow);
    const hasWindow = Number.isFinite(windowSize) && windowSize > 0;
    const clampLayers = value => Math.max(0, Math.min(numLayers, Math.round(value)));

    if (mechanism === 'sliding_window') {
        const fullLayers = clampLayers(Number.isFinite(explicitFull) ? explicitFull : Math.ceil(numLayers / 6));
        return {
            fullLayers,
            windowLayers: numLayers - fullLayers,
            windowSize: hasWindow ? windowSize : Infinity,
            linearLayers: 0,
            source: Number.isFinite(explicitFull) && hasWindow ? 'explicit' : 'default-ratio'
        };
    }

    if (['hybrid_linear', 'hybrid_ssm', 'state_space'].includes(mechanism)) {
        let fullLayers = null;
        if (Number.isFinite(explicitFull) && explicitFull >= 0) fullLayers = clampLayers(explicitFull);
        else if (Number.isFinite(interval) && interval >= 1) fullLayers = clampLayers(numLayers / interval);
        if (fullLayers === null) return null;
        if (hasWindow && Number.isFinite(modelConfig.slidingAttentionLayers)) {
            const windowLayers = Math.min(numLayers - fullLayers, clampLayers(modelConfig.slidingAttentionLayers));
            return { fullLayers, windowLayers, windowSize, linearLayers: numLayers - fullLayers - windowLayers, source: 'explicit' };
        }
        // Some hybrids additionally window their full layers (DeepSeek V4).
        return {
            fullLayers: hasWindow ? 0 : fullLayers,
            windowLayers: hasWindow ? fullLayers : 0,
            windowSize: hasWindow ? windowSize : Infinity,
            linearLayers: numLayers - fullLayers,
            source: 'explicit'
        };
    }

    if (mechanism === 'mla') {
        if (Number.isFinite(explicitFull)) {
            const fullLayers = clampLayers(explicitFull);
            return { fullLayers, windowLayers: 0, windowSize: Infinity, linearLayers: numLayers - fullLayers, source: 'explicit' };
        }
        // Hybrid KDA + MLA (Kimi K3): MLA only on every n-th layer.
        if (Number.isFinite(interval) && interval > 1) {
            const fullLayers = clampLayers(numLayers / interval);
            return { fullLayers, windowLayers: 0, windowSize: Infinity, linearLayers: numLayers - fullLayers, source: 'explicit' };
        }
        return { fullLayers: numLayers, windowLayers: 0, windowSize: Infinity, linearLayers: 0, source: 'dense' };
    }

    if (hasWindow) {
        const fullLayers = clampLayers(Number.isFinite(explicitFull) ? explicitFull : Math.ceil(numLayers / 2));
        return { fullLayers, windowLayers: numLayers - fullLayers, windowSize, linearLayers: 0, source: 'explicit' };
    }

    return { fullLayers: numLayers, windowLayers: 0, windowSize: Infinity, linearLayers: 0, source: 'dense' };
}


// Layer-weighted number of cached tokens each query attends at a given
// context depth: sum over layers of min(depth, window). Divided by
// numLayers this is the fraction of a dense model's KV traffic.
function getAttendedLayerTokens(modelConfig, contextTokens) {
    const depth = Math.max(0, parseFloat(contextTokens) || 0);
    const numLayers = Math.max(1, Math.round(parseFloat(modelConfig.numLayers) || 1));
    const mix = getAttentionLayerMix(modelConfig);
    if (!mix) {
        const attentionProfile = ATTENTION_MECHANISM_PROFILES[modelConfig.attentionMechanism] || ATTENTION_MECHANISM_PROFILES.standard;
        const architectureProfile = ARCHITECTURE_PROFILES[modelConfig.architectureType] || ARCHITECTURE_PROFILES.transformer;
        return numLayers * depth * (attentionProfile.kvCacheMultiplier || 1) * (architectureProfile.kvCacheMultiplier || 1);
    }
    const windowed = Number.isFinite(mix.windowSize) ? Math.min(depth, mix.windowSize) : depth;
    return (mix.fullLayers * depth) + (mix.windowLayers * windowed);
}

// Some models use a different head width and KV fan-out on global
// layers. Only that part grows past the sliding window.
function getGlobalLayerTokens(modelConfig, depth) {
    if (!modelConfig.globalHeadDim && !modelConfig.globalNumKVHeads) return 0;
    return (getAttentionLayerMix(modelConfig)?.fullLayers || 0) * depth;
}


// Context depth the decode phase reads per token (prompt plus the
// average position inside the response). Separate from seqLength,
// which sizes the KV *allocation* for memory fit.
function getDecodeContextTokens(modelConfig) {
    const explicit = parseFloat(modelConfig?.decodeContextTokens);
    if (Number.isFinite(explicit) && explicit >= 0) return explicit;
    return getAverageDecodeContextLength(modelConfig);
}


function getActiveParamsB(modelConfig) {
    const normalizedConfig = normalizeModelConfig(modelConfig);
    return normalizedConfig.activeParamsB || normalizedConfig.totalParamsB;
}


// Some models ship natively quantized (gpt-oss stores its experts as
// MXFP4): selecting "fp16" cannot inflate the weights past their
// native storage, so weight sizing is capped at the native width.
function getWeightBytesPerParam(modelConfig, dtypeSize) {
    const nativeBytes = modelConfig?.nativeBytesPerParam;
    return Number.isFinite(nativeBytes) && nativeBytes > 0 ? Math.min(dtypeSize, nativeBytes) : dtypeSize;
}


// Bytes per parameter including scales/metadata: the exact format when
// the plan names one (Q4_K_M, IQ4_XS, NVFP4, ...), else the family
// default. Natively low-bit checkpoints cannot be inflated past their
// storage width.
function getStoredBytesPerParam(modelConfig, dtypeSize) {
    const format = getQuantFormat(modelConfig?.quantFormat, modelConfig);
    const familyBytes = getWeightBytesPerParam(modelConfig, dtypeSize) * getWeightStorageOverhead(modelConfig?.quantizationType);
    if (format && format.family === modelConfig?.quantizationType && isQuantSupportedForModel(format, modelConfig)) {
        const formatBytes = format.bitsPerWeight / 8;
        const nativeBytes = modelConfig?.nativeBytesPerParam;
        return Number.isFinite(nativeBytes) && nativeBytes > 0 ? Math.min(formatBytes, nativeBytes) : formatBytes;
    }
    return familyBytes;
}


// Packed formats carry block scales, zero-points, alignment, and
// metadata. Keep this explicit and shared so the capacity view,
// execution map, and decode roofline cannot silently use different
// byte widths for the same plan.
function getWeightStorageOverhead(quantizationType) {
    // Family defaults reproduce typical file sizes: q4 -> 4.65 bpw (between
    // IQ4_XS 4.4 and Q4_K_M 4.9), q3 -> 3.9, q2 -> 3.0, q5 -> 5.7, q6 -> 6.6,
    // Q8_0 -> 8.5, FP8 -> 8.2 bits per weight.
    const overheads = { q6: 1.10, q5: 1.14, q4: 1.16, q3: 1.16, q2: 1.10, int8: 1.06, fp8: 1.025 };
    return overheads[quantizationType] || 1;
}


// Per-token n-gram rows. GGML block scales and the Xe row scale are part of each read.
const PLE_FORMATS = {
    BF16: 2, F16: 2, Q8_0: 34 / 32, Q5_1: 24 / 32, Q5_K: 176 / 256, Q6_K: 210 / 256, IQ4_NL: 18 / 32, INT8_ROW128: 130 / 128
};

function pleRowBytes(width, format) {
    if (!Object.hasOwn(PLE_FORMATS, format) || (/^Q[56]_K$/.test(format) && width % 256) || (format === 'INT8_ROW128' && width !== 128)) {
        throw new Error('Unsupported PLE format or row width.');
    }
    return width * PLE_FORMATS[format];
}

// Only the fixed Arcane XE4NGR1 header or a single-table GGUF split is accepted.
// Never read a multi-GB tensor or trust the filename to select its encoding.
async function inspectPleFile(file) {
    if (!Number.isSafeInteger(file?.size) || file.size < 192 || typeof file.slice !== 'function') throw new Error('Select a PLE sidecar file.');
    const view = new DataView(await file.slice(0, 4096).arrayBuffer());
    const u32 = offset => view.getUint32(offset, true);
    const u64 = offset => u32(offset) + u32(offset + 4) * 4294967296;
    const ascii = (offset, length) => String.fromCharCode(...new Uint8Array(view.buffer, offset, length));
    let width, rows, format, dataOffset;
    if (ascii(0, 8) === 'XE4NGR1\0') {
        dataOffset = 4096;
        format = 'INT8_ROW128';
        width = u32(24);
        rows = u64(16);
        if (view.byteLength < dataOffset || u32(8) !== 1 || u32(12) !== 1 || width !== 128 ||
            u32(28) !== 130 || u64(32) > 2147483647) throw new Error('Invalid XE4NGR1 header.');
        for (let i = 0; i < 16; i++) {
            const count = u64(64 + i * 8);
            const start = u64(192 + i * 8);
            if (!count || start + count > Math.min(rows, 2147483648)) throw new Error('Invalid PLE head extent.');
        }
    } else if (ascii(0, 4) === 'GGUF' && u32(4) === 3 && u64(8) === 1 && u64(16) <= 32) {
        let pos = 24;
        const name = () => {
            const n = u64(pos);
            if (n > 256 || pos + 8 + n > view.byteLength) throw new Error('Invalid GGUF PLE metadata.');
            pos += 8 + n;
            return ascii(pos - n, n);
        };
        let alignment = 32;
        for (let i = 0; i < u64(16); i++) {
            const key = name();
            const bytes = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8][u32(pos)];
            if (!bytes) throw new Error('Expected a single GGUF lookup split.');
            pos += 4;
            if (key === 'general.alignment') alignment = u32(pos);
            pos += bytes;
        }
        if (name() !== 'per_layer_token_embd.weight' || u32(pos) !== 2 || u64(pos + 24) !== 0 ||
            ![16, 32, 64, 128, 256, 512, 4096].includes(alignment)) throw new Error('Expected a GGUF n-gram table.');
        width = u64(pos + 4);
        rows = u64(pos + 12);
        format = ({ 1: 'F16', 7: 'Q5_1', 8: 'Q8_0', 13: 'Q5_K', 14: 'Q6_K', 20: 'IQ4_NL', 30: 'BF16' })[u32(pos + 20)];
        dataOffset = Math.ceil((pos + 32) / alignment) * alignment;
    } else {
        throw new Error('Choose an XE4NGR1 .bin or a single n-gram GGUF split.');
    }
    const rowBytes = pleRowBytes(width, format);
    const tableBytes = rows * rowBytes;
    if (!width || width % 32 || !rows || !Number.isSafeInteger(tableBytes) || tableBytes > file.size - dataOffset) {
        throw new Error('Invalid or truncated PLE table.');
    }
    return { format, rows, width, rowBytes, tableBytes, fileBytes: file.size };
}

function validatePleSelection(config, table) {
    if (!config.ple || (table.rows !== config.ple.rows || table.width !== config.ple.width)) {
        throw new Error('PLE dimensions do not match the selected model.');
    }
    pleRowBytes(table.width, table.format);
    return table.format;
}

// Byte spans between successive tensor offsets in the ISTA-DASLab GSQ-RCO
// GGUF first shards (linked by quantProfiles). Exclude token_embd and MTP.
// Shared tensors and output are read in full, only top-k experts are read.
const RCO_TENSORS = {
    'Qwen/Qwen4-35B-A3B': {
        'GSQ-RCO IQ2_S': [10078912512, 1442927104, 349634560],
        'GSQ-RCO Q2_K_XL': [11081351168, 1449480704, 417177600],
        'GSQ-RCO IQ3_XXS': [12108955648, 1496863232, 417177600],
        'GSQ-RCO IQ3_S': [13119782912, 1562071552, 417177600]
    },
    'Qwen/Qwen3.8-Flash-Next': {
        'GSQ-RCO Q2_0': [33973862400, 2928657920, 437043200],
        'GSQ-RCO IQ2_XS': [35454976000, 3084523520, 337715200],
        'GSQ-RCO IQ3_XXS': [42912972800, 3405667840, 437043200],
        'GSQ-RCO IQ3_S': [50292326400, 3654986240, 521472000]
    }
};

function getMixedReads(config) {
    const format = getQuantFormat(config.quantFormat, config);
    const sizes = format?.packed || RCO_TENSORS[config.hfId]?.[format?.label];
    if (!sizes || format.family !== config.quantizationType || (sizes[0] && (!config.isMoE || !config.numExperts))) return null;
    const [experts, shared, output] = sizes;
    const factor = config.uniqueLayers ? config.numLayers / config.uniqueLayers : 1;
    const activeExperts = experts ? experts * Math.min(1, config.activeExperts / config.numExperts) * factor : 0;
    const total = shared * factor + activeExperts + output;
    return { experts, activeExperts, shared: shared * factor, output, total };
}

function getActiveWeightBytes(config, dtype) {
    return getMixedReads(config)?.total ?? getActiveParamsB(config) * 1e9 * getStoredBytesPerParam(config, dtype);
}

// Checkpoint-specific mixed quants keep lookup-table storage independent of
// transformer precision. Host placement is explicit and never frees unified RAM.
function getModelWeightLayout(modelConfig, dtypeSize, devicesArray = []) {
    const bytes = getStoredBytesPerParam(modelConfig, dtypeSize);
    const lookupParamsB = Math.max(0, Math.min(modelConfig.totalParamsB, Number(modelConfig.lookupParamsB) || 0));
    const format = getQuantFormat(modelConfig.quantFormat, modelConfig);
    const profile = format?.family === modelConfig.quantizationType && modelConfig.quantProfiles?.includes(format) ? format : null;
    const lookupGB = modelConfig.ple && modelConfig.pleFormat
        ? modelConfig.ple.rows * pleRowBytes(modelConfig.ple.width, modelConfig.pleFormat) / 1e9
        : profile ? profile.lookupGB : lookupParamsB * Math.max(bytes, (Number(modelConfig.lookupMinBits) || 0) / 8);
    const coreGB = profile ? profile.coreGB : (modelConfig.totalParamsB - lookupParamsB) * bytes;
    const sharedPool = devicesArray.some(device => /CPU|AI PC|Integrated/i.test(device.type || '') || /Mac |Apple|Strix|DGX Spark|GB10/i.test(device.template || device.name || ''));
    const onHost = lookupGB > 0 && modelConfig.lookupPlacement === 'ram' && !sharedPool;
    return {
        coreGB, lookupGB, totalGB: coreGB + lookupGB,
        deviceWeightsGB: coreGB + (onHost ? 0 : lookupGB),
        hostLookupGB: onHost ? lookupGB : 0,
        placement: onHost ? 'ram' : 'device', sharedPool,
        profile: profile?.label || null,
        sourceUrl: profile ? (profile.sourceUrl || modelConfig.quantSourceUrl) : modelConfig.specSourceUrl || null
    };
}

function getResidentWeightBytes(modelConfig, dtypeSize, devicesArray = []) {
    const profiledResidentGB = Number(modelConfig?.residentWeightsGB);
    if (Number.isFinite(profiledResidentGB) && profiledResidentGB > 0) return profiledResidentGB * 1e9;
    return getModelWeightLayout(modelConfig, dtypeSize, devicesArray).deviceWeightsGB * 1e9;
}


function getDecodeWeightProfile(modelConfig, dtypeSize) {
    const customAggregateGB = Number(modelConfig?.decodeBytesPerPassGB);
    if (Number.isFinite(customAggregateGB) && customAggregateGB > 0) {
        return {
            aggregateWeightBytes: customAggregateGB * 1e9,
            includesKv: true,
            source: 'supplied',
            label: modelConfig.executionProfileName || 'Supplied / mixed execution assumptions'
        };
    }
    const architectureProfile = getArchitectureProfile(modelConfig);
    const format = getQuantFormat(modelConfig.quantFormat, modelConfig);
    return {
        aggregateWeightBytes: getActiveWeightBytes(modelConfig, dtypeSize) * architectureProfile.decodeWeightAccessMultiplier,
        includesKv: false,
        source: 'estimated',
        label: format && format.family === modelConfig.quantizationType && isQuantSupportedForModel(format, modelConfig)
            ? `${format.label} (${format.bitsPerWeight} bits/weight)`
            : `Uniform ${String(modelConfig.quantizationType || '').toUpperCase()} estimate`
    };
}


const KV_CACHE_COMPRESSION_PROFILES = {
    none: {
        label: 'No KV compression (fp16)',
        bitsPerChannel: null,
        quality: 'baseline'
    },
    bf16_kv: {
        label: 'BF16 KV',
        bitsPerChannel: 16,
        quality: 'baseline'
    },
    q8_kv: {
        label: 'Q8_0 KV',
        bitsPerChannel: 8.5,
        quality: 'quantized'
    },
    fp8_kv: {
        label: 'FP8 KV',
        bitsPerChannel: 8,
        quality: 'quantized'
    },
    int4_per_token_head: {
        label: 'INT4 KV (vLLM per token and head)',
        bitsPerChannel: 4,
        scaleBitsPerHead: 32,
        quality: 'quantized'
    },
    q4_kv: {
        label: 'Q4_0 KV',
        bitsPerChannel: 4.5,
        quality: 'quality risk on long context'
    },
    turboquant_3_5: {
        label: 'TurboQuant 3.5-bit KV',
        bitsPerChannel: 3.5,
        quality: 'quantized'
    },
    turboquant_2_5: {
        label: 'TurboQuant 2.5-bit KV',
        bitsPerChannel: 2.5,
        quality: 'slight quality risk'
    }
};

// Keep the two cache types from llama.cpp. An omitted side of an explicit
// -ctk/-ctv pair uses llama.cpp's f16 default. A wholly unreported cache
// stays unknown even though the physics projection needs a fallback.
function getEvidenceKVType(reference) {
    const command = reference.command || '';
    const key = command.match(/(?:^|\s)(?:-ctk|--cache-type-k)[=\s]+([\w.]+)/i)?.[1];
    const value = command.match(/(?:^|\s)(?:-ctv|--cache-type-v)[=\s]+([\w.]+)/i)?.[1];
    let raw = command.match(/(?:^|\s)--kv-cache-dtype[=\s]+([\w.]+)/i)?.[1] || reference.kvCacheDtype || '';
    if (key || value) {
        const pair = String(raw).trim().replace(/^k=(\w+)\s+v=(\w+)$/i, '$1/$2').split('/');
        const [recordedKey, recordedValue] = pair.length === 2 ? pair : ['f16', 'f16'];
        raw = `${key || recordedKey}/${value || recordedValue}`;
    }
    const parts = String(raw).trim().toLowerCase().replace(/^k=(\w+)\s+v=(\w+)$/, '$1/$2').split('/').map(part => {
        if (/^(fp16|float16|half)$/.test(part)) return 'f16';
        if (part === 'bfloat16') return 'bf16';
        return part.trim();
    });
    if (parts.length > 2 || parts.some(part => !part || part === 'auto' || part === 'default')) return null;
    return parts.length === 2 && parts[0] === parts[1] ? parts[0] : parts.join('/');
}

function evidenceKVMode(dtype) {
    if (!dtype) return null;
    const types = dtype.split('/');
    const modes = types.map(type => {
        if (type === 'f16') return 'none';
        if (type === 'bf16') return 'bf16_kv';
        if (type === 'q8_0') return 'q8_kv';
        if (/^(?:fp8(?:_e[45]m[23])?|e[45]m[23])$/.test(type)) return 'fp8_kv';
        if (type === 'q4_0') return 'q4_kv';
        if (type === 'int4_per_token_head') return type;
        if (type === 'q4_1' || type === 'q5_0') return type;
        return null;
    });
    return modes.every(Boolean) ? modes.join('/') : null;
}

function getKVCacheCompressionProfile(modelConfig, dtypeSize = 2) {
    const mode = typeof modelConfig?.kvCacheCompression === 'string' ? modelConfig.kvCacheCompression : 'none';
    if (mode.includes('/')) {
        const [key, value] = mode.split('/');
        const keyProfile = getKVCacheCompressionProfile({ ...modelConfig, kvCacheCompression: key }, dtypeSize);
        const valueProfile = getKVCacheCompressionProfile({ ...modelConfig, kvCacheCompression: value }, dtypeSize);
        return { key: mode, label: `${keyProfile.label} / ${valueProfile.label}`, quality: 'mixed KV',
            bitsPerChannel: ((keyProfile.bitsPerChannel || 16) + (valueProfile.bitsPerChannel || 16)) / 2,
            kvByteMultiplier: (keyProfile.kvByteMultiplier + valueProfile.kvByteMultiplier) / 2 };
    }
    if (mode === 'q4_1' || mode === 'q5_0') {
        const bitsPerChannel = mode === 'q4_1' ? 5 : 5.5;
        return { key: mode, label: mode, bitsPerChannel, quality: 'quantized', kvByteMultiplier: bitsPerChannel / (8 * dtypeSize) };
    }
    const profile = KV_CACHE_COMPRESSION_PROFILES[mode] || KV_CACHE_COMPRESSION_PROFILES.none;
    if (!profile.bitsPerChannel) {
        return {
            key: 'none',
            ...profile,
            kvByteMultiplier: 1
        };
    }

    const sourceBytesPerChannel = Math.max(parseFloat(dtypeSize) || 2, 0.125);
    const bitsPerChannel = profile.bitsPerChannel + (profile.scaleBitsPerHead ? profile.scaleBitsPerHead / getHeadDim(modelConfig) : 0);
    const compressedBytesPerChannel = bitsPerChannel / 8;
    return {
        key: mode,
        ...profile,
        bitsPerChannel,
        kvByteMultiplier: Math.min(1, compressedBytesPerChannel / sourceBytesPerChannel)
    };
}


function getDeviceComputeTflops(device, quantizationType) {
    if (quantizationType === 'fp8') {
        return device.computeTFlops?.fp8 ||
            device.computeTFlops?.int8 ||
            (device.computeTFlops?.float16 ? device.computeTFlops.float16 * 2 : null) ||
            device.computeTFlops?.bfloat16 ||
            device.computeTFlops?.float32 ||
            1;
    }

    return device.computeTFlops?.[quantizationType] ||
        device.computeTFlops?.float16 ||
        device.computeTFlops?.bfloat16 ||
        device.computeTFlops?.float32 ||
        1;
}


// Prefill GEMMs run at the *computation* precision, not the storage
// precision. Weight-only quantization (q4, and int8/fp8 outside engines
// with true low-precision kernels) dequantizes tiles to half precision
// for the matmul, so low-bit storage shrinks memory traffic but does
// not raise compute throughput. Only TensorRT-LLM, vLLM, and SGLang
// ship real W8A8/FP8 GEMM paths.
function getComputationPrecisionTflops(device, modelConfig, frameworkKey) {
    const quant = modelConfig.quantizationType;
    const lowPrecisionEngine = frameworkKey === 'tensorrt_llm' || frameworkKey === 'vllm' || frameworkKey === 'sglang';
    if (quant === 'float32') {
        return getDeviceComputeTflops(device, 'float32');
    }
    if ((quant === 'int8' || quant === 'fp8') && lowPrecisionEngine) {
        return getDeviceComputeTflops(device, quant) * 0.95;
    }
    const halfTflops = getDeviceComputeTflops(device, 'float16');
    const dequantTax = ['q6', 'q5', 'q4', 'q3', 'q2', 'int8', 'fp8'].includes(quant) ? 0.94 : 1.0;
    return halfTflops * dequantTax;
}


// AUTO runtime follows what the evidence shows people actually run:
// llama.cpp on consumer and workstation GPUs and AI PCs, vLLM on
// data-center NVIDIA parts, SGLang on Instinct/Gaudi/TPU, MLX on Macs.
function getDefaultFrameworkForDevice(device) {
    const name = (device.template || device.name || '').toLowerCase();
    if (/mac|apple|\bm[1-6]\b|m[1-6] (max|pro|ultra)/.test(name)) return 'mlx';
    if (/h100|h200|b200|b300|a100|dgx station|gb300/.test(name)) return 'vllm';
    if (/mi355|mi350|mi300|gaudi|tpu|trainium|inferentia/.test(name)) return 'sglang';
    return 'llama_cpp';
}


// Backend-specific efficiency: the same runtime reaches different
// fractions of peak on different drivers (llama.cpp's Metal backend
// streams weights at ~65% of peak and pays more per MoE layer than
// CUDA). Templates declare their backend; profiles may override.
function getBackendEfficiency(frameworkProfile, device) {
    const overrides = (device?.backend && frameworkProfile.backends?.[device.backend]) || {};
    return {
        bandwidthEfficiency: Number.isFinite(overrides.bandwidthEfficiency) ? overrides.bandwidthEfficiency : frameworkProfile.bandwidthEfficiency,
        kvReadEfficiency: Number.isFinite(overrides.kvReadEfficiency) ? overrides.kvReadEfficiency : (frameworkProfile.kvReadEfficiency || frameworkProfile.bandwidthEfficiency),
        moeOverheadScale: Number.isFinite(overrides.moeOverheadScale) && overrides.moeOverheadScale > 0 ? overrides.moeOverheadScale : 1,
        specDraftOverheadScale: Number.isFinite(overrides.specDraftOverheadScale) && overrides.specDraftOverheadScale > 0 ? overrides.specDraftOverheadScale : 1,
        batchedComputeScale: Number.isFinite(overrides.batchedComputeScale) && overrides.batchedComputeScale > 0 ? overrides.batchedComputeScale : 1,
        // MoE prompt processing relative to the same backend's dense GEMMs.
        // Dense and MoE prefill are not off by the same factor on every stack:
        // Intel's SYCL grouped-GEMM path leaves the XMX array far emptier than
        // its dense path does, so one template-wide prefill scale cannot fit both.
        moePrefillScale: Number.isFinite(overrides.moePrefillScale) && overrides.moePrefillScale > 0 ? overrides.moePrefillScale : 1
    };
}


function getFrameworkProfile(modelConfig, devicesArray = defaultDevices()) {
    let frameworkKey = modelConfig.runtimeFramework || 'auto';

    if (frameworkKey === 'auto') {
        frameworkKey = devicesArray.length > 0
            ? getDefaultFrameworkForDevice(devicesArray[0])
            : 'llama_cpp';
    }

    return {
        key: frameworkKey,
        ...(FRAMEWORK_PROFILES[frameworkKey] || XE_PROFILES[frameworkKey] || FRAMEWORK_PROFILES.auto)
    };
}


// Resolves the speculation method, draft length, acceptance curve, draft
// size, and runtime support for a plan. Pure: safe to call from the
// engine, the UI, and the sweeps.
function getSpeculationPlan(modelConfig, frameworkKey = null, devicesArray = null) {
    if ((modelConfig?.optimizationMode || 'none') !== 'speculative') return null;
    const requested = normalizeSpecMethod(modelConfig.specMethod);
    const methodKey = SPECULATION_METHODS[requested] ? requested : 'draft_model';
    const method = SPECULATION_METHODS[methodKey];
    const profile = modelConfig.quantProfiles && getQuantFormat(modelConfig.quantFormat, modelConfig);
    const draft = methodKey === 'dflash' ? modelConfig.dflashDraft
        : (profile && profile.family === modelConfig.quantizationType ? profile[methodKey] : null);
    const runtimeKey = frameworkKey || modelConfig.runtimeFramework || 'llama_cpp';
    const draftTokens = Math.max(1, Math.min(16, Math.round(parseFloat(modelConfig.specTokens) || method.defaultTokens)));
    let acceptance = Number.isFinite(parseFloat(modelConfig.specAcceptance))
        ? Math.max(0.05, Math.min(1, parseFloat(modelConfig.specAcceptance)))
        : method.acceptance;
    const transferred=XE_PROFILES[runtimeKey] && !Number.isFinite(parseFloat(modelConfig.specAcceptance))
        ? draftWorkloadYield(modelConfig,methodKey,draftTokens) : null;
    if (transferred) {
        // Invert the same accepted-prefix curve used for a manual acceptance.
        let lo=0,hi=1;
        for (let i=0;i<24;i++) {
            const mid=(lo+hi)/2;
            let emitted=1,p=1;
            for (let j=0;j<draftTokens;j++) {
                p*=Math.max(.02,mid*method.decay**j);
                emitted+=p;
            }
            if (emitted<transferred.tokens) lo=mid;
            else hi=mid;
        }
        acceptance=(lo+hi)/2;
    }
    // Tokens emitted per verified step: the bonus token plus the
    // expected accepted prefix, with per-position acceptance decaying
    // for autoregressive drafters.
    let survival = 1;
    let expectedAccepted = 0;
    for (let position = 0; position < draftTokens; position += 1) {
        survival *= Math.max(0.02, Math.min(1, acceptance * (method.decay ** position)));
        expectedAccepted += survival;
    }
    const tokensPerStep = 1 + expectedAccepted;

    const numLayers = Math.max(1, parseFloat(modelConfig.numLayers) || 1);
    const activeParamsB = getActiveParamsB(modelConfig);
    // Storage width: a MoE MTP layer keeps every expert resident. Read
    // width: routing touches only the active experts, so one drafted token
    // streams the active slice, not the whole layer (Gemma 4 26B-A4B: the
    // MTP layer holds ~0.87B but a draft token reads ~0.13B; charging the
    // full width made MTP lose to plain decode while the lab measures x1.6).
    const layerParamsB = (method.draftUsesTotalLayerWidth ? modelConfig.totalParamsB : activeParamsB) / numLayers;
    const layerReadParamsB = activeParamsB / numLayers;
    const vocabSize = parseFloat(modelConfig.vocabSize) || DEFAULT_VOCAB_SIZE;
    const hiddenSize = Math.max(1, parseFloat(modelConfig.hiddenSize) || 4096);
    const headParamsB = vocabSize * hiddenSize / 1e9;
    let draftParamsB = 0;
    let draftLabel = method.label;
    if (draft) {
        draftParamsB = draft.paramsB;
        draftLabel = methodKey === 'dflash' ? 'DFlash-2' : method.label;
    } else if (method.kind === 'autoregressive-model') {
        const ratio = Number.isFinite(parseFloat(modelConfig.specDraftRatio)) ? Math.max(0.002, Math.min(1, parseFloat(modelConfig.specDraftRatio))) : method.defaultDraftRatio;
        const named = modelConfig.specDraftModel && Object.values(MODEL_PRESETS).find(preset => preset.hfId && preset.hfId.toLowerCase() === String(modelConfig.specDraftModel).toLowerCase());
        draftParamsB = named ? named.totalParamsB : Math.max(0.1, modelConfig.totalParamsB * ratio);
        draftLabel = named ? (named.label || modelConfig.specDraftModel) : `${draftParamsB.toFixed(1)}B draft model`;
    } else if (method.kind !== 'lookup') {
        // Memory: draft layers plus (for heads with their own vocabulary)
        // an embedding table and a reduced LM head.
        draftParamsB = layerParamsB * method.draftLayersOfTarget + (method.ownHead ? headParamsB * (1 + (method.headVocabFraction || 1)) : 0);
    }
    const supported = Boolean(XE_PROFILES[runtimeKey]?.methods.includes(methodKey)) || Boolean(method.runtimes[runtimeKey]) ||
        (runtimeKey === 'ollama' && method.runtimes.ollama && devicesArray?.some(device => /mac|apple|\bm[1-5]\b/i.test(`${device.template || ''} ${device.name || ''}`)));
    const missingModelSupport = method.requiresModelField ? !modelConfig[method.requiresModelField] : false;
    return {
        method: methodKey,
        kind: method.kind,
        label: method.label,
        draftLabel,
        draftTokens,
        acceptance,
        decay: method.decay,
        expectedAccepted,
        ...(XE_PROFILES[runtimeKey] ? {yieldModels:transferred?.models||0,
            verificationTokens:transferred ? Math.min(draftTokens,Math.max(expectedAccepted,transferred.proposed)) : draftTokens,
            workload:modelConfig.draftWorkload||'auto'} : {}),
        tokensPerStep,
        draftParamsB,
        draftLayers: draft?.numLayers || (method.kind === 'autoregressive-model' ? Math.max(8, Math.round(numLayers * Math.cbrt(draftParamsB / Math.max(modelConfig.totalParamsB, 0.1)))) : (method.draftLayersOfTarget || 0)),
        reusesTargetHead: Boolean(method.reusesTargetHead),
        draftHeadParamsB: method.ownHead ? headParamsB * (method.headVocabFraction || 1) : 0,
        draftLayerParamsB: draft || method.kind === 'autoregressive-model' ? draftParamsB : layerParamsB * (method.draftLayersOfTarget || 0),
        // Bytes one drafted token actually streams through the draft layers.
        draftLayerReadParamsB: draft || method.kind === 'autoregressive-model' ? draftParamsB : layerReadParamsB * (method.draftLayersOfTarget || 0),
        headParamsB,
        draft,
        kvLayers: draft?.numLayers || method.kvLayers || 0,
        kvWindow: draft?.slidingWindow || method.kvWindow || null,
        bufferGB: (method.bufferGB || 0) + (method.bufferGBPerToken || 0) * draftTokens,
        lookupSeconds: method.lookupSeconds || 0,
        supported,
        supportNote: method.runtimes[runtimeKey] || null,
        missingModelSupport,
        runtimes: method.runtimes
    };
}


// Extra device memory a speculation plan needs: draft weights, the
// draft's KV cache (bounded for block drafters), and scratch buffers.
function getSpeculationMemoryBytes(modelConfig, dtypeSize, plan = null, devicesArray = null) {
    if (modelConfig?.optimizationMode !== 'speculative') return 0;
    const resolved = plan || getSpeculationPlan(modelConfig, getFrameworkProfile(modelConfig, devicesArray || defaultDevices()).key, devicesArray);
    if (!resolved?.supported || resolved.missingModelSupport || resolved.kind === 'lookup') return 0;
    // Heads/drafts ship at or above the target's storage width (Q8 GGUF, BF16 safetensors).
    const bytesPerParam = resolved.draft?.bytesPerParam || Math.max(getStoredBytesPerParam(modelConfig, dtypeSize), 1);
    const weightBytes = resolved.draftParamsB * 1e9 * bytesPerParam;
    const numLayers = Math.max(1, parseFloat(modelConfig.numLayers) || 1);
    const kvDepth = resolved.kvWindow ? Math.min(resolved.kvWindow, modelConfig.seqLength || 1) : (modelConfig.seqLength || 1);
    const targetKvPerLayer = resolved.draft
        ? 2 * 2 * kvDepth * (modelConfig.batchSize || 1) * resolved.draft.headDim * resolved.draft.numKVHeads
        : calculateKVCacheBytes({ ...modelConfig, sparseAttention: undefined, attentionMechanism: modelConfig.attentionMechanism === 'mla' ? 'mla' : 'grouped_query', fullAttentionLayers: undefined, fullAttentionInterval: undefined, slidingWindow: undefined }, 1, kvDepth) / numLayers;
    const kvLayers = resolved.kind === 'autoregressive-model' ? resolved.draftLayers : resolved.kvLayers;
    return weightBytes + targetKvPerLayer * kvLayers + resolved.bufferGB * 1e9;
}


function getOptimizationAdjustments(modelConfig) {
    const mode = modelConfig.optimizationMode || 'none';
    const batchSize = modelConfig.batchSize || 1;
    const seqLength = modelConfig.seqLength || 2048;

    const adjustments = {
        decodeMultiplier: 1,
        prefillMultiplier: 1,
        prefillTrafficMultiplier: 1,
        decodeTrafficMultiplier: 1,
        networkMultiplier: 1,
        label: 'Standard inference'
    };

    if (mode === 'speculative') {
        const plan = getSpeculationPlan(modelConfig);
        // The nominal multiplier ignores draft cost; the decode engine
        // computes the real step time (verification memory/compute,
        // draft passes, MoE expert growth) per device.
        adjustments.decodeMultiplier = plan.tokensPerStep;
        adjustments.networkMultiplier = 1.05;
        adjustments.label = `Speculative decoding (${plan.label}, ${plan.tokensPerStep.toFixed(2)} tokens/step)`;
        adjustments.speculation = {
            ...plan,
            candidateCount: plan.draftTokens,
            draftRatio: plan.draftParamsB > 0 ? plan.draftParamsB / Math.max(modelConfig.totalParamsB, 0.1) : 0,
            expectedOutputTokens: plan.tokensPerStep
        };
    } else if (mode === 'continuous_batching') {
        adjustments.decodeMultiplier = batchSize > 1 ? 1.18 : 1.05;
        adjustments.prefillMultiplier = batchSize > 1 ? 1.08 : 1.0;
        adjustments.label = 'Continuous batching';
    } else if (mode === 'paged_attention') {
        adjustments.decodeMultiplier = seqLength >= 8192 ? 1.12 : 1.06;
        adjustments.decodeTrafficMultiplier = seqLength >= 8192 ? 0.88 : 0.94;
        adjustments.prefillTrafficMultiplier = 0.96;
        adjustments.label = 'Paged attention';
    } else if (mode === 'flash_attention') {
        adjustments.prefillMultiplier = seqLength >= 4096 ? 1.20 : 1.10;
        adjustments.prefillTrafficMultiplier = seqLength >= 4096 ? 0.90 : 0.95;
        adjustments.label = 'Flash attention';
    }

    return adjustments;
}


// Per-token, per-device coordination time. Multi-device decode pays
// real fixed latency on every collective: ~2 all-reduces per layer for
// tensor parallelism, one activation handoff per stage boundary for
// pipelines. This is why tensor parallel over PCIe scales far worse
// than the bandwidth math alone suggests.
// A host bounce serializes two copies. Limit each leg to the host path
// rather than treating a high-speed device fabric as a PCIe link.
function hostStaging(config, devices) {
    return config?.transferMode === 'host' && devices.length > 1 && devices.every(d => d.type === 'GPU') &&
        config.parallelismStrategy !== 'data' && config.runtimeFramework !== 'exo';
}

function transferBandwidth(device, staged) {
    const link = device.networkBandwidthGBps || 0;
    return staged ? Math.min(link, device.hostLinkGBps || 32, device.ddr5BandwidthGBps || OVERFLOW_BANDWIDTH.ddr5_7200) / 2 : link;
}

function getMinInterconnectBandwidth(devicesArray, config) {
    const staged = hostStaging(config, devicesArray);
    return devicesArray.length > 1
        ? Math.min(...devicesArray.map(device => transferBandwidth(device, staged)))
        : Infinity;
}

function calculateDecodeCoordinationTimeSeconds(modelConfig, devicesArray) {
    if (!devicesArray || devicesArray.length <= 1) return 0;

    const frameworkProfile = getFrameworkProfile(modelConfig, devicesArray);
    const strategy = modelConfig.parallelismStrategy || 'pipeline';
    if (strategy === 'data') return 0;

    const tensorLike = ['tensor', 'hybrid_tp_pp', 'hybrid_tp_dp', 'expert', 'sequence', 'context'].includes(strategy);

    if (frameworkProfile.key === 'exo' && tensorLike) {
        // EXO coordinates whole nodes over a network fabric; its
        // per-step cost is dominated by cross-node round trips.
        const minInterconnectBandwidth = Math.max(1, getMinInterconnectBandwidth(devicesArray));
        const baseLatencyMs = ((devicesArray.length - 1) * 6) + (modelConfig.isMoE ? 4 : 0);
        const rdmaReferenceBandwidth = INTERCONNECT_BANDWIDTH.thunderbolt5_rdma;
        return (baseLatencyMs * (rdmaReferenceBandwidth / minInterconnectBandwidth)) / 1000;
    }

    const deviceCount = devicesArray.length;
    const minBw = Math.max(0.5, getMinInterconnectBandwidth(devicesArray, modelConfig));
    const copies = hostStaging(modelConfig, devicesArray) ? 2 : 1;
    const legBw = minBw * copies;
    // Fixed exposed latency per collective by link class, in seconds.
    // NVLink/NVSwitch with fused custom all-reduce kernels ~4 us;
    // PCIe peer copies ~30 us; network links ~120 us. At batch 1 the
    // collective cannot hide behind compute, so it is fully exposed.
    const baseLatencySeconds = copies * (legBw >= 300 ? 4 : (legBw >= 60 ? 20 : (legBw >= 16 ? 30 : 120))) / 1e6;
    // llama.cpp's row split reduces through plain device copies rather
    // than fused NCCL kernels; measured 2-GPU row-split runs land at
    // ~1.7x of layer-split, consistent with roughly double the
    // per-collective latency of a NCCL engine.
    const latencySeconds = tensorLike && frameworkProfile.key === 'llama_cpp' ? baseLatencySeconds * 2 : baseLatencySeconds;
    // Activations move at fp16 regardless of weight quantization.
    const activationBytes = 2 * Math.max(1, modelConfig.hiddenSize || 4096) * Math.max(1, modelConfig.batchSize || 1);
    const layers = Math.max(1, modelConfig.numLayers || 1);

    if (tensorLike) {
        const latencyScale = strategy === 'expert' ? 1.5 : 1;
        const ringPayloadSeconds = (activationBytes * 2 * (deviceCount - 1) / deviceCount) / (minBw * 1e9);
        return layers * 2 * ((latencySeconds * latencyScale) + ringPayloadSeconds);
    }

    if (strategy === 'pipeline') {
        // One handoff per stage boundary; each device carries its
        // share so the summed pipeline time counts each hop once.
        const hopSeconds = latencySeconds + activationBytes / (minBw * 1e9);
        return ((deviceCount - 1) * hopSeconds) / deviceCount;
    }

    return 0;
}

function getMemoryProportion(devicesArray, deviceIndex) {
    const totalSystemMemory = devicesArray.reduce((sum, device) => sum + device.memoryGB * 1e9, 0);
    const deviceMemory = devicesArray[deviceIndex]?.memoryGB * 1e9 || 0;
    return totalSystemMemory > 0 ? deviceMemory / totalSystemMemory : 1;
}


function getParallelismScales(modelConfig, devicesArray, deviceIndex) {
    const deviceCount = Math.max(devicesArray.length, 1);
    const strategy = modelConfig.parallelismStrategy || 'pipeline';
    const memoryProportion = getMemoryProportion(devicesArray, deviceIndex);

    if (strategy === 'tensor' || strategy === 'hybrid_tp_pp' || strategy === 'hybrid_tp_dp') {
        return { residentScale: 1 / deviceCount, accessedScale: 1 / deviceCount, kvScale: 1 / deviceCount, activationScale: 1 / deviceCount };
    }

    if (strategy === 'pipeline') {
        return { residentScale: memoryProportion, accessedScale: memoryProportion, kvScale: memoryProportion, activationScale: memoryProportion };
    }

    if (strategy === 'expert') {
        const participatingDevices = Math.min(deviceCount, Math.max(modelConfig.activeExperts || 1, 1));
        return { residentScale: 1 / deviceCount, accessedScale: 1 / participatingDevices, kvScale: 1, activationScale: 1 };
    }

    if (strategy === 'sequence' || strategy === 'context') {
        return { residentScale: 1, accessedScale: 1, kvScale: 1 / deviceCount, activationScale: 1 / deviceCount };
    }

    return { residentScale: 1, accessedScale: 1, kvScale: 1, activationScale: 1 };
}


function getParallelismComputeScale(modelConfig, devicesArray, deviceIndex) {
    const count = Math.max(devicesArray.length, 1);
    const strategy = modelConfig.parallelismStrategy || 'pipeline';
    if (strategy === 'data') return 1;
    if (strategy === 'pipeline') return getMemoryProportion(devicesArray, deviceIndex);
    if (strategy === 'expert') return 1 / Math.min(count, Math.max(modelConfig.activeExperts || 1, 1));
    return 1 / count;
}


function getTensorCommunicationEfficiency(devicesArray, config) {
    if (devicesArray.length <= 1) return 1;

    const minBw = getMinInterconnectBandwidth(devicesArray, config);

    // Collective latency is modeled explicitly per token in
    // calculateDecodeCoordinationTimeSeconds; this factor covers only
    // residual kernel-overlap and contention losses.
    if (minBw >= 300) return 0.97;
    if (minBw >= 64) return 0.95;
    if (minBw >= 32) return 0.93;
    if (minBw >= 16) return 0.88;
    return 0.80;
}


function calculateSystemRateFromDeviceRates(deviceRates, strategy, batchSize, devicesArray, options = {}) {
    const validRates = deviceRates.filter(rate => Number.isFinite(rate) && rate > 0);
    if (validRates.length === 0) return 0;

    const minRate = Math.min(...validRates);
    const sumRate = validRates.reduce((sum, rate) => sum + rate, 0);
    const stageTimes = validRates.map(rate => 1 / rate);

    if (strategy === 'data') {
        return sumRate;
    }

    const applyAggregationPenalty = options.applyAggregationPenalty !== false;

    if (strategy === 'tensor' || strategy === 'hybrid_tp_pp' || strategy === 'hybrid_tp_dp') {
        return minRate * (applyAggregationPenalty ? getTensorCommunicationEfficiency(devicesArray, options.linkConfig) : 1);
    }

    if (strategy === 'pipeline') {
        // One device is not a pipeline: its rate is the rate. Across
        // stages, a batch of sequences streams through (micro-batching:
        // the slowest stage sets the pace, with bubble losses), while a
        // single sequence visits every stage in turn.
        if (validRates.length === 1) return validRates[0];
        return batchSize > 1
            ? (1 / Math.max(...stageTimes)) * 0.85
            : 1 / stageTimes.reduce((sum, value) => sum + value, 0);
    }

    if (strategy === 'expert') {
        return minRate * (applyAggregationPenalty ? 0.9 : 1);
    }

    return minRate * (applyAggregationPenalty ? 0.92 : 1);
}


// Physical-roofline aggregation deliberately removes every modeled
// software, collective, scheduling, and pipeline-warmup loss. Device
// rates passed here are already based on official peak hardware specs.
function calculateIdealSystemRateFromDeviceRates(deviceRates, strategy, batchSize) {
    const validRates = deviceRates.filter(rate => Number.isFinite(rate) && rate > 0);
    if (validRates.length === 0) return 0;

    const minRate = Math.min(...validRates);
    if (strategy === 'data') return validRates.reduce((sum, rate) => sum + rate, 0);
    if (strategy === 'pipeline' && batchSize <= 1) {
        return 1 / validRates.reduce((seconds, rate) => seconds + (1 / rate), 0);
    }
    return minRate;
}


// Peak compute uses the declared arithmetic precision. Runtime-specific
// kernel and dequantization costs belong to the expected path only.
function peakDecodeTflops(device, quant) {
    const precision = ['float32','bfloat16','int8','fp8'].includes(quant) ? quant : 'float16';
    return getDeviceComputeTflops(device,precision);
}

// The optimization target includes a dispatch budget. This assumption
// can change as runtimes evolve, independently of the hardware ideal.
function calculateMinimalRuntimeOverheadSeconds(modelConfig, layerShare = 1) {
    const profiles = Object.values(FRAMEWORK_PROFILES).filter(profile => Number.isFinite(profile.perLayerOverheadUs));
    const floorProfile = {
        perLayerOverheadUs: Math.min(...profiles.map(profile => profile.perLayerOverheadUs)),
        perTokenOverheadUs: Math.min(...profiles.map(profile => profile.perTokenOverheadUs || 0))
    };
    return calculateDecodeRuntimeOverheadSeconds(modelConfig, floorProfile, { kernelOverheadScale: 1 }, layerShare, 0);
}

function calculateProjectionBounds(modelConfig, metrics, strategy, devicesArray) {
    const physicalRates = [];
    const latencyBoundRates = [];
    const optimizedRates = [];
    const modeledCoordinationSeconds = calculateDecodeCoordinationTimeSeconds(modelConfig, devicesArray);

    metrics.forEach((metric, index) => {
        const passRate = Math.max(metric.theoreticalMaxTokensPerSecond || 0, 0);
        if (!Number.isFinite(passRate) || passRate <= 0) return;
        const share = strategy === 'pipeline'
            ? getParallelismScales(modelConfig, devicesArray, index).accessedScale : 1;
        const latency = modeledCoordinationSeconds * share + calculateMinimalRuntimeOverheadSeconds(modelConfig,share);
        const spec = metric.speculation?.effective ? metric.speculation : null;
        if (!spec) {
            physicalRates.push(passRate);
            latencyBoundRates.push(1 / (1 / passRate + latency));
            optimizedRates.push(1 / (1 / passRate + latency));
            return;
        }
        // Hardware limit: verify the full window at peak compute with a
        // single target read and perfect draft overlap. An observed acceptance
        // ratio or a slow kernel must never change this limit.
        const windowTokens = 1 + spec.draftTokens;
        const verify = Math.max(1 / metric.theoreticalMemoryMaxTokensPerSecond,
            windowTokens * metric.peakDecodeComputeSeconds);
        physicalRates.push(windowTokens / verify);
        latencyBoundRates.push(windowTokens / (verify + latency));

        // A serial draft and additional routed experts cost real bytes.
        // Use the configured window, never the measured adaptive window.
        const targetGB = metric.activeModelSizeGB + metric.activeWeightSizeGB * (spec.peakWeightScale - 1);
        const draftGB = modelConfig[SEPARATE_DRAFT] ? 0 : spec.draftTrafficGB;
        const step = Math.max(targetGB / metric.effectiveBandwidthGBps,
            windowTokens * metric.peakDecodeComputeSeconds) + draftGB / metric.effectiveBandwidthGBps + latency;
        // Use the caller's explicit acceptance if specified. Otherwise this
        // is a best-case target, with all proposed tokens accepted.
        const emitted = Number.isFinite(parseFloat(modelConfig.specAcceptance)) ? spec.tokensPerStep : windowTokens;
        optimizedRates.push(Math.max(1 / (1 / passRate + latency), emitted / step));
    });

    return {
        physicalTokS: calculateIdealSystemRateFromDeviceRates(physicalRates, strategy, modelConfig.batchSize || 1),
        latencyBoundTokS: calculateIdealSystemRateFromDeviceRates(latencyBoundRates, strategy, modelConfig.batchSize || 1),
        optimizedTokS: calculateIdealSystemRateFromDeviceRates(optimizedRates, strategy, modelConfig.batchSize || 1),
        modeledCoordinationSeconds
    };
}


function getSystemRateOptions(modelConfig) {
    // A supplied end-to-end overhead already contains the runtime and
    // collective loss. Applying the generic topology haircut as well
    // would charge the same loss twice.
    const hasProfiledOverhead = Number.isFinite(modelConfig?.decodeOverheadMs) && modelConfig.decodeOverheadMs >= 0;
    return { applyAggregationPenalty: !hasProfiledOverhead, linkConfig: modelConfig };
}


// Qwen sparse attention keeps the entire KV history available. Each query
// scores one pooled key per group, then reads only the selected token blocks.
// The pooled index is a separate FP16 key stream, even for quantized KV.
function getSparseAttentionWork(modelConfig, depth) {
    const index = modelConfig.sparseAttention;
    const layers = getAttentionLayerMix(modelConfig)?.fullLayers ?? modelConfig.numLayers;
    const groups = Math.ceil(depth / index.groupSize);
    const selected = Math.min(depth, index.budget);
    return {
        selected,
        indexBytes: layers * groups * index.headDim * 2,
        indexFlops: layers * groups * 2 * index.heads * index.headDim,
        // Integral of min(t, budget) over a causal prompt, divided by depth.
        meanSelected: selected * (1 - selected / (2 * Math.max(1, depth)))
    };
}

// KV bytes for `contextTokens` cached positions (defaults to the full
// configured window, i.e. the allocation). Pass the decode depth to get
// the bytes one decode step actually reads.
function calculateKVCacheBytes(modelConfig, kvScale = 1, contextTokens = null, readOnly = false) {
    const kvCacheDtypeSize = 2;
    const kvCompressionProfile = getKVCacheCompressionProfile(modelConfig, kvCacheDtypeSize);
    const batchSize = Math.max(parseFloat(modelConfig.batchSize) || 1, 1);
    const seqLength = Math.max(parseFloat(modelConfig.seqLength) || 1, 1);
    const depth = Math.max(0, Number.isFinite(parseFloat(contextTokens)) ? parseFloat(contextTokens) : seqLength);
    const sparse = modelConfig.sparseAttention && getSparseAttentionWork(modelConfig, depth);
    const layerTokens = getAttendedLayerTokens(modelConfig, readOnly && sparse ? sparse.selected : depth);

    // MLA stores one compressed latent vector plus the RoPE key
    // component per token/layer; applying a generic GQA head count on
    // top of kv_lora_rank overstates long-context cache by multiples.
    if (modelConfig.attentionMechanism === 'mla' && Number(modelConfig.kvLoraRank) > 0) {
        const latentChannels = Number(modelConfig.kvLoraRank) + Math.max(0, Number(modelConfig.qkRopeHeadDim ?? 64));
        return batchSize * layerTokens * latentChannels * kvCacheDtypeSize *
            kvCompressionProfile.kvByteMultiplier * kvScale;
    }

    const headDim = getHeadDim(modelConfig);
    const kvHeads = getKVHeads(modelConfig);
    const globalTokens = getGlobalLayerTokens(modelConfig, depth);
    const channels = (layerTokens - globalTokens) * headDim * kvHeads +
        globalTokens * (modelConfig.globalHeadDim || headDim) * (modelConfig.globalNumKVHeads || kvHeads);
    const kvBytes = 2 * channels * kvCacheDtypeSize * kvCompressionProfile.kvByteMultiplier;
    return batchSize * (kvBytes + (sparse ? sparse.indexBytes : 0)) * kvScale;
}

function calculateMemoryBreakdown(modelConfig, dtypeSize, deviceCount, isPipeline, deviceIndex, devicesArray = defaultDevices()) {
	const architectureProfile = getArchitectureProfile(modelConfig);
	const parallelScales = getParallelismScales(modelConfig, devicesArray, deviceIndex);
	// KV cache entries are stored at fp16 by every mainstream runtime
	// regardless of weight quantization; only explicit KV compression
	// (the TurboQuant modes) shrinks them.
    const paramsMemory = getResidentWeightBytes(modelConfig, dtypeSize, devicesArray);
	const kvCacheMemory = calculateKVCacheBytes(modelConfig, 1);
	const intermediateSize = modelConfig.intermediateSize || (4 * modelConfig.hiddenSize);
	const activationSizePerLayer = modelConfig.batchSize * modelConfig.seqLength *
		(modelConfig.hiddenSize + intermediateSize * 0.35) * dtypeSize * architectureProfile.activationMultiplier;
	// Inference reuses activation buffers layer to layer: only a couple of
	// layers are ever in flight, unlike training which keeps all of them
	// for the backward pass. Traffic still touches every layer once.
	const activationWorkingSetLayers = Math.min(modelConfig.numLayers, 2);
	const activationMemory = activationSizePerLayer * activationWorkingSetLayers;
	const activationTrafficMemory = activationSizePerLayer * modelConfig.numLayers;
	// Flash/tiled attention (every modern runtime) never materializes the
	// S x S score matrix in device memory; the workspace is linear in
	// sequence length (Q/O tiles plus softmax statistics).
	const attentionMemory = modelConfig.batchSize * modelConfig.seqLength *
		modelConfig.hiddenSize * 2 * dtypeSize * architectureProfile.attentionMemoryMultiplier;

	const adjustedParamsMemory = paramsMemory * parallelScales.residentScale;
	const adjustedKVCacheMemory = kvCacheMemory * parallelScales.kvScale;
	const adjustedActivationMemory = activationMemory * parallelScales.activationScale;
	const adjustedActivationTrafficMemory = activationTrafficMemory * parallelScales.activationScale;
	const adjustedAttentionMemory = attentionMemory * parallelScales.activationScale;
	// Draft heads/models follow the weight sharding of the target.
    const speculationMemory = modelConfig[SEPARATE_DRAFT] ? 0 : getSpeculationMemoryBytes(modelConfig, dtypeSize, null, devicesArray) * parallelScales.residentScale;

	return {
		paramsMemory: adjustedParamsMemory,
		kvCacheMemory: adjustedKVCacheMemory,
		activationMemory: adjustedActivationMemory,
		activationTrafficMemory: adjustedActivationTrafficMemory,
		attentionMemory: adjustedAttentionMemory,
		speculationMemory,
		total: adjustedParamsMemory + adjustedKVCacheMemory +
			   adjustedActivationMemory + adjustedAttentionMemory + speculationMemory
	};
}


function calculateNetworkTraffic(modelConfig, dtypeSize, deviceCount, isPipeline) {
	if (deviceCount <= 1) return 0;

	const architectureProfile = getArchitectureProfile(modelConfig);
	const batchSize = modelConfig.batchSize;
	const seqLength = modelConfig.seqLength;
	const hiddenSize = modelConfig.hiddenSize;
	// Activations cross devices at fp16 regardless of weight quantization.
	const activationDtypeSize = 2;

	if (isPipeline) {
		// Pipeline parallelism: activation handoff between stages during inference
		const activationSize = batchSize * seqLength * hiddenSize * activationDtypeSize;
		return activationSize * (deviceCount - 1) * architectureProfile.networkTrafficMultiplier;
	} else {
		// Tensor parallelism: activation collectives for each forward step
		const activationSize = batchSize * seqLength * hiddenSize * activationDtypeSize;
		return activationSize * 2 * (deviceCount - 1) / deviceCount * architectureProfile.networkTrafficMultiplier;
	}
}


// Improved FLOPs calculation (more accurate for forward and backward pass)
// Prefill FLOPs. Linear layers cost 2 FLOPs per active parameter per
// token (the "2N" rule, which covers attention projections, FFN/expert
// matrices, and the LM head without re-deriving every architecture's
// matrix shapes). Attention scores add 4 x heads x head_dim per cached
// position; causal masking with tiled kernels halves that on average,
// and sliding-window / linear layers attend far fewer positions.
function calculateTransformerFlops(modelConfig) {
    const batchSize = Math.max(parseFloat(modelConfig.batchSize) || 1, 1);
    const seqLength = Math.max(parseFloat(modelConfig.seqLength) || 1, 1);
    const numHeads = Math.max(parseFloat(modelConfig.numHeads) || 1, 1);
    const headDim = getPrefillAttentionDim(modelConfig);
    const activeParams = Math.max(Number(modelConfig.prefillActiveParamsB) || getActiveParamsB(modelConfig), 0.001) * 1e9;
    const sparse = modelConfig.sparseAttention && getSparseAttentionWork(modelConfig, seqLength);
    const layerTokens = getAttendedLayerTokens(modelConfig, sparse ? sparse.meanSelected * 2 : seqLength);
    // Average causal span is half the prompt; per-layer attended tokens
    // already encode windows and linear layers.
    const globalTokens = getGlobalLayerTokens(modelConfig, seqLength);
    const scoreFlopsPerToken = 2 * numHeads * (headDim * (layerTokens - globalTokens) +
        globalTokens * (modelConfig.globalHeadDim || headDim));
    return batchSize * seqLength * ((2 * activeParams) + scoreFlopsPerToken + (sparse ? sparse.indexFlops / 2 : 0));
}

// A template's prefillEfficiencyScale is a number, or a per-runtime map
// ({ llama_cpp: 0.8, default: 1 }) when only some backends miss the
// hardware's matrix paths (llama.cpp's Metal backend on Apple M5 does not
// use the Neural Accelerators that MLX does).
function getDevicePrefillScale(device, frameworkKey) {
    const raw = device?.prefillEfficiencyScale;
    const value = raw && typeof raw === 'object'
        ? (Number.isFinite(raw[frameworkKey]) ? raw[frameworkKey] : raw.default)
        : raw;
    return Number.isFinite(value) && value > 0 ? value : 1;
}

// Per-head width for prefill attention FLOPs. MLA prefill runs the
// non-absorbed projection: scores over qk_nope + qk_rope, values over
// v_head_dim (DeepSeek V3/V4, GLM-5, Kimi: 128 + 64 and 128), so the
// 4·heads·dim·positions rule needs their average, not hidden/heads.
function getPrefillAttentionDim(modelConfig) {
    if (modelConfig.attentionMechanism === 'mla' && Number(modelConfig.kvLoraRank) > 0) {
        const qkDim = (Number(modelConfig.qkNopeHeadDim) || 128) + Number(modelConfig.qkRopeHeadDim ?? 64);
        const vDim = Number(modelConfig.vHeadDim) || 128;
        return (qkDim + vDim) / 2;
    }
    return getHeadDim(modelConfig);
}

// Per-head score/value width the decode attention kernel works over.
// MLA runs decode in the absorbed form (every head reads the shared
// latent + RoPE key and the latent value), so the arithmetic per
// attended position is 4·kv_lora_rank + 2·rope, not 4·head_dim.
function getDecodeAttentionDim(modelConfig) {
    if (modelConfig.attentionMechanism === 'mla' && Number(modelConfig.kvLoraRank) > 0) {
        const rope = Math.max(0, Number(modelConfig.qkRopeHeadDim ?? 64));
        return Number(modelConfig.kvLoraRank) + rope / 2;
    }
    return getHeadDim(modelConfig);
}

// GEMM/GEMV FLOPs for one decode step: 2 per active parameter per
// sequence (the 2N rule).
function calculateDecodeGemmFlops(modelConfig) {
    const batchSize = Math.max(parseFloat(modelConfig.batchSize) || 1, 1);
    const activeParams = Math.max(getActiveParamsB(modelConfig), 0.001) * 1e9;
    return batchSize * 2 * activeParams;
}

// Attention-score FLOPs for one decode step: every sequence's new token
// attends its whole (windowed) KV — 4·heads·dim per attended position.
function calculateDecodeAttentionFlops(modelConfig) {
    const batchSize = Math.max(parseFloat(modelConfig.batchSize) || 1, 1);
    const depth = Math.max(parseFloat(modelConfig.seqLength) || 1, 1);
    const numHeads = Math.max(parseFloat(modelConfig.numHeads) || 1, 1);
    const sparse = modelConfig.sparseAttention && getSparseAttentionWork(modelConfig, depth);
    const layerTokens = getAttendedLayerTokens(modelConfig, sparse ? sparse.selected : depth);
    const globalTokens = getGlobalLayerTokens(modelConfig, depth);
    const width = getDecodeAttentionDim(modelConfig);
    return batchSize * (4 * numHeads * (width * (layerTokens - globalTokens) +
        globalTokens * (modelConfig.globalHeadDim || width)) + (sparse ? sparse.indexFlops : 0));
}

// Decode FLOPs for one step over `batchSize` sequences at the
// configured context depth (seqLength is the depth here; callers pass
// the decode-context config).
function calculateDecodeFlops(modelConfig) {
    return calculateDecodeGemmFlops(modelConfig) + calculateDecodeAttentionFlops(modelConfig);
}

function calculateDecodeKVCacheBytes(modelConfig, dtypeSize, kvScale = 1) {
    return calculateKVCacheBytes(modelConfig, kvScale, getDecodeContextTokens(modelConfig), true);
}

// A single-request, target-only trace. Use the same layer and FLOP functions
// as predict(), but strip quantization, execution overrides and speculation.
// Cold, batch-one target pass. Count logical bytes, before hardware-specific
// reuse, kernel efficiency, parallelism, offload or draft acceptance.
function scoreModelTraffic(modelConfig) {
    const config = normalizeModelConfig({ ...modelConfig, batchSize: 1, optimizationMode: 'none' });
    const dtype = DTYPE_SIZES[config.quantizationType];
    const depth = getDecodeContextTokens(config);
    const layout = getModelWeightLayout(config, dtype);
    const activeGB = getActiveWeightBytes(config, dtype) / 1e9;
    const kvGB = calculateDecodeKVCacheBytes(config, dtype) / 1e9;
    const lookupReadGB = config.ple ? layout.lookupGB * config.ple.reads / config.ple.rows : 0;
    const totalGB = activeGB + kvGB + lookupReadGB;
    const limit = Math.floor(config.contextLength || config.maxPositionEmbeddings || 0);
    // Sliding windows and sparse attention can plateau before the crossover.
    const kvAt = tokens => calculateKVCacheBytes(config, 1, tokens, true) / 1e9;
    let kvCrossoverTokens = null;
    if (Number.isSafeInteger(limit) && limit > 0 && kvAt(limit) >= activeGB) {
        let lo = 1, hi = limit;
        while (lo < hi) {
            const mid = lo + Math.floor((hi - lo) / 2);
            if (kvAt(mid) >= activeGB) hi = mid;
            else lo = mid + 1;
        }
        kvCrossoverTokens = lo;
    }
    return {
        promptTokens: config.promptTokens, outputTokens: config.outputTokens, decodeDepthTokens: depth,
        checkpointGB: layout.totalGB, lookupGB: layout.lookupGB, mixedReads: getMixedReads(config),
        maxContextTokens: limit || null, uniqueLayers: config.uniqueLayers || config.numLayers, layerPasses: config.numLayers,
        residentKvGB: calculateKVCacheBytes(config) / 1e9,
        activeWeightReadGB: activeGB, kvReadGB: kvGB, lookupReadGB, totalReadGB: totalGB,
        tokensPerTB: 1000 / totalGB, kvCrossoverTokens,
        decodeGFlops: calculateDecodeFlops({ ...config, seqLength: depth }) / 1e9,
        prefillTFlops: calculateTransformerFlops({ ...config, seqLength: config.promptTokens }) / 1e12,
        exceedsModelLimit: limit > 0 && config.seqLength > limit
    };
}

// BF16 is a reference width, even for checkpoints only shipped in low bits.
function measureModelBlueprint(modelConfig) {
    const config = normalizeModelConfig({
        ...modelConfig, batchSize: 1, optimizationMode: 'none',
        quantizationType: 'bfloat16', quantFormat: '', pleFormat: null, kvCacheCompression: 'none',
        decodeBytesPerPassGB: null, nativeBytesPerParam: null
    });
    const mix = getAttentionLayerMix(config);
    const depth = getDecodeContextTokens(config);
    const lookup = Number(config.lookupParamsB) || 0;
    const sparse = config.sparseAttention;
    return {
        totalParamsB: config.totalParamsB, activeParamsB: config.activeParamsB,
        lookupParamsB: lookup, numLayers: config.numLayers, numHeads: config.numHeads,
        uniqueLayers: config.uniqueLayers || config.numLayers, maxContextTokens: config.contextLength || config.maxPositionEmbeddings || null,
        hasVision: config.hasVision ?? null,
        numKVHeads: config.numKVHeads, headDim: config.headDim,
        activeExperts: config.isMoE ? config.activeExperts : 0,
        numExperts: config.isMoE ? config.numExperts : 0,
        fullLayers: mix ? (sparse ? 0 : mix.fullLayers) : null,
        sparseLayers: sparse ? (mix?.fullLayers ?? config.numLayers) : 0, sparseBudget: sparse?.budget || 0,
        linearLayers: mix?.linearLayers ?? null, windowLayers: mix?.windowLayers ?? null,
        promptTokens: config.promptTokens, outputTokens: config.outputTokens, decodeDepthTokens: depth,
        bf16: {
            checkpointGB: config.totalParamsB * 2, lookupGB: lookup * 2,
            activeWeightGB: getDecodeWeightProfile(config, 2).aggregateWeightBytes / 1e9,
            residentKvBytes: calculateKVCacheBytes(config),
            decodeKvReadBytes: calculateDecodeKVCacheBytes(config, 2)
        },
        prefillFlops: calculateTransformerFlops({ ...config, seqLength: config.promptTokens }),
        decodeFlopsPerToken: calculateDecodeFlops({ ...config, seqLength: depth })
    };
}

// Runtimes that can park routed experts in system RAM while the rest of
// the model stays on the GPU.
const EXPERT_OFFLOAD_RUNTIMES = new Set(['llama_cpp', 'ollama']);


// Plans the expert split for a MoE model that does not fit: how many
// expert layers must live in RAM, and the per-token bytes each side
// reads. Returns null when expert offload does not apply (dense model,
// runtime without the feature, or even the non-expert part overflows).
// An explicit `cpuMoeLayers` (llama.cpp --n-cpu-moe N / -ncmoe N; 'all' or
// -ot exps=CPU for every layer) pins the offloaded fraction instead of
// deriving it from what fits.
function getExplicitExpertOffloadFraction(modelConfig) {
    const raw = modelConfig?.cpuMoeLayers;
    if (raw === 'all' || raw === true || raw === Infinity) return 1;
    const layers = Number(raw);
    const numLayers = Math.max(1, parseFloat(modelConfig?.uniqueLayers || modelConfig?.numLayers) || 1);
    if (!Number.isFinite(layers) || layers <= 0) return null;
    return Math.min(1, layers / numLayers);
}

function describeExpertOffload(modelConfig, device, residentWeightBytes, residentKvCacheBytes, accessedWeightBytes, parallelScales) {
    if (!modelConfig?.isMoE) return null;
    const runtimeKey = getFrameworkProfile(modelConfig, [device]).key;
    if (!EXPERT_OFFLOAD_RUNTIMES.has(runtimeKey)) return null;
    const composition = deriveMoEComposition(modelConfig);
    if (!(composition.expertParamsB > 0) || !(modelConfig.totalParamsB > 0)) return null;
    const deviceMemoryBytes = device.memoryGB * 1e9;
    const layout = getModelWeightLayout(modelConfig, DTYPE_SIZES[modelConfig.quantizationType], [device]);
    const coreParamsB = modelConfig.totalParamsB - (Number(modelConfig.lookupParamsB) || 0);
    const mixed = !modelConfig.decodeBytesPerPassGB && getMixedReads(modelConfig);
    const expertShare = mixed ? mixed.experts / (layout.deviceWeightsGB * 1e9) : composition.expertParamsB / Math.max(coreParamsB, 1e-9) * (layout.coreGB / Math.max(layout.deviceWeightsGB, 1e-9));
    const activeExpertShare = mixed ? mixed.activeExperts / mixed.total : composition.activeExpertParamsB / Math.max(modelConfig.activeParamsB || modelConfig.totalParamsB, 1e-9);
    const residentExpertBytes = residentWeightBytes * expertShare;
    const residentDenseBytes = residentWeightBytes - residentExpertBytes;
    // Workspace for activations/compute buffers, kept on the GPU.
    const reservedBytes = Math.min(deviceMemoryBytes * 0.08, 2.5e9);
    const gpuBudgetForExperts = deviceMemoryBytes - residentDenseBytes - residentKvCacheBytes - reservedBytes;
    if (gpuBudgetForExperts <= 0) return null; // the dense part alone does not fit: plain overflow
    const explicitFraction = getExplicitExpertOffloadFraction(modelConfig);
    const neededFraction = Math.min(1, Math.max(0, 1 - gpuBudgetForExperts / residentExpertBytes));
    // A user-chosen layer count is honored even when fewer layers would
    // fit; it can never be less than what memory forces.
    const offloadedLayerFraction = explicitFraction !== null ? Math.max(explicitFraction, neededFraction) : neededFraction;
    if (offloadedLayerFraction <= 0) return null;
    const activeExpertBytesPerToken = accessedWeightBytes * activeExpertShare;
    return {
        offloadedLayerFraction,
        offloadedBytes: residentExpertBytes * offloadedLayerFraction,
        cpuAccessBytes: activeExpertBytesPerToken * offloadedLayerFraction,
        gpuAccessBytes: accessedWeightBytes - activeExpertBytesPerToken * offloadedLayerFraction
    };
}


// Bandwidth summary for a token whose routed experts partly stream from
// system RAM (shared by the explicit and the memory-forced offload paths).
function buildExpertOffloadBandwidth(device, expertOffload, sizes, overflowBandwidthGBps) {
    const { residentWeightBytes, residentModelSizeBytes, residentKvCacheBytes, accessedModelSizeBytes, accessedWeightBytes, decodeKvCacheBytes, weightProfile } = sizes;
    const gpuBytes = expertOffload.gpuAccessBytes + decodeKvCacheBytes;
    const cpuBytes = expertOffload.cpuAccessBytes;
    const gpuTimeMs = (gpuBytes / (device.localBandwidthGBps * 1e9)) * 1000;
    const cpuTimeMs = (cpuBytes / (overflowBandwidthGBps * 1e9)) * 1000;
    const offloadTotalMs = gpuTimeMs + cpuTimeMs;
    return {
        effectiveBandwidthGBps: (accessedModelSizeBytes / (offloadTotalMs / 1000)) / 1e9,
        localPortion: residentModelSizeBytes - expertOffload.offloadedBytes,
        overflowPortion: expertOffload.offloadedBytes,
        overflowBandwidthGBps,
        bottleneckReason: `expert offload to system RAM (${Math.round(expertOffload.offloadedLayerFraction * 100)}% of expert layers on the CPU)`,
        localTimeMs: gpuTimeMs,
        overflowTimeMs: cpuTimeMs,
        totalTimeMs: offloadTotalMs,
        hasOverflow: true,
        overflowMode: 'experts',
        overflowGB: expertOffload.offloadedBytes / 1e9,
        offloadedLayerFraction: expertOffload.offloadedLayerFraction,
        cpuExpertBytesPerToken: cpuBytes,
        residentWeightBytes,
        residentModelSizeBytes,
        residentKvCacheBytes,
        accessedModelSizeBytes,
        accessedWeightBytes,
        decodeKvCacheBytes,
        byteProfileSource: weightProfile.source,
        byteProfileLabel: weightProfile.label
    };
}

/**
 * Calculate effective memory bandwidth considering PCIe overflow
 *
 * Key insight for LLM inference at batch=1:
 * - Performance is dominated by memory bandwidth
 * - tokens/sec ≈ memory_bandwidth / model_size_bytes
 *
 * When model overflows to secondary storage:
 * time_per_token = (local_portion / local_bw) + (overflow_portion / overflow_bw)
 */
function calculateEffectiveBandwidth(device, modelSizeBytes, allDevices, modelConfig, deviceIndex = 0) {
    const deviceMemoryBytes = device.memoryGB * 1e9;
    const architectureProfile = modelConfig ? getArchitectureProfile(modelConfig) : ARCHITECTURE_PROFILES.transformer;
    const parallelScales = modelConfig
        ? getParallelismScales(modelConfig, allDevices, deviceIndex)
        : { residentScale: 1, accessedScale: 1 };
    const dtypeSize = modelConfig
        ? (DTYPE_SIZES[modelConfig.quantizationType] || (modelConfig.totalParamsB > 0
            ? modelSizeBytes / (modelConfig.totalParamsB * 1e9 * getWeightStorageOverhead(modelConfig.quantizationType))
            : 1))
        : 1;
    // KV read per decode step is sized by the decode depth; KV
    // residency (memory fit) is sized by the full configured window.
    const decodeKvCacheBytes = modelConfig
        ? calculateDecodeKVCacheBytes(modelConfig, dtypeSize, parallelScales.kvScale || 1)
        : 0;
    const residentKvCacheBytes = modelConfig
        ? calculateKVCacheBytes(modelConfig, parallelScales.kvScale || 1)
        : 0;
    const residentWeightBytes = modelSizeBytes * parallelScales.residentScale;
    const residentSpeculationBytes = modelConfig && !modelConfig[SEPARATE_DRAFT] ? getSpeculationMemoryBytes(modelConfig, dtypeSize, null, allDevices) * parallelScales.residentScale : 0;
    const residentModelSizeBytes = residentWeightBytes + residentKvCacheBytes + residentSpeculationBytes;
    const weightProfile = modelConfig ? getDecodeWeightProfile(modelConfig, dtypeSize) : {
        aggregateWeightBytes: modelSizeBytes,
        includesKv: false,
        source: 'estimated',
        label: 'Model-size estimate'
    };
    const profiledAccessBytes = weightProfile.aggregateWeightBytes * parallelScales.accessedScale;
    const accessedModelSizeBytes = weightProfile.includesKv
        ? profiledAccessBytes
        : profiledAccessBytes + decodeKvCacheBytes;
    const accessedWeightBytes = weightProfile.includesKv
        ? Math.max(0, accessedModelSizeBytes - decodeKvCacheBytes)
        : profiledAccessBytes;
    // Explicit expert offload (--n-cpu-moe) runs the routed experts of
    // the chosen layers from system RAM whether or not they would fit.
    const explicitExpertOffload = modelConfig && getExplicitExpertOffloadFraction(modelConfig) !== null && (device.overflowTarget === 'ddr5' || !device.overflowTarget)
        ? describeExpertOffload(modelConfig, device, residentWeightBytes, residentKvCacheBytes, accessedWeightBytes, parallelScales)
        : null;
    if (explicitExpertOffload) {
        return buildExpertOffloadBandwidth(device, explicitExpertOffload, {
            residentWeightBytes, residentModelSizeBytes, residentKvCacheBytes, accessedModelSizeBytes, accessedWeightBytes, decodeKvCacheBytes, weightProfile
        }, (device.ddr5BandwidthGBps || OVERFLOW_BANDWIDTH['ddr5_7200']) * CPU_OFFLOAD_BANDWIDTH_EFFICIENCY);
    }

    // Case 1: Model fits entirely in device memory
    if (residentModelSizeBytes <= deviceMemoryBytes) {
        return {
            effectiveBandwidthGBps: device.localBandwidthGBps,
            localPortion: residentModelSizeBytes,
            overflowPortion: 0,
            overflowBandwidthGBps: 0,
            bottleneckReason: 'none',
            hasOverflow: false,
            residentWeightBytes,
            residentModelSizeBytes,
            residentKvCacheBytes,
            accessedModelSizeBytes,
            accessedWeightBytes,
            decodeKvCacheBytes,
            byteProfileSource: weightProfile.source,
            byteProfileLabel: weightProfile.label
        };
    }

    // Case 2: Model overflows - need to determine overflow bandwidth
    const localPortion = deviceMemoryBytes;
    const overflowPortion = residentModelSizeBytes - deviceMemoryBytes;
    const localAccessBytes = accessedModelSizeBytes * (localPortion / residentModelSizeBytes);
    const overflowAccessBytes = Math.max(0, accessedModelSizeBytes - localAccessBytes);

    let overflowBandwidthGBps;
    let bottleneckReason;

    // Check if there's an overflow target specified
    if (device.overflowTarget === 'ddr5') {
        // Overflow to system DDR5 RAM. Offloaded layers execute on the
        // CPU, whose quantized GEMV path sustains roughly half of the
        // DRAM peak, so the effective rate is well below the spec.
        overflowBandwidthGBps = (device.ddr5BandwidthGBps || OVERFLOW_BANDWIDTH['ddr5_7200']) * CPU_OFFLOAD_BANDWIDTH_EFFICIENCY;
        bottleneckReason = 'DDR5 RAM overflow (CPU-executed layers)';
    } else if (device.overflowTarget && typeof device.overflowTarget === 'number') {
        // Overflow to another device via network/interconnect
        const targetDevice = allDevices.find(d => d.id === device.overflowTarget);
        if (targetDevice) {
            // Use the slower of the two network bandwidths
            const sourceBw = device.networkBandwidthGBps || 32;
            const targetBw = targetDevice.networkBandwidthGBps || 32;
            overflowBandwidthGBps = hostStaging(modelConfig, [device, targetDevice])
                ? getMinInterconnectBandwidth([device, targetDevice], modelConfig) : Math.min(sourceBw, targetBw);
            // Show interconnect type if available
            const interconnectLabel = device.interconnectType
                ? device.interconnectType.replace(/_/g, ' ')
                : `${overflowBandwidthGBps} GB/s`;
            bottleneckReason = `${interconnectLabel} to ${targetDevice.name}`;
        } else {
            // Fallback: use device's own network bandwidth
            overflowBandwidthGBps = device.networkBandwidthGBps || 32;
            bottleneckReason = 'Network overflow';
        }
    } else {
        // Default: assume overflow to system RAM, executed by the CPU.
        // This represents the typical case where model doesn't fit in VRAM
        overflowBandwidthGBps = OVERFLOW_BANDWIDTH['ddr5_7200'] * CPU_OFFLOAD_BANDWIDTH_EFFICIENCY;
        bottleneckReason = 'System RAM overflow (auto, CPU-executed layers)';
    }

    // Expert offload (llama.cpp --n-cpu-moe / -ot exps=CPU): the
    // runtime keeps attention, shared experts, embeddings, and the KV
    // cache on the GPU and moves routed experts of as many layers as
    // needed to system RAM. A token then reads only its ACTIVE experts
    // from RAM — a few hundred MB for a 3B-active model — instead of a
    // proportional slice of everything. This is how 35B-A3B class
    // models run on 24 GB cards at usable speed.
    const expertOffload = modelConfig && (device.overflowTarget === 'ddr5' || !device.overflowTarget)
        ? describeExpertOffload(modelConfig, device, residentWeightBytes, residentKvCacheBytes, accessedWeightBytes, parallelScales)
        : null;
    if (expertOffload) {
        return buildExpertOffloadBandwidth(device, expertOffload, {
            residentWeightBytes, residentModelSizeBytes, residentKvCacheBytes, accessedModelSizeBytes, accessedWeightBytes, decodeKvCacheBytes, weightProfile
        }, overflowBandwidthGBps);
    }

    // Calculate weighted effective bandwidth
    // Time = (local_portion / local_bw) + (overflow_portion / overflow_bw)
    // Effective_BW = total_size / time
    const localTimeMs = (localAccessBytes / (device.localBandwidthGBps * 1e9)) * 1000;
    const overflowTimeMs = (overflowAccessBytes / (overflowBandwidthGBps * 1e9)) * 1000;
    const totalTimeMs = localTimeMs + overflowTimeMs;
    const effectiveBandwidthGBps = (accessedModelSizeBytes / (totalTimeMs / 1000)) / 1e9;

    return {
        effectiveBandwidthGBps,
        localPortion,
        overflowPortion,
        overflowBandwidthGBps,
        bottleneckReason,
        localTimeMs,
        overflowTimeMs,
        totalTimeMs,
        hasOverflow: true,
        overflowMode: 'layers',
        overflowGB: overflowPortion / 1e9,
        residentWeightBytes,
        residentModelSizeBytes,
        residentKvCacheBytes,
        accessedModelSizeBytes,
        accessedWeightBytes,
        decodeKvCacheBytes,
        byteProfileSource: weightProfile.source,
        byteProfileLabel: weightProfile.label
    };
}


/**
 * Calculate theoretical decode token rate for LLM inference
 *
 * Key insight: LLM inference at batch=1 is memory-bandwidth-bound
 * tokens/sec = effective_bandwidth / bytes_per_token
 *
 * For autoregressive decoding, each token requires reading the model weights
 * bytes_per_token ≈ model_size_bytes (must read all weights per token)
 */
// Fixed per-step runtime overhead (seconds) for one device's share of
// the model: kernel launches, routing, norms, sampling, scheduling.
const EXPERT_OFFLOAD_ROUND_TRIP_US = 150;

// llama.cpp default micro-batch (-ub) and a desktop CPU's sustained
// quantized matmul throughput for prefill on offloaded experts.
const PREFILL_MICRO_BATCH_TOKENS = 512;

// Tokens per expert per micro-batch at which MoE expert GEMMs reach
// dense-class efficiency (fit on 63 community MoE prefill rates).
const MOE_PREFILL_TOKENS_PER_EXPERT_REF = 96;

const CPU_PREFILL_TFLOPS = 1.2;


function calculateDecodeRuntimeOverheadSeconds(modelConfig, frameworkProfile, device, layerShare = 1, offloadedLayerFraction = 0, tensorWays = 1) {
    const layers = Math.max(1, parseFloat(modelConfig.numLayers) || 1) * Math.max(0, Math.min(1, layerShare));
    // Tensor parallelism splits every layer's kernels across the cards, so
    // the per-layer launch work each card does shrinks with the split. It
    // does not vanish (each card still launches its slice and the
    // all-reduce is charged as coordination); the lab's B70 ladder for a
    // dense 27B on vLLM XPU (TP1 30.3, TP2 ~46, TP4 71.5 tok/s - about
    // x1.5 per doubling) is reproduced by a 1/sqrt(N) share. Pipeline
    // strategies keep the whole per-layer cost on the card running the
    // layer (layerShare already scopes the layer count).
    // On CUDA-class backends the split is clean. On SYCL/XPU the MoE routing
    // kernels are the least optimized part and do not shrink with the
    // split (six multi-card B70 MoE gold rows land at 1.23x over-projection
    // with a full share; the dense 27B ladder wants the full share), so MoE
    // targets on such backends keep half of the launch work per card.
    const backendDamped = modelConfig.isMoE && Number.isFinite(device?.kernelOverheadScale) && device.kernelOverheadScale > 1;
    const rawShare = tensorWays > 1 ? 1 / Math.sqrt(tensorWays) : 1;
    const tensorLaunchShare = backendDamped ? (0.5 + 0.5 * rawShare) : rawShare;
    // Runtimes with fused kernels for a layer family (MLX's gated-delta
    // and SSM paths) override the default per-mechanism launch scale.
    const runtimeAttentionScale = frameworkProfile.attentionOverheadScales?.[modelConfig.attentionMechanism];
    const attentionScale = Number.isFinite(runtimeAttentionScale)
        ? runtimeAttentionScale
        : (LAYER_OVERHEAD_SCALES.attention[modelConfig.attentionMechanism] || 1);
    const deviceScale = Number.isFinite(device?.kernelOverheadScale) && device.kernelOverheadScale > 0
        ? device.kernelOverheadScale
        : 1;
    // MoE routing kernels are the least optimized part of non-CUDA
    // backends, so the expert penalty grows with the backend factor.
    const moeExtra = Number.isFinite(frameworkProfile.moeOverheadExtra) ? frameworkProfile.moeOverheadExtra : LAYER_OVERHEAD_SCALES.moeExtra;
    const moeScale = modelConfig.isMoE ? (1 + moeExtra * deviceScale * getBackendEfficiency(frameworkProfile, device).moeOverheadScale) : 1;
    const perLayerUs = (frameworkProfile.perLayerOverheadUs || 0) * attentionScale * moeScale * deviceScale * tensorLaunchShare;
    const perTokenUs = (frameworkProfile.perTokenOverheadUs || 0) * deviceScale;
    // Layers whose experts live in system RAM add a GPU->CPU->GPU round
    // trip (activation copy, CPU thread fan-out, result copy) each step.
    const offloadedLayers = layers * Math.max(0, Math.min(1, offloadedLayerFraction || 0));
    return ((layers * perLayerUs) + (offloadedLayers * EXPERT_OFFLOAD_ROUND_TRIP_US) + perTokenUs) / 1e6;
}


// Decode attention runs on the vector units, not the tensor cores: a
// single query row per sequence is a GEMV over the KV blocks, so the
// kernel reaches only a small fraction of the card's fp32 peak, and
// dequantizing a compressed KV cache inside the kernel costs more
// (measured: 3060 Ti q4_0 KV ~1 TFLOP/s, V100 f16 ~3 / q8 ~1.4 /
// q4 ~1.05 TFLOP/s, 5090 f16 ~16 TFLOP/s). Below ~8k tokens the work
// hides under the KV read; past it, attention becomes the limiter.
const DECODE_ATTENTION_EFFICIENCY = { none: 0.2, bf16_kv: 0.2, q8_kv: 0.1, fp8_kv: 0.1, q4_kv: 0.06 };

function getDecodeAttentionEfficiency(modelConfig, device) {
    const mode = typeof modelConfig.kvCacheCompression === 'string' ? modelConfig.kvCacheCompression : 'none';
    const modes = mode.split('/');
    const base = modes.length / modes.reduce((sum, type) => sum + 1 / (DECODE_ATTENTION_EFFICIENCY[type] || DECODE_ATTENTION_EFFICIENCY.q4_kv), 0);
    const deviceScale = Number.isFinite(device?.kernelOverheadScale) && device.kernelOverheadScale > 0 ? device.kernelOverheadScale : 1;
    // Backends with slower dispatch also run the attention kernels slower;
    // a faster-dispatch backend (Apple M5) is not credited without data.
    return base / Math.max(deviceScale, 1);
}

function calculateDecodeAttentionSeconds(modelConfig, device, frameworkProfile, computeScale = 1) {
    const flops = calculateDecodeAttentionFlops(modelConfig) * computeScale;
    const vectorTflops = Math.max(getDeviceComputeTflops(device, 'float32') || 0, (getDeviceComputeTflops(device, 'float16') || 0) / 8, 0.5);
    return flops / (vectorTflops * 1e12 * getDecodeAttentionEfficiency(modelConfig, device));
}

// One decode pass = the weight stream (or the GEMM work it hides) plus
// the attention kernel (its KV read or its score arithmetic, whichever
// is longer). Used by the engine and by the per-token waterfall so the
// bands always sum to the modeled total.
function combineDecodeCoreSeconds(weightSeconds, kvSeconds, gemmComputeSeconds, attentionComputeSeconds) {
    const weightBound = weightSeconds >= gemmComputeSeconds;
    const attentionBound = attentionComputeSeconds > kvSeconds;
    return {
        seconds: Math.max(weightSeconds, gemmComputeSeconds) + Math.max(kvSeconds, attentionComputeSeconds),
        weightBound,
        attentionBound
    };
}

// Compute time for one decode step over the batch. GEMV/GEMM
// efficiency ramps with the number of sequences sharing a weight read:
// one row cannot feed the tensor cores, a few dozen rows can.
function calculateDecodeComputeSeconds(modelConfig, device, frameworkProfile, computeScale = 1) {
    const batchSize = Math.max(parseFloat(modelConfig.batchSize) || 1, 1);
    const flops = calculateDecodeGemmFlops(modelConfig) * computeScale;
    const tflops = getComputationPrecisionTflops(device, modelConfig, frameworkProfile.key);
    // A single row is memory-bound, so its arithmetic hides under the
    // weight stream; efficiency climbs from about half the batched
    // ceiling toward it as more sequences share each weight tile.
    const ramp = Math.max(1, frameworkProfile.batchRampSequences || 24);
    const maxEfficiency = (frameworkProfile.batchedComputeEfficiency || 0.45) * getBackendEfficiency(frameworkProfile, device).batchedComputeScale;
    const efficiency = Math.max(0.02, maxEfficiency * (0.5 + 0.5 * (batchSize / (batchSize + ramp))));
    return flops / (Math.max(tflops, 0.001) * 1e12 * efficiency);
}


const SEPARATE_DRAFT = Symbol("separate draft device");

function getDraftCost(modelConfig, plan, device, allDevices, frameworkProfile, realisticBandwidthGBps, kvBandwidthGBps, parallelScales, dtypeSize) {
    const K = plan.draftTokens;
    const batchSize = modelConfig.batchSize || 1;
    const draftBytesPerParam = plan.draft?.bytesPerParam || Math.max(getStoredBytesPerParam(modelConfig, dtypeSize), 1);
    // Per-draft-token reads: the draft's transformer layers plus the
    // vocabulary projection it runs (the target head for MTP, a
    // reduced-vocab head for EAGLE-3); embedding rows are lookups.
    const draftReadParamsB = plan.kind === 'autoregressive-model'
        ? plan.draftParamsB
        : (Number.isFinite(plan.draftLayerReadParamsB) ? plan.draftLayerReadParamsB : plan.draftLayerParamsB) + plan.draftHeadParamsB;
    const draftWeightBytes = (plan.draft?.activeGB ?? Math.max(0, draftReadParamsB) * draftBytesPerParam) * 1e9 * parallelScales.accessedScale;
    const headBytes = plan.reusesTargetHead ? (getMixedReads(modelConfig)?.output ??
        plan.headParamsB * 1e9 * getStoredBytesPerParam(modelConfig, dtypeSize)) * parallelScales.accessedScale : 0;
    const draftKvBytes = getSpeculationMemoryBytes(modelConfig, dtypeSize, plan, allDevices) * parallelScales.residentScale - plan.draftParamsB * 1e9 * draftBytesPerParam * parallelScales.residentScale - plan.bufferGB * 1e9 * parallelScales.residentScale;
    const deviceScale = Number.isFinite(device?.kernelOverheadScale) && device.kernelOverheadScale > 0 ? device.kernelOverheadScale : 1;
    const draftLayerOverhead = (plan.draftLayers || 0) * ((frameworkProfile.perLayerOverheadUs || 40) * deviceScale) / 1e6;
    // Fixed per-draft-token cost (sampling, host sync, launches):
    // ~1.5 ms on llama.cpp, a few hundred microseconds on
    // graph-captured engines. Block drafters pay it once per step,
    // but llama.cpp's unmerged DFlash path is still immature.
    const draftStepOverhead = ((frameworkProfile.specDraftStepOverheadUs || 500) * deviceScale * getBackendEfficiency(frameworkProfile, device).specDraftOverheadScale) / 1e6;
    // Engines without batched drafting run the draft per slot.
    const draftBatchScale = frameworkProfile.specBatchedDrafting === false ? batchSize : 1;
    let draftSeconds = 0;
    if (plan.kind === 'lookup') {
        draftSeconds = plan.lookupSeconds * K * draftBatchScale;
    } else if (plan.kind === 'block') {
        draftSeconds = (draftWeightBytes / (Math.max(realisticBandwidthGBps, 0.0001) * 1e9) + Math.max(0, draftKvBytes) / (Math.max(kvBandwidthGBps, 0.0001) * 1e9) + draftLayerOverhead + draftStepOverhead * (frameworkProfile.key === 'llama_cpp' ? 4 : 1)) * draftBatchScale;
    } else {
        // A native MTP head on a MoE target drafts through one routed
        // layer: launches are per active expert slice, not per full
        // layer, so the fixed per-draft-token cost scales with the
        // active fraction (Gemma 4 26B-A4B on SYCL: the lab measures
        // x1.19 at MTP3 where a full-cost draft predicted x1.06).
        const draftActiveShare = modelConfig.isMoE ? Math.max(0.25, Math.min(1, getActiveParamsB(modelConfig) / Math.max(modelConfig.totalParamsB, 1e-9) * 2)) : 1;
        const perDraftToken = (draftWeightBytes + headBytes) / (Math.max(realisticBandwidthGBps, 0.0001) * 1e9) + Math.max(0, draftKvBytes) / (Math.max(kvBandwidthGBps, 0.0001) * 1e9) + draftLayerOverhead + draftStepOverhead * draftActiveShare;
        draftSeconds = perDraftToken * K * draftBatchScale;
    }
    const draftTrafficBytes = plan.kind==='lookup' ? 0 : plan.kind==='block'
        ? draftWeightBytes + Math.max(0,draftKvBytes)
        : K * (draftWeightBytes + headBytes + Math.max(0,draftKvBytes));
    return { draftSeconds, draftWeightBytes, draftTrafficBytes };
}

/**
 * Decode token rate for LLM inference on one device.
 *
 * One decode pass reads the active weights once and the KV cache of
 * every sequence in the batch once; tokens/pass = batch (x accepted
 * speculative tokens). The pass time is the larger of the memory and
 * compute times plus a fixed runtime overhead — not a proportional
 * "efficiency" — because launch and scheduling costs do not shrink
 * with the model.
 */
function calculateDecodeTokenRate(device, modelConfig, dtypeSize, allDevices, deviceIndex = 0) {
    const modelSizeBytes = getResidentWeightBytes(modelConfig, dtypeSize, allDevices);
    const frameworkProfile = getFrameworkProfile(modelConfig, allDevices);
    const optimization = getOptimizationAdjustments(modelConfig);
    const batchSize = Math.max(parseFloat(modelConfig.batchSize) || 1, 1);

    const bandwidthInfo = calculateEffectiveBandwidth(device, modelSizeBytes, allDevices, modelConfig, deviceIndex);
    const parallelScales = getParallelismScales(modelConfig, allDevices, deviceIndex);
    const computeScale = getParallelismComputeScale(modelConfig, allDevices, deviceIndex);

    // Zero-overhead per-pass roofline from official peak bandwidth.
    const theoreticalTokensPerSec = (bandwidthInfo.effectiveBandwidthGBps * 1e9) /
        Math.max(bandwidthInfo.accessedModelSizeBytes, 1);

    const suppliedSustainedBandwidth = Number(device.sustainedBandwidthGBps);
    const usesSuppliedSustainedBandwidth = !bandwidthInfo.hasOverflow && Number.isFinite(suppliedSustainedBandwidth) && suppliedSustainedBandwidth > 0;
    const backendEfficiency = getBackendEfficiency(frameworkProfile, device);
    const realisticBandwidthGBps = usesSuppliedSustainedBandwidth
        ? Math.min(device.localBandwidthGBps, suppliedSustainedBandwidth)
        : bandwidthInfo.effectiveBandwidthGBps * backendEfficiency.bandwidthEfficiency;
    const kvBandwidthGBps = usesSuppliedSustainedBandwidth
        ? realisticBandwidthGBps
        : bandwidthInfo.effectiveBandwidthGBps * backendEfficiency.kvReadEfficiency;
    const weightSeconds = bandwidthInfo.accessedWeightBytes / (Math.max(realisticBandwidthGBps, 0.0001) * 1e9);
    const kvSeconds = bandwidthInfo.decodeKvCacheBytes / (Math.max(kvBandwidthGBps, 0.0001) * 1e9);
    const realisticMemorySeconds = weightSeconds + kvSeconds;

    const decodeDepthConfig = { ...modelConfig, seqLength: getDecodeContextTokens(modelConfig) };
    const gemmComputeSeconds = calculateDecodeComputeSeconds(decodeDepthConfig, device, frameworkProfile, computeScale);
    const attentionComputeSeconds = calculateDecodeAttentionSeconds(decodeDepthConfig, device, frameworkProfile, computeScale);
    const computeSeconds = gemmComputeSeconds + attentionComputeSeconds;

    const hasSuppliedOverhead = Number.isFinite(modelConfig.decodeOverheadMs) && modelConfig.decodeOverheadMs >= 0;
    const layerShare = modelConfig.parallelismStrategy === 'pipeline' ? parallelScales.accessedScale : 1;
    const runtimeOverheadSeconds = hasSuppliedOverhead
        ? 0
        : calculateDecodeRuntimeOverheadSeconds(modelConfig, frameworkProfile, device, layerShare, bandwidthInfo.offloadedLayerFraction || 0,
            ['tensor', 'hybrid_tp_pp', 'hybrid_tp_dp'].includes(modelConfig.parallelismStrategy) ? Math.max(1, (allDevices || []).length) : 1);

    // Other optimization modes are modest efficiency changes on the core
    // pass. Speculative decoding is modeled as a real step: the target
    // verifies K+1 tokens per sequence (weights and KV read once, compute
    // grows with K+1 and the batch, MoE verification touches more
    // experts), plus the draft's own passes. It emits 1 + accepted
    // tokens per step, so it can pass the per-pass bandwidth ceiling —
    // and it can also lose once verification turns compute-bound.
    const efficiencyMultiplier = optimization.speculation ? 1 : optimization.decodeMultiplier;
    const core = combineDecodeCoreSeconds(realisticMemorySeconds - kvSeconds, kvSeconds, gemmComputeSeconds, attentionComputeSeconds);
    const coreSeconds = core.seconds;
    const plainPassSeconds = (coreSeconds + runtimeOverheadSeconds) / Math.max(efficiencyMultiplier, 0.05);
    let speculation = null;
    let stepSeconds = plainPassSeconds;
    let tokensPerStep = 1;
    if (optimization.speculation) {
        const plan = getSpeculationPlan(modelConfig, frameworkProfile.key, allDevices);
        const effective = plan.supported && !plan.missingModelSupport;
        const K = plan.verificationTokens ?? plan.draftTokens;
        // MoE: a verification batch of K+1 tokens routes through more
        // distinct experts than a single token would, so expert bytes
        // grow toward the full expert set as K rises.
        let verifyWeightSeconds = weightSeconds, peakWeightScale = 1;
        if (modelConfig.isMoE) {
            const composition = deriveMoEComposition(modelConfig);
            const mixed = !modelConfig.decodeBytesPerPassGB && getMixedReads(modelConfig);
            const expertShare = mixed ? mixed.activeExperts / mixed.total : composition.activeExpertParamsB / Math.max(getActiveParamsB(modelConfig), 1e-9);
            const perTokenFraction = Math.min(1, (modelConfig.activeExperts || 1) / Math.max(modelConfig.numExperts || 1, 1));
            const scale = n => {
                const touchedFraction = 1 - (1 - perTokenFraction) ** (n + 1);
                const expertGrowth = Math.max(1, touchedFraction / Math.max(perTokenFraction, 1e-9));
                return 1 + expertShare * (expertGrowth - 1);
            };
            verifyWeightSeconds = weightSeconds * scale(K);
            peakWeightScale = scale(plan.draftTokens);
        }
        const kvReread = frameworkProfile.specVerifyReadsKvPerToken ? (K + 1) : 1;
        const verifyKvSeconds = kvSeconds * kvReread;
        // Verification GEMMs run on ragged (K+1)-token groups with
        // bonus-token bookkeeping; measured batched EAGLE-3 gains
        // (1.38x at 64 requests on an H100) put them near 60% of the
        // plain batched efficiency.
        const verifyBatchConfig = { ...decodeDepthConfig, batchSize: batchSize * (K + 1) };
        const verifyGemmSeconds = calculateDecodeComputeSeconds(verifyBatchConfig, device, frameworkProfile, computeScale) / SPEC_VERIFY_COMPUTE_EFFICIENCY;
        // Every drafted token attends the whole KV, so the attention
        // arithmetic grows with K+1 even where the KV read does not.
        const verifyAttentionSeconds = calculateDecodeAttentionSeconds(verifyBatchConfig, device, frameworkProfile, computeScale);
        const verifyComputeSeconds = verifyGemmSeconds + verifyAttentionSeconds;
        // Draft cost.
        const { draftSeconds, draftWeightBytes, draftTrafficBytes } = getDraftCost(modelConfig, plan, device, allDevices,
            frameworkProfile, realisticBandwidthGBps, kvBandwidthGBps, parallelScales, dtypeSize);
        const verifyCoreSeconds = combineDecodeCoreSeconds(verifyWeightSeconds, verifyKvSeconds, verifyGemmSeconds, verifyAttentionSeconds).seconds;
        const speculativeStepSeconds = verifyCoreSeconds + runtimeOverheadSeconds + draftSeconds;
        if (effective) {
            stepSeconds = speculativeStepSeconds;
            tokensPerStep = plan.tokensPerStep;
        }
        speculation = {
            ...plan,
            effective,
            verifyWeightSeconds,
            verifyKvSeconds,
            verifyComputeSeconds,
            verifyGemmSeconds,
            verifyAttentionSeconds,
            verifyBinding: verifyComputeSeconds > verifyWeightSeconds + verifyKvSeconds ? 'compute' : 'memory',
            draftSeconds,
            stepSeconds: speculativeStepSeconds,
            draftWeightGB: draftWeightBytes / 1e9,
            draftTrafficGB: draftTrafficBytes / 1e9,
            peakWeightScale,
            extraMemoryGB: getSpeculationMemoryBytes(modelConfig, dtypeSize, plan, allDevices) * parallelScales.residentScale / 1e9
        };
    }
    const actualTokensPerSec = stepSeconds > 0 ? tokensPerStep / stepSeconds : 0;
    const targetOnlyPassSeconds = speculation?.effective && bandwidthInfo.hasOverflow
        ? calculateDecodeTokenRate(device, { ...modelConfig, optimizationMode: 'none' }, dtypeSize, allDevices, deviceIndex).plainPassSeconds
        : plainPassSeconds;
    const baselineTokensPerSec = targetOnlyPassSeconds > 0 ? 1 / targetOnlyPassSeconds : 0;
    const speculationMultiplier = baselineTokensPerSec > 0 ? actualTokensPerSec / baselineTokensPerSec : 1;

    return {
        tokensPerSecond: actualTokensPerSec,
        tokensPerSecondWithoutSpeculation: baselineTokensPerSec,
        aggregateTokensPerSecond: actualTokensPerSec * batchSize,
        batchSize,
        speculationMultiplier,
        speculation,
        tokensPerStep,
        stepSeconds,
        plainPassSeconds: targetOnlyPassSeconds,
        efficiencyMultiplier,
        theoreticalMax: theoreticalTokensPerSec,
        modelSizeGB: modelSizeBytes / 1e9,
        activeModelSizeGB: bandwidthInfo.accessedModelSizeBytes / 1e9,
        activeWeightSizeGB: bandwidthInfo.accessedWeightBytes / 1e9,
        decodeKvCacheGB: bandwidthInfo.decodeKvCacheBytes / 1e9,
        residentKvCacheGB: (bandwidthInfo.residentKvCacheBytes || 0) / 1e9,
        residentWeightSizeGB: bandwidthInfo.residentWeightBytes / 1e9,
        realisticBandwidthGBps,
        kvBandwidthGBps,
        usesSuppliedSustainedBandwidth,
        realisticMemorySeconds,
        weightSeconds,
        kvSeconds,
        computeSeconds,
        gemmComputeSeconds,
        attentionComputeSeconds,
        coreBinding: !core.weightBound ? 'compute' : (core.attentionBound && attentionComputeSeconds >= 0.25 * Math.max(weightSeconds, gemmComputeSeconds) ? 'attention' : 'memory'),
        runtimeOverheadSeconds,
        hasSuppliedOverhead,
        frameworkLabel: frameworkProfile.label,
        ...bandwidthInfo
    };
}

/**
 * Calculate image generation metrics (compute-bound, not memory-bound)
 */
function calculateImageGenMetrics(device, modelConfig, dtypeSize) {
    // Image generation is compute-bound, not memory-bound
    // Time = compute_flops / device_tflops

    const modelFlops = modelConfig.flopsPerImage || 2.5e12; // Default to SDXL
    const deviceTflops = getDeviceComputeTflops(device, dtypeSize);

    const timePerImage = modelFlops / (deviceTflops * 1e12);
    const imagesPerSecond = 1 / timePerImage;

    return {
        imagesPerSecond,
        timePerImage,
        bottleneck: 'compute',
        computeUtilization: 100 // Image gen is compute-bound
    };
}


/**
 * Get PCIe bandwidth for a given generation and lane count
 */
function getPcieBandwidth(gen, lanes) {
    const pcieBw = PCIE_BANDWIDTH[`pcie${gen || 4}`];
    return pcieBw ? pcieBw[`x${lanes || 16}`] : 32;
}


/**
 * Find the optimal parallelism strategy for current configuration
 * Returns: { strategy, reasoning, results: [{strategy, rate, valid, reason}] }
 */
function findOptimalStrategy(configOverride = null, devicesArray = null) {
    const baseConfig = configOverride || buildEffectiveModelConfig();
    const devices = devicesArray || defaultDevices();
    const deviceCount = devices.length;
    const seqLength = baseConfig.seqLength || 2048;
    const batchSize = baseConfig.batchSize || 1;
    const isMoE = isMoEModel(baseConfig);
    const runtimeKey = getFrameworkProfile(baseConfig, devices).key;
    // vLLM/SGLang/TRT-LLM shard with NCCL; llama.cpp offers `-sm row`
    // (tensor split over PCIe peer copies), which the evidence shows
    // scales ~1.7x on 2 GPUs for dense models. Ollama/MLX/EXO only
    // layer-split.
    const xePreview=Object.hasOwn(XE_PROFILES,runtimeKey);
    const tensorCapable = ['vllm', 'sglang', 'tensorrt_llm', 'llama_cpp', 'arcane'].includes(runtimeKey);
    const expertCapable = ['vllm', 'sglang'].includes(runtimeKey);
    const networkFloor = getMinInterconnectBandwidth(devices, baseConfig);
    const computeValues = devices.map(device => getDeviceComputeTflops(device, baseConfig.quantizationType));
    const minCompute = computeValues.length ? Math.min(...computeValues) : 1;
    const maxCompute = computeValues.length ? Math.max(...computeValues) : 1;
    const areDevicesSimilar = maxCompute > 0 ? (maxCompute / minCompute) <= 1.25 : true;

    // Define all strategies and their validity conditions
    const strategies = [
        {
            value: 'pipeline',
            name: 'Pipeline Parallelism (PP)',
            valid: true,
            reason: 'Valid for any configuration'
        },
        {
            value: 'tensor',
            name: 'Tensor Parallelism (TP)',
            valid: deviceCount >= 2 && tensorCapable,
            reason: deviceCount < 2
                ? 'Need 2+ devices for tensor parallelism'
                : (tensorCapable
                    ? (runtimeKey === 'llama_cpp' ? 'llama.cpp -sm row: each matrix split across GPUs, reduced over PCIe' : `Supported by ${runtimeKey}`)
                    : `${runtimeKey} uses layer/model splitting here, not true tensor parallelism`)
        },
        {
            value: 'data',
            name: 'Data Parallelism (DP)',
            valid: deviceCount >= 2,
            reason: deviceCount >= 2 ? 'Valid for multi-device throughput' : 'Need 2+ devices for data parallelism'
        },
        {
            value: 'expert',
            name: 'Expert Parallelism (EP)',
            valid: isMoE && deviceCount >= 2 && expertCapable,
            reason: !isMoE
                ? 'Only valid for MoE models'
                : (deviceCount < 2 ? 'Need 2+ devices' : (expertCapable ? `Supported by ${runtimeKey}` : `${runtimeKey} does not expose expert parallelism in this planner`))
        },
        {
            value: 'sequence',
            name: 'Sequence Parallelism (SP)',
            valid: deviceCount >= 2 && seqLength > 4096 && tensorCapable,
            reason: (deviceCount >= 2 && seqLength > 4096 && tensorCapable) ? 'Valid for long sequences' : 'Needs a distributed runtime, 2+ devices, and seq_len > 4096'
        },
        {
            value: 'context',
            name: 'Context Parallelism (CP)',
            valid: deviceCount >= 2 && seqLength > 8192 && tensorCapable,
            reason: (deviceCount >= 2 && seqLength > 8192 && tensorCapable) ? 'Valid for very long contexts' : 'Needs a distributed runtime, 2+ devices, and seq_len > 8192'
        },
        {
            value: 'hybrid_tp_pp',
            name: 'Hybrid TP+PP',
            valid: deviceCount >= 4 && tensorCapable,
            reason: deviceCount < 4 ? 'Need 4+ devices for hybrid TP+PP' : (tensorCapable ? `Supported by ${runtimeKey}` : `${runtimeKey} does not expose hybrid tensor parallelism here`)
        },
        {
            value: 'hybrid_tp_dp',
            name: 'Hybrid TP+DP',
            valid: deviceCount >= 4 && tensorCapable,
            reason: deviceCount < 4 ? 'Need 4+ devices for hybrid TP+DP' : (tensorCapable ? `Supported by ${runtimeKey}` : `${runtimeKey} does not expose hybrid tensor parallelism here`)
        }
    ];

    const results = [];
    let bestStrategy = null;
    let bestRate = -1;
    let bestScore = -1;
    let bestHasOverflow = true;

    // Test each strategy
    strategies.forEach(strat => {
        // The Xe2 preview models a single sharded target. Replicas would
        // count independent requests toward the same user's decode speed.
        if (xePreview && !['pipeline','tensor'].includes(strat.value)) {
            strat.valid=false;
            strat.reason='Outside the Xe2 execution profile';
        }
        if (!strat.valid) {
            results.push({
                strategy: strat.value,
                name: strat.name,
                rate: 0,
                valid: false,
                reason: strat.reason,
                hasOverflow: false
            });
            return;
        }

        // Temporarily set the strategy and calculate metrics
        const tempConfig = normalizeModelConfig({ ...baseConfig, parallelismStrategy: strat.value });
        const dtypeSize = DTYPE_SIZES[tempConfig.quantizationType];
        const isPipeline = strat.value === 'pipeline';

        // Calculate metrics for each device
        let totalRate = 0;
        let minRate = Infinity;
        let hasOverflow = false;
        let memoryOverflow = false;
        const deviceRates = [];

        devices.forEach((device, deviceIndex) => {
            const memoryBreakdown = calculateMemoryBreakdown(tempConfig, dtypeSize, deviceCount, isPipeline, deviceIndex, devices);
            const tokenRateInfo = calculateDecodeTokenRate(device, tempConfig, dtypeSize, devices, deviceIndex);
            const hasProfiledOverhead = Number.isFinite(tempConfig.decodeOverheadMs) && tempConfig.decodeOverheadMs >= 0;
            const overheadScale = strat.value === 'pipeline'
                ? getParallelismScales(tempConfig, devices, deviceIndex).accessedScale
                : 1;
            const coordinationSeconds = hasProfiledOverhead
                ? (tempConfig.decodeOverheadMs * overheadScale) / 1000
                : calculateDecodeCoordinationTimeSeconds(tempConfig, devices);
            const stepSeconds = tokenRateInfo.stepSeconds || (1 / Math.max(tokenRateInfo.tokensPerSecondWithoutSpeculation, 0.0001));
            const deviceRate = (tokenRateInfo.tokensPerStep || 1) / Math.max(stepSeconds + coordinationSeconds, 0.000001);

            if (tokenRateInfo.hasOverflow) hasOverflow = true;
            if (memoryBreakdown.total > device.memoryGB * 1e9) memoryOverflow = true;

            totalRate += deviceRate;
            minRate = Math.min(minRate, deviceRate);
            deviceRates.push(deviceRate);
        });

        const systemRate = calculateSystemRateFromDeviceRates(deviceRates, strat.value, batchSize, devices, getSystemRateOptions(tempConfig));

        let strategyScore = systemRate;
        let scoreReason = strat.reason;

        if (batchSize <= 1 && strat.value === 'data') {
            strategyScore *= 0.50;
            scoreReason = 'Data parallelism boosts aggregate throughput, but not single-request latency';
        }

        if (batchSize <= 1 && strat.value === 'expert') {
            strategyScore *= 0.90;
        }

        if ((strat.value === 'tensor' || strat.value === 'hybrid_tp_pp' || strat.value === 'hybrid_tp_dp') && networkFloor < 16) {
            strategyScore *= 0.72;
            scoreReason = `Tensor-style parallelism penalized by low interconnect (${networkFloor.toFixed(1)} GB/s)`;
        }

        if (strat.value === 'tensor' && areDevicesSimilar && networkFloor >= 32) {
            strategyScore *= 1.08;
        }

        if (memoryOverflow) {
            strategyScore *= 0.5;
        }

        results.push({
            strategy: strat.value,
            name: strat.name,
            rate: systemRate,
            score: strategyScore,
            valid: true,
            reason: scoreReason,
            hasOverflow: hasOverflow,
            memoryOverflow: memoryOverflow
        });

        // Determine if this is the best strategy
        // Prefer strategies without overflow, then highest rate
        const isBetter =
            (!hasOverflow && bestHasOverflow) ||
            (hasOverflow === bestHasOverflow && strategyScore > bestScore) ||
            (hasOverflow === bestHasOverflow && strategyScore === bestScore && systemRate > bestRate);

        if (isBetter) {
            bestRate = systemRate;
            bestScore = strategyScore;
            bestStrategy = strat.value;
            bestHasOverflow = hasOverflow;
        }
    });

    // Generate reasoning
    let reasoning = '';
    if (deviceCount === 1) {
        reasoning = 'Single device: parallelism has no effect';
        bestStrategy = 'pipeline';
    } else if (bestStrategy === 'data') {
        reasoning = batchSize <= 1
            ? 'The model fits on one device and splitting it would add synchronization cost: each request runs on a single device, the others serve additional requests'
            : 'Data parallelism maximizes throughput for independent requests';
    } else if (bestStrategy === 'tensor') {
        reasoning = 'Tensor parallelism optimal for shared inference with high-bandwidth interconnect';
    } else if (bestStrategy === 'expert' && isMoE) {
        reasoning = 'Expert parallelism leverages MoE architecture for efficient distribution';
    } else if (bestStrategy === 'hybrid_tp_pp') {
        reasoning = 'Hybrid TP+PP balances memory and compute across many devices';
    } else if (bestStrategy === 'pipeline') {
        reasoning = 'Pipeline parallelism provides good throughput with lower interconnect requirements';
    }

    return {
        strategy: bestStrategy,
        reasoning: reasoning,
        results: results.sort((a, b) => b.score - a.score)
    };
}


/**
 * Estimate TDP (Thermal Design Power) for a device
 * Returns watts based on device template/name
 */
function estimateDeviceTDP(device) {
    if (Number.isFinite(device.powerWatts) && device.powerWatts > 0) return device.powerWatts;
    const name = (device.template || device.name || '').toLowerCase();

    // Datacenter GPUs
    if (name.includes('b200')) return 700;
    if (name.includes('h100')) return 700;
    if (name.includes('h200')) return 700;
    if (name.includes('a100')) return 400;
    if (name.includes('l40s')) return 350;
    if (name.includes('l40')) return 300;

    // Consumer NVIDIA GPUs
    if (name.includes('5090') && name.includes('soc')) return 600;
    if (name.includes('5090')) return 575;
    if (name.includes('5080')) return 360;
    if (name.includes('5070 ti')) return 300;
    if (name.includes('5070')) return 250;
    if (name.includes('5060 ti')) return 180;
    if (name.includes('5060')) return 150;
    if (name.includes('4090')) return 450;
    if (name.includes('4080')) return 320;
    if (name.includes('4070 ti')) return 285;
    if (name.includes('4070')) return 200;
    if (name.includes('4060 ti')) return 165;
    if (name.includes('4060')) return 115;
    if (name.includes('3090')) return 350;
    if (name.includes('3080')) return 320;
    if (name.includes('3070')) return 220;
    if (name.includes('rtx pro 6000')) return 600;
    if (name.includes('rtx 6000')) return 300;

    // AMD GPUs
    if (name.includes('mi300x')) return 750;
    if (name.includes('mi250x')) return 500;
    if (name.includes('7900 xtx')) return 355;
    if (name.includes('7900 xt')) return 315;

    // Apple Silicon (whole system estimate for inference load)
    if (name.includes('m4 max') || name.includes('m3 max')) return 80;
    if (name.includes('m4 pro') || name.includes('m3 pro')) return 50;
    if (name.includes('m4 ultra') || name.includes('m3 ultra')) return 150;
    if (name.includes('m4') || name.includes('m3')) return 25;
    if (name.includes('m2 ultra')) return 150;
    if (name.includes('m2 max')) return 70;
    if (name.includes('m2')) return 22;
    if (name.includes('m1 ultra')) return 120;
    if (name.includes('m1 max')) return 60;
    if (name.includes('m1')) return 20;

    // Intel CPUs
    if (name.includes('xeon')) return 350;
    if (name.includes('core') && name.includes('ultra')) return 125;

    // Default estimate based on compute capability
    const tflops = device.computeTFlops?.float16 || device.computeTFlops?.float32 || 10;
    // Rough estimate: ~0.3W per TFLOP for modern GPUs
    return Math.max(50, Math.min(800, tflops * 0.3));
}


/**
 * Calculate power draw and cost for a given configuration
 * @param {Array} devicesArray - Array of device configurations
 * @param {number} tokensPerSecond - Token generation rate
 * @returns {Object} Power and cost estimates
 */
function calculatePowerAndCost(devicesArray, tokensPerSecond, metricsArray = [], usage = null) {
    const usageProfile = usage || (typeof getUsageAssumptionsFromDom === 'function' ? getUsageAssumptionsFromDom() : {});
    const electricityCostPerKWh = parseFloat(usageProfile.costPerKwh) || 0.12;
    const hoursPerDay = parseFloat(usageProfile.hoursPerDay) || 8;

    let totalTDP = 0;
    let actualPowerWatts = 0;
    const devicePower = devicesArray.map((device, index) => {
        const tdp = estimateDeviceTDP(device);
        const idlePower = Math.max(10, tdp * 0.12);
        const metric = metricsArray[index];
        const utilization = metric ? Math.min(
            1,
            Math.max(
                metric.computeUtilization || 0,
                metric.localBandwidthUtilization || 0,
                metric.decodeLocalBandwidthUtilization || 0,
                metric.decodeComputeUtilization || 0,
                (metric.memoryUtilization || 0) * 0.3
            ) / 100
        ) : 0.65;
        const estimatedPower = idlePower + ((tdp - idlePower) * utilization);

        totalTDP += tdp;
        actualPowerWatts += estimatedPower;

        return {
            name: device.name || device.template,
            tdp,
            estimatedPower
        };
    });

    // Cost calculations
    const powerKW = actualPowerWatts / 1000;
    const costPerHour = powerKW * electricityCostPerKWh;
    const dailyCost = costPerHour * hoursPerDay;
    const monthlyCost = dailyCost * 30;
    const yearlyCost = dailyCost * 365;
    const tokensPerHour = tokensPerSecond * 3600;
    const costPer1KTokens = tokensPerHour > 0 ? (costPerHour / tokensPerHour) * 1000 : 0;
    const costPer1MTokens = costPer1KTokens * 1000;

    return {
        totalTDP,
        actualPowerWatts,
        powerKW,
        costPerHour,
        dailyCost,
        monthlyCost,
        yearlyCost,
        costPerKwh: electricityCostPerKWh,
        hoursPerDay,
        costPer1KTokens,
        costPer1MTokens,
        devicePower,
        tokensPerKWh: powerKW > 0 ? tokensPerHour / powerKW : 0
    };
}


/**
 * Calculate EXO-style phase split optimization
 * Routes prefill to compute-heavy devices, decode to bandwidth-heavy devices
 */
function calculateEXOPhaseSplit(devicesArray, modelConfig) {
    if (devicesArray.length < 2) {
        return null;
    }

    const effectiveConfig = normalizeModelConfig(modelConfig);
    const tokenLengths = normalizeTokenLengths(effectiveConfig);
    const prefillConfig = { ...effectiveConfig, seqLength: tokenLengths.promptTokens };
    const architectureProfile = getArchitectureProfile(effectiveConfig);
    const dtypeSize = DTYPE_SIZES[effectiveConfig.quantizationType];

    // Calculate compute-to-bandwidth ratio for each device
    const deviceRatios = devicesArray.map((device, idx) => {
        const tflops = getDeviceComputeTflops(device, effectiveConfig.quantizationType);
        const bandwidth = device.localBandwidthGBps || 100;
        // Higher ratio = more compute-heavy (good for prefill)
        // Lower ratio = more bandwidth-heavy (good for decode)
        const ratio = tflops / bandwidth;

        return {
            device,
            index: idx,
            tflops,
            bandwidth,
            ratio,
            name: device.name || device.template
        };
    });

    // Sort by ratio (highest first = most compute-heavy)
    const sorted = [...deviceRatios].sort((a, b) => b.ratio - a.ratio);

    // Split: first half for prefill, second half for decode
    const splitPoint = Math.ceil(sorted.length / 2);
    const prefillDevices = sorted.slice(0, splitPoint);
    const decodeDevices = sorted.slice(splitPoint).length > 0 ? sorted.slice(splitPoint) : sorted;

    // Calculate prefill rate (compute-bound)
    const totalPrefillFlops = calculateTransformerFlops(prefillConfig);

    // Sum of prefill device TFLOPS
    const prefillTflops = prefillDevices.reduce((sum, d) => sum + d.tflops, 0);
    const prefillTimeSeconds = totalPrefillFlops / (prefillTflops * 1e12);
    const prefillRate = (effectiveConfig.batchSize * tokenLengths.promptTokens) / prefillTimeSeconds;

    // Decode rate: the decode group runs the model as a layer-split
    // pipeline over its own devices, using the same per-device engine
    // model as the main projection.
    const decodeGroup = decodeDevices.map(d => d.device);
    const decodeConfig = { ...effectiveConfig, parallelismStrategy: 'pipeline' };
    const decodeRates = decodeGroup.map((device, index) =>
        calculateDecodeTokenRate(device, decodeConfig, dtypeSize, decodeGroup, index).tokensPerSecond);
    const decodeBandwidth = decodeDevices.reduce((sum, d) => sum + d.bandwidth, 0);
    const decodeRate = calculateSystemRateFromDeviceRates(decodeRates, 'pipeline', effectiveConfig.batchSize || 1, decodeGroup);

    // Calculate KV cache transfer overhead (the prompt's cache moves
    // from the prefill group to the decode group once).
    const kvCacheSize = calculateKVCacheBytes(prefillConfig, 1);

    // Assume minimum network bandwidth between prefill and decode devices
    const minNetworkBw = Math.min(
        ...prefillDevices.map(d => d.device.networkBandwidthGBps || 10),
        ...decodeDevices.map(d => d.device.networkBandwidthGBps || 10)
    );
    const kvTransferTime = kvCacheSize / (minNetworkBw * 1e9);

    return {
        prefillDevices: prefillDevices.map(d => d.name),
        decodeDevices: decodeDevices.map(d => d.name),
        prefillRate: prefillRate,
        decodeRate: decodeRate,
        kvTransferTimeMs: kvTransferTime * 1000,
        totalPrefillTflops: prefillTflops,
        totalDecodeBandwidth: decodeBandwidth,
        reasoning: `Prefill on ${prefillDevices.map(d => d.name).join(', ')} (${prefillTflops.toFixed(0)} TFLOPS), Decode on ${decodeDevices.map(d => d.name).join(', ')} (${decodeBandwidth.toFixed(0)} GB/s)`
    };
}


// Pure per-device engine: no DOM reads, no globals mutated. The
// parallelism strategy must already be concrete.
function calculateMetricsForConfig(modelConfig, devicesArray) {
		const architectureProfile = getArchitectureProfile(modelConfig);
		const frameworkProfile = getFrameworkProfile(modelConfig, devicesArray);
		const optimization = getOptimizationAdjustments(modelConfig);
		const dtypeSize = DTYPE_SIZES[modelConfig.quantizationType];
		const isPipeline = modelConfig.parallelismStrategy === 'pipeline';
		const deviceCount = devicesArray.length;
    const tokenLengths = normalizeTokenLengths(modelConfig);
    const prefillConfig = { ...modelConfig, seqLength: tokenLengths.promptTokens };
    const decodeComputeConfig = { ...modelConfig, seqLength: getDecodeContextTokens(modelConfig) };

		return devicesArray.map((device, deviceIndex) => {
			// Calculate per-device memory and network requirements
			const memoryBreakdown = calculateMemoryBreakdown(modelConfig, dtypeSize, deviceCount, isPipeline, deviceIndex, devicesArray);
			const prefillMemoryBreakdown = calculateMemoryBreakdown(prefillConfig, dtypeSize, deviceCount, isPipeline, deviceIndex, devicesArray);
			const networkTraffic = calculateNetworkTraffic(prefillConfig, dtypeSize, deviceCount, isPipeline);
			const deviceTflops = getComputationPrecisionTflops(device, modelConfig, frameworkProfile.key);

			const computeScale = getParallelismComputeScale(modelConfig, devicesArray, deviceIndex);
			const totalPrefillFlops = calculateTransformerFlops(prefillConfig) * computeScale;
			const theoreticalPrefillComputeTime = totalPrefillFlops / (deviceTflops * 1e12);


			// Network time calculation
			const networkTime = (networkTraffic * optimization.networkMultiplier) /
                (Math.max(transferBandwidth(device, hostStaging(modelConfig, devicesArray)), 0.1) * 1e9);
			
			// Memory traffic calculation adjusted for distributed setup
			// For inference, we only need forward pass (no gradients), so 1x activations not 3x
			const memoryTrafficScale = ['q6', 'q5', 'q4', 'q3', 'q2'].includes(modelConfig.quantizationType) ? 1.10 : (modelConfig.quantizationType === 'fp8' ? 1.03 : 1.0);
			const totalPrefillMemoryTraffic = optimization.prefillTrafficMultiplier * memoryTrafficScale * (
				prefillMemoryBreakdown.paramsMemory +
				(2 * prefillMemoryBreakdown.kvCacheMemory) +
				(1 * prefillMemoryBreakdown.activationTrafficMemory) +
				(1 * prefillMemoryBreakdown.attentionMemory)
			);

			// Overflow-aware bandwidth: when weights spill past device memory,
			// prefill streams them at the same harmonic-mean bandwidth decode does.
			const tokenRateInfo = calculateDecodeTokenRate(device, modelConfig, dtypeSize, devicesArray, deviceIndex);

			const prefillBandwidthLimitedTime = totalPrefillMemoryTraffic /
				(Math.max(tokenRateInfo.effectiveBandwidthGBps * getBackendEfficiency(frameworkProfile, device).bandwidthEfficiency, 1) * 1e9);

			// prefillEfficiency is the sustained fraction of peak tensor
			// throughput real prefill kernels achieve on long prompts; it
			// applies to the compute term only. Short prompts cannot fill
			// the GEMM tiles, so efficiency ramps up with prompt length
			// (measured: pp74 runs at roughly half the pp2048 rate).
			// Bandwidth and network terms carry their own efficiency factors.
			const prefillRamp = Math.max(1, frameworkProfile.prefillRampTokens || 384);
			const prefillFloor = Number.isFinite(frameworkProfile.prefillRampFloor) ? frameworkProfile.prefillRampFloor : 0.35;
			const promptBatchTokens = tokenLengths.promptTokens * Math.max(1, modelConfig.batchSize || 1);
			const prefillLengthEfficiency = prefillFloor + (1 - prefillFloor) * (promptBatchTokens / (promptBatchTokens + prefillRamp));
			// MoE prefill: each expert only sees the tokens routed to it within
			// a micro-batch, so its GEMMs run at a fraction of the dense
			// efficiency (measured: ~0.4x below 16 tokens/expert, ~0.75x above).
			const tokensPerExpert = modelConfig.isMoE
				? Math.min(PREFILL_MICRO_BATCH_TOKENS, promptBatchTokens) * Math.min(1, (modelConfig.activeExperts || 1) / Math.max(modelConfig.numExperts || 1, 1))
				: Infinity;
			// ...and the backend's own grouped-GEMM maturity scales that further.
			const moePrefillFactor = modelConfig.isMoE
				? Math.max(0.25, Math.min(1, Math.sqrt(tokensPerExpert / MOE_PREFILL_TOKENS_PER_EXPERT_REF)))
					* getBackendEfficiency(frameworkProfile, device).moePrefillScale
				: 1;
			// Backend kernel maturity for prefill (Volta without FA/MMQ paths,
			// RDNA WMMA paths, iGPUs) is a template property like kernelOverheadScale.
			const devicePrefillScale = getDevicePrefillScale(device, frameworkProfile.key);
			const effectivePrefillComputeTime = theoreticalPrefillComputeTime /
				Math.max(frameworkProfile.prefillEfficiency * prefillLengthEfficiency * moePrefillFactor * devicePrefillScale * optimization.prefillMultiplier, 0.02);
			// Every prefill step still pays the per-layer launch floor once.
			const prefillOverheadTime = calculateDecodeRuntimeOverheadSeconds(modelConfig, frameworkProfile, device, computeScale);
			// Experts parked in system RAM are computed by the CPU during
			// prefill: every routed expert of an offloaded layer is touched
			// once per micro-batch, and the CPU's own matmul throughput,
			// not the GPU's, bounds that work.
			let cpuExpertPrefillTime = 0;
			if (tokenRateInfo.overflowMode === 'experts' && tokenRateInfo.offloadedLayerFraction > 0) {
				const composition = deriveMoEComposition(modelConfig);
				const fraction = tokenRateInfo.offloadedLayerFraction;
				const microBatches = Math.ceil(tokenLengths.promptTokens / PREFILL_MICRO_BATCH_TOKENS);
                const repeat = modelConfig.baseActiveParamsB ? modelConfig.numLayers / modelConfig.uniqueLayers : 1;
                const expertBytes = (getMixedReads(modelConfig)?.experts ??
                    composition.expertParamsB * 1e9 * getStoredBytesPerParam(modelConfig, dtypeSize)) * fraction * repeat;
				const streamSeconds = (expertBytes * microBatches) / (Math.max(tokenRateInfo.overflowBandwidthGBps || 1, 1) * 1e9);
				const cpuFlops = tokenLengths.promptTokens * modelConfig.batchSize * 2 * composition.activeExpertParamsB * 1e9 * fraction;
				cpuExpertPrefillTime = Math.max(streamSeconds, cpuFlops / (CPU_PREFILL_TFLOPS * 1e12));
			}
			const actualPrefillTime = Math.max(
				effectivePrefillComputeTime,
				prefillBandwidthLimitedTime,
				networkTime
			) + prefillOverheadTime + cpuExpertPrefillTime;

			// Calculate utilizations
			const prefillComputeUtilization = (effectivePrefillComputeTime / actualPrefillTime) * 100;
			const prefillLocalBandwidthUtilization = (prefillBandwidthLimitedTime / actualPrefillTime) * 100;
			const networkBandwidthUtilization = (networkTime / actualPrefillTime) * 100;
			const memoryUtilization = (memoryBreakdown.total / (device.memoryGB * 1e9)) * 100;

			// Calculate bottleneck factor
			const bottleneckFactor = Math.max(
				1,
				prefillComputeUtilization / 100,
				memoryUtilization / 100,
				prefillLocalBandwidthUtilization / 100,
				networkBandwidthUtilization / 100
			);

			// Decode calculations. tokenRateInfo already holds the realistic
			// weight / KV / compute / fixed-overhead split for this device's
			// shard; here we add the exposed coordination latency and the
			// zero-overhead physical ceiling.
			const decodeFlops = calculateDecodeFlops(decodeComputeConfig) * computeScale;
            const theoreticalDecodeTime = decodeFlops / (peakDecodeTflops(device, modelConfig.quantizationType) * 1e12);
			const theoreticalMemoryTime = 1 / Math.max(tokenRateInfo.theoreticalMax, 0.0001);
			const theoreticalIdealPassRate = 1 / Math.max(theoreticalMemoryTime, theoreticalDecodeTime);
			const modeledCoordinationTime = calculateDecodeCoordinationTimeSeconds(modelConfig, devicesArray);
			const hasSuppliedDecodeOverhead = Number.isFinite(modelConfig.decodeOverheadMs) && modelConfig.decodeOverheadMs >= 0;
			const suppliedOverheadScale = modelConfig.parallelismStrategy === 'pipeline'
				? getParallelismScales(modelConfig, devicesArray, deviceIndex).accessedScale
				: 1;
			const exposedDecodeOverheadTime = hasSuppliedDecodeOverhead
				? (modelConfig.decodeOverheadMs * suppliedOverheadScale) / 1000
				: modeledCoordinationTime;

			// One verified step reads the weights once and pays coordination
			// once; with speculation the step also carries the draft passes
			// and emits 1 + accepted tokens, so every band is amortized per
			// emitted token.
			const batchSize = Math.max(parseFloat(modelConfig.batchSize) || 1, 1);
			const spec = tokenRateInfo.speculation && tokenRateInfo.speculation.effective ? tokenRateInfo.speculation : null;
			const tokensPerStep = spec ? tokenRateInfo.tokensPerStep : 1;
			const memorySecondsPerPass = spec ? (spec.verifyWeightSeconds + spec.verifyKvSeconds) : tokenRateInfo.realisticMemorySeconds;
			const weightSecondsPerPass = spec ? spec.verifyWeightSeconds : (tokenRateInfo.weightSeconds || 0);
			const kvSecondsPerPass = spec ? spec.verifyKvSeconds : (tokenRateInfo.kvSeconds || 0);
			const computeSecondsPerPass = spec ? spec.verifyComputeSeconds : (tokenRateInfo.computeSeconds || 0);
			const gemmSecondsPerPass = spec ? spec.verifyGemmSeconds : (tokenRateInfo.gemmComputeSeconds || 0);
			const attentionSecondsPerPass = spec ? spec.verifyAttentionSeconds : (tokenRateInfo.attentionComputeSeconds || 0);
            const draftSecondsPerPass = spec && !modelConfig[SEPARATE_DRAFT] ? spec.draftSeconds : 0;
			const core = combineDecodeCoreSeconds(weightSecondsPerPass, kvSecondsPerPass, gemmSecondsPerPass, attentionSecondsPerPass);
			const computeOrMemorySeconds = core.seconds;
			const engineCoreSeconds = (computeOrMemorySeconds + tokenRateInfo.runtimeOverheadSeconds) /
				Math.max(tokenRateInfo.efficiencyMultiplier || 1, 0.05) + draftSecondsPerPass;
			const perPassSeconds = engineCoreSeconds + exposedDecodeOverheadTime;
			const plainPassSeconds = tokenRateInfo.plainPassSeconds + exposedDecodeOverheadTime;
			const actualDecodeTime = perPassSeconds / tokensPerStep;
			const rawPrefillTokensPerSecond = modelConfig.batchSize * tokenLengths.promptTokens / actualPrefillTime;
			// Per-sequence rate (what one user sees). Aggregate multiplies
			// by the number of sequences decoded in the same pass.
			const decodeTokensPerSecond = Number.isFinite(actualDecodeTime) && actualDecodeTime > 0
				? 1 / actualDecodeTime
				: 0;
			const aggregateDecodeTokensPerSecond = decodeTokensPerSecond * batchSize;
			const decodeTokensPerSecondWithoutSpeculation = Number.isFinite(plainPassSeconds) && plainPassSeconds > 0
				? 1 / plainPassSeconds
				: 0;
			const speculationMultiplier = decodeTokensPerSecondWithoutSpeculation > 0
				? decodeTokensPerSecond / decodeTokensPerSecondWithoutSpeculation
				: 1;
			// No artificial prefill/decode ratio cap: the compute-precision
			// model and measured kernel efficiencies bound prefill honestly.
			const prefillTokensPerSecond = rawPrefillTokensPerSecond;

			// Per-token decode time budget: where each millisecond goes.
			// Weight and KV reads are modeled separately; the GEMV/GEMM
			// compute overlaps the reads unless it is the larger term.
			// All bands are amortized per accepted token, so they still sum
			// to the per-token total under speculation.
			const efficiencyScale = 1 / Math.max(tokenRateInfo.efficiencyMultiplier || 1, 0.05);
			const perTokenScale = efficiencyScale / tokensPerStep;
			// The weight stream hides the GEMM work unless the batch makes
			// arithmetic the longer term; the attention kernel is its KV read
			// unless the score arithmetic over a deep context is longer.
			// 'attention' only when the score arithmetic is a material share of
			// the pass; at short context it is attention-bound but negligible.
			const attentionMaterial = core.attentionBound && attentionSecondsPerPass >= 0.25 * Math.max(weightSecondsPerPass, gemmSecondsPerPass);
			const coreBinding = !core.weightBound ? 'compute' : (attentionMaterial ? 'attention' : 'memory');
			const weightReadMs = core.weightBound ? weightSecondsPerPass * perTokenScale * 1000 : 0;
			const kvReadMs = core.attentionBound ? 0 : kvSecondsPerPass * perTokenScale * 1000;
			const computeMs = ((core.weightBound ? 0 : gemmSecondsPerPass) + (core.attentionBound ? attentionSecondsPerPass : 0)) * perTokenScale * 1000;
			const attentionComputeMs = core.attentionBound ? attentionSecondsPerPass * perTokenScale * 1000 : 0;
			const memoryMsPerToken = memorySecondsPerPass * perTokenScale * 1000;
			const runtimeMsPerToken = (tokenRateInfo.runtimeOverheadSeconds || 0) * perTokenScale * 1000;
			const draftMsPerToken = (draftSecondsPerPass / tokensPerStep) * 1000;
			const exposedOverheadMsPerToken = (exposedDecodeOverheadTime / tokensPerStep) * 1000;
			const exposedComponents = {
				memory: weightReadMs + kvReadMs,
				compute: computeMs,
				runtime: runtimeMsPerToken,
				draft: draftMsPerToken,
				coordination: exposedOverheadMsPerToken
			};
			const dominantDecodeComponent = Object.entries(exposedComponents).sort((a, b) => b[1] - a[1])[0]?.[0] || 'memory';
			const decodeTimeBreakdown = {
                // Keep both sides of each overlap for the what-if calculator.
                coreMs: { weights: weightSecondsPerPass * perTokenScale * 1000, kv: kvSecondsPerPass * perTokenScale * 1000,
                    gemm: gemmSecondsPerPass * perTokenScale * 1000, attention: attentionSecondsPerPass * perTokenScale * 1000 },
				weightReadMs,
				kvReadMs,
				computeMs,
				attentionComputeMs,
				memoryReadMs: memoryMsPerToken,
				runtimeMs: runtimeMsPerToken,
				draftMs: draftMsPerToken,
				coordinationMs: exposedOverheadMsPerToken,
				totalMs: Number.isFinite(actualDecodeTime) ? actualDecodeTime * 1000 : Infinity,
				computeBusyPct: Number.isFinite(actualDecodeTime) && actualDecodeTime > 0
					? Math.min(100, (computeSecondsPerPass / (actualDecodeTime * tokensPerStep)) * 100)
					: 0,
				hasOverflow: tokenRateInfo.hasOverflow,
				coreBinding,
				dominant: dominantDecodeComponent,
				overheadSource: hasSuppliedDecodeOverhead ? 'supplied' : 'modeled'
			};
			const prefillBindingSeconds = Math.max(effectivePrefillComputeTime, prefillBandwidthLimitedTime, networkTime);
			const prefillTimeBreakdown = {
				computeSeconds: effectivePrefillComputeTime,
				bandwidthSeconds: prefillBandwidthLimitedTime,
				networkSeconds: networkTime,
				overheadSeconds: prefillOverheadTime,
				cpuExpertSeconds: cpuExpertPrefillTime,
				totalSeconds: actualPrefillTime,
				binding: prefillBindingSeconds === effectivePrefillComputeTime
					? 'compute'
					: (prefillBindingSeconds === prefillBandwidthLimitedTime ? 'bandwidth' : 'network')
			};

			// Check if this is an image generation model
			const isImageGen = modelConfig.isImageGen || architectureProfile.key === 'diffusion_transformer';
			let imageGenInfo = null;
			if (isImageGen) {
				imageGenInfo = calculateImageGenMetrics(device, modelConfig, modelConfig.quantizationType);
			}

			return {
				name: device.name,
				framework: frameworkProfile.label,
				memoryUtilization,
				localBandwidthUtilization: prefillLocalBandwidthUtilization,
				networkBandwidthUtilization,
				computeUtilization: prefillComputeUtilization,
				rawMemoryUtilization: memoryUtilization,
				rawLocalBandwidthUtilization: prefillLocalBandwidthUtilization,
				rawNetworkBandwidthUtilization: networkBandwidthUtilization,
				rawComputeUtilization: prefillComputeUtilization,
				bottleneckFactor,
				isBottleneck: bottleneckFactor > 1,
				promptTokens: tokenLengths.promptTokens,
				outputTokens: tokenLengths.outputTokens,
				totalSequenceTokens: tokenLengths.seqLength,
				prefillTimeSeconds: actualPrefillTime,
				rawPrefillTokensPerSecond,
				prefillTokensPerSecond,
				decodeTokensPerSecond,
				aggregateDecodeTokensPerSecond,
				batchSize,
				decodeTokensPerSecondWithoutSpeculation,
				speculationMultiplier,
				speculation: tokenRateInfo.speculation || null,
				speculationTokensPerStep: tokensPerStep,
				decodeTimePerTokenSeconds: actualDecodeTime,
				// Each sequence receives one token per pass, so a response
				// of N tokens takes N passes regardless of batch size.
				decodeResponseTimeSeconds: decodeTokensPerSecond > 0 ? tokenLengths.outputTokens / decodeTokensPerSecond : Infinity,
				theoreticalMaxTokensPerSecond: theoreticalIdealPassRate,
                peakDecodeComputeSeconds: theoreticalDecodeTime,
				theoreticalMemoryMaxTokensPerSecond: tokenRateInfo.theoreticalMax,
				decodeComputeUtilization: Math.min(100, (computeSecondsPerPass / (actualDecodeTime * tokensPerStep)) * 100),
				decodeLocalBandwidthUtilization: Math.min(100, (memorySecondsPerPass / (actualDecodeTime * tokensPerStep)) * 100),
				decodeWeightReadMs: weightReadMs,
				decodeKvReadMs: kvReadMs,
				decodeContextTokens: getDecodeContextTokens(modelConfig),
				decodeCoordinationTimeMs: exposedDecodeOverheadTime * 1000,
				decodeRuntimeOverheadTimeMs: tokenRateInfo.runtimeOverheadSeconds * 1000,
				decodeDominantComponent: dominantDecodeComponent,
				decodeTimeBreakdown,
				prefillTimeBreakdown,
				decodeBottleneckFactor: 1,
				// NEW: Overflow information
				hasOverflow: tokenRateInfo.hasOverflow,
				overflowMode: tokenRateInfo.overflowMode || null,
				offloadedLayerFraction: tokenRateInfo.offloadedLayerFraction || 0,
				cpuExpertBytesPerToken: tokenRateInfo.cpuExpertBytesPerToken || 0,
				overflowGB: tokenRateInfo.overflowGB || 0,
				overflowBandwidthGBps: tokenRateInfo.overflowBandwidthGBps || 0,
				effectiveBandwidthGBps: tokenRateInfo.effectiveBandwidthGBps,
				realisticBandwidthGBps: tokenRateInfo.realisticBandwidthGBps,
				usesSuppliedSustainedBandwidth: tokenRateInfo.usesSuppliedSustainedBandwidth,
				overflowBottleneckReason: tokenRateInfo.bottleneckReason || 'none',
				modelSizeGB: tokenRateInfo.modelSizeGB,
				residentWeightSizeGB: tokenRateInfo.residentWeightSizeGB,
				activeModelSizeGB: tokenRateInfo.activeModelSizeGB,
				activeWeightSizeGB: tokenRateInfo.activeWeightSizeGB,
				decodeKvCacheGB: tokenRateInfo.decodeKvCacheGB,
				residentKvCacheGB: tokenRateInfo.residentKvCacheGB,
				byteProfileSource: tokenRateInfo.byteProfileSource,
				byteProfileLabel: tokenRateInfo.byteProfileLabel,
				// Image generation info
				isImageGen,
				imagesPerSecond: imageGenInfo ? imageGenInfo.imagesPerSecond : null,
				timePerImage: imageGenInfo ? imageGenInfo.timePerImage : null
			};
		});
	}


// ---------------------------------------------------------------
// Scaling sweeps. Both mirror the active plan exactly (same devices,
// runtime, quantization, strategy) and vary one axis.
// ---------------------------------------------------------------

function getSystemDecodeRateForMetrics(modelConfig, metricsArray, devicesArray, strategy) {
    return calculateSystemRateFromDeviceRates(
        metricsArray.map(metric => metric.decodeTokensPerSecond || 0),
        strategy,
        parseFloat(modelConfig.batchSize) || 1,
        devicesArray,
        getSystemRateOptions(modelConfig)
    );
}


function getSystemPrefillRateForMetrics(modelConfig, metricsArray, devicesArray, strategy) {
    return calculateSystemRateFromDeviceRates(
        metricsArray.map(metric => metric.prefillTokensPerSecond || 0),
        strategy,
        parseFloat(modelConfig.batchSize) || 1,
        devicesArray, { linkConfig: modelConfig }
    );
}


function resolveSweepStrategy(modelConfig, options = {}) {
    if (options.strategy && options.strategy !== 'auto') return options.strategy;
    if (modelConfig.parallelismStrategy && modelConfig.parallelismStrategy !== 'auto') return modelConfig.parallelismStrategy;
    if (typeof resolvePlanStrategy === 'function') return resolvePlanStrategy(modelConfig);
    return 'pipeline';
}

// Arcane v1.6s XMX single-image cases. Keep image encoding, text prefill,
// and reply speed separate. Never use these as text calibration peers.
// Each tuple is width, height, visual rows, cold encoder ms, images/s,
// prefill TTFT ms, decode tokens/s and recall of the lab OCR targets.
const VISION_RUNS = {
    'lfm2_vl_1.6b': [
        ['B70 Q8_0', [[512,512,256,121,8.26,103,289.4,1], [1024,1024,1024,179,5.59,323.7,219.5,1], [1920,1080,1008,182,5.49,315.2,221.1,0]]],
        ['B70 Q2_K', [[512,512,256,96,10.42,369,159.5,1], [1024,1024,1024,181,5.52,1304.9,136.8,0], [1920,1080,1008,180,5.56,1278.6,137.1,0]]]
    ],
    'qwen4_35b_a3b': [
        ['2x B70 XeBit4 + DFlash-2', [[512,512,256,40,25,87.7,450.8,1], [1024,1024,1024,164,6.1,239.9,478.6,0.5], [1920,1080,2040,529,1.89,324.1,403.8,0.5]]],
        ['1x B70 UD-Q4_K_XL + DFlash-2', [[512,512,256,85,11.76,104.8,290.17,1]]]
    ],
    'qwen3.5_4b': [['B70 Q4_K_M', [[512,512,256,63,15.87,211.3,129.6,1], [1024,1024,1024,123,8.13,571.9,130.6,0.25], [1920,1080,2040,374,2.67,1084.4,128.2,0.5]]]],
    'qwen3.8_27b': [['1x B70 Q4_K_M + MTP', [[512,512,256,70,14.29,968,49.4,1], [1024,1024,1024,184,5.43,3078,57,0.75], [1920,1080,2040,563,1.78,5776.2,55.7,0.5]]]],
    'inkling2_mini': [['B70 + DFlash-2', [[512,512,169,47,21.28,231.6,128.5,null], [1024,1024,676,69,14.49,647.9,259.9,null], [1920,1080,1296,173,5.78,1143.7,121,null]]]],
    'ornith_1.5_35b_a3b': [['2x B70 Q4_K_M + MTP', [[512,512,256,64,15.62,273,183.8,1], [1024,1024,1024,164,6.1,434.2,224.4,0.25], [1920,1080,2040,529,1.89,806.6,228.6,0.5]]]]
};

function analyzeVision(config, image) {
    const key = config.modelPreset;
    const cases = (Object.hasOwn(VISION_RUNS, key) ? VISION_RUNS[key] : []).flatMap(([setup, rows]) =>
        rows.map(([width,height,tokens,encodeMs,imagesPerSecond,prefillMs,decodeTokS,ocrRecall]) =>
            ({ setup, width, height, tokens, encodeMs, imagesPerSecond, prefillMs, decodeTokS, ocrRecall })));
    const grid = ['qwen4_35b_a3b', 'qwen3.8_flash_next', 'qwen3.5_4b', 'qwen3.8_27b', 'ornith_1.5_35b_a3b'].includes(key);
    const projectorGB = ({ qwen4_35b_a3b: 0.902822048, 'qwen3.8_flash_next': 0.907543008 })[key] || null;
    const result = {
        supported: config.hasVision ?? (cases.length || grid ? true : null),
        maxPixels: grid ? 16777216 : null, maxImageTokens: grid ? 16384 : null,
        processorUrl: grid ? 'https://huggingface.co/' + MODEL_PRESETS[key].hfId + '/blob/main/preprocessor_config.json' : null,
        projectorGB, projectorUrl: projectorGB ? 'https://huggingface.co/ISTA-DASLab/' + MODEL_PRESETS[key].hfId.split('/')[1] + '-GSQ-RCO-GGUF/tree/main' : null,
        cases, sourceUrl: cases.length ? 'https://neural.download/docs/release-notes/arcane-v1.6s-vit-gdn-receipts.json' : null,
        estimate: null
    };
    if (!image) return result;
    const { width, height, count = 1 } = image;
    if (![width, height, count].every(n => Number.isSafeInteger(n) && n > 0 && n <= 1000000)) throw new Error('Enter positive image dimensions and count up to 1,000,000.');
    let tokens = cases.find(r => r.width === width && r.height === height)?.tokens;
    if (grid) {
        if (Math.max(width, height) / Math.min(width, height) > 200) throw new Error('Image aspect ratio exceeds 200:1.');
        // Qwen2VLImageProcessor uses 16px patches merged in groups of 2x2.
        const units = n => Math.max(1, Math.round(n / 32));
        tokens = units(width) * units(height);
        if (tokens > result.maxImageTokens || tokens < 64) {
            const down = tokens > result.maxImageTokens;
            const scale = Math.sqrt((down ? result.maxImageTokens : 64) / (width * height));
            const resize = n => Math.max(1, (down ? Math.floor : Math.ceil)(n * scale));
            tokens = resize(width) * resize(height);
        }
    }
    if (tokens) {
        const totalTokens = config.seqLength + count * tokens;
        const limit = config.contextLength || config.maxPositionEmbeddings;
        result.estimate = { tokensPerImage: tokens, totalTokens,
            extraKvGB: (calculateKVCacheBytes(config, 1, totalTokens) - calculateKVCacheBytes(config)) / 1e9,
            exceedsModelLimit: limit ? totalTokens > limit : null };
    }
    return result;
}

function fixedStrategy(config, devices) {
    return config.parallelismStrategy && config.parallelismStrategy !== 'auto' ? config
        : { ...config, parallelismStrategy: findOptimalStrategy(config, devices).strategy };
}

function compareMemoryPaths(config, devices) {
    const plan = fixedStrategy(config, devices);
    const strategy = plan.parallelismStrategy;
    const declared = Math.floor(plan.contextLength || plan.maxPositionEmbeddings || 0);
    const limit = Number.isSafeInteger(declared) && declared > 0 ? declared : 0;
    const dtype = DTYPE_SIZES[plan.quantizationType];
    function trial(candidate) {
        const metrics = calculateMetricsForConfig(candidate, devices);
        return {
            fits: metrics.every(m => !m.hasOverflow),
            kvGB: metrics.reduce((n, m) => n + m.residentKvCacheGB, 0),
            decodeTokS: getSystemDecodeRateForMetrics(candidate, metrics, devices, strategy),
            prefillTokS: getSystemPrefillRateForMetrics(candidate, metrics, devices, strategy)
        };
    }
    // Weights and partitioning are fixed throughout the search. Each
    // candidate length needs just one cache calculation across all cards.
    const weights = getResidentWeightBytes(plan, dtype, devices);
    const shards = devices.map((device, i) => ({
        ...getParallelismScales(plan, devices, i), capacity: device.memoryGB * 1e9
    }));
    const spec = getSpeculationPlan(plan, getFrameworkProfile(plan, devices).key, devices);
    const modes = new Set([...Object.keys(KV_CACHE_COMPRESSION_PROFILES), plan.kvCacheCompression || 'none']);
    const kv = Array.from(modes, mode => {
        const candidate = { ...plan, kvCacheCompression: mode };
        // Same residency test as predict: weights, draft, and KV on each
        // shard, including any replicated cache. Workspace is runtime-dependent.
        const fits = seqLength => {
            const point = { ...candidate, promptTokens: seqLength - 1, outputTokens: 1, seqLength };
            const cache = calculateKVCacheBytes(point, 1);
            const draft = point[SEPARATE_DRAFT] ? 0 : getSpeculationMemoryBytes(point, dtype, spec, devices);
            return shards.every(({ residentScale, kvScale, capacity }) =>
                weights * residentScale + cache * kvScale + draft * residentScale <= capacity);
        };
        let lo = 1, hi = limit;
        while (hi > lo) {
            const mid = lo + Math.ceil((hi - lo) / 2);
            if (fits(mid)) lo = mid;
            else hi = mid - 1;
        }
        return { mode, label: getKVCacheCompressionProfile(candidate).label, ...trial(candidate),
            maxResidentTokens: limit ? (lo === 1 ? 0 : lo) : null };
    });
    const links = hostStaging({ ...plan, transferMode: 'host' }, devices) && !Number.isFinite(plan.decodeOverheadMs)
        ? ['p2p', 'host'].map(transferMode => {
            const candidate = { ...plan, transferMode };
            return { transferMode, bandwidthGBps: getMinInterconnectBandwidth(devices, candidate),
                coordinationMs: 1000 * calculateDecodeCoordinationTimeSeconds(candidate, devices), ...trial(candidate) };
        }) : [];
    return { strategy, maxContextTokens: limit || null, kv, links };
}

// Compare the same hot, batch-one target pass with extra, non-overlapped
// staging before each pass. Remove existing CPU spill from the counterfactual
// baseline so we never charge a slow path twice. Read floors exclude startup,
// CPU execution, file parsing, compilation, and device allocation.
function compareStorage(config, devices, options = {}) {
    const { streamPercent = config.ple ? 0 : 10, hitPercent = 90, customGBps, customIOPS = 10000 } = options;
    if (![streamPercent, hitPercent].every(n => Number.isFinite(n) && n >= 0 && n <= 100)) throw new Error('Percentages must be between 0 and 100.');
    if (customGBps != null && ![customGBps, customIOPS].every(n => n > 0 && Number.isFinite(n))) throw new Error('Enter a positive GB/s and 4K IOPS.');
    const plan = fixedStrategy({ ...config, optimizationMode: 'none', batchSize: 1, cpuMoeLayers: null,
        decodeBytesPerPassGB: null, decodeOverheadMs: null, residentWeightsGB: null }, devices);
    const score = scoreModelTraffic(plan);
    // Scale capacity uniformly so heterogeneous pipeline shares stay fixed.
    const scale = Math.max(1, (score.checkpointGB + score.residentKvGB + 1) / Math.min(...devices.map(d => d.memoryGB)));
    const virtual = devices.map(d => ({ ...d, memoryGB: d.memoryGB * scale }));
    const metrics = calculateMetricsForConfig(plan, virtual);
    const hotTokS = getSystemDecodeRateForMetrics(plan, metrics, virtual, plan.parallelismStrategy);
    const streamGB = score.activeWeightReadGB * streamPercent / 100;
    const rowReads = plan.ple?.reads || 0;
    const rowBytes = rowReads ? Math.round(score.lookupGB * 1e9 / plan.ple.rows) : 0;
    const misses = rowReads * (1 - hitPercent / 100);
    const gpu = devices.every(d => d.type === 'GPU') && !getModelWeightLayout(plan, DTYPE_SIZES[plan.quantizationType], devices).sharedPool;
    const link = gpu ? Math.min(...devices.map(d => d.hostLinkGBps || Math.min(d.networkBandwidthGBps || 32, 32))) : Infinity;
    const ram = Math.min(...devices.map(d => d.ddr5BandwidthGBps || OVERFLOW_BANDWIDTH.ddr5_7200));
    const local = Math.min(...devices.map(d => d.sustainedBandwidthGBps || d.localBandwidthGBps));
    function row(label, gbps, iops, resident = false) {
        const bw = Math.min(gbps, link);
        const streamMs = resident ? 0 : 1000 * streamGB / bw;
        // One random 4K page per missed row, no read-ahead or coalescing.
        const pageMs = iops ? 1000 * misses * Math.max(1 / iops, 4096 / (gbps * 1e9)) : 0;
        const lookupMs = resident ? 0 : pageMs + rowReads * rowBytes / (Math.min(ram, link) * 1e6);
        return { label, gbps, iops, readFloorSeconds: resident ? 0 : score.checkpointGB / gbps,
            streamMs, lookupMs, decodeTokS: 1000 / (1000 / hotTokS + streamMs + lookupMs) };
    }
    const tiers = [row(gpu ? 'VRAM' : 'Local memory', local, null, true)];
    if (gpu) tiers.push(row('System RAM', ram, null));
    tiers.push(row('NVMe Gen 5', OVERFLOW_BANDWIDTH.nvme_gen5, 50000),
        row('NVMe Gen 4', OVERFLOW_BANDWIDTH.nvme_gen4, 30000), row('SATA SSD', 0.55, 10000), row('USB SSD', 0.4, 5000));
    if (customGBps != null) tiers.push(row('Custom drive', customGBps, customIOPS));
    return { strategy: plan.parallelismStrategy, hotTokS, streamGB, rowReads, rowBytes, misses,
        checkpointGB: score.checkpointGB, hostLinkGBps: gpu ? link : null, tiers };
}

// Recompute the critical path, including work hidden by another operation.
// The selected topology and the calibration factor stay fixed across trials.
function simulateOptimizations(config, devices, speedup = 2) {
    if (!Number.isFinite(speedup) || speedup < 1) throw new Error('Speedup must be at least 1.');
    const strategy = config.parallelismStrategy && config.parallelismStrategy !== 'auto'
        ? config.parallelismStrategy : findOptimalStrategy(config, devices).strategy;
    const plan = { ...config, parallelismStrategy: strategy };
    const metrics = calculateMetricsForConfig(plan, devices);
    if (config.isImageGen || config.isAudioModel || config.isVideoGen || !metrics.length || metrics.some(m => !m.decodeTimeBreakdown)) throw new Error('Select a language model and hardware.');
    const rate = getSystemDecodeRateForMetrics(plan, metrics, devices, strategy);
    const forecast = calculateCurrentCalibration(plan, metrics, rate, strategy, devices);
    const baselineTokS = forecast.expectedTokS;
    const trials = [];
    for (const stage of ['weights', 'kv', 'gemm', 'attention', 'runtime', 'coordination', 'draft']) {
        let active = false;
        const rates = metrics.map(m => {
            const b = m.decodeTimeBreakdown;
            const times = { ...b.coreMs, runtime: b.runtimeMs, coordination: b.coordinationMs, draft: b.draftMs };
            if (times[stage] > 0) active = true;
            times[stage] /= speedup;
            const core = combineDecodeCoreSeconds(times.weights, times.kv, times.gemm, times.attention);
            return 1000 / (core.seconds + times.runtime + times.coordination + times.draft);
        });
        if (!active) continue;
        const engineTokS = calculateSystemRateFromDeviceRates(rates, strategy, plan.batchSize || 1, devices, getSystemRateOptions(plan));
        const expectedTokS = expectedDecodeRate(engineTokS,forecast.optimizedTokS,forecast.correctionFactor);
        trials.push({ stage, expectedTokS, savedMsPerToken: 1000 / baselineTokS - 1000 / expectedTokS });
    }
    return { strategy, baselineTokS, speedup, trials: trials.sort((a, b) => b.savedMsPerToken - a.savedMsPerToken) };
}

// A dedicated draft GPU is a placement experiment, not a runtime support
// claim. Keep verification on the target group, charge the draft once, and
// exchange IDs and (for DFlash) target features on each serial round trip.
function estimateSeparateDraft(config, targets, spare, linkLatencyUs) {
    if (config.batchSize !== 1 || config.optimizationMode !== 'speculative' ||
        !['pipeline', 'tensor'].includes(config.parallelismStrategy) || targets.some(d => d.type !== 'GPU') || spare.type !== 'GPU') return null;
    const framework = getFrameworkProfile(config, targets);
    const plan = getSpeculationPlan(config, framework.key, targets);
    if (!plan?.supported || plan.missingModelSupport || !(plan.kind === 'autoregressive-model' || plan.draft?.targetLayers)) return null;
    const link = getMinInterconnectBandwidth([...targets, spare], config);
    if (hostStaging(config, [...targets, spare])) linkLatencyUs *= 2;
    if (!(link > 0 && Number.isFinite(link))) return null;
    const dtype = DTYPE_SIZES[config.quantizationType];
    const memoryGB = getSpeculationMemoryBytes(config, dtype, plan, targets) / 1e9;
    if (memoryGB > spare.memoryGB) return null;
    const verifier = { ...config, [SEPARATE_DRAFT]: true };
    const metrics = calculateMetricsForConfig(verifier, targets);
    if (metrics.some(m => m.hasOverflow)) return null;
    const verifyRate = getSystemDecodeRateForMetrics(verifier, metrics, targets, config.parallelismStrategy);
    const efficiency = getBackendEfficiency(framework, spare);
    const bw = Math.min(spare.localBandwidthGBps, spare.sustainedBandwidthGBps || Infinity);
    const draft = getDraftCost(config, plan, spare, [spare], framework,
        spare.sustainedBandwidthGBps ? bw : bw * efficiency.bandwidthEfficiency,
        spare.sustainedBandwidthGBps ? bw : bw * efficiency.kvReadEfficiency, { residentScale: 1, accessedScale: 1 }, dtype);
    const featureBytes = (plan.draft?.targetLayers || 0) * config.hiddenSize * 2 * (1 + plan.draftTokens);
    const transferMs = 2 * linkLatencyUs / 1000 + (featureBytes + (plan.draftTokens + 1) * 4) / (link * 1e6);
    const draftMs = 1000 * draft.draftSeconds;
    const verifyMs = 1000 * plan.tokensPerStep / verifyRate;
    return { memoryGB, transferMs, draftMs, verifyMs, tokensPerStep: plan.tokensPerStep,
        engineTokS: 1000 * plan.tokensPerStep / (verifyMs + draftMs + transferMs) };
}

function hasCustomModelSetup(modelConfig, preset, spec) {
    return !preset || ['totalParamsB', 'activeParamsB', 'numLayers', 'hiddenSize', 'numHeads',
        'numKVHeads', 'headDim', 'numExperts', 'activeExperts', 'fullAttentionLayers', 'lookupParamsB',
        'attentionMechanism'].some(key => preset[key] != null && modelConfig[key] !== preset[key]) ||
        ['budget', 'groupSize', 'heads', 'headDim'].some(key => modelConfig.sparseAttention?.[key] !== preset.sparseAttention?.[key]) ||
        (spec?.method === 'dflash' && modelConfig.specDraftModel &&
            String(modelConfig.specDraftModel).toLowerCase() !== preset.dflashDraft?.hfId?.toLowerCase()) ||
        modelConfig.cpuMoeLayers > 0 || modelConfig.decodeBytesPerPassGB > 0 || modelConfig.residentWeightsGB > 0;
}

// Lab throughput is a separate, measured comparison. For equal output
// lengths the elapsed times add, so use the harmonic mean of the rates.
function planArcaneWorkload(config, { workload = 'mix', mode = 'lossless', targetTokS = 30 } = {}) {
    if (!['mix', 'all', 'code', 'math', 'prose'].includes(workload) || !(targetTokS > 0 && Number.isFinite(targetTokS))) {
        throw new Error('Choose a workload and a positive decode target.');
    }
    const spec = getSpeculationPlan(config);
    if (!spec || config.batchSize !== 1 || config.pleFormat || config.baseActiveParamsB ||
        hasCustomModelSetup(config, MODEL_PRESETS[config.modelPreset], spec)) return [];
    const format = getQuantFormat(config.quantFormat, config)?.label;
    const matches = getLabEvidenceRows().filter(r => r.runtimeKey === 'arcane' && r.samples && r.mode === mode &&
        (config.transferMode !== 'host' || r.deviceCount === 1) &&
        r.qualityStatus !== 'unresolved' && r.hardwareTemplate === 'Intel Arc Pro B70' &&
        r.presetKey === config.modelPreset && r.quantization === format && r.lookupPlacement === config.lookupPlacement &&
        r.speculation?.method === spec.method && r.speculation.tokens === spec.draftTokens);
    return matches.map(r => {
        const chosen = r.samples.find(s => s.workload === workload);
        const focus = chosen || r.samples.reduce((a,b) => a.decodeTokS < b.decodeTokS ? a : b);
        const ms = r.samples.reduce((sum, s) => sum + 1000 / s.decodeTokS, 0);
        const tokS = workload === 'mix' ? r.samples.length * 1000 / ms : focus.decodeTokS;
        const budget = workload === 'mix' ? r.samples.length * 1000 / targetTokS - (ms - 1000 / focus.decodeTokS) : 1000 / targetTokS;
        return { cards: r.deviceCount, mode, workload, tokS, meetsTarget: tokS >= targetTokS, meanTokS: r.observedTokS,
            focus: focus.workload, focusTokS: focus.decodeTokS, requiredFocusTokS: budget > 0 ? 1000 / budget : null,
            stepMs: focus.steps && focus.decodeMs ? focus.decodeMs / focus.steps : focus.tokensPerStep * 1000 / focus.decodeTokS,
            targetStepMs: budget > 0 ? budget * focus.tokensPerStep : null,
            version: r.engineVersion, url: r.url || r.source };
    }).sort((a,b) => a.cards - b.cards);
}

const PLANNER_HARDWARE = ['RTX 3060', 'RTX 3090', 'RTX 4090', 'RTX 5090', 'Intel Arc B580', 'Intel Arc Pro B70',
    'RX 7900 XTX', 'AMD Radeon AI PRO R9700', 'Mac M4 Max (128)', 'RTX PRO 6000 Blackwell', 'H100', 'AMD MI300X'];

function plannerBackend(d) {
    if (d.backend) return d.backend;
    const name = (d.template || '') + ' ' + d.name;
    if (/radeon|\bRX \d|AMD (MI|Strix)/i.test(name)) return 'rocm';
    if (/nvidia|RTX|GTX|\b[AHB][12]00\b/i.test(name)) return 'cuda';
    return d.template || d.name;
}

// Compare like-for-like: no automatic precision reductions or lossy modes.
// An inventory represents one machine. Catalog choices are separate machines.
function recommendHardware(config, inventory, options = {}) {
    const { targetTokS = 30, maxTTFTSeconds = Infinity, maxCards = Math.max(4, inventory.length),
        includeCatalog = !inventory.length, linkLatencyUs = 30 } = options;
    if (!(Number.isFinite(targetTokS) && targetTokS > 0 && typeof maxTTFTSeconds === 'number' && maxTTFTSeconds > 0 &&
        Number.isSafeInteger(maxCards) && maxCards > 0 && Number.isFinite(linkLatencyUs) && linkLatencyUs >= 0)) {
        throw new Error('Check the speed target, prompt deadline, card count and link latency.');
    }
    const rows = [], draftLayouts = [];
    if (config.isImageGen || config.isVideoGen || config.isAudioModel) throw new Error('Choose a language model for decode planning.');
    if (config.contextLength && config.seqLength > config.contextLength) {
        return { rows, draftLayouts, reason: 'Input and output exceed the model context limit.' };
    }
    const xe = /^XeBit/i.test(config.quantFormat || '');
    const signature = d => JSON.stringify([d.template, d.memoryGB, d.localBandwidthGBps, d.computeTFlops,
        d.sustainedBandwidthGBps, d.networkBandwidthGBps, d.hostLinkGBps, d.ddr5BandwidthGBps, d.kernelOverheadScale, d.backend]);
    const unique = new Set();
    function compare(group, source) {
        const devices = group.map(i => source[i]);
        const owned = source === inventory;
        const first = devices[0], count = devices.length;
        const key = JSON.stringify(devices.map(signature));
        if (count > maxCards || unique.has(key)) return;
        unique.add(key);
        if (xeRuntimeIssue(config,devices)) return;
        const runtime = getFrameworkProfile(config, devices).key;
        const backend = plannerBackend(first);
        if (devices.some(d => plannerBackend(d) !== backend)) return;
        if ((xe && devices.some(d => !/Arc (?:Pro )?B\d/i.test(d.template || d.name))) ||
            (runtime === 'mlx' && backend !== 'metal') || (runtime === 'tensorrt_llm' && backend !== 'cuda')) return;
        if (count > 1 && devices.some(d => d.type !== 'GPU')) return;
        const requested = config.parallelismStrategy || 'auto';
        const strategy = requested === 'auto' ? findOptimalStrategy(config, devices).strategy : requested;
        if (count === 1 && !['pipeline','auto'].includes(requested)) return;
        const plan = { ...config, parallelismStrategy: strategy };
        const metrics = calculateMetricsForConfig(plan, devices);
        if (!metrics.length || metrics.some(m => !m.decodeTimeBreakdown || (plan.optimizationMode === 'speculative' && !m.speculation?.effective))) return;
        const fits = metrics.every(m => !m.hasOverflow);
        const rate = getSystemDecodeRateForMetrics(plan, metrics, devices, strategy);
        const forecast = calculateCurrentCalibration(plan, metrics, rate, strategy, devices);
        const expectedTokS = forecast.expectedTokS;
        const prefill = getSystemPrefillRateForMetrics(plan, metrics, devices, strategy);
        const ttftSeconds = plan.promptTokens * plan.batchSize / prefill;
        const row = {
            owned, deviceIndices: owned ? group : [], templates: devices.map(d => d.template || d.name),
            count, strategy, runtime, fits, expectedTokS, engineTokS: rate, ttftSeconds,
            memoryGB: devices.reduce((sum, d) => sum + Number(d.memoryGB), 0),
            optimizedTokS: forecast.optimizedTokS, confidence: forecast.confidence,
            peakMemoryPercent: Math.max(...metrics.map(m => m.rawMemoryUtilization ?? m.memoryUtilization)),
            hostLookupGB: getModelWeightLayout(plan, DTYPE_SIZES[plan.quantizationType], devices).hostLookupGB,
            meetsTarget: fits && expectedTokS >= targetTokS && ttftSeconds <= maxTTFTSeconds
        };
        rows.push(row);
        if (!owned || count >= maxCards || config.optimizationMode !== 'speculative') return;
        const tested = new Set();
        for (const [i, spare] of inventory.entries()) {
            if (group.includes(i) || tested.has(signature(spare)) || plannerBackend(spare) !== backend) continue;
            tested.add(signature(spare));
            const cost = estimateSeparateDraft(plan, devices, spare, linkLatencyUs);
            if (cost) draftLayouts.push({ ...cost, targets: group, draft: i, strategy, sharedEngineTokS: rate, sharedFits: fits });
        }
    }
    const groups = new Map(), byBackend = new Map();
    inventory.forEach((d,i) => {
        for (const [map,key] of [[groups,signature(d)], [byBackend,plannerBackend(d)]]) {
            if (!map.has(key)) map.set(key, []);
            map.get(key).push(i);
        }
    });
    for (const indices of groups.values()) {
        for (let n = 1; n <= Math.min(indices.length, maxCards); n++) compare(indices.slice(0,n), inventory);
    }
    for (const indices of byBackend.values()) {
        indices.sort((a,b) => inventory[b].localBandwidthGBps - inventory[a].localBandwidthGBps);
        for (let n = 2; n <= Math.min(indices.length, maxCards); n++) compare(indices.slice(0,n), inventory);
    }
    if (includeCatalog) for (const template of PLANNER_HARDWARE) {
        const device = DEVICE_TEMPLATES[template];
        if (!device) continue;
        for (const n of (template === 'Intel Arc Pro B70' ? [1,2,4,6,8] : [1,2,4,8])) {
            if (n > maxCards || (n > 1 && device.type !== 'GPU')) break;
            const pool = Array.from({length:n}, (_,i) => ({ ...device, template, id:i+1 }));
            compare(pool.map((_,i) => i), pool);
        }
    }
    rows.sort((a,b) => Number(b.meetsTarget) - Number(a.meetsTarget) || Number(b.fits) - Number(a.fits) ||
        (a.meetsTarget ? Number(b.owned) - Number(a.owned) || a.count - b.count || a.memoryGB - b.memoryGB : 0) ||
        b.expectedTokS - a.expectedTokS);
    for (const layout of draftLayouts) {
        const available = [...layout.targets, layout.draft];
        const alternatives = rows.filter(r => r.owned && r.fits && r.deviceIndices.every(i => available.includes(i)));
        layout.bestSharedTokS = alternatives.length ? Math.max(...alternatives.map(r => r.engineTokS)) : null;
    }
    draftLayouts.sort((a,b) => b.engineTokS - a.engineTokS);
    return { rows, draftLayouts, reason: rows.length ? null : 'No compatible layout. Check the runtime, format and drafting method.' };
}

function buildContextSweepPoints(maxContext) {
    const base = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];
    const points = base.filter(value => value <= maxContext);
    if (!points.length || points[points.length - 1] < maxContext) points.push(maxContext);
    return points;
}

// Compare complete plans, keeping the chosen sharding, cache and workload
// fixed. A different checkpoint may move the model across the offload cliff.
function calculateQuantizationSweep(config, devicesArray, labels = null) {
    const strategy = config.parallelismStrategy === 'auto'
        ? findOptimalStrategy(config, devicesArray).strategy : config.parallelismStrategy;
    const defaults = ['BF16', 'Q8_0', 'Q6_K', 'Q5_K_M', 'Q4_K_M', 'IQ4_XS', 'IQ3_S', 'Q2_K'];
    const xe = devicesArray.every(device => device.backend === 'sycl');
    const profiles = (config.quantProfiles || []).filter(profile => xe || !profile.label.startsWith('XeBit'));
    const current = config.quantFormat || config.quantizationType;
    const labFormats = xe ? getLabEvidenceRows().filter(row => row.runtimeKey === 'arcane' &&
        row.presetKey === config.modelPreset && row.deviceCount === devicesArray.length &&
        row.hardwareTemplate === devicesArray[0]?.template && row.mode === 'lossless')
        .map(row => row.quantization) : [];
    const names = labels || [...new Set([current, ...labFormats, ...defaults, ...profiles.map(profile => profile.label)])];
    const project = label => {
        const family = Object.hasOwn(DTYPE_SIZES, label);
        const format = family ? null : getQuantFormat(label, config);
        if (!family && (!format || !isQuantSupportedForModel(format, config))) {
            throw new Error('Unknown or incompatible quantization "' + label + '".');
        }
        const quantizationType = family ? label : format.family;
        const plan = { ...config, parallelismStrategy: strategy, quantizationType, dtype: quantizationType,
            quantFormat: family ? '' : label };
        const metrics = calculateMetricsForConfig(plan, devicesArray);
        const raw = getSystemDecodeRateForMetrics(plan, metrics, devicesArray, strategy);
        const forecast = calculateCurrentCalibration(plan, metrics, raw, strategy, devicesArray);
        const layout = getModelWeightLayout(plan, DTYPE_SIZES[quantizationType], devicesArray);
        return {
            label, family: quantizationType, strategy, deviceWeightsGB: layout.deviceWeightsGB,
            hostLookupGB: layout.hostLookupGB, fits: metrics.every(metric => !metric.hasOverflow),
            synthetic: scoreModelTraffic(plan),
            arcane: xe ? getArcaneComparison(buildEvidenceTarget(plan, devicesArray, metrics)) : null,
            prefillTokS: getSystemPrefillRateForMetrics(plan, metrics, devicesArray, strategy),
            expectedDecodeTokS: forecast.expectedTokS, optimizedDecodeTokS: forecast.optimizedTokS,
            physicalDecodeTokS: forecast.physicalTokS, confidence: forecast.confidence, peers: forecast.peers
        };
    };
    const rows = names.map(project);
    const baseline = rows.find(row => row.label === current) || project(current);
    for (const row of rows) {
        // Extra *exposed* time per emitted token that would erase the
        // forecast improvement. A negative value is time we need to save.
        row.deltaMsPerToken = 1000 / baseline.expectedDecodeTokS - 1000 / row.expectedDecodeTokS;
        row.trafficSpeedup = row.synthetic.tokensPerTB / baseline.synthetic.tokensPerTB;
    }
    return rows;
}


// Decode / prefill / memory fit across input lengths. Each point is
// "a prompt of N tokens followed by the plan's response length", so
// the decode rate is read at N + response/2 and memory is sized for
// N + response.
function calculateContextSweep(modelConfig, devicesArray = defaultDevices(), options = {}) {
    const strategy = resolveSweepStrategy(modelConfig, options);
    const tokenLengths = normalizeTokenLengths(modelConfig);
    const outputTokens = Math.max(1, tokenLengths.outputTokens);
    const modelLimit = Math.max(parseFloat(modelConfig.contextLength) || 0, parseFloat(modelConfig.maxPositionEmbeddings) || 0);
    const maxPrompt = Math.max(
        options.maxContext || 0,
        Math.min(modelLimit || 131072, 1048576) - outputTokens,
        tokenLengths.promptTokens
    );
    const prompts = buildContextSweepPoints(Math.max(512, maxPrompt));
    if (options.calibrate && !prompts.includes(tokenLengths.promptTokens)) {
        prompts.push(tokenLengths.promptTokens);
        prompts.sort((a, b) => a - b);
    }
    const correction = Number.isFinite(options.correctionFactor) && options.correctionFactor > 0 ? options.correctionFactor : 1;
    const points = prompts.map(promptTokens => {
        const contextTokens = promptTokens + outputTokens;
        const config = normalizeModelConfig({
            ...modelConfig,
            parallelismStrategy: strategy,
            promptTokens,
            outputTokens,
            seqLength: promptTokens + outputTokens,
            decodeContextTokens: null
        });
        const metricsArray = calculateMetricsForConfig(config, devicesArray);
        const decodeTokS = getSystemDecodeRateForMetrics(config, metricsArray, devicesArray, strategy);
        const forecast = options.calibrate && calculateCurrentCalibration(config, metricsArray, decodeTokS, strategy, devicesArray);
        const prefillTokS = getSystemPrefillRateForMetrics(config, metricsArray, devicesArray, strategy);
        const worst = metricsArray.reduce((a, b) => (b.memoryUtilization || 0) > (a.memoryUtilization || 0) ? b : a, metricsArray[0]);
        return {
            contextTokens,
            promptTokens,
            decodeTokS,
            expectedDecodeTokS: forecast ? forecast.expectedTokS : decodeTokS * correction,
            ...(forecast ? { optimizedDecodeTokS: forecast.optimizedTokS, physicalDecodeTokS: forecast.physicalTokS,
                peers: forecast.peers, confidence: forecast.confidence, correctionFactor: forecast.correctionFactor } : {}),
            prefillTokS,
            ttftSeconds: prefillTokS > 0 ? promptTokens / prefillTokS : Infinity,
            kvReadGB: worst?.decodeKvCacheGB || 0,
            residentKvGB: metricsArray.reduce((sum, metric) => sum + (metric.residentKvCacheGB || 0), 0),
            memoryUtilization: worst?.memoryUtilization || 0,
            fits: !metricsArray.some(metric => metric.hasOverflow || (metric.memoryUtilization || 0) > 100),
            exceedsModelLimit: modelLimit > 0 && contextTokens > modelLimit,
            isCurrent: promptTokens === tokenLengths.promptTokens
        };
    });
    return {
        strategy,
        outputTokens,
        currentPromptTokens: tokenLengths.promptTokens,
        currentContextTokens: tokenLengths.seqLength,
        modelLimit: modelLimit || null,
        correctionFactor: options.calibrate ? points.find(point => point.isCurrent)?.correctionFactor ?? null : correction,
        points
    };
}


// Aggregate and per-user decode rates as more sequences share each
// weight pass (continuous batching). Stops one step past the first
// concurrency whose KV cache no longer fits.
function calculateConcurrencySweep(modelConfig, devicesArray = defaultDevices(), options = {}) {
    const strategy = resolveSweepStrategy(modelConfig, options);
    const levels = options.levels || [1, 2, 4, 8, 16, 32, 64, 128, 256];
    const correction = Number.isFinite(options.correctionFactor) && options.correctionFactor > 0 ? options.correctionFactor : 1;
    const frameworkProfile = getFrameworkProfile(modelConfig, devicesArray);
    const points = [];
    let overflowed = false;
    for (const concurrency of levels) {
        const config = normalizeModelConfig({ ...modelConfig, parallelismStrategy: strategy, batchSize: concurrency, decodeContextTokens: null });
        const metricsArray = calculateMetricsForConfig(config, devicesArray);
        const perUserTokS = getSystemDecodeRateForMetrics(config, metricsArray, devicesArray, strategy);
        const forecast = options.calibrate && calculateCurrentCalibration(config, metricsArray, perUserTokS, strategy, devicesArray);
        const expectedPerUserTokS = forecast ? forecast.expectedTokS : perUserTokS * correction;
        const prefillTokS = getSystemPrefillRateForMetrics(config, metricsArray, devicesArray, strategy);
        const worst = metricsArray.reduce((a, b) => (b.memoryUtilization || 0) > (a.memoryUtilization || 0) ? b : a, metricsArray[0]);
        const fits = !metricsArray.some(metric => metric.hasOverflow || (metric.memoryUtilization || 0) > 100);
        const binding = worst?.decodeTimeBreakdown?.dominant || 'memory';
        points.push({
            concurrency,
            perUserTokS,
            expectedPerUserTokS,
            aggregateTokS: perUserTokS * concurrency,
            expectedAggregateTokS: expectedPerUserTokS * concurrency,
            ...(forecast ? { optimizedPerUserTokS: forecast.optimizedTokS, physicalPerUserTokS: forecast.physicalTokS,
                peers: forecast.peers, confidence: forecast.confidence, correctionFactor: forecast.correctionFactor } : {}),
            speculationMultiplier: metricsArray[0]?.speculationMultiplier || 1,
            prefillTokS,
            kvGB: metricsArray.reduce((sum, metric) => sum + (metric.residentKvCacheGB || 0), 0),
            memoryUtilization: worst?.memoryUtilization || 0,
            computeBusyPct: worst?.decodeTimeBreakdown?.computeBusyPct || 0,
            binding,
            fits
        });
        if (!fits) {
            if (overflowed) break;
            overflowed = true;
        }
    }
    const fitting = points.filter(point => point.fits);
    const best = fitting.reduce((a, b) => (b.expectedAggregateTokS > (a?.expectedAggregateTokS || 0) ? b : a), fitting[0] || null);
    const speculationLoses = fitting.find(point => Number.isFinite(point.speculationMultiplier) && point.speculationMultiplier < 1);
    return {
        strategy,
        frameworkLabel: frameworkProfile.label,
        frameworkKey: frameworkProfile.key,
        correctionFactor: options.calibrate ? points.find(point => point.concurrency === modelConfig.batchSize)?.correctionFactor ?? null : correction,
        maxFittingConcurrency: fitting.length ? fitting[fitting.length - 1].concurrency : 0,
        bestAggregate: best,
        speculationBreakEven: speculationLoses ? speculationLoses.concurrency : null,
        points
    };
}


function deriveMoEComposition(modelConfig) {
    const config = normalizeModelConfig(modelConfig);
    config.totalParamsB -= Math.max(0, Math.min(config.totalParamsB, Number(config.lookupParamsB) || 0));
    if (!config.isMoE) {
        return {
            denseParamsB: config.totalParamsB,
            expertParamsB: 0,
            activeExpertParamsB: 0
        };
    }

    const expertActivationRatio = Math.min(1, config.activeExperts / Math.max(config.numExperts, 1));
    const denseParamsB = expertActivationRatio < 1
        ? Math.min(config.totalParamsB, Math.max(0, ((config.baseActiveParamsB || config.activeParamsB) - (config.totalParamsB * expertActivationRatio)) / (1 - expertActivationRatio)))
        : 0;
    const expertParamsB = Math.max(0, config.totalParamsB - denseParamsB);
    return {
        denseParamsB,
        expertParamsB,
        activeExpertParamsB: expertParamsB * expertActivationRatio * (config.baseActiveParamsB ? config.numLayers / config.uniqueLayers : 1)
    };
}


function getLayerRange(index, count, layers) {
    const start = Math.floor((index * layers) / count) + 1;
    const end = Math.floor(((index + 1) * layers) / count);
    return { start, end: Math.max(start, end) };
}


function buildExecutionPlan(modelConfig, devicesArray, metricsArray = [], strategyOverride = null) {
    const config = normalizeModelConfig(modelConfig);
    const strategy = strategyOverride || config.parallelismStrategy || 'pipeline';
    const count = Math.max(devicesArray.length, 1);
    const dtypeSize = DTYPE_SIZES[config.quantizationType] || 2;
    const composition = deriveMoEComposition(config);
    const totalWeightsGB = getResidentWeightBytes(config, dtypeSize, devicesArray) / 1e9;
    const activeWeightsGB = getDecodeWeightProfile(config, dtypeSize).aggregateWeightBytes / 1e9;
    const tensorDegree = Math.max(1, Math.floor(Math.sqrt(count)));
    const pipelineDegree = Math.max(1, Math.ceil(count / tensorDegree));

    const storedLayers = config.uniqueLayers || config.numLayers;
    const shards = devicesArray.map((device, index) => {
        const layerRange = getLayerRange(index, count, storedLayers);
        const expertRange = getLayerRange(index, count, config.numExperts);
        const metric = metricsArray[index] || {};
        let assignment;
        let detail;

        if (strategy === 'pipeline') {
            assignment = `Layers ${layerRange.start}-${layerRange.end}`;
            detail = config.isMoE ? `All ${config.numExperts} experts inside those layers` : 'Complete attention and feed-forward blocks';
        } else if (strategy === 'tensor') {
            assignment = `All ${storedLayers} layers - tensor slice ${index + 1}/${count}`;
            detail = config.isMoE ? `Each matrix and expert is sharded ${count} ways` : `Each matrix is sharded ${count} ways`;
        } else if (strategy === 'expert') {
            assignment = `Experts ${expertRange.start}-${expertRange.end}`;
            detail = `All ${storedLayers} routers; about ${(config.activeExperts / count).toFixed(1)} active experts/device/token`;
        } else if (strategy === 'data') {
            assignment = `Full ${storedLayers}-layer replica`;
            detail = 'Independent request stream; no model sharding';
        } else if (strategy === 'hybrid_tp_pp') {
            const ppIndex = Math.floor(index / tensorDegree);
            const tpIndex = index % tensorDegree;
            const ppRange = getLayerRange(ppIndex, pipelineDegree, storedLayers);
            assignment = `Layers ${ppRange.start}-${ppRange.end} - tensor slice ${tpIndex + 1}/${tensorDegree}`;
            detail = `${pipelineDegree} pipeline stages x ${tensorDegree}-way tensor parallel`;
        } else if (strategy === 'hybrid_tp_dp') {
            const group = Math.floor(index / tensorDegree) + 1;
            assignment = `Replica ${group} - tensor slice ${(index % tensorDegree) + 1}/${tensorDegree}`;
            detail = 'Tensor-sharded replicas serve independent batches';
        } else if (strategy === 'sequence' || strategy === 'context') {
            assignment = `All ${storedLayers} layers - ${strategy} slice ${index + 1}/${count}`;
            detail = 'Weights replicated; token positions and KV cache are partitioned';
        } else {
            assignment = `All ${storedLayers} layers`;
            detail = 'Single execution path';
        }

        const parallelScales = getParallelismScales({ ...config, parallelismStrategy: strategy }, devicesArray, index);
        const residentWeightsGB = totalWeightsGB * parallelScales.residentScale;
        const activeModelSizeGB = activeWeightsGB * parallelScales.accessedScale;
        const memoryUtilization = Number.isFinite(metric.memoryUtilization)
            ? metric.memoryUtilization
            : (residentWeightsGB / Math.max(device.memoryGB, 0.1)) * 100;

        return {
            index,
            device,
            assignment,
            detail,
            residentWeightsGB,
            activeModelSizeGB,
            kvCacheGB: metric.decodeKvCacheGB || 0,
            memoryUtilization,
            layerRange,
            expertRange,
            metric
        };
    });

    const communication = count <= 1 ? 'Single device - no inter-device traffic' : {
        pipeline: `${Math.max(0, count - 1)} activation ${count === 2 ? 'boundary' : 'boundaries'} per token`,
        tensor: `${config.numLayers} collective steps per token across ${count} devices`,
        expert: `${config.numLayers} router all-to-all steps; ${config.activeExperts} expert routes per token`,
        data: 'No per-token device traffic; requests are independent',
        sequence: `${config.numLayers} activation collectives across sequence shards`,
        context: `${config.numLayers} attention/KV collectives across context shards`,
        hybrid_tp_pp: `${pipelineDegree} stages with ${tensorDegree}-way collectives inside each stage`,
        hybrid_tp_dp: `Independent replicas with ${tensorDegree}-way collectives inside each replica`
    }[strategy] || 'Single-device execution path';

    const systemDecodeRate = metricsArray.length
        ? calculateSystemRateFromDeviceRates(
            metricsArray.map(metric => metric.decodeTokensPerSecond),
            strategy,
            config.batchSize,
            devicesArray,
            getSystemRateOptions(config)
        )
        : null;

    return {
        config,
        strategy,
        shards,
        composition,
        totalWeightsGB,
        activeWeightsGB,
        communication,
        systemDecodeRate
    };
}


function median(values) {
    const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
    if (!sorted.length) return null;
    const midpoint = Math.floor(sorted.length / 2);
    return sorted.length % 2 ? sorted[midpoint] : (sorted[midpoint - 1] + sorted[midpoint]) / 2;
}


function percentile(values, fraction) {
    const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
    if (!sorted.length) return null;
    const position = Math.max(0, Math.min(sorted.length - 1, (sorted.length - 1) * fraction));
    const lower = Math.floor(position);
    const upper = Math.ceil(position);
    if (lower === upper) return sorted[lower];
    const weight = position - lower;
    return sorted[lower] * (1 - weight) + sorted[upper] * weight;
}


function goldCaseSetup(reference) {
    const preset = MODEL_PRESETS[reference.presetKey];
    const template = DEVICE_TEMPLATES[reference.hardwareTemplate];
    if (!preset || !template || !DTYPE_SIZES[reference.quantKey]) return null;
    // A recorded parameter count far from the preset's means the run
    // is a different model (a 9B fine-tune mapped onto a 7B preset);
    // it cannot be evidence for this preset's physics.
    if (Number.isFinite(reference.paramsB) && reference.paramsB > 0 && preset.totalParamsB > 0 &&
        Math.abs(reference.paramsB - preset.totalParamsB) / preset.totalParamsB > 0.25) return null;

    // A recorded memory size below the template's is a smaller SKU of the
    // same card (GTX 1060 3GB, 8 GB 5060 Ti); the run lived in that pool.
    const recordedMemoryGB = Number(reference.memoryGB) || 0;
    const caseDevices = Array.from({ length: Math.max(1, reference.deviceCount || 1) }, (_, index) => ({
        id: index + 1,
        template: reference.hardwareTemplate,
        name: `${template.name || reference.hardwareTemplate}${reference.deviceCount > 1 ? ` #${index + 1}` : ''}`,
        ...JSON.parse(JSON.stringify(template)),
        ...(recordedMemoryGB > 0 && recordedMemoryGB < template.memoryGB ? { memoryGB: recordedMemoryGB } : {})
    }));
    // Only vLLM/SGLang/TensorRT-LLM aggregate bandwidth via tensor
    // parallelism; llama.cpp, Ollama, and MLX split by layers, so a
    // multi-GPU run decodes at roughly single-GPU pace.
    const tensorCapable = ['vllm', 'sglang', 'tensorrt_llm'].includes(reference.runtimeKey) || ['row', 'tensor'].includes(reference.splitMode);
    const strategy = caseDevices.length > 1 ? (tensorCapable ? 'tensor' : 'pipeline') : 'pipeline';
    const contextLength = Math.max(2, reference.contextLength || 2048);
    // contextLength is the configured window (KV allocation). The
    // depth a decode step actually reads comes from the recorded
    // prompt/output lengths. This holds for llama-bench rows too: in
    // the corpus, tg rates fall as 1/p with the -p size (2x RTX 3060,
    // 8B Q4: 33 -> 16 -> 9 tok/s for p = 32K/64K/128K), which only a
    // decode at the prompt depth reproduces; modeling tg at depth 0
    // doubled the RMS log error of those rows.
    const promptTokens = Number.isFinite(reference.promptTokens) ? reference.promptTokens : null;
    const outputTokens = Number.isFinite(reference.outputTokens) && reference.outputTokens > 0 ? reference.outputTokens : 128;
    // An explicit llama-bench depth (-d N, or the prompt half of -pg N,M)
    // overrides the prompt-length rule.
    const decodeDepth = Number.isFinite(reference.decodeDepthTokens)
        ? Math.max(1, reference.decodeDepthTokens + outputTokens / 2)
        : (promptTokens === null
            ? Math.max(1, contextLength - 1)
            : Math.max(1, promptTokens + outputTokens / 2));
    const kvCacheDtype = getEvidenceKVType(reference);
    const kvCacheCompression = evidenceKVMode(kvCacheDtype);
    // A recorded peak residency below the device pool proves the run
    // fit. Mixed-precision community quants ("UD-IQ4_XS") can be far
    // smaller than the uniform byte estimate, so trust the recorded
    // residency for the fit decision rather than assuming overflow.
    const totalDeviceMemoryGB = caseDevices.reduce((sum, device) => sum + (device.memoryGB || 0), 0);
    const peakVramGb = Number(reference.peakVramGb) || 0;
    const uniformResidentGB = preset.totalParamsB * getStoredBytesPerParam({ ...preset, quantizationType: reference.quantKey, quantFormat: reference.quantization }, DTYPE_SIZES[reference.quantKey]);
    // The proof only holds when the recorded residency is close to the
    // uniform estimate (dynamic "UD" quants run 10-40% under it). A peak far
    // below it means weights were not resident: experts pinned by
    // --n-cpu-moe or moved by llama.cpp's automatic fit, or a dense
    // model spilled to RAM — the overflow physics models those instead.
    const cpuMoeLayers = reference.cpuMoeLayers === 'all' ? 'all' : (Number(reference.cpuMoeLayers) > 0 ? Number(reference.cpuMoeLayers) : null);
    const residentWeightsGB = !cpuMoeLayers && peakVramGb > 0 && peakVramGb <= totalDeviceMemoryGB &&
        uniformResidentGB > totalDeviceMemoryGB * 0.96 && peakVramGb >= uniformResidentGB * 0.6
        ? Math.min(uniformResidentGB, peakVramGb * 0.92)
        : null;
    const modelConfig = normalizeModelConfig({
        ...preset,
        modelPreset: reference.presetKey,
        hfId: preset.hfId || reference.hfId,
        quantizationType: reference.quantKey,
        quantFormat: reference.quantization || '',
        lookupPlacement: reference.lookupPlacement || 'device',
        runtimeFramework: reference.runtimeKey,
        parallelismStrategy: strategy,
        optimizationMode: 'none',
        kvCacheCompression,
        batchSize: 1,
        promptTokens: contextLength - 1,
        outputTokens: 1,
        seqLength: contextLength,
        decodeContextTokens: Math.min(decodeDepth, contextLength),
        ...(cpuMoeLayers ? { cpuMoeLayers } : {}),
        ...(residentWeightsGB ? { residentWeightsGB } : {})
    });
    return {modelConfig, caseDevices, strategy, kvCacheDtype, kvCacheCompression};
}

function calculateGoldCaseProjection(reference) {
    const setup = goldCaseSetup(reference);
    if (!setup) return null;
    const {modelConfig, caseDevices, strategy, kvCacheDtype, kvCacheCompression} = setup;
    const coordinationSeconds = calculateDecodeCoordinationTimeSeconds(modelConfig, caseDevices);
    const genericRates = [];
    const physicalRates = [];
    const latencyBoundRates = [];
    let hasOverflow = false;

    caseDevices.forEach((device, index) => {
        const rate = calculateDecodeTokenRate(device, modelConfig, DTYPE_SIZES[reference.quantKey], caseDevices, index);
        if (rate.hasOverflow) hasOverflow = true;
        const deviceTflops = peakDecodeTflops(device,reference.quantKey);
        const decodeFlops = calculateDecodeFlops(modelConfig) * getParallelismComputeScale(modelConfig, caseDevices, index);
        const computeRoofline = (deviceTflops * 1e12) / Math.max(decodeFlops, 1);
        const physicalPassRate = Math.min(rate.theoreticalMax, computeRoofline);
        genericRates.push(1 / ((1 / Math.max(rate.tokensPerSecond, 0.0001)) + coordinationSeconds));
        physicalRates.push(physicalPassRate);
        const share = strategy==='pipeline' ? getParallelismScales(modelConfig,caseDevices,index).accessedScale : 1;
        latencyBoundRates.push(1 / (1 / physicalPassRate + coordinationSeconds * share +
            calculateMinimalRuntimeOverheadSeconds(modelConfig,share)));
    });

    const genericTokS = calculateSystemRateFromDeviceRates(genericRates, strategy, 1, caseDevices);
    const physicalTokS = calculateIdealSystemRateFromDeviceRates(physicalRates, strategy, 1);
    const latencyBoundTokS = calculateIdealSystemRateFromDeviceRates(latencyBoundRates, strategy, 1);
    if (!Number.isFinite(genericTokS) || !Number.isFinite(physicalTokS) || !Number.isFinite(latencyBoundTokS) ||
        genericTokS <= 0 || physicalTokS <= 0 || latencyBoundTokS <= 0) return null;

    return {
        ...reference,
        strategy,
        kvCacheDtype,
        kvCacheCompression,
        decodeContextTokens: modelConfig.decodeContextTokens,
        hasOverflow,
        genericTokS,
        physicalTokS,
        latencyBoundTokS,
        // Backward-compatible alias for callers that have not yet
        // distinguished an attainable target from a raw roofline.
        idealTokS: physicalTokS,
        observedToGeneric: reference.observedTokS / genericTokS,
        observedToLatencyBound: reference.observedTokS / latencyBoundTokS,
        observedToPhysical: reference.observedTokS / physicalTokS,
        observedToIdeal: reference.observedTokS / physicalTokS
    };
}


// Similarity for peer selection. Hardware and runtime dominate because
// decode speed is a property of the machine; the exact repo id only
// breaks ties between variants of the same preset (it must never let
// a different GPU's run outrank a same-GPU run).
function getGoldSimilarity(target, peer) {
    let score = 0;
    if (target.hfId && target.hfId === peer.hfId) score += 2;
    if (target.presetKey && target.presetKey === peer.presetKey) score += 5;
    if (target.hardwareTemplate && target.hardwareTemplate === peer.hardwareTemplate) score += 6;
    if (target.runtimeKey && target.runtimeKey === peer.runtimeKey) score += 3;
    if (target.quantKey && target.quantKey === peer.quantKey) score += 2;
    if (target.quantization && target.quantization === peer.quantization) score += 2;
    if (target.engineVersion && target.engineVersion === peer.engineVersion) score += 2;
    if ((target.deviceCount || 1) === (peer.deviceCount || 1)) score += 1;
    const targetDepth = Number.isFinite(target.decodeContextTokens) ? target.decodeContextTokens : target.contextLength;
    const peerDepth = Number.isFinite(peer.decodeContextTokens) ? peer.decodeContextTokens : peer.contextLength;
    if (targetDepth && peerDepth) {
        const contextRatio = Math.max(targetDepth, peerDepth, 64) / Math.max(64, Math.min(targetDepth, peerDepth));
        if (contextRatio <= 1.25) score += 2;
        else if (contextRatio <= 2.5) score += 1;
    }
    const targetPreset = MODEL_PRESETS[target.presetKey] || {};
    const peerPreset = MODEL_PRESETS[peer.presetKey] || {};
    if (Boolean(targetPreset.isMoE) === Boolean(peerPreset.isMoE)) score += 1;
    return score;
}


function getPeerCorrection(target, rows, excludeId = null) {
    // A correction describes a particular execution stack. A slow multi-card
    // collective or an unrelated GPU must not discount a single-card forecast.
    const derived = target.derivedBlueprint || MODEL_PRESETS[target.presetKey]?.revision;
    const sameModel = row => Boolean(target.presetKey && target.presetKey===row.presetKey);
    // vLLM receipts call the Intel backend XPU. Arc templates use SYCL.
    const backend = key => key==='xpu' && target.runtimeKey==='vllm' ? 'sycl' : key;
    const sameStack = row => target.hardwareTemplate && target.hardwareTemplate===row.hardwareTemplate &&
        row.runtimeKey===target.runtimeKey && (target.deviceCount||1)===(row.deviceCount||1) &&
        (target.batchSize||1)===(row.batchSize||1) &&
        (!target.backend || !row.backend || backend(row.backend)===backend(target.backend)) &&
        (!(target.deviceCount>1) || !target.strategy || row.strategy===target.strategy) &&
        Boolean(row.hasOverflow)===Boolean(target.hasOverflow);
    const validRows = target.scenario || target.customSetup || target.speculation ? [] : rows.filter(row =>
        row.id!==excludeId && sameStack(row) && !row.decodeMeasurementIssue && !row.speculation &&
        row.qualityStatus!=='unresolved' && row.stack!=='tuned' &&
        Number.isFinite(row.observedToGeneric) && row.observedToGeneric>=0.02 && row.observedToGeneric<=30 &&
        (!Number.isFinite(row.observedToPhysical) || row.observedToPhysical<=1.05));
    const precisionRows = validRows.filter(row => row.quantKey===target.quantKey &&
        row.kvCacheCompression!=null && row.kvCacheCompression===target.kvCacheCompression &&
        (!target.quantization || String(row.quantization).toLowerCase()===target.quantization.toLowerCase()));
    const exact = precisionRows.filter(sameModel);
    // A different model is useful only with comparable routing, precision
    // and corroboration from multiple models on this hardware.
    const siblings = precisionRows.filter(row => !derived && MODEL_PRESETS[target.presetKey] &&
        MODEL_PRESETS[row.presetKey] && Boolean(MODEL_PRESETS[row.presetKey].isMoE)===Boolean(MODEL_PRESETS[target.presetKey].isMoE));
    const direct = exact.length ? exact : new Set(siblings.map(r=>r.presetKey)).size>=2 ? siblings : [];
    const fallback = derived ? [] : validRows.filter(sameModel);
    const candidates = (direct.length ? direct : fallback)
        .map(row => ({ row, score: getGoldSimilarity(target, row) }))
        .sort((a, b) => b.score - a.score || b.row.reproducibility - a.row.reproducibility);
    const bestScore = candidates[0]?.score || 0;
    // Take the closest evidence per model. A dozen repeats of one
    // configuration should not crowd out an independent model.
    const chosen = [];
    const groups = new Map();
    for (const candidate of candidates) {
        const key = candidate.row.presetKey;
        if (!groups.has(key)) groups.set(key, []);
        const group = groups.get(key);
        if (group.length >= 12 || (group.length && candidate.score < group[0].score - 1)) continue;
        group.push(candidate);
        chosen.push(candidate);
    }
    // Each model contributes one median ratio. A precision mismatch can
    // only lower the expected speed on the same model.
    const correction = median([...groups.values()].map(group => median(group.map(c => c.row.observedToGeneric))));
    const scope = !chosen.length ? 'none' : exact.length ? 'model' : direct.length ? 'hardware' : 'other-precision';
    // Across models, split the difference between the engine and the
    // measured ratio in log space. A 4x speedup or slowdown becomes 2x.
    const ratio = scope === 'hardware' ? Math.sqrt(correction) : correction;
    const factor = Math.max(0.05, Math.min(direct.length ? 8 : 1, ratio || 1));
    return {
        factor, scope, models:groups.size,
        upperFactor:Math.max(factor, Math.min(direct.length ? 8 : 1,
            percentile(chosen.map(({row})=>row.observedToGeneric),0.90) || factor)),
        // Historical context for older plan exports only. Never scale a
        // roofline or an optimization target by this observed fraction.
        optimizedEfficiency:direct.length ? percentile(chosen.map(({row})=>row.observedToLatencyBound),0.90) : null,
        peers: chosen.length,
        precisionPeers: direct.length ? chosen.length : 0,
        envelopePeers: direct.length ? chosen.length : 0,
        verifiedPeers: chosen.filter(candidate => candidate.row.verifiedRun === true).length,
        bestScore
    };
}


function expectedDecodeRate(engineTokS, targetTokS, factor) {
    return Math.min(targetTokS,engineTokS * factor);
}

function getGoldValidationRows() {
    if (goldValidationCache) return goldValidationCache;
    const projected = (ENGINE_EVIDENCE.goldCases || []).map(calculateGoldCaseProjection).filter(Boolean);
    goldValidationCache = projected.map(row => {
        const calibration = getPeerCorrection(row, projected, row.id);
        const optimizedTokS = row.latencyBoundTokS;
        const calibratedTokS = expectedDecodeRate(row.genericTokS, optimizedTokS, calibration.factor);
        const absoluteErrorPct = Math.abs(calibratedTokS - row.observedTokS) / row.observedTokS * 100;
        return {
            ...row,
            idealTokS: optimizedTokS,
            optimizedTokS,
            calibratedTokS,
            absoluteErrorPct,
            calibrationPeers: calibration.peers,
            calibrationScope: calibration.scope,
            calibrationModels: calibration.models,
            calibrationFactor: calibration.factor,
            upperCalibrationFactor: calibration.upperFactor,
            optimizedEfficiency: calibration.optimizedEfficiency
        };
    });
    return goldValidationCache;
}


// ---- Lab evidence (neural.download) ------------------------------------
const LAB_EVIDENCE_ORIGIN = 'neural.download';
const TENSOR_CAPABLE_RUNTIMES = ['vllm', 'sglang', 'tensorrt_llm'];

// One measured lab point in the shape the gold helpers understand. Depth
// sweeps and speculation ladders expand into one row per point so a plan
// at 32K depth finds the 32K measurement, not the 128-token one.
function normalizeLabEvidenceRow(row, overrides = {}) {
    const preset = MODEL_PRESETS[row.presetKey];
    const template = DEVICE_TEMPLATES[row.hardwareTemplate];
    if (!preset || !template) return null;
    const format = getQuantFormat(row.quantization, preset);
    const quantKey = format ? format.family : String(row.quantization || 'q4').toLowerCase();
    const promptTokens = Number.isFinite(overrides.promptTokens) ? overrides.promptTokens : (Number.isFinite(row.promptTokens) ? row.promptTokens : 128);
    const outputTokens = Number.isFinite(row.outputTokens) && row.outputTokens > 0 ? row.outputTokens : 128;
    const speculation = overrides.speculation !== undefined ? overrides.speculation : (row.speculation || null);
    const observedTokS = Number.isFinite(overrides.observedTokS) ? overrides.observedTokS : row.observedTokS;
    if (!Number.isFinite(observedTokS) || observedTokS <= 0) return null;
    const batchSize = Math.max(1, Number(overrides.batchSize) || 1);
    const deviceCount = Math.max(1, Number(row.deviceCount) || 1);
    const runtime = FRAMEWORK_PROFILES[row.runtimeKey];
    const strategy = row.strategy || (deviceCount > 1 ? (TENSOR_CAPABLE_RUNTIMES.includes(row.runtimeKey) ? 'tensor' : 'pipeline') : 'pipeline');
    return {
        id: overrides.id || row.id,
        origin: LAB_EVIDENCE_ORIGIN,
        isLab: true,
        suite: row.suite || null,
        stack: row.stack || 'stock',
        qualityStatus: overrides.qualityStatus || row.qualityStatus || 'unchecked',
        qualityNote: row.qualityNote || '',
        baselineTokS: row.baselineTokS || null,
        lookupPlacement: row.lookupPlacement || 'device',
        source: row.url || '',
        url: row.url || '',
        note: row.note || '',
        model: preset.label || row.presetKey,
        hfId: preset.hfId || '',
        presetKey: row.presetKey,
        hardware: template.name || row.hardwareTemplate,
        hardwareTemplate: row.hardwareTemplate,
        deviceCount,
        runtimeKey: row.runtimeKey,
        engine: runtime ? runtime.label : (row.runtimeLabel || row.runtimeKey),
        engineVersion: row.engineVersion || '',
        mode: row.mode || null,
        samples: row.samples || null,
        quantization: row.quantization || quantKey,
        quantKey,
        kvCacheDtype: getEvidenceKVType(row),
        kvCacheCompression: evidenceKVMode(getEvidenceKVType(row)),
        strategy,
        speculation,
        promptTokens,
        outputTokens,
        contextLength: promptTokens + outputTokens,
        decodeContextTokens: promptTokens + outputTokens / 2,
        // Per-request decode rate (one sequence's tokens per second); the
        // aggregate across a batched run is kept separately.
        observedTokS,
        batchSize,
        // A flagged research row may exceed the engine's optimized target;
        // it is shown, never used as a stock reference or a calibration anchor.
        exceedsOptimizedTarget: Boolean(row.exceedsOptimizedTarget),
        aggregateTokS: Number.isFinite(overrides.aggregateTokS) ? overrides.aggregateTokS : observedTokS * batchSize,
        prefillTokS: Number.isFinite(overrides.prefillTokS) ? overrides.prefillTokS : (Number.isFinite(row.prefillTokS) ? row.prefillTokS : null),
        reproducibility: 1
    };
}

function getLabEvidenceRows() {
    if (labEvidenceCache) return labEvidenceCache;
    const rows = [];
    for (const row of ENGINE_EVIDENCE.labCases || []) {
        if (!row || typeof row !== 'object' || !row.id) continue;
        const base = normalizeLabEvidenceRow(row);
        if (base) rows.push(base);
        // One mean per quality mode. A configured context limit is not the
        // prompt length. Retain the individual prompts and actual EOS lengths.
        for (const run of Array.isArray(row.modeSweep) ? row.modeSweep : []) {
            const samples = run.samples;
            if (!Array.isArray(samples) || !samples.length || !samples.every(sample =>
                ['promptTokens', 'outputTokens', 'prefillTokS', 'decodeTokS'].every(key =>
                    Number.isFinite(sample?.[key]) && sample[key] > 0))) continue;
            const mean = key => samples.reduce((sum, sample) => sum + sample[key], 0) / samples.length;
            const point = normalizeLabEvidenceRow({
                ...row, id: row.id + '@' + run.mode, samples, mode: run.mode,
                kvCacheDtype: run.kvCacheDtype, promptTokens: Math.round(mean('promptTokens')),
                outputTokens: Math.round(mean('outputTokens')), prefillTokS: mean('prefillTokS'),
                observedTokS: mean('decodeTokS')
            });
            if (point) rows.push(point);
        }
        for (const point of Array.isArray(row.depthSweep) ? row.depthSweep : []) {
            const swept = normalizeLabEvidenceRow(row, {
                id: `${row.id}@${point.promptTokens}`,
                promptTokens: point.promptTokens,
                observedTokS: point.decodeTokS,
                prefillTokS: point.prefillTokS
            });
            if (swept) rows.push(swept);
        }
        for (const rung of Array.isArray(row.speculationLadder) ? row.speculationLadder : []) {
            const stepped = normalizeLabEvidenceRow(row, {
                id: `${row.id}@${rung.method}${rung.tokens}`,
                speculation: { method: rung.method, tokens: rung.tokens },
                observedTokS: rung.observedTokS
            });
            if (stepped) rows.push(stepped);
        }
        // Concurrency sweeps: { users, perUserTokS, aggregateTokS } per level
        // (llama-batched-bench -npl / vllm bench serve --max-concurrency).
        for (const level of Array.isArray(row.concurrencySweep) ? row.concurrencySweep : []) {
            const users = Math.max(1, Number(level.users) || 1);
            const perUser = Number.isFinite(level.perUserTokS) ? level.perUserTokS : (Number.isFinite(level.aggregateTokS) ? level.aggregateTokS / users : NaN);
            const batched = normalizeLabEvidenceRow(row, {
                id: `${row.id}@u${users}`,
                batchSize: users,
                qualityStatus: level.qualityStatus,
                observedTokS: perUser,
                aggregateTokS: Number.isFinite(level.aggregateTokS) ? level.aggregateTokS : perUser * users
            });
            if (batched) rows.push(batched);
        }
    }
    labEvidenceCache = rows;
    return rows;
}

// Published suite summaries lack per-prompt lengths. Compare draft depths
// on the same hardware without inventing a length or calibrating stock rates.
function getMeasuredDraftSweep(target) {
    if (target.customSetup || target.hasOverflow || target.batchSize !== 1 ||
        target.kvCacheCompression !== 'none' || !target.quantization ||
        (target.speculation && target.speculation.method !== 'dspark')) return [];
    const row = ENGINE_EVIDENCE.labCases.find(r => Array.isArray(r?.draftSweep) &&
        r.presetKey === target.presetKey && r.hardwareTemplate === target.hardwareTemplate &&
        r.deviceCount === target.deviceCount && r.lookupPlacement === target.lookupPlacement &&
        r.quantization === getQuantFormat(target.quantization, MODEL_PRESETS[target.presetKey])?.label);
    return row ? row.draftSweep.map(point => ({ ...point })) : [];
}

// A separate comparison for tuned builds. Match the exact checkpoint and
// draft. Never pass these measurements into the community correction.
function matchesArcaneRun(target, row) {
    if (row.runtimeKey !== 'arcane' || row.qualityStatus === 'unresolved' || !row.mode ||
        !target.quantization || !target.speculation || target.hasOverflow || target.customSetup ||
        target.presetKey !== row.presetKey || target.hardwareTemplate !== row.hardwareTemplate ||
        target.deviceCount !== row.deviceCount || !sameBatch(target, row) ||
        target.speculation.method !== row.speculation?.method || target.speculation.tokens !== row.speculation.tokens ||
        target.lookupPlacement !== row.lookupPlacement) return false;
    return getQuantFormat(target.quantization, MODEL_PRESETS[target.presetKey])?.label === row.quantization;
}

function getArcaneComparison(target) {
    const rows = getLabEvidenceRows().filter(row => matchesArcaneRun(target, row));
    if (!rows.length) return null;
    const modes = [];
    for (const mode of ['lossless', 'balanced', 'speed']) {
        const runs = rows.filter(row => row.mode === mode);
        if (!runs.length) continue;
        const short = runs.find(row => row.samples);
        const curve = runs.filter(row => !row.samples).sort((a, b) => a.promptTokens - b.promptTokens);
        // Interpolate time per token within the same cold-code sweep only.
        // Short mixed prompts are a different workload on a different build.
        const lo = curve.filter(row => row.promptTokens <= target.promptTokens).pop();
        const hi = curve.find(row => row.promptTokens >= target.promptTokens);
        let atPrompt = null;
        if (lo && hi && lo.engineVersion === hi.engineVersion && lo.outputTokens === hi.outputTokens &&
            lo.kvCacheDtype === hi.kvCacheDtype && lo.prefillTokS > 0 && hi.prefillTokS > 0) {
            const fraction = hi === lo ? 0 : (target.promptTokens - lo.promptTokens) / (hi.promptTokens - lo.promptTokens);
            const rate = field => 1 / ((1 - fraction) / lo[field] + fraction / hi[field]);
            atPrompt = {
                source: hi === lo ? 'measured' : 'interpolated', promptTokens: target.promptTokens,
                outputTokens: lo.outputTokens, prefillTokS: rate('prefillTokS'), decodeTokS: rate('observedTokS'),
                lowerPrompt: lo.promptTokens, upperPrompt: hi.promptTokens, version: lo.engineVersion, url: lo.url
            };
        }
        if (!short && !atPrompt) continue;
        modes.push({
            mode, lossy: mode !== 'lossless', kvCacheDtype: runs[0].kvCacheDtype,
            short: short ? {
                prefillTokS: short.prefillTokS, decodeTokS: short.observedTokS,
                samples: short.samples.map(sample => ({ ...sample })), version: short.engineVersion, url: short.url
            } : null,
            atPrompt
        });
    }
    return modes.length ? { quantization: rows[0].quantization, deviceCount: target.deviceCount,
        strategy: rows[0].strategy, speculation: { ...target.speculation }, modes } : null;
}

// Rows that can stand in as the plan's "nearest measured" run: community
// gold runs plus the lab's stock / baseline rows without speculation. A
// tuned stack is not a stock reference.
function isUsableGoldReference(row) {
    return !row.decodeMeasurementIssue && !row.speculation && row.qualityStatus !== 'unresolved' && row.observedToPhysical <= 1.05;
}

function getMeasuredReferenceRows() {
    return getGoldValidationRows().filter(isUsableGoldReference)
        .concat(getLabEvidenceRows().filter(row => row.stack !== 'tuned' && row.qualityStatus !== 'unresolved'));
}

function describeSameSetup(target, row) {
    if (target.scenario) return false;
    const sameFormat = !target.quantization ||
        target.quantization.toLowerCase() === String(row.quantization || '').toLowerCase();
    return row.runtimeKey === target.runtimeKey && row.quantKey === target.quantKey && sameFormat &&
        row.kvCacheCompression != null && row.kvCacheCompression === target.kvCacheCompression &&
        (row.speculation?.method || null) === (target.speculation?.method || null) &&
        (row.speculation?.tokens || 0) === (target.speculation?.tokens || 0) &&
        (row.deviceCount || 1) === (target.deviceCount || 1) && sameBatch(target, row);
}

// A reference run must serve the same number of concurrent requests as
// the plan: per-request decode at 16 users says nothing about one user.
function sameBatch(target, row) {
    return (row.batchSize || 1) === (target.batchSize || 1);
}

function depthDistance(target, row) {
    const targetDepth = Math.max(64, Number.isFinite(target.decodeContextTokens) ? target.decodeContextTokens : (target.contextLength || 64));
    const rowDepth = Math.max(64, Number.isFinite(row.decodeContextTokens) ? row.decodeContextTokens : (row.contextLength || 64));
    return Math.abs(Math.log(targetDepth / rowDepth));
}

// Closest measured run for the ladder: same preset and hardware template
// are required; runtime, quantization, device count, and decode depth
// refine the choice. Community runs and lab stock rows compete equally.
function findNearestMeasuredRun(target) {
    if (!target?.presetKey || !target.hardwareTemplate) return null;
    const candidates = getMeasuredReferenceRows()
        .filter(row => row.presetKey === target.presetKey && row.hardwareTemplate === target.hardwareTemplate && sameBatch(target, row) &&
            (!row.speculation || describeSameSetup(target, row)))
        .map(row => ({ row, score: getGoldSimilarity(target, row) }))
        .sort((a, b) => Number(describeSameSetup(target, b.row)) - Number(describeSameSetup(target, a.row)) || b.score - a.score ||
            depthDistance(target, a.row) - depthDistance(target, b.row) ||
            (b.row.reproducibility || 0) - (a.row.reproducibility || 0));
    const best = candidates[0];
    if (!best) return null;
    return { ...best.row, sameSetup: describeSameSetup(target, best.row), similarity: best.score };
}

// The tuned lab result closest to this plan on the same machine (same
// hardware template and device count — a different card count is a
// different roofline); runtime, quantization, and depth refine the
// choice and ties go to the faster run. Labeled as tuned, never used as
// a stock reference.
function findLabTunedRun(target) {
    if (!target?.presetKey || !target.hardwareTemplate) return null;
    const candidates = getLabEvidenceRows()
        .filter(row => row.stack === 'tuned' && row.qualityStatus !== 'unresolved' && row.presetKey === target.presetKey &&
            (row.suite !== 'uniform' || (!target.customSetup && !target.hasOverflow &&
                target.runtimeKey === row.runtimeKey && target.quantKey === row.quantKey &&
                (!target.quantization || target.quantization.toLowerCase() === row.quantization.toLowerCase()) &&
                target.speculation?.method === row.speculation?.method && target.speculation?.tokens === row.speculation?.tokens)) &&
            (row.runtimeKey !== 'arcane' || (row.mode === 'lossless' && row.kvCacheCompression === target.kvCacheCompression && matchesArcaneRun(target, row))) &&
            row.hardwareTemplate === target.hardwareTemplate && (row.deviceCount || 1) === (target.deviceCount || 1) && sameBatch(target, row))
        .map(row => ({ row, score: getGoldSimilarity(target, row) }))
        .sort((a, b) => Number(describeSameSetup(target, b.row)) - Number(describeSameSetup(target, a.row)) || b.score - a.score ||
            depthDistance(target, a.row) - depthDistance(target, b.row) ||
            b.row.observedTokS - a.row.observedTokS);
    const best = candidates[0];
    if (!best) return null;
    return { ...best.row, sameSetup: describeSameSetup(target, best.row), similarity: best.score };
}

function buildEvidenceTarget(modelConfig, devicesArray, metrics = null) {
    const runtime = getFrameworkProfile(modelConfig, devicesArray).key;
    const spec = getSpeculationPlan(modelConfig, runtime, devicesArray);
    const preset = MODEL_PRESETS[modelConfig.modelPreset];
    const scenario = Boolean(modelConfig.pleFormat || modelConfig.baseActiveParamsB || hostStaging(modelConfig, devicesArray));
    const customSetup = scenario || hasCustomModelSetup(modelConfig, preset, spec) ||
        devicesArray.some(device => device.isEdited || device.sustainedBandwidthGBps > 0 ||
            device.localBandwidthGBps !== DEVICE_TEMPLATES[device.template]?.localBandwidthGBps ||
            device.memoryGB !== DEVICE_TEMPLATES[device.template]?.memoryGB ||
            device.networkBandwidthGBps !== DEVICE_TEMPLATES[device.template]?.networkBandwidthGBps ||
            Object.keys(DEVICE_TEMPLATES[device.template]?.computeTFlops || {}).some(key =>
                device.computeTFlops?.[key] !== DEVICE_TEMPLATES[device.template].computeTFlops[key]));
    return {
        scenario, customSetup, promptTokens: modelConfig.promptTokens,
        strategy:modelConfig.parallelismStrategy,
        backend:devicesArray[0]?.backend || null,
        derivedBlueprint: Boolean(modelConfig.revision || (!preset && modelConfig.modelType && modelConfig.hfId)),
        lookupPlacement: preset?.lookupParamsB ? modelConfig.lookupPlacement || 'device' : 'device',
        hfId: modelConfig.hfId,
        presetKey: modelConfig.modelPreset,
        hardwareTemplate: devicesArray.every(device => device.template === devicesArray[0]?.template) ? devicesArray[0]?.template || '' : '',
        runtimeKey: runtime,
        quantKey: modelConfig.quantizationType,
        quantization: modelConfig.quantFormat || '',
        kvCacheCompression: modelConfig.kvCacheCompression || 'none',
        speculation: spec?.supported && !spec.missingModelSupport ? { method: spec.method, tokens: spec.draftTokens } : null,
        deviceCount: devicesArray.length,
        contextLength: modelConfig.seqLength,
        decodeContextTokens: getDecodeContextTokens(modelConfig),
        hasOverflow: Array.isArray(metrics) ? metrics.some(metric => metric.hasOverflow) : false,
        batchSize: modelConfig.batchSize || 1
    };
}

// The engine's view of one lab row in the row's own setup (speculation
// included when the row used it): stock projection, optimized target, and
// physical roofline. Stock rows show how the engine tracks the lab's
// hardware; tuned rows show how much of the optimized target a tuned
// stack actually reached.
function calculateLabCaseProjection(row) {
    const preset = MODEL_PRESETS[row.presetKey];
    const template = DEVICE_TEMPLATES[row.hardwareTemplate];
    if (!preset || !template || !DTYPE_SIZES[row.quantKey]) return null;
    // A measured custom engine has no stock profile to compare against.
    if (!FRAMEWORK_PROFILES[row.runtimeKey]) return { ...row, expectedTokS: null, optimizedTokS: null };
    const devices = Array.from({ length: row.deviceCount }, (_, index) => ({
        id: index + 1,
        template: row.hardwareTemplate,
        name: `${template.name || row.hardwareTemplate}${row.deviceCount > 1 ? ` #${index + 1}` : ''}`,
        ...JSON.parse(JSON.stringify(template))
    }));
    const strategy = row.strategy;
    const spec = row.speculation;
    const modelConfig = normalizeModelConfig({
        ...preset,
        modelPreset: row.presetKey,
        quantizationType: row.quantKey,
        lookupPlacement: row.lookupPlacement || 'device',
        quantFormat: getQuantFormat(row.quantization) ? row.quantization : '',
        runtimeFramework: row.runtimeKey,
        parallelismStrategy: strategy,
        optimizationMode: spec ? 'speculative' : 'none',
        specMethod: spec ? spec.method : 'mtp',
        specTokens: spec ? spec.tokens : null,
        specAcceptance: spec && Number.isFinite(spec.acceptance) ? spec.acceptance : null,
        specDraftRatio: spec && Number.isFinite(spec.draftRatio) ? spec.draftRatio : null,
        kvCacheCompression: row.kvCacheCompression || 'none',
        batchSize: row.batchSize || 1,
        promptTokens: row.promptTokens,
        outputTokens: row.outputTokens,
        seqLength: row.promptTokens + row.outputTokens
    });
    const metrics = calculateMetricsForConfig(modelConfig, devices);
    const genericTokS = calculateSystemRateFromDeviceRates(metrics.map(metric => metric.decodeTokensPerSecond), strategy, row.batchSize || 1, devices, getSystemRateOptions(modelConfig));
    const prefillProjectedTokS = getSystemPrefillRateForMetrics(modelConfig, metrics, devices, strategy);
    const calibration = calculateCurrentCalibration(modelConfig, metrics, genericTokS, strategy, devices);
    if (!calibration || !Number.isFinite(genericTokS) || genericTokS <= 0) return null;
    return {
        ...row,
        genericTokS,
        prefillProjectedTokS,
        expectedTokS: calibration.expectedTokS,
        optimizedTokS: calibration.optimizedTokS,
        physicalTokS: calibration.physicalTokS,
        latencyBoundTokS: calibration.latencyBoundTokS,
        calibrationPeers: calibration.peers,
        confidence: calibration.confidence,
        observedToGeneric: row.observedTokS / genericTokS,
        observedToExpected: row.observedTokS / calibration.expectedTokS,
        observedToOptimized: row.observedTokS / calibration.optimizedTokS,
        observedToPhysical: row.observedTokS / calibration.physicalTokS,
        hasOverflow: metrics.some(metric => metric.hasOverflow)
    };
}

function getLabValidationRows() {
    if (labValidationCache) return labValidationCache;
    labValidationCache = getLabEvidenceRows().map(calculateLabCaseProjection).filter(Boolean);
    return labValidationCache;
}


function calculateCurrentCalibration(modelConfig, metrics, genericSystemRate, strategy, devicesArray = null, comparePlain = true) {
    const devices = devicesArray || defaultDevices();
    if (!metrics?.length || !Number.isFinite(genericSystemRate)) return null;
    const bounds = calculateProjectionBounds(modelConfig, metrics, strategy, devices);
    const target = buildEvidenceTarget(modelConfig, devices, metrics);
    target.strategy = strategy;
    const validationRows = getGoldValidationRows();
    const peerCalibration = getPeerCorrection(target, validationRows);
    const hasComparablePeers = !XE_PROFILES[modelConfig.runtimeFramework] && peerCalibration.bestScore >= 6 && peerCalibration.peers > 0;
    const hasExplicitExecutionProfile = Number(modelConfig.decodeBytesPerPassGB) > 0 &&
        Number.isFinite(modelConfig.decodeOverheadMs) && modelConfig.decodeOverheadMs >= 0 &&
        devices.every(device => Number(device.sustainedBandwidthGBps) > 0);
    const correctionFactor = hasExplicitExecutionProfile
        ? 1
        : (hasComparablePeers ? peerCalibration.factor : 1);
    const optimizedTokS = bounds.optimizedTokS;
    const expectedTokS = expectedDecodeRate(genericSystemRate,optimizedTokS,correctionFactor);
    const confidence = hasExplicitExecutionProfile
        ? 'input-derived'
        : (hasComparablePeers && peerCalibration.scope==='model' && peerCalibration.bestScore >= 10 && peerCalibration.precisionPeers >= 3 && peerCalibration.verifiedPeers > 0
            ? 'strong'
            : (hasComparablePeers ? 'directional' : 'uncalibrated'));
    // Removing the drafter can bring a spilled target back into VRAM. Compare
    // complete system rates at the same batch, placement and workload.
    let withoutSpeculation = null;
    if (comparePlain && metrics.some(metric => metric.speculation?.effective)) {
        const plainConfig = { ...modelConfig, parallelismStrategy: strategy, optimizationMode: 'none' };
        const plainMetrics = calculateMetricsForConfig(plainConfig, devices);
        const plainRate = getSystemDecodeRateForMetrics(plainConfig, plainMetrics, devices, strategy);
        const plain = calculateCurrentCalibration(plainConfig, plainMetrics, plainRate, strategy, devices);
        withoutSpeculation = { genericTokS: plainRate, expectedTokS: plain.expectedTokS };
    }
    return {
        withoutSpeculation,
        // Historical name for the optimization target. GPU value rankings
        // use physicalTokS for the zero-overhead hardware ideal.
        idealTokS: optimizedTokS,
        optimizedTokS,
        physicalTokS: bounds.physicalTokS,
        latencyBoundTokS: bounds.latencyBoundTokS,
        genericTokS: genericSystemRate,
        expectedTokS,
        realityFactor: optimizedTokS > 0 ? expectedTokS / optimizedTokS : 0,
        correctionFactor,
        calibrationScope:hasComparablePeers ? peerCalibration.scope : 'none',
        calibrationModels:hasComparablePeers ? peerCalibration.models : 0,
        upperCorrectionFactor: peerCalibration.upperFactor,
        optimizedEfficiency: peerCalibration.optimizedEfficiency,
        peers: hasComparablePeers ? peerCalibration.peers : 0,
        envelopePeers: hasComparablePeers ? peerCalibration.envelopePeers : 0,
        verifiedPeers: hasComparablePeers ? peerCalibration.verifiedPeers : 0,
        confidence,
        hasExplicitExecutionProfile,
        profileProvenance: hasExplicitExecutionProfile ? 'user-supplied-unverified' : 'estimated'
    };
}


// Older releases whose successor exists as a preset. The landing page
// prefers current models and the picker offers the upgrade.
const PRESET_SUPERSEDED_BY = {
    'deepseek_v4_flash': 'deepseek_v4.1_flash',
    'qwen3.5_27b': 'qwen3.8_27b',
    'qwen3.6_27b': 'qwen3.8_27b',
    'qwen3.5_9b': 'ornith_1.5_9b',
    'qwen3.5_35b_a3b': 'qwen3.6_35b_a3b',
    'ornith_1_9b': 'ornith_1.5_9b',
    'ornith_1_35b_a3b': 'ornith_1.5_35b_a3b',
    'gemma3_27b': 'gemma4_31b',
    'gemma3_12b': 'gemma4_12b',
    'gemma3_4b': 'gemma4_e4b',
    'gemma3_1b': 'gemma4_e2b',
    'gemma2_27b': 'gemma4_31b',
    'gemma2_9b': 'gemma4_12b',
    'gemma2_2b': 'gemma4_e2b',
    'gemma_7b': 'gemma4_12b',
    'gemma_2b': 'gemma4_e2b',
    'deepseek_v3_671b': 'deepseek_v4_pro',
    'deepseek_v3.2': 'deepseek_v4_pro',
    'deepseek_r1': 'deepseek_v4_pro',
    'kimi_k2': 'kimi_k3',
    'kimi_k2.5': 'kimi_k3',
    'kimi_k2.6': 'kimi_k3',
    'glm5': 'glm5_2',
    'glm5_1': 'glm5_2',
    'minimax_m2': 'minimax_m3',
    'minimax_m2.5': 'minimax_m3',
    'minimax_m2.7': 'minimax_m3',
    'llama3_70b': 'llama3.3_70b',
    'nemotron3_nano_30b_a3b': 'nemotron3.5_lightning_30b_a3b',
    'mistral_large_2_123b': 'mistral_medium_3.5_128b',
    'mistral_small_24b': 'mistral_small_3.1_24b',
    'qwen2.5_7b': 'qwen3_8b',
    'qwen2.5_3b': 'lfm2.5_2.6b',
    'phi3_14b': 'phi4_14b',
    'phi3_3.8b': 'phi4_mini_3.8b',
    'phi3_medium_14b': 'phi4_14b',
    'phi3_mini_3.8b': 'phi4_mini_3.8b',
    'lfm2_350m': 'lfm2.5_2.6b'
};


function getPresetSuccessor(presetKey) {
    let key = PRESET_SUPERSEDED_BY[presetKey];
    const seen = new Set();
    while (key && PRESET_SUPERSEDED_BY[key] && !seen.has(key)) {
        seen.add(key);
        key = PRESET_SUPERSEDED_BY[key];
    }
    return key && MODEL_PRESETS[key] ? key : null;
}
