// Type definitions for the ML Bottleneck engine SDK.

export type QuantFamily = 'float32' | 'float16' | 'bfloat16' | 'int8' | 'fp8' | 'q6' | 'q5' | 'q4' | 'q3' | 'q2';
export type Runtime = 'auto' | 'llama_cpp' | 'ollama' | 'mlx' | 'vllm' | 'sglang' | 'tensorrt_llm' | 'exo';
export type Strategy = 'auto' | 'pipeline' | 'tensor' | 'data' | 'expert' | 'sequence' | 'context' | 'hybrid_tp_pp' | 'hybrid_tp_dp';
export type SpeculationMethod = 'mtp' | 'dflash' | 'dflash2' | 'DFlash-2' | 'dspark' | 'eagle3' | 'draft_model' | 'ngram' | 'suffix';
export type Confidence = 'strong' | 'directional' | 'uncalibrated' | 'input-derived';

export interface ModelArchitecture {
  /** Start from a catalog preset and override fields. */
  preset?: string;
  label?: string;
  hfId?: string;
  totalParamsB: number;
  activeParamsB?: number;
  prefillActiveParamsB?: number;
  lookupParamsB?: number;
  lookupMinBits?: number;
  hiddenSize: number;
  numLayers: number;
  numHeads: number;
  numKVHeads?: number;
  headDim?: number;
  globalHeadDim?: number;
  globalNumKVHeads?: number;
  intermediateSize?: number;
  vocabSize?: number;
  isMoE?: boolean;
  numExperts?: number;
  activeExperts?: number;
  attentionMechanism?: 'auto' | 'standard' | 'grouped_query' | 'multi_query' | 'mla' | 'sliding_window' | 'hybrid_linear' | 'hybrid_ssm';
  fullAttentionLayers?: number;
  fullAttentionInterval?: number;
  sparseAttention?: { budget: number; groupSize: number; heads: number; headDim: number };
  slidingAttentionLayers?: number;
  slidingWindow?: number;
  contextLength?: number;
  /** Model ships a multi-token-prediction head (enables the `mtp` method). */
  useMTP?: boolean;
}

export interface HardwareSpec {
  /** Catalog template key, e.g. "RTX 4090" (case/space-insensitive). */
  template?: string;
  /** Number of identical devices. */
  count?: number;
  name?: string;
  memoryGB?: number;
  localBandwidthGBps?: number;
  networkBandwidthGBps?: number;
  computeTFlops?: Partial<Record<'float32' | 'float16' | 'bfloat16' | 'int8' | 'fp8' | 'q4', number>>;
  /** Measured sustained bandwidth (GB/s) when you have it; replaces the modeled efficiency. */
  sustainedBandwidthGBps?: number;
}

export interface SpeculationRequest {
  method?: SpeculationMethod;
  /** Draft tokens per step (defaults to the method's published value). */
  tokens?: number;
  /** First-token acceptance, 0-1. */
  acceptance?: number;
  /** Draft model size as a fraction of the target (draft_model only). */
  draftRatio?: number;
  draftModel?: string;
}

export interface PredictRequest {
  model: string | ModelArchitecture;
  hardware: string | HardwareSpec | Array<string | HardwareSpec>;
  /** Family ("q4") or format label ("Q4_K_M", "MXFP4", "AWQ"); default q4. */
  quantization?: QuantFamily | string;
  runtime?: Runtime;
  strategy?: Strategy;
  batchSize?: number;
  promptTokens?: number;
  outputTokens?: number;
  kvCacheCompression?: 'none' | 'bf16_kv' | 'q8_kv' | 'fp8_kv' | 'q4_kv' | 'int4_per_token_head' | string;
  /** MoE only: pin this many layers' routed experts to system RAM (llama.cpp --n-cpu-moe N). */
  cpuMoeLayers?: number;
  /** Place sparse lookup tables in host RAM; does not offload experts or free unified memory. */
  lookupPlacement?: 'device' | 'ram';
  optimization?: 'none' | 'speculative' | string;
  speculation?: SpeculationRequest;
  usage?: { hoursPerDay?: number; costPerKwh?: number };
  /** Attach the full engine output (`raw`). */
  includeRaw?: boolean;
}

export interface DeviceSummary {
  name: string;
  template: string;
  memoryGB: number;
  residentWeightGB: number | null;
  kvCacheGB: number | null;
  memoryUtilization: number | null;
  hasOverflow: boolean;
  overflowMode: 'experts' | 'weights' | string | null;
  decodeTokensPerSecond: number | null;
  prefillTokensPerSecond: number | null;
  rooflineTokensPerSecond: number | null;
  dominant: string | null;
  /** 'memory' (weight stream), 'compute' (batched GEMMs), or 'attention' (score arithmetic over a deep KV). */
  coreBinding: 'memory' | 'compute' | 'attention' | null;
  decodeBreakdownMs: {
    weightRead: number | null; kvRead: number | null; compute: number | null; attentionCompute: number | null; runtime: number | null;
    draft: number | null; coordination: number | null; total: number | null;
  } | null;
}

export interface MeasuredRun {
  tokensPerSecond: number;
  prefillTokensPerSecond: number | null;
  version: string | null;
  mode: string | null;
  origin: 'community' | 'lab';
  stack: 'stock' | 'lab-baseline' | 'tuned';
  model: string;
  hardware: string;
  deviceCount: number;
  runtime: string;
  quantization: string;
  kvCacheDtype: string | null;
  qualityStatus: 'unchecked' | 'tokens-matched' | 'unresolved';
  qualityNote: string | null;
  baselineTokensPerSecond: number | null;
  depthTokens: number;
  /** Concurrent requests in the measured run (always equals the request's batch size). */
  concurrency: number;
  /** tokensPerSecond is per request; this is the combined rate across the batch. */
  aggregateTokensPerSecond: number;
  speculation: { method: string; tokens: number | null } | null;
  /** Matching runtime, weight family (and format if specified), KV mode, speculation, concurrency and device count. */
  sameSetup: boolean;
  url: string | null;
  note: string | null;
}

export interface ModelBlueprint {
  totalParamsB: number; activeParamsB: number; lookupParamsB: number;
  numLayers: number; numHeads: number; numKVHeads: number; headDim: number;
  numExperts: number; activeExperts: number;
  fullLayers: number | null; windowLayers: number | null; linearLayers: number | null;
  sparseLayers: number; sparseBudget: number;
  promptTokens: number; outputTokens: number; decodeDepthTokens: number;
  bf16: { checkpointGB: number; lookupGB: number; activeWeightGB: number; residentKvBytes: number; decodeKvReadBytes: number };
  prefillFlops: number; decodeFlopsPerToken: number;
}

export interface QuantFormat {
  label: string; family: QuantFamily; bitsPerWeight: number;
  coreGB: number | null; lookupGB: number | null; sourceUrl: string | null;
}

export interface ModelTraffic {
  promptTokens: number; outputTokens: number; decodeDepthTokens: number;
  checkpointGB: number; lookupGB: number; residentKvGB: number;
  activeWeightReadGB: number; kvReadGB: number; totalReadGB: number;
  tokensPerTB: number; kvCrossoverTokens: number | null;
  decodeGFlops: number; prefillTFlops: number; exceedsModelLimit: boolean;
}

export interface QuantComparison {
  synthetic: ModelTraffic;
  /** Positive values are the extra milliseconds per token available before losing to the selected format. */
  deltaMsPerToken: number;
  trafficSpeedup: number;
  label: string; family: QuantFamily; strategy: Strategy;
  deviceWeightsGB: number; hostLookupGB: number; fits: boolean;
  arcane: Prediction['arcane'];
  prefillTokS: number; expectedDecodeTokS: number; optimizedDecodeTokS: number;
  physicalDecodeTokS: number; confidence: Confidence; peers: number;
}

export interface ArcaneSample {
  workload: string; promptTokens: number; outputTokens: number;
  prefillTokS: number; decodeTokS: number; tokensPerStep: number;
}
export interface ArcaneMode {
  mode: 'lossless' | 'balanced' | 'speed'; lossy: boolean; kvCacheDtype: string;
  short: { prefillTokS: number; decodeTokS: number; samples: ArcaneSample[]; version: string; url: string } | null;
  atPrompt: {
    source: 'measured' | 'interpolated'; promptTokens: number; outputTokens: number;
    prefillTokS: number; decodeTokS: number; lowerPrompt: number; upperPrompt: number;
    version: string; url: string;
  } | null;
}

export interface Prediction {
  synthetic: ModelTraffic;
  fits: boolean;
  strategy: { key: Strategy; label: string; reasoning: string | null; auto: boolean };
  decode: {
    tokensPerSecond: number | null;
    msPerToken: number | null;
    perUserTokensPerSecond: number | null;
    withoutSpeculation: number | null;
    speculationMultiplier: number | null;
  };
  prefill: { tokensPerSecond: number | null; timeToFirstTokenSeconds: number | null };
  ceiling: {
    physicalTokensPerSecond: number | null;
    latencyBoundTokensPerSecond: number | null;
    optimizedTokensPerSecond: number | null;
    expectedTokensPerSecond: number | null;
    engineTokensPerSecond: number | null;
    correctionFactor: number | null;
    confidence: Confidence;
    peers: number;
    verifiedPeers: number;
  } | null;
  memory: { checkpointWeightsGB: number | null; lookupTableGB: number | null; hostLookupGB: number | null; activeWeightGB: number | null; modelSizeGB: number | null; residentWeightsGB: number | null; kvCacheGB: number | null; availableGB: number | null };
  /** Separate single-user Arcane comparisons on matching B70 hardware. */
  arcane: { quantization: string; deviceCount: number; strategy: Strategy; speculation: { method: string; tokens: number }; modes: ArcaneMode[] } | null;
  /** Measured runs on the same model and hardware template (null when none exist). */
  measured: {
    /** Closest stock measurement: a community gold run or a lab stock/baseline row. */
    nearest: MeasuredRun | null;
    /** Closest tuned neural.download lab result: what a tuned stack reached, never a stock reference. */
    labTuned: MeasuredRun | null;
  };
  bottleneck: string | null;
  power: { watts: number | null; tdpWatts: number | null; costPerDay: number | null; costPer1KTokens: number | null } | null;
  devices: DeviceSummary[];
  warnings: string[];
  config: {
    model: string; quantization: QuantFamily; quantFormat: string | null; kvCacheCompression: string; lookupPlacement: 'device' | 'ram'; runtime: Runtime;
    batchSize: number; promptTokens: number; outputTokens: number;
    speculation: { method: string; label: string; tokensPerStep: number | null } | null;
  };
  raw?: { config: any; devices: any[]; metrics: any[]; strategy: any; calibration: any };
}

export interface ModelListing {
  specStatus: string | null; specSourceUrl: string | null;
  key: string; label: string; hfId: string | null; totalParamsB: number; activeParamsB: number;
  isMoE: boolean; contextLength: number | null; supersededBy: string | null;
}

export interface HardwareListing {
  key: string; name: string; type: string | null; memoryGB: number; bandwidthGBps: number;
  computeTFlops: Record<string, number> | null; backend: string | null;
}

export interface EvidenceSnapshot {
  generatedAt?: string;
  calibrationGeneratedAt?: string;
  /** Community gold rows: calibrate the engine (peer correction, optimized target). */
  goldCases: any[];
  /** neural.download lab rows (stock / lab-baseline / tuned): measured references only, never calibration. */
  labCases?: any[];
  labSource?: string;
  labUpdated?: string;
}

export interface Engine {
  version: string;
  evidenceGeneratedAt: string | null;
  predict(request: PredictRequest): Prediction;
  scoreModel(request: Omit<PredictRequest, 'hardware'> & { hardware?: PredictRequest['hardware'] }): ModelTraffic;
  measureModel(request: Omit<PredictRequest, 'hardware'> & { hardware?: PredictRequest['hardware'] }): {
    blueprint: ModelBlueprint; reference: Prediction | null; selected: Prediction | null;
  };
  blueprintFromConfig(config: object, metadata?: object): ModelArchitecture;
  listQuantFormats(model?: PredictRequest['model']): QuantFormat[];
  compareQuantizations(request: PredictRequest, labels?: string[]): QuantComparison[];
  sweep(request: PredictRequest, options?: { maxContext?: number; levels?: number[] }): { context: any; concurrency: any };
  listModels(): ModelListing[];
  listHardware(): HardwareListing[];
  setEvidence(snapshot: EvidenceSnapshot): void;
  runtimes: Runtime[];
  strategies: Strategy[];
  quantizations: QuantFamily[];
  speculationMethods: SpeculationMethod[];
  catalogs: { MODEL_PRESETS: Record<string, any>; DEVICE_TEMPLATES: Record<string, any>; FRAMEWORK_PROFILES: Record<string, any>; SPECULATION_METHODS: Record<string, any>; QUANT_FORMATS: any[]; RUNTIME_GUIDES: any[] };
  /** Lower-level engine functions, same signatures as in engine.js. */
  engine: Record<string, (...args: any[]) => any>;
}

export function createEngine(options?: { snapshot?: EvidenceSnapshot }): Engine;
export const version: string;
export default createEngine;
