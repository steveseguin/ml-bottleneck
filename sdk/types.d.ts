// Type definitions for the ML Bottleneck engine SDK.

export type QuantFamily = 'float32' | 'float16' | 'bfloat16' | 'int8' | 'fp8' | 'q6' | 'q5' | 'q4' | 'q3' | 'q2';
export type Runtime = 'auto' | 'llama_cpp' | 'ollama' | 'mlx' | 'vllm' | 'sglang' | 'tensorrt_llm' | 'exo' | 'arcane' | 'inkling_xe2';
export type DraftWorkload = 'auto' | 'code' | 'math' | 'prose';
export type Strategy = 'auto' | 'pipeline' | 'tensor' | 'data' | 'expert' | 'sequence' | 'context' | 'hybrid_tp_pp' | 'hybrid_tp_dp';
export type SpeculationMethod = 'mtp' | 'dflash' | 'dflash2' | 'DFlash-2' | 'dspark' | 'eagle3' | 'draft_model' | 'ngram' | 'suffix';
export type Confidence = 'strong' | 'directional' | 'uncalibrated' | 'input-derived';

export type PleFormat = 'BF16' | 'F16' | 'Q8_0' | 'Q5_1' | 'Q5_K' | 'Q6_K' | 'IQ4_NL' | 'INT8_ROW128';
export interface PleTable {
  format: PleFormat; rows: number; width: number; rowBytes: number; tableBytes: number; fileBytes: number;
}
export interface VisionReport {
  supported: boolean | null; maxPixels: number | null; maxImageTokens: number | null;
  projectorGB: number | null; projectorUrl: string | null; processorUrl: string | null; sourceUrl: string | null;
  cases: Array<{setup: string; width: number; height: number; tokens: number; encodeMs: number;
    imagesPerSecond: number; prefillMs: number; decodeTokS: number; ocrRecall: number | null}>;
  estimate: { tokensPerImage: number; totalTokens: number; extraKvGB: number; exceedsModelLimit: boolean | null } | null;
}
export interface PathEstimate {
  fits: boolean; kvGB: number; decodeTokS: number; prefillTokS: number;
}
export interface ModelArchitecture {
  hasVision?: boolean;
  ple?: { rows: number; width: number; reads: number };
  defaultLayerLoop?: { start: number; count: number; passes: number };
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
  kvLoraRank?: number;
  qkRopeHeadDim?: number;
  qkNopeHeadDim?: number;
  vHeadDim?: number;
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
  hostLinkGBps?: number;
  ddr5BandwidthGBps?: number;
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
  draftWorkload?: DraftWorkload;
  strategy?: Strategy;
  batchSize?: number;
  promptTokens?: number;
  outputTokens?: number;
  /** Allocate KV for at least the requested input + output. Does not increase the work performed. */
  reservedTokens?: number;
  kvCacheCompression?: 'none' | 'bf16_kv' | 'q8_kv' | 'fp8_kv' | 'q4_kv' | 'int4_per_token_head' | string;
  /** MoE only: pin this many layers' routed experts to system RAM (llama.cpp --n-cpu-moe N). */
  cpuMoeLayers?: number;
  /** Place sparse lookup tables in host RAM; does not offload experts or free unified memory. */
  lookupPlacement?: 'device' | 'ram';
  pleFormat?: PleFormat;
  ple?: PleTable;
  transferMode?: 'auto' | 'p2p' | 'host';
  /** First layer is 1, passes includes the initial execution. */
  layerLoop?: { start: number; count: number; passes: number };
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
  uniqueLayers: number; maxContextTokens: number | null; hasVision: boolean | null;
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
  uniqueLayers: number; layerPasses: number; maxContextTokens: number | null;
  /** Packed bytes for a checkpoint with a known tensor allocation, before runtime overhead. */
  mixedReads: {experts: number; activeExperts: number; shared: number; output: number; total: number} | null;
  promptTokens: number; outputTokens: number; decodeDepthTokens: number;
  checkpointGB: number; lookupGB: number; residentKvGB: number;
  activeWeightReadGB: number; lookupReadGB: number; kvReadGB: number; totalReadGB: number;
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

export interface LabRun {
  id: string; model: string; hardware: string; cards: number; runtime: string; version: string; stack: string;
  strategy: Strategy; quantization: string; lookupPlacement: 'ram' | 'device';
  kvCacheDtype: string | null; kvCacheCompression: string | null; speculation: SpeculationRequest | null;
  suite: string | null; mode: string | null; qualityStatus: string; qualityNote: string; workload: string | null;
  batchSize: number; promptTokens: number; outputTokens: number; prefillTokS: number | null;
  decodeTokS: number; aggregateTokS: number; tokensPerStep: number | null;
  steps: number | null; decodeMs: number | null; stepMs: number | null;
  accepted: number | null; proposed: number | null; url: string; note: string;
}

export interface ArcaneSample {
  steps?: number; decodeMs?: number; accepted?: number; proposed?: number;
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

export interface Xe1Reference {
  model: string; format: string; firstFileBytes: number; reservedTokens: 32768; outputTokens: 64;
  estimatedDecodeTokS: number;
  validation: { promptTokens: number; observedDecodeTokS: number; errorPercent: number };
  promptTokens: [number,number]; prefillTokS: [number,number]; decodeTokS: [number,number];
}
export interface DesktopComparison {
  measured: { promptTokens: number; outputTokens: number; context: number; reusedTokens: number | null;
    promptMs: number | null; decodeTokS: number | null; firstVisibleMs: number | null;
    elapsedMs: number; freshPromptTokS: number | null };
  model: string | null; quantization: string | null; notes: string[];
  forecast: { hardware: string; runtime: 'llama_cpp'; decodeTokS: number; promptTokS: number } | null;
  reference: Xe1Reference | null;
}
export interface Prediction {
  /** Nearby short-prompt Windows observations, independent of the requested forecast. */
  xe1Reference?: Xe1Reference | null;
  vision: VisionReport;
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
    calibrationScope: 'none' | 'model' | 'hardware' | 'other-precision';
    calibrationModels: number;
    draftAssumption: 'full-acceptance' | 'supplied-acceptance' | null;
    confidence: Confidence;
    peers: number;
    verifiedPeers: number;
  } | null;
  memory: { checkpointWeightsGB: number | null; lookupTableGB: number | null; hostLookupGB: number | null; activeWeightGB: number | null; modelSizeGB: number | null; residentWeightsGB: number | null; kvCacheGB: number | null; availableGB: number | null };
  /** Separate single-user Arcane comparisons on matching B70 hardware. */
  arcane: { quantization: string; deviceCount: number; strategy: Strategy; speculation: { method: string; tokens: number }; modes: ArcaneMode[] } | null;
  /** Measured runs on the same model and hardware template (null when none exist). */
  measured: {
    /** Lossless Arcane DSpark suite at fixed hardware, independent of prompt length. */
    draftSweep?: {
      tokens: number; version: string; url: string; prefillTokS: number; decodeTokS: number;
      code: number; math: number; prose: number;
      accepted?: number; proposed?: number; steps?: number; draftMs?: number; verifyMs?: number;
    }[];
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
    pleFormat: PleFormat | null; transferMode: 'auto' | 'p2p' | 'host';
    batchSize: number; promptTokens: number; outputTokens: number;
    draftWorkload?: DraftWorkload; stepMs?: number | null; yieldModels?: number;
    speculation: { method: string; label: string; tokensPerStep: number | null } | null;
  };
  raw?: { config: any; devices: any[]; metrics: any[]; strategy: any; calibration: any };
}

export interface ModelListing {
  specStatus: string | null; specSourceUrl: string | null;
  key: string; label: string; hfId: string | null; totalParamsB: number; activeParamsB: number;
  isMoE: boolean; hasVision: boolean | null; contextLength: number | null; supersededBy: string | null;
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

export type ModelRequest = Omit<PredictRequest, 'hardware'> & { hardware?: PredictRequest['hardware'] };
export type HubFetch = (url: string) => Promise<{ ok: boolean; status: number; json(): Promise<any> }>;
export interface HardwareProfile {
  hardware: Array<HardwareSpec & { template: string; count: number; memoryGB: number; isPrimary: boolean }>;
  unmatched: string[];
}
export interface HardwareGoal {
  targetTokS?: number;
  maxTTFTSeconds?: number;
  maxCards?: number;
  includeCatalog?: boolean;
  linkLatencyUs?: number;
}
export interface HardwareChoice {
  owned: boolean; deviceIndices: number[]; templates: string[]; count: number;
  strategy: Strategy; runtime: Runtime; fits: boolean; meetsTarget: boolean; confidence: Confidence;
  expectedTokS: number; engineTokS: number; optimizedTokS: number; ttftSeconds: number;
  memoryGB: number; peakMemoryPercent: number; hostLookupGB: number;
}
export interface DraftLayout {
  targets: number[]; draft: number; strategy: Strategy; memoryGB: number;
  transferMs: number; draftMs: number; verifyMs: number; tokensPerStep: number;
  engineTokS: number; sharedEngineTokS: number; sharedFits: boolean; bestSharedTokS: number | null;
}
export type ArcaneWorkload = 'mix' | 'all' | 'code' | 'math' | 'prose';
export interface ArcaneGoal {
  workload?: ArcaneWorkload; mode?: 'lossless' | 'balanced' | 'speed'; targetTokS?: number;
}
export interface ArcaneWorkloadResult {
  cards: number; mode: string; workload: ArcaneWorkload; tokS: number; meanTokS: number; meetsTarget: boolean;
  focus: string; focusTokS: number; requiredFocusTokS: number | null; stepMs: number; targetStepMs: number | null;
  version: string; url: string;
}
export interface OptimizationTrial {
  stage: 'weights' | 'kv' | 'gemm' | 'attention' | 'runtime' | 'coordination' | 'draft';
  expectedTokS: number; savedMsPerToken: number;
}

export interface Measurement {
  decodeTokS: number; prefillTokS?: number; peakGB?: number; ttftMs?: number;
  task?: string; build?: string; technique?: string; github?: string; notes?: string;
}
export interface Benchmark {
  id: string; time: string; setup: { model: string; hardware: unknown[][]; quantization: string; kv: string;
    prompt: number; output: number; users: number; runtime: string; strategy: string; task: string };
  decodeTokS: number; prefillTokS: number | null; peakGB: number | null; ttftMs: number | null;
  build: string; notes: string; github: string; expectedTokS: number; physicalTokS: number;
  targetTokS: number; targetPercent: number; suggestion: string; technique?: string; source?: string;
}
export interface ValueOptions {
  /** Language model key from listModels(), or dense (default), moe, large or vision. */
  workload?: string;
  prices: Record<string,number>;
  promptTokens?: number; quantization?: 'q4' | 'int8' | 'bfloat16';
  kvCacheCompression?: 'none' | 'q8_kv' | 'q4_kv';
}
export interface ValueOffer {
  template: string; cards: number; costUSD: number; model: string; fits: boolean;
  visualTokens: number; projectorGB: number; idealTokS: number | null; expectedTokS: number | null; perThousandUSD: number | null;
}
export interface BenchmarkChannel { owner: string; sha: string; runs: Benchmark[]; likes: string[] }
export interface PersonalEvidence { runs?: Benchmark[]; channels?: BenchmarkChannel[]; task?: string }
export interface PersonalForecast {
  expectedTokS: number; targetTokS: number; physicalTokS: number; predictedTokS: number;
  source: 'personal' | 'community' | 'engine'; personalTokS: number | null;
  communityTokS: number | null; personalRuns: number; contributors: number;
}
export interface ParsedBenchmark {
  source: string; request: Partial<PredictRequest>; measurement: Measurement & {source: string; referenceRuntime?: string};
  warnings: string[];
}
export interface VirtualQuant {
  bits: number; sharedBits?: number; highPercent?: number; highBits?: number; overheadMs?: number;
}
export interface ForecastSnapshot {
  schema: 'mlbottleneck.forecast.v1'; id: string; time: string; version: string | null;
  evidenceDate: string | null; setup: Benchmark['setup']; expectedTokS: number; targetTokS: number; physicalTokS: number;
}
export interface ForecastPoint {
  id: string; time: string; decodeTokS: number; build: string; aboveCeiling: boolean;
  vsExpectedPercent: number; targetPercent: number;
}
export interface ExperimentRanking {
  rankBy?: 'priority' | 'gainPercent' | 'savedMs';
  effort?: Partial<Record<OptimizationTrial['stage'],number>>;
}
export interface Opportunity {
  id: string; model: string; measured: boolean; limited: boolean; confidence: Confidence;
  stage: OptimizationTrial['stage']; action: string; baselineTokS: number; expectedTokS: number;
  targetTokS: number; estimatedTokS: number; savedMs: number; gainPercent: number;
  weight: number; effort: number; priority: number;
}
export interface LabSummary {
  count: number; medianError: number; medianAbsoluteError: number; within20: number;
  models: number; modelMedian: number; modelMedianInterval: [number,number] | null;
  proxyCount: number; observedRatio: [number,number] | null;
}
export interface LabProjection extends LabRun {
  forecastTokensPerStep: number | null; forecastStepMs: number | null; yieldModels: number;
  errorPercent: number; expectedTokS: number; targetTokS: number; physicalTokS: number; forecastTokS: number;
  proxy: boolean; architecture: 'Dense' | 'MoE'; architectureType: string; family: string; forecastRuntime: string;
  confidence: Confidence; limited: boolean; reason?: string;
}
export type LabGroup = 'model' | 'architecture' | 'architectureType' | 'family' | 'quantization' |
  'runtime' | 'cards' | 'hardware' | 'stack' | 'mode' | 'qualityStatus' | 'proxy' | 'batchSize';
export interface LabStudy extends ExperimentRanking {
  xeProfiles?: boolean;
  groupBy?: LabGroup; basis?: 'expected' | 'target'; filter?: Partial<Pick<LabProjection,LabGroup>>;
}
export interface LoopStep {
  run: Benchmark; experiment: ReturnType<Engine['adviseBenchmark']>['experiment'];
  comparison: ReturnType<Engine['compareBenchmarks']> | null; errorPercent: number | null;
}
export interface LoopInput {
  index: number; expectedTokS: number; targetTokS: number; previous: Benchmark | null;
  experiment: LoopStep['experiment'] | null; signal?: AbortSignal;
}
export interface LocalMeasurements {
  schema: 'mlbottleneck.hardware.v1'; time?: string; adapter?: string;
  ramGBps?: number; gpuGBps?: number; uploadGBps?: number; downloadGBps?: number;
  storageGBps?: number; fp32TFlops?: number;
}
export interface SetupSearch {
  targetTokS?: number; prices?: Record<string, number>; formats?: string[]; caches?: string[];
  maxCandidates?: number; drafting?: boolean; includeOffload?: boolean; extraCard?: boolean;
  speedup?: number; draftGPU?: string | HardwareSpec; linkLatencyUs?: number;
}
export interface SetupChoice {
  indices: number[]; hardware: string[]; runtime: Runtime; format: string; kvCacheCompression: string;
  strategy: Strategy; cpuMoeLayers: number; offload: boolean; peakMemoryPercent: number; hostLookupGB: number;
  speculation: {method: string; tokens: number; acceptance?: number | null} | null;
  expectedTokS: number; physicalTokS: number; optimizedTokS: number; confidence: Confidence; costUSD: number | null;
}
export interface EngineeringTrial {
  change: string; expectedTokS: number; gainPercent: number; savedMs: number; action: string;
  extraUSD?: number | null;
  split?: {memoryGB: number; transferMs: number; draftMs: number; verifyMs: number; tokensPerStep: number; engineTokS: number};
}
export interface SetupResults {
  checked: number; skipped: number; truncated: boolean; targetTokS: number; rows: SetupChoice[];
  fastest: SetupChoice | null; cheapest: SetupChoice | null; fewest: SetupChoice | null;
  engineering: {baselineTokS: number; strategy: Strategy; speedup: number; experiments: EngineeringTrial[]; best: EngineeringTrial | null};
}
export interface Engine {
  applyHardwareProfile(hardware: string | HardwareSpec, profile: LocalMeasurements): {
    hardware: HardwareSpec; changes: Pick<HardwareSpec,'ddr5BandwidthGBps'|'sustainedBandwidthGBps'|'hostLinkGBps'>;
    storageGBps: number | null;
  };
  exploreSetups(request: PredictRequest, options?: SetupSearch): SetupResults;
  evaluateLab(options?: LabStudy): { basis: 'expected' | 'target'; rows: LabProjection[];
    summary: LabSummary | null; groups: Array<LabSummary & {key:string}>; opportunities: Array<Opportunity & LabProjection> };
  rankOpportunities(requests: Array<{id:string;request:PredictRequest;decodeTokS?:number}>, options?: ExperimentRanking): Opportunity[];
  captureForecast(request: PredictRequest, task?: string): ForecastSnapshot;
  compareForecast(snapshot: ForecastSnapshot, runs: Benchmark[]): {
    snapshot: ForecastSnapshot; points: ForecastPoint[]; latest: ForecastPoint | null;
  };
  simulateQuant(request: PredictRequest, options: VirtualQuant): QuantComparison & {
    effectiveBits: number; baselineTokS: number; overheadMs: number; breakEvenMs: number; gainPercent: number;
  };
  runOptimizationLoop(request: PredictRequest, measure: (input: LoopInput)=>Measurement | null | Promise<Measurement | null>,
    options?: {maxRuns?:number;signal?:AbortSignal}): Promise<LoopStep[]>;
  rankHardwareValue(options: ValueOptions & {cards?: 'auto' | 1 | 2 | 4 | 6 | 8}): ValueOffer[];
  shopHardware(options: ValueOptions & {budgetUSD: number; maxCards?: 'auto' | number; rankBy?: 'ideal' | 'expected'}): ValueOffer[];
  predictPersonal(request: PredictRequest, evidence?: PersonalEvidence): PersonalForecast;
  adviseBenchmark(request: PredictRequest, measurement: Measurement, evidence?: PersonalEvidence): {
    run: Benchmark; forecast: PersonalForecast; experiment: { previousBestTokS: number | null; remainingTokS: number;
      stage: string | null; action: string; estimatedGainPercent: number | null; estimatedTokS: number | null };
  };
  parseBenchmark(input: unknown): ParsedBenchmark | null;
  importBenchmark(input: unknown, fallback?: Partial<PredictRequest>): ParsedBenchmark & {run: Benchmark};
  evaluateExperiment(report: ReturnType<Engine['adviseBenchmark']>, after: Benchmark):
    ReturnType<Engine['compareBenchmarks']> & {predictedTokS:number; actualTokS:number; errorPercent:number};
  compareBenchmarks(before: Benchmark, after: Benchmark): {comparable: boolean; changes: string[];
    measuredPercent: number; predictedPercent: number; savedMsPerToken: number};
  optimizationHistory(runs: Benchmark[]): {
    changes: Array<{fromId: string; toId: string; model: string; hardware: string[]; fromBuild: string; toBuild: string;
      technique: string; previousTechnique: string; fromTokS: number; toTokS: number; beforeRuns: number; afterRuns: number; changePercent: number}>;
    techniques: Array<{name: string; comparisons: number; improved: number; medianPercent: number; models: string[]; hardware: string[]}>;
  };
  createBenchmark(request: PredictRequest, measurement: Measurement): Benchmark;
  summarizeBenchmarks(runs: Benchmark[]): { sorted: Benchmark[]; latest: Benchmark; bestTokS: number;
    changePercent: number; usableRuns: number; medianTokS: number | null; expectedRatio: number | null };
  publishBenchmark(run: Benchmark, accessToken: string): Promise<{owner: string; repo: string; result: string}>;
  getBenchmarkChannel(owner: string): Promise<BenchmarkChannel | null>;
  version: string;
  evidenceGeneratedAt: string | null;
  predict(request: PredictRequest): Prediction;
  compareDesktopMeasurement(data: unknown, hardware?: string): DesktopComparison;
  listLabRuns(options?: { model?: string }): LabRun[];
  inspectPleFile(file: { size: number; slice(start: number, end: number): { arrayBuffer(): Promise<ArrayBuffer> } }): Promise<PleTable>;
  compareMemoryPaths(request: PredictRequest): {
    strategy: Strategy; maxContextTokens: number | null;
    kv: Array<PathEstimate & {mode: string; label: string; maxResidentTokens: number | null}>;
    links: Array<PathEstimate & {transferMode: 'p2p' | 'host'; bandwidthGBps: number; coordinationMs: number}>;
  };
  compareStorage(request: PredictRequest, options?: {
    streamPercent?: number; hitPercent?: number; customGBps?: number; customIOPS?: number;
  }): {
    strategy: Strategy; hotTokS: number; streamGB: number; rowReads: number; rowBytes: number; misses: number;
    checkpointGB: number; hostLinkGBps: number | null;
    tiers: Array<{label: string; gbps: number; iops: number | null; readFloorSeconds: number;
      streamMs: number; lookupMs: number; decodeTokS: number}>;
  };
  analyzeVision(request: ModelRequest, image?: { width: number; height: number; count?: number }): VisionReport;
  loadHuggingFaceModel(idOrPage: string, fetcher?: HubFetch): Promise<{
    id: string; model: ModelArchitecture & { modelPreset?: string }; quantization: string | null;
  }>;
  loadHuggingFaceHardware(username: string, fetcher?: HubFetch): Promise<HardwareProfile>;
  hardwareFromProfile(profile: { hardwareItems?: Array<{sku: string[]; mem: number; num?: number; isPrimary?: boolean}> }): HardwareProfile;
  recommendHardware(request: ModelRequest, options?: HardwareGoal): {
    rows: HardwareChoice[]; draftLayouts: DraftLayout[]; reason: string | null;
  };
  simulateOptimizations(request: PredictRequest, speedup?: number): {
    strategy: Strategy; baselineTokS: number; speedup: number; trials: OptimizationTrial[];
  };
  planArcaneWorkload(request: ModelRequest, options?: ArcaneGoal): ArcaneWorkloadResult[];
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
