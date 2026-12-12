import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { loadApp, loadSnapshot, loadCalibrationFixture } from './load-index-app.mjs';

function cloneTemplate(hooks, templateName, id = 1, name = templateName) {
  const template = hooks.DEVICE_TEMPLATES[templateName];
  return {
    id,
    name,
    template: templateName,
    ...JSON.parse(JSON.stringify(template))
  };
}

function cloneMacClusterNode(hooks, id, { bandwidth = 40, interconnectType = 'thunderbolt5_rdma' } = {}) {
  return {
    id,
    name: `Mac M3 Ultra #${id}`,
    template: 'Mac M3 Ultra (512)',
    ...JSON.parse(JSON.stringify(hooks.DEVICE_TEMPLATES['Mac M3 Ultra (512)'])),
    networkBandwidthGBps: bandwidth,
    interconnectType
  };
}

function setLlmDefaults(app, { preset, quant = 'q4', framework = 'auto', strategy = 'auto', batchSize = 1, seqLength = 2048, promptTokens, outputTokens, kvCacheCompression = 'none' } = {}) {
  if (preset) {
    app.applyPreset(preset);
  }
  const resolvedOutputTokens = outputTokens ?? 1;
  const resolvedPromptTokens = promptTokens ?? Math.max(1, seqLength - resolvedOutputTokens);
  app.setValue('quantizationType', quant);
  app.setValue('runtimeFramework', framework);
  app.setValue('parallelismStrategy', strategy);
  app.setValue('kvCacheCompression', kvCacheCompression);
  app.setValue('batchSize', batchSize);
  app.setValue('promptTokens', resolvedPromptTokens);
  app.setValue('outputTokens', resolvedOutputTokens);
  app.setValue('seqLength', seqLength);
}

function buildCustomDevice({ id = 1, name, memoryGB, localBandwidthGBps, networkBandwidthGBps = 32, computeTFlops }) {
  return {
    id,
    name,
    template: 'Custom',
    memoryGB,
    localBandwidthGBps,
    networkBandwidthGBps,
    computeTFlops: computeTFlops || {
      float16: 50,
      bfloat16: 50,
      int8: 100,
      fp8: 110,
      q4: 145
    }
  };
}

function getSystemResult(app, explicitStrategy) {
  const modelConfig = app.hooks.buildEffectiveModelConfig();
  const strategy = explicitStrategy || (
    modelConfig.parallelismStrategy === 'auto'
      ? app.hooks.findOptimalStrategy().strategy
      : modelConfig.parallelismStrategy
  );
  const metrics = app.hooks.calculateMetrics();
  const systemRate = app.hooks.calculateSystemRateFromDeviceRates(
    metrics.map(metric => metric.decodeTokensPerSecond),
    strategy,
    modelConfig.batchSize,
    app.hooks.getDevices()
  );

  return { modelConfig, metrics, strategy, systemRate };
}

function assertFiniteNumber(value, label) {
  assert.equal(Number.isFinite(value), true, `${label} should be finite, got ${value}`);
}

test('effective config keeps user overrides on top of preset defaults', () => {
  const app = loadApp();
  app.applyPreset('llama3_8b');
  app.setValue('totalParamsB', 9);
  app.setValue('numKVHeads', 6);

  const modelConfig = app.hooks.buildEffectiveModelConfig();

  assert.equal(modelConfig.totalParamsB, 9);
  assert.equal(modelConfig.numKVHeads, 6);
  assert.equal(modelConfig.hiddenSize, 4096);
});

test('new Qwen, Kimi, GLM, and MiniMax presets carry routing and attention metadata', () => {
  const app = loadApp();

  app.applyPreset('qwen3.5_27b');
  let modelConfig = app.hooks.buildEffectiveModelConfig();
  assert.equal(modelConfig.routingType, 'dense');
  assert.equal(modelConfig.attentionMechanism, 'hybrid_linear');
  assert.equal(modelConfig.contextLength, 262144);

  app.applyPreset('qwen3.6_35b_a3b');
  modelConfig = app.hooks.buildEffectiveModelConfig();
  assert.equal(modelConfig.routingType, 'moe');
  assert.equal(modelConfig.activeParamsB, 3);
  assert.equal(modelConfig.attentionMechanism, 'hybrid_linear');

  app.applyPreset('kimi_k2.5');
  modelConfig = app.hooks.buildEffectiveModelConfig();
  assert.equal(modelConfig.routingType, 'moe');
  assert.equal(modelConfig.attentionMechanism, 'mla');
  assert.equal(modelConfig.hasVision, true);

  app.applyPreset('kimi_k3');
  modelConfig = app.hooks.buildEffectiveModelConfig();
  assert.equal(modelConfig.totalParamsB, 2800);
  assert.equal(modelConfig.routingType, 'moe');
  assert.equal(modelConfig.numExperts, 896);
  assert.equal(modelConfig.activeExperts, 16);
  // Moonshot's published config: 104B active, 93 layers, 1M context.
  assert.equal(modelConfig.activeParamsB, 104);
  assert.equal(modelConfig.numLayers, 93);
  assert.equal(modelConfig.attentionMechanism, 'hybrid_linear');
  assert.equal(modelConfig.architectureType, 'multimodal_transformer');
  assert.equal(modelConfig.contextLength, 1048576);
  assert.equal(modelConfig.specStatus, 'verified');

  app.applyPreset('glm5_1');
  modelConfig = app.hooks.buildEffectiveModelConfig();
  assert.equal(modelConfig.routingType, 'moe');
  assert.equal(modelConfig.activeParamsB, 40);
  assert.equal(modelConfig.attentionMechanism, 'mla');

  app.applyPreset('minimax_m2.5');
  modelConfig = app.hooks.buildEffectiveModelConfig();
  assert.equal(modelConfig.routingType, 'moe');
  assert.equal(modelConfig.activeParamsB, 10);
  assert.equal(modelConfig.numExperts, 256);

  app.applyPreset('minimax_m2.7');
  modelConfig = app.hooks.buildEffectiveModelConfig();
  assert.equal(modelConfig.routingType, 'moe');
  assert.equal(modelConfig.activeParamsB, 10);
  assert.equal(modelConfig.contextLength, 204800);
});

test('current Localmaxxing leaders have first-class architecture presets', () => {
  const app = loadApp();

  app.applyPreset('gemma4_26b_a4b');
  let model = app.hooks.buildEffectiveModelConfig();
  assert.equal(model.hfId, 'google/gemma-4-26B-A4B');
  assert.equal(model.totalParamsB, 25.2);
  assert.equal(model.activeParamsB, 3.8);
  assert.equal(model.numExperts, 128);
  assert.equal(model.activeExperts, 8);
  assert.equal(model.fullAttentionLayers, 5);
  assert.equal(model.useMTP, true);
  assert.equal(model.specStatus, 'verified');

  app.applyPreset('gemma4_12b');
  model = app.hooks.buildEffectiveModelConfig();
  assert.equal(model.numLayers, 48);
  assert.equal(model.fullAttentionLayers, 8);
  assert.equal(model.numKVHeads, 8);
  assert.equal(model.hasVision, true);

  app.applyPreset('gemma4_e4b');
  model = app.hooks.buildEffectiveModelConfig();
  assert.equal(model.numLayers, 42);
  assert.equal(model.fullAttentionLayers, 7);

  app.applyPreset('gemma4_e2b');
  model = app.hooks.buildEffectiveModelConfig();
  assert.equal(model.numLayers, 35);
  assert.equal(model.fullAttentionLayers, 7);

  app.applyPreset('deepseek_v4_flash');
  model = app.hooks.buildEffectiveModelConfig();
  assert.equal(model.totalParamsB, 284);
  assert.equal(model.activeParamsB, 13);
  assert.equal(model.contextLength, 1048576);

  app.applyPreset('deepseek_v4_flash_reap_180b');
  model = app.hooks.buildEffectiveModelConfig();
  assert.equal(model.totalParamsB, 180);
  assert.equal(model.numExperts, 160);
  assert.equal(model.activeExperts, 6);
  assert.equal(model.specStatus, 'derived');

  app.applyPreset('deepseek_v4_pro');
  model = app.hooks.buildEffectiveModelConfig();
  assert.equal(model.totalParamsB, 1600);
  assert.equal(model.activeParamsB, 49);
  assert.equal(model.numExperts, 384);

  app.applyPreset('minimax_m3');
  model = app.hooks.buildEffectiveModelConfig();
  assert.equal(model.totalParamsB, 428);
  assert.equal(model.activeParamsB, 23);
  assert.equal(model.architectureType, 'multimodal_transformer');
  assert.equal(model.contextLength, 1048576);

  app.applyPreset('nemotron3_super_120b_a12b');
  model = app.hooks.buildEffectiveModelConfig();
  assert.equal(model.totalParamsB, 120);
  assert.equal(model.activeParamsB, 12);
  assert.equal(model.architectureType, 'hybrid_ssm_transformer');
  assert.equal(model.numExperts, 512);

  app.applyPreset('qwen3_coder_next');
  model = app.hooks.buildEffectiveModelConfig();
  assert.equal(model.totalParamsB, 80);
  assert.equal(model.activeParamsB, 3);
  assert.equal(model.numExperts, 512);

  app.applyPreset('gpt_oss_120b');
  model = app.hooks.buildEffectiveModelConfig();
  assert.equal(model.routingType, 'moe');
  assert.equal(model.activeParamsB, 5.1);
});

test('versioned Localmaxxing snapshot contains a broad catalog and strict gold cases', () => {
  const source = fs.readFileSync(process.env.ML_BOTTLENECK_TEST_SNAPSHOT || new URL('../data/localmaxxing-snapshot.js', import.meta.url), 'utf8');
  const match = source.match(/Object\.freeze\(([\s\S]+)\);\s*$/);
  assert.ok(match, 'snapshot should be a single frozen JSON payload');
  const snapshot = JSON.parse(match[1]);

  assert.ok(snapshot.models.length >= 500, `catalog had ${snapshot.models.length} models`);
  assert.ok(snapshot.goldCases.length >= 75, `gold set had ${snapshot.goldCases.length} cases`);
  assert.ok(snapshot.models.some(model => model.hfId === 'google/gemma-4-26B-A4B'));
  assert.ok(snapshot.models.some(model => model.hfId === 'deepseek-ai/DeepSeek-V4-Flash'));
  for (const reference of snapshot.goldCases) {
    assert.equal(reference.batchSize, 1);
    assert.ok(reference.command.length > 0);
    assert.ok(reference.presetKey && reference.hardwareTemplate && reference.runtimeKey && reference.quantKey);
    assert.ok(reference.observedTokS > 0);
  }
});

test('gold-case projection separates the physical roofline from runtime efficiency', () => {
  const app = loadApp();
  const projection = app.hooks.calculateGoldCaseProjection({
    id: 'fixture',
    presetKey: 'qwen3.6_27b',
    hfId: 'Qwen/Qwen3.6-27B',
    model: 'Qwen3.6-27B',
    hardwareTemplate: 'RTX 3090',
    hardware: 'RTX 3090',
    deviceCount: 1,
    memoryGB: 24,
    runtimeKey: 'llama_cpp',
    engine: 'llama.cpp',
    quantKey: 'q4',
    quantization: 'Q4_K_M',
    contextLength: 8192,
    observedTokS: 39,
    reproducibility: 7
  });

  assert.ok(projection.physicalTokS >= projection.latencyBoundTokS);
  assert.ok(projection.latencyBoundTokS > projection.genericTokS);
  assert.ok(projection.genericTokS > 0);
  assert.ok(Number.isFinite(projection.observedToPhysical));
});

test('DeepSeek R1 still separates resident and active weights under overflow', () => {
  const app = loadApp();
  app.hooks.setDevices([cloneTemplate(app.hooks, 'H100')]);
  setLlmDefaults(app, {
    preset: 'deepseek_r1',
    quant: 'int8',
    framework: 'tensorrt_llm',
    strategy: 'pipeline',
    batchSize: 1,
    seqLength: 2048
  });

  const [metric] = app.hooks.calculateMetrics();

  assert.equal(metric.hasOverflow, true);
  // Q8_0 is 8.5 bits per weight on disk (block scales): 671B -> ~713 GB, matching the published GGUF size.
  assert.ok(metric.modelSizeGB > 705 && metric.modelSizeGB < 720, `resident size was ${metric.modelSizeGB}`);
  assert.ok(metric.activeModelSizeGB > 30 && metric.activeModelSizeGB < 45, `active size was ${metric.activeModelSizeGB}`);
});

test('AUTO strategy prefers tensor parallelism for dual 4090 interactive inference on a NCCL engine', () => {
  const app = loadApp();
  app.hooks.setDevices([
    cloneTemplate(app.hooks, 'RTX 4090', 1, 'RTX 4090 #1'),
    cloneTemplate(app.hooks, 'RTX 4090', 2, 'RTX 4090 #2')
  ]);
  setLlmDefaults(app, {
    preset: 'llama3_8b',
    quant: 'q4',
    framework: 'tensorrt_llm',
    strategy: 'auto',
    batchSize: 1,
    seqLength: 2048
  });
  assert.equal(app.hooks.findOptimalStrategy().strategy, 'tensor');

  // AUTO runtime on consumer cards is llama.cpp, whose `-sm row` reduces
  // over PCIe copies; for an 8B that fits on one card the collective cost
  // matches the halved weight read, so one request per device wins.
  app.setValue('runtimeFramework', 'auto');
  const llamaResult = app.hooks.findOptimalStrategy();
  assert.ok(['data', 'pipeline'].includes(llamaResult.strategy), `llama.cpp AUTO chose ${llamaResult.strategy}`);
  const tensorRow = llamaResult.results.find(row => row.strategy === 'tensor');
  assert.ok(tensorRow.valid, 'llama.cpp row split is offered as a valid tensor strategy');
});

test('decode-rate calibration stays in realistic benchmark-backed ranges', () => {
  const app = loadApp();
  app.hooks.setDevices([cloneTemplate(app.hooks, 'RTX 4090')]);
  setLlmDefaults(app, {
    preset: 'llama3_8b',
    quant: 'q4',
    framework: 'llama_cpp',
    strategy: 'pipeline',
    batchSize: 1,
    seqLength: 2048
  });
  const llamaCppRate = app.hooks.calculateMetrics()[0].decodeTokensPerSecond;

  app.setValue('runtimeFramework', 'tensorrt_llm');
  const tensorRtRate = app.hooks.calculateMetrics()[0].decodeTokensPerSecond;

  assert.ok(llamaCppRate > 100 && llamaCppRate < 220, `llama.cpp rate was ${llamaCppRate}`);
  assert.ok(tensorRtRate > llamaCppRate, `TensorRT-LLM ${tensorRtRate} was not faster than llama.cpp ${llamaCppRate}`);
  assert.ok(tensorRtRate < 260, `TensorRT-LLM rate was ${tensorRtRate}`);

  app.hooks.setDevices([
    cloneTemplate(app.hooks, 'H100', 1, 'H100 #1'),
    cloneTemplate(app.hooks, 'H100', 2, 'H100 #2')
  ]);
  setLlmDefaults(app, {
    preset: 'llama3.3_70b',
    quant: 'fp8',
    framework: 'tensorrt_llm',
    strategy: 'tensor',
    batchSize: 1,
    seqLength: 500
  });
  const h100Metrics = app.hooks.calculateMetrics();
  const systemRate = app.hooks.calculateSystemRateFromDeviceRates(
    h100Metrics.map(metric => metric.decodeTokensPerSecond),
    'tensor',
    1,
    app.hooks.getDevices()
  );

  assert.ok(systemRate > 35 && systemRate < 80, `2x H100 system rate was ${systemRate}`);
});

test('benchmark data remains normalized and official references win first', () => {
  const app = loadApp();
  const benchmarkData = app.hooks.getBenchmarkData();

  assert.ok(benchmarkData.length > 20);
  assert.ok(benchmarkData.every(row => row.source.startsWith('https://')));
  assert.ok(benchmarkData.some(row => row.model === 'Llama 3.3 70B' && row.framework === 'NVIDIA NIM'));
  assert.ok(benchmarkData.some(row => row.hardware === '8 x MI355X (aggregate)' && row.framework === 'AMD MaxText'));
  assert.ok(benchmarkData.some(row => row.model === 'Qwen 3.6 35B A3B' && row.hardware === 'SWE-bench Verified' && row.tokenRateSingle === '73.4%'));
  assert.ok(benchmarkData.some(row => row.model === 'MiniMax M2.7 229B A10B' && row.hardware === 'Terminal Bench 2' && row.tokenRateSingle === '57.0%'));
  assert.ok(benchmarkData.some(row => row.model === 'GLM 5.1' && row.hardware === 'SWE-Bench Pro' && row.tokenRateSingle === '58.4%'));
  assert.ok(benchmarkData.some(row => row.model === 'Qwen 3.6 35B A3B' && row.framework === 'SGLang' && row.tokenRateSingle === '216.45 tok/s'));
  assert.ok(benchmarkData.some(row => row.model === 'DeepSeek R1 Distill Qwen 32B' && row.framework === 'MLX' && row.tokenRateSingle === '11.96 t/s'));
  assert.equal(app.hooks.getBenchmarkSourceTier('https://huggingface.co/Qwen/Qwen3.6-35B-A3B'), 2);
  assert.equal(app.hooks.getBenchmarkSourceTier('https://x.com/royjossfolk'), 1);

  app.hooks.setDevices([
    cloneTemplate(app.hooks, 'H100', 1, 'H100 #1'),
    cloneTemplate(app.hooks, 'H100', 2, 'H100 #2')
  ]);
  setLlmDefaults(app, {
    preset: 'llama3.3_70b',
    quant: 'fp8',
    framework: 'tensorrt_llm',
    strategy: 'tensor',
    batchSize: 1,
    seqLength: 500
  });

  const matches = app.hooks.findBenchmarkMatches(app.hooks.buildEffectiveModelConfig(), app.hooks.getDevices());
  assert.ok(matches.length > 0);
  assert.equal(matches[0].source.includes('docs.nvidia.com'), true);
});

test('community throughput rows are usable references without becoming official evidence', () => {
  const app = loadApp();
  const benchmarkData = app.hooks.getBenchmarkData();
  const qwenFp8Row = benchmarkData.find(row =>
    row.model === 'Qwen 3.6 35B A3B' &&
    row.framework === 'SGLang' &&
    row.tokenRateSingle === '216.45 tok/s'
  );

  assert.ok(qwenFp8Row);
  assert.equal(app.hooks.isThroughputBenchmarkRow(qwenFp8Row), true);
  assert.equal(qwenFp8Row.source, 'https://x.com/royjossfolk');
  assert.equal(app.hooks.getBenchmarkSourceTier(qwenFp8Row.source), 1);

  app.hooks.setDevices([cloneTemplate(app.hooks, 'H100')]);
  setLlmDefaults(app, {
    preset: 'qwen3.6_35b_a3b',
    quant: 'fp8',
    framework: 'sglang',
    strategy: 'pipeline',
    batchSize: 1,
    seqLength: 2048
  });
  const { metrics, systemRate } = getSystemResult(app, 'pipeline');
  const alignment = app.hooks.getBenchmarkAlignmentSummary(app.hooks.buildEffectiveModelConfig(), app.hooks.getDevices(), metrics, systemRate);

  assert.ok(alignment.some(row => row.source === 'https://x.com/royjossfolk'));
  assert.ok(alignment.every(row => row.sourceTier === 1));
});

test('validation matrix stays inside broad benchmark-justified ranges', () => {
  const app = loadApp();
  const m4Pro = buildCustomDevice({ name: 'M4 Pro 48GB', memoryGB: 48, localBandwidthGBps: 273 });

  const cases = [
    {
      name: 'Qwen 7B 8-bit on M4 Pro tracks community MLX reports',
      devices: [m4Pro],
      preset: 'qwen2.5_7b',
      quant: 'int8',
      framework: 'mlx',
      strategy: 'pipeline',
      seqLength: 2048,
      minRate: 20,
      maxRate: 45,
      maxMemoryUtilization: 35
    },
    {
      name: 'DeepSeek R1 Distill Qwen 32B 4-bit on M4 Pro is in the low-teens',
      devices: [m4Pro],
      preset: 'deepseek_r1_distill_32b',
      quant: 'q4',
      framework: 'mlx',
      strategy: 'pipeline',
      seqLength: 2048,
      minRate: 8,
      maxRate: 18,
      maxMemoryUtilization: 70
    },
    {
      // 27.8B x 0.54 B/param = 15 GB per token; 546 GB/s peak caps a
      // non-speculative decode at ~36 tok/s. Community 35-57 tok/s reports
      // include MTP self-speculation, which the planner models separately.
      name: 'Qwen 3.5 27B Q4 on M4 Max sits below its 36 tok/s bandwidth roofline',
      devices: [cloneTemplate(app.hooks, 'Mac M4 Max (128)')],
      preset: 'qwen3.5_27b',
      quant: 'q4',
      framework: 'mlx',
      strategy: 'pipeline',
      seqLength: 2048,
      minRate: 20,
      maxRate: 36,
      maxMemoryUtilization: 30
    },
    {
      // 37 GB of Q8 weights plus a 240K KV window do not fit 24 GB, so
      // llama.cpp parks routed experts of roughly half the layers in system
      // RAM (--n-cpu-moe). Each token then streams only its active experts
      // (~0.5 GB) from RAM, which keeps this in the tens of tok/s rather
      // than the single digits a whole-layer spill would give.
      name: 'Qwen 3.5 35B A3B Q8 on RTX 3090 long context reflects expert-offload drag',
      devices: [cloneTemplate(app.hooks, 'RTX 3090')],
      preset: 'qwen3.5_35b_a3b',
      quant: 'int8',
      framework: 'llama_cpp',
      strategy: 'pipeline',
      seqLength: 240000,
      minRate: 10,
      maxRate: 55,
      minMemoryUtilization: 100,
      expectOverflow: true
    },
    {
      name: 'Qwen 3.5 27B Q4 on RTX 3090 at 262K reflects KV-cache spill over PCIe',
      devices: [cloneTemplate(app.hooks, 'RTX 3090')],
      preset: 'qwen3.5_27b',
      quant: 'q4',
      framework: 'llama_cpp',
      strategy: 'pipeline',
      seqLength: 262144,
      minRate: 4,
      maxRate: 15,
      minMemoryUtilization: 100,
      minDecodeKvCacheGB: 10
    },
    {
      name: 'MiniMax M2.5 FP8 on 4x H200 remains a high-throughput datacenter setup',
      devices: [1, 2, 3, 4].map(id => cloneTemplate(app.hooks, 'H200', id, `H200 #${id}`)),
      preset: 'minimax_m2.5',
      quant: 'fp8',
      framework: 'vllm',
      strategy: 'tensor',
      batchSize: 8,
      seqLength: 4096,
      minRate: 400,
      maxRate: 3000,
      maxMemoryUtilization: 80
    },
    {
      name: 'GLM 5.1 FP8 needs ten 80GB H100s to fit without overflow',
      devices: Array.from({ length: 10 }, (_, index) => cloneTemplate(app.hooks, 'H100', index + 1, `H100 #${index + 1}`)),
      preset: 'glm5_1',
      quant: 'fp8',
      framework: 'vllm',
      strategy: 'tensor',
      batchSize: 8,
      seqLength: 4096,
      minRate: 100,
      maxRate: 2500,
      maxMemoryUtilization: 100
    }
  ];

  for (const testCase of cases) {
    app.hooks.setDevices(testCase.devices.map(device => ({ ...device, computeTFlops: { ...device.computeTFlops } })));
    setLlmDefaults(app, {
      preset: testCase.preset,
      quant: testCase.quant,
      framework: testCase.framework,
      strategy: testCase.strategy,
      batchSize: testCase.batchSize || 1,
      seqLength: testCase.seqLength
    });

    const { metrics, systemRate } = getSystemResult(app, testCase.strategy);
    // systemRate is per sequence; batched cases are judged on the aggregate
    // throughput the batch delivers (batch x per-sequence rate).
    const throughput = systemRate * (testCase.batchSize || 1);
    assert.ok(throughput >= testCase.minRate && throughput <= testCase.maxRate, `${testCase.name}: ${throughput} tok/s`);
    const maxMemory = Math.max(...metrics.map(metric => metric.memoryUtilization));
    if (testCase.maxMemoryUtilization !== undefined) {
      assert.ok(maxMemory <= testCase.maxMemoryUtilization, `${testCase.name}: memory ${maxMemory}%`);
    }
    if (testCase.minMemoryUtilization !== undefined) {
      assert.ok(maxMemory >= testCase.minMemoryUtilization, `${testCase.name}: memory ${maxMemory}%`);
    }
    if (testCase.expectOverflow !== undefined) {
      assert.equal(metrics.some(metric => metric.hasOverflow), testCase.expectOverflow, testCase.name);
    }
    if (testCase.minDecodeKvCacheGB !== undefined) {
      assert.ok(Math.max(...metrics.map(metric => metric.decodeKvCacheGB || 0)) >= testCase.minDecodeKvCacheGB, testCase.name);
    }
  }
});

test('quantization and sharding monotonic checks catch obvious regressions', () => {
  const app = loadApp();
  app.hooks.setDevices([cloneTemplate(app.hooks, 'Mac M4 Max (128)')]);
  setLlmDefaults(app, { preset: 'qwen3.5_27b', quant: 'q4', framework: 'mlx', strategy: 'pipeline' });
  const q4 = getSystemResult(app, 'pipeline');

  app.setValue('quantizationType', 'int8');
  const int8 = getSystemResult(app, 'pipeline');

  app.setValue('quantizationType', 'float16');
  const float16 = getSystemResult(app, 'pipeline');

  assert.ok(q4.metrics[0].modelSizeGB < int8.metrics[0].modelSizeGB);
  assert.ok(int8.metrics[0].modelSizeGB < float16.metrics[0].modelSizeGB);
  assert.ok(q4.systemRate > int8.systemRate);
  assert.ok(int8.systemRate > float16.systemRate);

  app.hooks.setDevices([cloneTemplate(app.hooks, 'H100')]);
  setLlmDefaults(app, { preset: 'qwen3.6_35b_a3b', quant: 'fp8', framework: 'sglang', strategy: 'pipeline' });
  const singleH100 = getSystemResult(app, 'pipeline').systemRate;

  app.hooks.setDevices([1, 2, 3, 4].map(id => cloneTemplate(app.hooks, 'H100', id, `H100 #${id}`)));
  setLlmDefaults(app, { preset: 'qwen3.6_35b_a3b', quant: 'fp8', framework: 'sglang', strategy: 'tensor' });
  const fourH100 = getSystemResult(app, 'tensor').systemRate;

  // Batch-1 tensor parallelism shards the ~3 GB weight read four ways but
  // every GPU still launches every layer's kernels and pays each all-reduce,
  // so a 3B-active MoE gains only modestly (the weight read is already
  // ~1 ms of a ~4-5 ms step). Linear scaling would be a zero-overhead fantasy.
  assert.ok(fourH100 > singleH100 * 1.03, `4x H100 ${fourH100} should beat 1x H100 ${singleH100}`);
  assert.ok(fourH100 < singleH100 * 4, `4x H100 ${fourH100} cannot exceed linear scaling of 1x ${singleH100}`);
});

test('deterministic config fuzzing keeps metrics finite and UI output sane', () => {
  const app = loadApp();
  const presets = ['llama3_8b', 'qwen3.5_27b', 'qwen3.6_35b_a3b', 'kimi_k2.5', 'minimax_m2.7', 'glm5_1', 'deepseek_r1_distill_32b'];
  const quantizations = ['q4', 'int8', 'fp8', 'float16'];
  const frameworks = ['auto', 'llama_cpp', 'mlx', 'vllm', 'sglang', 'tensorrt_llm', 'exo'];
  const strategies = ['auto', 'pipeline', 'tensor', 'expert'];
  const seqLengths = [256, 2048, 8192, 32768, 262144];
  const batchSizes = [1, 2, 4, 8];
  const deviceSets = [
    () => [cloneTemplate(app.hooks, 'RTX 4090')],
    () => [cloneTemplate(app.hooks, 'H100')],
    () => [cloneTemplate(app.hooks, 'Mac M4 Max (128)')],
    () => [1, 2].map(id => cloneTemplate(app.hooks, 'RTX 4090', id, `RTX 4090 #${id}`)),
    () => [1, 2, 3, 4].map(id => cloneMacClusterNode(app.hooks, id))
  ];

  let seed = 20260419;
  const next = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed;
  };
  const pick = values => values[next() % values.length];

  for (let i = 0; i < 96; i += 1) {
    const preset = pick(presets);
    const quant = pick(quantizations);
    const framework = pick(frameworks);
    const strategy = pick(strategies);
    const seqLength = pick(seqLengths);
    const batchSize = pick(batchSizes);
    const devices = pick(deviceSets)();

    app.hooks.setDevices(devices);
    setLlmDefaults(app, { preset, quant, framework, strategy, batchSize, seqLength });

    const { metrics, systemRate } = getSystemResult(app);
    assert.equal(metrics.length, devices.length, `case ${i}: metric count`);
    assertFiniteNumber(systemRate, `case ${i} system rate`);
    assert.ok(systemRate >= 0 && systemRate < 1_000_000, `case ${i}: unreasonable rate ${systemRate}`);

    for (const [metricIndex, metric] of metrics.entries()) {
      for (const key of ['memoryUtilization', 'prefillTokensPerSecond', 'decodeTokensPerSecond', 'modelSizeGB', 'activeModelSizeGB', 'effectiveBandwidthGBps']) {
        assertFiniteNumber(metric[key], `case ${i} metric ${metricIndex} ${key}`);
      }
      assert.ok(metric.memoryUtilization >= 0, `case ${i}: negative memory utilization`);
      assert.ok(metric.decodeTokensPerSecond >= 0, `case ${i}: negative decode rate`);
    }

    app.hooks.updateSystemAnalysis();
    const html = app.elements.get('systemAnalysis').innerHTML;
    assert.doesNotMatch(html, /NaN|undefined/, `case ${i}: rendered invalid text for ${preset}/${quant}/${framework}`);
  }
});

test('long-context decode accounts for KV-cache bytes in the active working set', () => {
  const app = loadApp();
  app.hooks.setDevices([cloneTemplate(app.hooks, 'RTX 3090')]);
  setLlmDefaults(app, {
    preset: 'qwen3.5_27b',
    quant: 'q4',
    framework: 'llama_cpp',
    strategy: 'pipeline',
    batchSize: 1,
    seqLength: 2048
  });
  const shortContext = getSystemResult(app, 'pipeline');

  app.setValue('promptTokens', 262143);
  app.setValue('outputTokens', 1);
  app.setValue('seqLength', 262144);
  const longContext = getSystemResult(app, 'pipeline');

  assert.ok(longContext.metrics[0].decodeKvCacheGB > shortContext.metrics[0].decodeKvCacheGB * 100);
  assert.ok(longContext.metrics[0].activeModelSizeGB > shortContext.metrics[0].activeModelSizeGB);
  assert.ok(longContext.systemRate < shortContext.systemRate);
});

test('TurboQuant reduces KV-cache memory without shrinking model weights', () => {
  const app = loadApp();
  app.hooks.setDevices([cloneTemplate(app.hooks, 'RTX 3090')]);
  setLlmDefaults(app, {
    preset: 'qwen3.5_27b',
    quant: 'float16',
    framework: 'llama_cpp',
    strategy: 'pipeline',
    batchSize: 1,
    seqLength: 262144
  });
  const baseline = getSystemResult(app, 'pipeline');

  app.setValue('kvCacheCompression', 'turboquant_3_5');
  const turboQuant = getSystemResult(app, 'pipeline');
  const compressionProfile = app.hooks.getKVCacheCompressionProfile(turboQuant.modelConfig, 2);

  assert.equal(compressionProfile.bitsPerChannel, 3.5);
  assert.ok(turboQuant.metrics[0].decodeKvCacheGB < baseline.metrics[0].decodeKvCacheGB * 0.25);
  assert.equal(turboQuant.metrics[0].modelSizeGB, baseline.metrics[0].modelSizeGB);
  assert.ok(turboQuant.systemRate > baseline.systemRate);
});

test('hardware templates include corrected RTX PRO 6000 and 5090 SOC options', () => {
  const app = loadApp();
  const pro6000 = app.hooks.DEVICE_TEMPLATES['RTX PRO 6000 Blackwell'];
  const soc5090 = app.hooks.DEVICE_TEMPLATES['RTX 5090 SUPRIM SOC'];

  assert.equal(pro6000.memoryGB, 96);
  assert.equal(pro6000.localBandwidthGBps, 1792);
  assert.equal(pro6000.pcieGeneration, 5);
  assert.equal(pro6000.pcieLanes, 16);

  assert.equal(soc5090.memoryGB, 32);
  assert.equal(soc5090.localBandwidthGBps, 1792);
  // 21760 CUDA cores at MSI's 2.565 GHz boost, 16x shader FP32 for dense FP4.
  assert.equal(soc5090.computeTFlops.q4, 1786.1);
});

test('current and exotic hardware presets use first-party capacity and bandwidth specs', () => {
  const app = loadApp();
  const { DEVICE_TEMPLATES: hardware } = app.hooks;

  assert.equal(hardware.B200.memoryGB, 180);
  assert.equal(hardware.B200.localBandwidthGBps, 8000);
  assert.equal(hardware.B300.memoryGB, 288);
  assert.equal(hardware.H100.memoryGB, 80);
  assert.equal(hardware['RTX 6000'].localBandwidthGBps, 960);
  assert.equal(hardware['NVIDIA DGX Station (GB300)'].memoryGB, 252);
  assert.equal(hardware['NVIDIA DGX Station (GB300)'].hostMemoryGB, 496);
  assert.equal(hardware['AMD MI355X'].computeTFlops.float16, 2500);
  assert.equal(hardware['AWS Trainium2 (trn2.xlarge)'].memoryGB, 96);
  assert.equal(hardware['AWS Trainium3'].localBandwidthGBps, 4900);
  assert.equal(hardware['Google TPU7x (Ironwood)'].memoryGB, 192);
  assert.equal(hardware['Mac M5 Max (128)'].localBandwidthGBps, 614);
  assert.equal(hardware['Intel Gaudi3'].localBandwidthGBps, 3700);
  assert.equal(hardware['Cerebras WSE-3'].hidden, true);
});

test('measured-result importer recognizes common nested fields without mutating the plan', () => {
  const app = loadApp();
  const imported = app.hooks.parseMeasuredResultPayload({
    id: 'run-42',
    result: { tokens_per_second: 42.5 },
    configuration: {
      model: { id: 'kimi-k3' },
      hardware: '2x NVIDIA RTX 5090',
      engine: 'llama.cpp CUDA',
      quantization: 'Q4_K_M',
      context_length: 32768,
      engine_flags: ['-ngl', '999']
    }
  });

  assert.equal(imported.observedTokS, 42.5);
  assert.equal(imported.modelPreset, 'kimi_k3');
  assert.equal(imported.hardware.length, 1);
  assert.equal(imported.hardware[0].template, 'RTX 5090');
  assert.equal(imported.hardware[0].count, 2);
  assert.equal(imported.runtimeFramework, 'llama_cpp');
  assert.equal(imported.quantizationType, 'q4');
  assert.equal(imported.contextLength, 32768);
  assert.deepEqual(Array.from(imported.engineFlags), ['-ngl', '999']);
  assert.equal(imported.hasConfiguration, true);
  assert.equal(app.hooks.parseMeasuredResultPayload({ tokSOut: 1, context: 65536 }).contextLength, 65536);
  assert.throws(() => app.hooks.parseMeasuredResultPayload([]), /must be an object/);
});

test('official task-score benchmark rows render but stay out of throughput matching', () => {
  const app = loadApp();
  const benchmarkData = app.hooks.getBenchmarkData();
  const taskScoreRow = benchmarkData.find(row => row.model === 'Qwen 3.6 35B A3B' && row.hardware === 'SWE-bench Verified');
  const throughputRow = benchmarkData.find(row => row.model === 'Llama 3.1 8B' && row.framework === 'NVIDIA NIM');

  assert.ok(taskScoreRow);
  assert.ok(throughputRow);
  assert.equal(app.hooks.isThroughputBenchmarkRow(taskScoreRow), false);
  assert.equal(app.hooks.isThroughputBenchmarkRow(throughputRow), true);

  app.hooks.setDevices([{
    ...cloneTemplate(app.hooks, 'H100', 1, 'SWE-bench Verified'),
    name: 'SWE-bench Verified',
    template: 'SWE-bench Verified'
  }]);
  app.applyPreset('qwen3.6_35b_a3b');
  app.setValue('quantizationType', 'Official eval');

  const matches = app.hooks.findBenchmarkMatches(app.hooks.buildEffectiveModelConfig(), app.hooks.getDevices());
  assert.ok(matches.every(row => app.hooks.isThroughputBenchmarkRow(row)));
});

test('hardware editor shows one selected device with a position indicator across all devices', () => {
  const app = loadApp();
  app.hooks.setDevices([
    cloneTemplate(app.hooks, 'RTX 4090', 1, 'Primary 4090'),
    cloneTemplate(app.hooks, 'H100', 2, 'Second H100')
  ]);

  app.hooks.updateDeviceDisplay();
  let html = app.elements.get('devices').innerHTML;
  let metaHtml = app.elements.get('hardwareHeadMeta').innerHTML;
  assert.equal(app.hooks.getSelectedDeviceId(), 1);
  assert.equal((html.match(/Advanced hardware settings/g) || []).length, 1);
  assert.equal((html.match(/class="device /g) || []).length, 1);
  assert.match(html, /NVIDIA RTX 4090/);
  assert.match(html, /NVIDIA H100/);
  assert.match(metaHtml, /Editing device 1 of 2/);
  assert.doesNotMatch(html, /<details class="hardware-advanced" open>/);

  app.hooks.selectDevice(2);
  html = app.elements.get('devices').innerHTML;
  metaHtml = app.elements.get('hardwareHeadMeta').innerHTML;
  assert.equal(app.hooks.getSelectedDeviceId(), 2);
  assert.equal((html.match(/Advanced hardware settings/g) || []).length, 1);
  assert.match(html, /NVIDIA H100/);
  assert.match(metaHtml, /Editing device 2 of 2/);

  app.hooks.addDevice();
  html = app.elements.get('devices').innerHTML;
  metaHtml = app.elements.get('hardwareHeadMeta').innerHTML;
  assert.equal(app.hooks.getDevices().length, 3);
  assert.equal(app.hooks.getSelectedDeviceId(), 3);
  assert.match(metaHtml, /Editing device 3 of 3/);
  assert.match(html, /value="Device 3"/);
  assert.equal((html.match(/Advanced hardware settings/g) || []).length, 1);

  app.hooks.updateDevice(3, 'template', 'Custom');
  html = app.elements.get('devices').innerHTML;
  assert.match(html, /<details class="hardware-advanced" open>/);
});

test('benchmark rate parser handles approximate and ranged values', () => {
  const app = loadApp();

  assert.equal(app.hooks.parseBenchmarkRate('~32 t/s'), 32);
  assert.equal(app.hooks.parseBenchmarkRate('96-100 t/s'), 98);
  assert.equal(app.hooks.parseBenchmarkRate('10,907 t/s'), 10907);
  assert.equal(app.hooks.parseBenchmarkRate(''), null);
});

test('benchmark parser filters malformed rows and keeps valid https sources', () => {
  const app = loadApp();
  const parsed = app.hooks.parseBenchmarkData(`Model\tQuantization\tFramework\tHardware\tBatch Size\tSequence Length\tToken Rate (Batch)\tToken Rate (Single)\tSource
Bad Row\tQ4\tllama.cpp\t\t1\t2048\t\t140 t/s\thttps://example.com
Valid Model\tQ4\tllama.cpp\tRTX 4090\t1\t2048\t\t140 t/s\thttps://example.com
Missing Source\tQ4\tllama.cpp\tRTX 4090\t1\t2048\t\t140 t/s\tnot-a-url`);

  assert.equal(parsed.length, 1);
  assert.equal(parsed[0].model, 'Valid Model');
});

test('scenario preset builds four-node Thunderbolt 5 RDMA Apple cluster', () => {
  const app = loadApp();
  app.hooks.loadScenarioPreset('m3_ultra_x4_tb5_rdma');

  const devices = app.hooks.getDevices();
  assert.equal(devices.length, 4);
  assert.ok(devices.every(device => device.interconnectType === 'thunderbolt5_rdma'));
  assert.ok(devices.every(device => device.networkBandwidthGBps === 40));
});

test('EXO decode coordination materially reduces multi-node synthetic throughput', () => {
  const app = loadApp();
  app.hooks.setDevices([
    cloneMacClusterNode(app.hooks, 1),
    cloneMacClusterNode(app.hooks, 2),
    cloneMacClusterNode(app.hooks, 3),
    cloneMacClusterNode(app.hooks, 4)
  ]);
  setLlmDefaults(app, {
    preset: 'qwen3_235b_moe',
    quant: 'int8',
    framework: 'exo',
    strategy: 'tensor',
    batchSize: 1,
    seqLength: 2048
  });

  const metrics = app.hooks.calculateMetrics();
  const systemRate = app.hooks.calculateSystemRateFromDeviceRates(
    metrics.map(metric => metric.decodeTokensPerSecond),
    'tensor',
    1,
    app.hooks.getDevices()
  );

  assert.ok(metrics[0].decodeCoordinationTimeMs >= 20);
  // 94 MoE layers cost ~20 ms of fixed per-layer time on every node plus
  // ~20 ms of cross-node coordination; sharding the 23 GB Q8 weight read
  // four ways cannot recover that, so 4 nodes land in the high teens.
  assert.ok(systemRate > 12 && systemRate < 40, `4-node EXO rate was ${systemRate}`);
});

test('Thunderbolt 5 RDMA materially outperforms standard Thunderbolt 5 for EXO clusters', () => {
  const app = loadApp();

  app.hooks.setDevices([
    cloneMacClusterNode(app.hooks, 1, { bandwidth: 10, interconnectType: 'thunderbolt5' }),
    cloneMacClusterNode(app.hooks, 2, { bandwidth: 10, interconnectType: 'thunderbolt5' }),
    cloneMacClusterNode(app.hooks, 3, { bandwidth: 10, interconnectType: 'thunderbolt5' }),
    cloneMacClusterNode(app.hooks, 4, { bandwidth: 10, interconnectType: 'thunderbolt5' })
  ]);
  setLlmDefaults(app, {
    preset: 'qwen3_235b_moe',
    quant: 'int8',
    framework: 'exo',
    strategy: 'tensor',
    batchSize: 1,
    seqLength: 2048
  });
  let metrics = app.hooks.calculateMetrics();
  const tb5Rate = app.hooks.calculateSystemRateFromDeviceRates(metrics.map(metric => metric.decodeTokensPerSecond), 'tensor', 1, app.hooks.getDevices());

  app.hooks.setDevices([
    cloneMacClusterNode(app.hooks, 1),
    cloneMacClusterNode(app.hooks, 2),
    cloneMacClusterNode(app.hooks, 3),
    cloneMacClusterNode(app.hooks, 4)
  ]);
  metrics = app.hooks.calculateMetrics();
  const rdmaRate = app.hooks.calculateSystemRateFromDeviceRates(metrics.map(metric => metric.decodeTokensPerSecond), 'tensor', 1, app.hooks.getDevices());

  assert.ok(rdmaRate > tb5Rate * 2, `RDMA ${rdmaRate} was not materially faster than TB5 ${tb5Rate}`);
});

test('benchmark alignment explains EXO RDMA mismatches on low-bandwidth Thunderbolt clusters', () => {
  const app = loadApp();
  app.hooks.setDevices([
    cloneMacClusterNode(app.hooks, 1, { bandwidth: 10, interconnectType: 'thunderbolt5' }),
    cloneMacClusterNode(app.hooks, 2, { bandwidth: 10, interconnectType: 'thunderbolt5' }),
    cloneMacClusterNode(app.hooks, 3, { bandwidth: 10, interconnectType: 'thunderbolt5' }),
    cloneMacClusterNode(app.hooks, 4, { bandwidth: 10, interconnectType: 'thunderbolt5' })
  ]);
  setLlmDefaults(app, {
    preset: 'qwen3_235b_moe',
    quant: 'int8',
    framework: 'exo',
    strategy: 'tensor',
    batchSize: 1,
    seqLength: 2048
  });

  const metrics = app.hooks.calculateMetrics();
  const systemRate = app.hooks.calculateSystemRateFromDeviceRates(metrics.map(metric => metric.decodeTokensPerSecond), 'tensor', 1, app.hooks.getDevices());
  const alignment = app.hooks.getBenchmarkAlignmentSummary(app.hooks.buildEffectiveModelConfig(), app.hooks.getDevices(), metrics, systemRate);

  assert.ok(alignment.length > 0);
  assert.equal(alignment[0].status, 'mismatch');
  assert.ok(alignment[0].reasons.some(reason => reason.includes('Thunderbolt 5 RDMA')));
});

test('confidence summary distinguishes aligned, nearby, and unsupported estimates', () => {
  const app = loadApp();

  assert.equal(app.hooks.getConfidenceSummary([{ sourceTier: 2, deltaPct: 8 }]).label, 'High');
  assert.equal(app.hooks.getConfidenceSummary([{ sourceTier: 1, deltaPct: 20 }]).label, 'Medium');
  assert.equal(app.hooks.getConfidenceSummary([{ sourceTier: 1, deltaPct: 80 }]).label, 'Low');
  assert.equal(app.hooks.getConfidenceSummary([]).label, 'Low');
});

test('recommended setup html surfaces confidence, strategy, and bottleneck reasons', () => {
  const app = loadApp();
  app.hooks.setDevices([
    cloneMacClusterNode(app.hooks, 1, { bandwidth: 10, interconnectType: 'thunderbolt5' }),
    cloneMacClusterNode(app.hooks, 2, { bandwidth: 10, interconnectType: 'thunderbolt5' }),
    cloneMacClusterNode(app.hooks, 3, { bandwidth: 10, interconnectType: 'thunderbolt5' }),
    cloneMacClusterNode(app.hooks, 4, { bandwidth: 10, interconnectType: 'thunderbolt5' })
  ]);
  setLlmDefaults(app, {
    preset: 'qwen3_235b_moe',
    quant: 'int8',
    framework: 'exo',
    strategy: 'tensor',
    batchSize: 1,
    seqLength: 2048
  });

  const metrics = app.hooks.calculateMetrics();
  const systemRate = app.hooks.calculateSystemRateFromDeviceRates(metrics.map(metric => metric.decodeTokensPerSecond), 'tensor', 1, app.hooks.getDevices());
  const alignment = app.hooks.getBenchmarkAlignmentSummary(app.hooks.buildEffectiveModelConfig(), app.hooks.getDevices(), metrics, systemRate);
  const html = app.hooks.buildRecommendedSetupHtml(
    app.hooks.buildEffectiveModelConfig(),
    app.hooks.getDevices(),
    metrics,
    systemRate,
    'tensor',
    alignment,
    `${systemRate.toFixed(1)} tok/s`
  );

  assert.match(html, /Recommended Setup/);
  assert.match(html, /Tensor Parallel/);
  assert.match(html, /confidence-low/);
  assert.match(html, /Thunderbolt 5 RDMA/);
});

test('system analysis leads with decode rate and collapses breakdown', () => {
  const app = loadApp();
  app.hooks.setDevices([cloneTemplate(app.hooks, 'RTX 4090')]);
  setLlmDefaults(app, {
    preset: 'llama3_8b',
    quant: 'q4',
    framework: 'llama_cpp',
    strategy: 'pipeline',
    batchSize: 1,
    seqLength: 2048
  });

  app.hooks.updateSystemAnalysis();
  const html = app.elements.get('systemAnalysis').innerHTML;

  // Primary result hero must come before the collapsed breakdown
  const heroIdx = html.indexOf('result-hero');
  const breakdownIdx = html.indexOf('Timing, costs &amp; device breakdown');
  const recommendationIdx = html.indexOf('Recommended Setup');
  assert.ok(heroIdx >= 0, 'result hero should render at top');
  assert.ok(breakdownIdx > heroIdx, 'breakdown accordion should come after hero');
  assert.ok(recommendationIdx > breakdownIdx, 'recommendation should be inside collapsed breakdown');
  assert.match(html, /Projected real decode/);
  assert.match(html, /Per-device/);
});

test('prompt and output token split drives end-to-end timing summary', () => {
  const app = loadApp();
  app.hooks.setDevices([cloneTemplate(app.hooks, 'RTX 4090')]);
  setLlmDefaults(app, {
    preset: 'llama3_8b',
    quant: 'q4',
    framework: 'llama_cpp',
    strategy: 'pipeline',
    batchSize: 1,
    promptTokens: 16384,
    outputTokens: 4096,
    seqLength: 20480
  });

  const { modelConfig, metrics, strategy, systemRate } = getSystemResult(app, 'pipeline');
  const workflow = app.hooks.calculateWorkflowSummary(modelConfig, metrics, systemRate, strategy, app.hooks.getDevices());

  assert.equal(modelConfig.promptTokens, 16384);
  assert.equal(modelConfig.outputTokens, 4096);
  assert.equal(modelConfig.seqLength, 20480);
  assert.ok(workflow.prefillSystemRate > workflow.decodeSystemRate);
  assert.ok(workflow.promptSeconds > 0);
  assert.ok(workflow.decodeSeconds > 0);
  assert.equal(Number(workflow.decodeSeconds.toFixed(6)), Number((4096 / systemRate).toFixed(6)));
  assert.equal(
    Number(workflow.averageTokensPerSecond.toFixed(6)),
    Number((20480 / workflow.totalSeconds).toFixed(6))
  );

  app.hooks.updateSystemAnalysis();
  const html = app.elements.get('systemAnalysis').innerHTML;
  assert.match(html, /phase-summary-grid/);
  assert.match(html, /Prompt/);
  assert.match(html, /Decode/);
  assert.match(html, /Total/);
  assert.match(html, /Input 16K \/ output 4\.1K/);
  assert.match(html, /Avg End-to-End/);
});

test('calculateEffectiveBandwidth honors overflow target device bandwidth', () => {
  const app = loadApp();
  const devices = [
    {
      ...cloneTemplate(app.hooks, 'RTX 4090', 1, 'Primary RTX 4090'),
      overflowTarget: 2,
      networkBandwidthGBps: 16
    },
    {
      ...cloneTemplate(app.hooks, 'RTX 4080', 2, 'Secondary RTX 4080'),
      networkBandwidthGBps: 16
    }
  ];

  const modelConfig = app.hooks.normalizeModelConfig({
    totalParamsB: 70,
    hiddenSize: 8192,
    numLayers: 80,
    numHeads: 64,
    numKVHeads: 8,
    batchSize: 1,
    seqLength: 2048,
    quantizationType: 'q4',
    parallelismStrategy: 'pipeline',
    runtimeFramework: 'llama_cpp',
    routingType: 'dense',
    attentionMechanism: 'grouped_query'
  });

  const bandwidth = app.hooks.calculateEffectiveBandwidth(devices[0], 90 * 1e9, devices, modelConfig, 0);

  assert.equal(bandwidth.hasOverflow, true);
  assert.equal(bandwidth.overflowBandwidthGBps, 16);
});

test('EXO phase split assigns prefill to compute-heavier device and decode to bandwidth-heavier device', () => {
  const app = loadApp();
  app.hooks.setDevices([
    {
      id: 1,
      name: 'Compute Node',
      template: 'Custom',
      memoryGB: 128,
      localBandwidthGBps: 500,
      networkBandwidthGBps: 40,
      computeTFlops: { float16: 220, bfloat16: 220, int8: 440, q4: 660 }
    },
    {
      id: 2,
      name: 'Bandwidth Node',
      template: 'Custom',
      memoryGB: 128,
      localBandwidthGBps: 1200,
      networkBandwidthGBps: 40,
      computeTFlops: { float16: 80, bfloat16: 80, int8: 160, q4: 240 }
    }
  ]);
  setLlmDefaults(app, {
    preset: 'llama3_70b',
    quant: 'float16',
    framework: 'exo',
    strategy: 'tensor',
    batchSize: 1,
    seqLength: 4096
  });

  const split = app.hooks.calculateEXOPhaseSplit(app.hooks.getDevices(), app.hooks.buildEffectiveModelConfig());

  assert.equal(split.prefillDevices[0], 'Compute Node');
  assert.equal(split.decodeDevices[0], 'Bandwidth Node');
});

test('execution map explains MiniMax MoE routing and four-way tensor sharding', () => {
  const app = loadApp();
  const b70 = app.hooks.DEVICE_TEMPLATES['Intel Arc Pro B70'];
  assert.equal(b70.memoryGB, 32);
  assert.equal(b70.localBandwidthGBps, 608);

  app.hooks.setDevices([1, 2, 3, 4].map(id => ({
    id,
    template: 'Intel Arc Pro B70',
    ...JSON.parse(JSON.stringify(b70)),
    name: `Intel Arc Pro B70 #${id}`
  })));
  setLlmDefaults(app, {
    preset: 'minimax_m2.7',
    quant: 'q4',
    framework: 'vllm',
    strategy: 'tensor',
    batchSize: 1,
    seqLength: 20480
  });
  // The community runs this as AutoRound INT4 (~4.3 bits/weight); a generic
  // "4-bit" family average (4.65 bpw) would not fit four 32 GB cards.
  app.setValue('quantFormat', 'AutoRound INT4');

  const config = app.hooks.buildEffectiveModelConfig();
  const metrics = app.hooks.calculateMetrics();
  const plan = app.hooks.buildExecutionPlan(config, app.hooks.getDevices(), metrics, 'tensor');
  const html = app.hooks.buildExecutionMapHtml(plan, app.hooks.getExecutionEvidence(config, app.hooks.getDevices()));

  assert.equal(config.hfId, 'MiniMaxAI/MiniMax-M2.7');
  assert.equal(plan.shards.length, 4);
  assert.ok(plan.shards.every(shard => shard.residentWeightsGB < 32));
  assert.equal(plan.composition.denseParamsB.toFixed(1), '2.9');
  assert.match(plan.shards[0].assignment, /All 62 layers/);
  assert.match(plan.shards[0].detail, /sharded 4 ways/);
  assert.match(html, /top 8 of 256 experts active/);
  assert.match(html, /Each device stores a unique 1\/4 slice/);
  assert.match(html, /All-reduce \/ gather after each layer/);
  assert.match(html, /weight slices are not duplicates/);
  assert.match(html, /3 MTP modules/);
  // With snapshot evidence loaded this heading upgrades to a measured
  // comparison; without it, the honest estimate warning shows.
  assert.match(html, /Related measurements|Measured comparison available/);
  assert.doesNotMatch(html, /bhk_/);
});

test('Hugging Face metadata parser imports nested dense and MoE configs', () => {
  const app = loadApp();
  const dense = app.hooks.parseHuggingFaceModelMetadata(
    { id: 'Qwen/Qwen3-8B', safetensors: { total: 8_190_000_000 } },
    { text_config: { hidden_size: 4096, num_hidden_layers: 36, num_attention_heads: 32, num_key_value_heads: 8, intermediate_size: 12288 } },
    'Qwen/Qwen3-8B'
  );
  const moe = app.hooks.parseHuggingFaceModelMetadata(
    { id: 'org/moe', safetensors: { total: 200_000_000_000 } },
    { hidden_size: 4096, num_hidden_layers: 48, num_attention_heads: 32, num_key_value_heads: 8, intermediate_size: 14336, num_local_experts: 128, num_experts_per_tok: 8 },
    'org/moe'
  );

  assert.equal(dense.hfId, 'Qwen/Qwen3-8B');
  assert.equal(dense.totalParamsB, 8.19);
  assert.equal(dense.numKVHeads, 8);
  assert.equal(moe.isMoE, true);
  assert.equal(moe.numExperts, 128);
  assert.equal(moe.activeExperts, 8);
});

test('HF imports preserve all-sliding and periodic attention without inventing full layers', () => {
  const H = loadApp().hooks;
  // mistralai/Mistral-7B-v0.1/config.json (verified 2026-09-05).
  const config = { hidden_size: 4096, num_hidden_layers: 32, num_attention_heads: 32,
    num_key_value_heads: 8, intermediate_size: 14336, vocab_size: 32000,
    max_position_embeddings: 32768, sliding_window: 4096 };
  const info = { safetensors: { total: 7241732096 } };
  const mistral = H.parseHuggingFaceModelMetadata(info, config);
  assert.equal(mistral.fullAttentionLayers, 0);
  assert.equal(mistral.vocabSize, 32000);
  const atDepth = (model, depth) => H.calculateKVCacheBytes({ ...model, seqLength: depth, batchSize: 1 });
  assert.equal(atDepth(mistral, 32768), atDepth(mistral, 4096));

  // Gemma3TextConfig: five sliding layers then one full layer; 34 layers -> 5 full.
  const gemma = H.parseHuggingFaceModelMetadata(info, { ...config, num_hidden_layers: 34,
    sliding_window: 1024, sliding_window_pattern: 6, vocab_size: 262208 });
  assert.equal(gemma.fullAttentionLayers, 5);
  assert.equal(gemma.vocabSize, 262208);
  assert.equal(atDepth(gemma, 32768), (5 * 32768 + 29 * 1024) * 2 * 8 * 128 * 2);

  const explicit = H.parseHuggingFaceModelMetadata(info, { ...config, sliding_window_pattern: 6,
    layer_types: Array.from({ length: 32 }, (_, i) => i < 2 ? 'full_attention' : 'sliding_attention') });
  assert.equal(explicit.fullAttentionLayers, 2, 'explicit layer list wins over the periodic fallback');
  const allFull = H.parseHuggingFaceModelMetadata(info, { ...config,
    layer_types: Array(32).fill('full_attention') });
  assert.equal(atDepth(allFull, 32768), atDepth(allFull, 4096) * 8,
    'an explicit all-full list wins over a leftover sliding-window size');
  const disabled = H.parseHuggingFaceModelMetadata(info, { ...config, use_sliding_window: false });
  assert.equal(atDepth(disabled, 32768), atDepth(disabled, 4096) * 8);
});

test('speculative decoding model responds to acceptance and draft cost', () => {
  const app = loadApp();
  const fast = app.hooks.getOptimizationAdjustments({
    optimizationMode: 'speculative', batchSize: 1, specMethod: 'eagle3', specTokens: 5, specAcceptance: 0.9, specDraftRatio: 0.04
  });
  const slow = app.hooks.getOptimizationAdjustments({
    optimizationMode: 'speculative', batchSize: 1, specMethod: 'draft_model', specTokens: 5, specAcceptance: 0.35, specDraftRatio: 0.2
  });

  assert.ok(fast.decodeMultiplier > 2);
  assert.ok(fast.decodeMultiplier > slow.decodeMultiplier);
  assert.equal(fast.speculation.candidateCount, 5);
});

test('current workstation hardware families include scalable 16 to 32 GB options', () => {
  const app = loadApp();
  assert.equal(app.hooks.DEVICE_TEMPLATES['Intel Arc Pro B50'].memoryGB, 16);
  assert.equal(app.hooks.DEVICE_TEMPLATES['Intel Arc Pro B60'].memoryGB, 24);
  assert.equal(app.hooks.DEVICE_TEMPLATES['Intel Arc Pro B65'].memoryGB, 32);
  assert.equal(app.hooks.DEVICE_TEMPLATES['AMD Radeon AI PRO R9700'].memoryGB, 32);
  assert.equal(app.hooks.DEVICE_TEMPLATES['AMD MI350X'].localBandwidthGBps, 8000);
});

test('four B70 scenario loads a complete MiniMax planning configuration', () => {
  // Evidence rows derive from the snapshot now, so load it into the harness.
  const app = loadApp({ snapshot: loadSnapshot() });

  app.hooks.loadScenarioPreset('b70_x4_minimax_m27');

  assert.equal(app.hooks.getDevices().length, 4);
  assert.ok(app.hooks.getDevices().every(device => device.template === 'Intel Arc Pro B70'));
  assert.equal(app.elements.get('modelPreset').value, 'minimax_m2.7');
  assert.equal(app.elements.get('quantizationType').value, 'q4');
  assert.equal(app.elements.get('parallelismStrategy').value, 'tensor');
  assert.equal(app.elements.get('runtimeFramework').value, 'vllm');
  assert.match(app.elements.get('executionMap').innerHTML, /Intel Arc Pro B70 #1/);
  assert.match(app.elements.get('executionMap').innerHTML, /Matching run|Related evidence/);
});

test('measured imports retain cache and draft settings and plan exports round-trip them', () => {
  const app = loadApp();
  const H = app.hooks;
  const measured = H.parseMeasuredResultPayload({
    tokSOut: 52.2, kvCacheDtype: 'fp8', engineFlags: { specMethod: 'mtp', specNumTokens: 2, specAcceptanceRate: 0.75 }
  });
  assert.equal(measured.kvCacheCompression, 'fp8_kv');
  assert.equal(measured.optimizationMode, 'speculative');
  assert.equal(measured.speculation.tokens, 2);
  app.applyPreset('qwen3.8_27b');
  app.setValue('optimizationMode', 'speculative');
  app.setValue('kvCacheCompression', 'fp8_kv');
  app.setValue('specMethod', 'mtp');
  app.setValue('specTokens', 2);
  app.setValue('specAcceptance', 75);
  const imported = H.parseMeasuredResultPayload(H.buildPlanExport());
  assert.equal(imported.kvCacheCompression, 'fp8_kv');
  assert.equal(imported.speculation.acceptance, 0.75);
  assert.equal(imported.speculation.tokens, 2);
});

test('four-B70 DeepSeek plan uses benchmark peers without hidden case-specific measurements', () => {
  const app = loadApp({ snapshot: loadCalibrationFixture() });
  app.hooks.loadScenarioPreset('b70_x4_dsv4_reap_record');

  const plan = app.hooks.getActivePlanOutcome();
  const firstMetric = plan.metrics[0];

  assert.equal(app.elements.get('decodeBytesPerPassGB').value, '');
  assert.equal(app.elements.get('residentWeightsGB').value, '');
  assert.equal(app.elements.get('decodeOverheadMs').value, '');
  assert.ok(app.hooks.getDevices().every(device => !Number(device.sustainedBandwidthGBps)),
    'the scenario must not smuggle in a measured-bandwidth assumption');
  // Measured: 40-44 tok/s on this exact rig. The generic engine now lands
  // within ~12% of that on its own (fixed per-layer overhead on a 43-layer
  // MoE over SYCL), so the peer correction is mild rather than the old 4x.
  assert.ok(plan.calibration.expectedTokS >= 40.3 && plan.calibration.expectedTokS <= 40.7,
    `projected real was ${plan.calibration.expectedTokS} tok/s`);
  // The optimized target includes the modeled dispatch and coordination floor, so it sits well under the raw roofline.
  assert.ok(plan.calibration.optimizedTokS >= 150.2 && plan.calibration.optimizedTokS <= 150.5,
    `optimized target was ${plan.calibration.optimizedTokS} tok/s`);
  assert.ok(plan.calibration.physicalTokS >= 389.3 && plan.calibration.physicalTokS <= 389.7,
    `physical roofline was ${plan.calibration.physicalTokS} tok/s`);
  assert.ok(plan.calibration.correctionFactor >= 0.5 && plan.calibration.correctionFactor <= 0.95,
    `benchmark correction was ${plan.calibration.correctionFactor}`);
  assert.ok(plan.calibration.expectedTokS <= plan.calibration.optimizedTokS);
  assert.ok(plan.calibration.optimizedTokS < plan.calibration.physicalTokS);
  assert.equal(plan.calibration.confidence, 'directional');
  assert.equal(plan.calibration.verifiedPeers, 0);
  assert.equal(firstMetric.byteProfileSource, 'estimated');
  assert.notEqual(firstMetric.realisticBandwidthGBps, 527);
  assert.equal(firstMetric.effectiveBandwidthGBps, 608);
  // 180B x 4.65 bits (generic q4 family) x 1.16 storage overhead = 104 GB checkpoint, 26 GB per card.
  assert.ok(firstMetric.modelSizeGB >= 104.3 && firstMetric.modelSizeGB <= 104.5);
  assert.ok(firstMetric.residentWeightSizeGB >= 26.0 && firstMetric.residentWeightSizeGB <= 26.2);
  assert.equal(firstMetric.decodeTimeBreakdown.overheadSource, 'modeled');

  app.hooks.updateSystemAnalysis();
  const analysisHtml = app.elements.get('systemAnalysis').innerHTML;
  assert.match(analysisHtml, /recommendation-label">Decode Rate<\/div>\s*<div class="recommendation-value">40\.[0-9] tok\/s/,
    'recommended setup must use the projected primary result');
  assert.match(analysisHtml, /phase-summary-label">Decode<\/div>\s*<div class="phase-summary-value">40\.[0-9] tok\/s/,
    'workflow timing must use the projected primary result');
  // Four-B70 vLLM MoE peers land well under the stock projection (the SYCL
  // MoE routing path is the least optimized part of the stack), so the page
  // names observed stack efficiency as the limit for this plan.
  assert.match(analysisHtml, /observed stack efficiency/,
    'a large peer correction is presented as a stack-efficiency limit');
  assert.match(app.elements.get('headerResultRate').textContent, /40\.[0-9] tok\/s \/ 150 optimized/,
    'the compact result strip must label the optimized target, not the physical roofline');
});

test('current evidence keeps scenario predictions finite, ordered, and consistent with exports', () => {
  const app = loadApp({ snapshot: loadSnapshot() });
  for (const scenario of ['b70_x4_dsv4_reap_record', 'b70_x4_minimax_m27']) {
    app.hooks.loadScenarioPreset(scenario);
    const plan = app.hooks.getActivePlanOutcome();
    const { expectedTokS, optimizedTokS, physicalTokS } = plan.calibration;
    for (const rate of [expectedTokS, optimizedTokS, physicalTokS]) {
      assert.ok(Number.isFinite(rate) && rate > 0, `${scenario}: invalid rate ${rate}`);
    }
    assert.ok(expectedTokS <= optimizedTokS && optimizedTokS <= physicalTokS, scenario);
    const payload = app.hooks.buildPlanExport(plan);
    assert.equal(payload.prediction.primary.decodeTokensPerSecond, Number(expectedTokS.toFixed(3)));
    assert.equal(payload.prediction.optimizedTarget.decodeTokensPerSecond, Number(optimizedTokS.toFixed(3)));
    assert.equal(payload.prediction.physicalRoofline.decodeTokensPerSecond, Number(physicalTokS.toFixed(3)));
  }
});

test('supplied execution assumptions reproduce their arithmetic without becoming benchmark facts', () => {
  const app = loadApp({ snapshot: loadCalibrationFixture() });
  app.hooks.loadScenarioPreset('b70_x4_dsv4_reap_record');
  app.hooks.setDevices(app.hooks.getDevices().map(device => ({ ...device, sustainedBandwidthGBps: 527 })));
  app.setValue('decodeBytesPerPassGB', 15.3);
  app.setValue('residentWeightsGB', 90);
  app.setValue('decodeOverheadMs', 15.6);
  app.setValue('executionProfileName', 'Unverified mixed-precision hypothesis');
  const baseline = app.hooks.getActivePlanOutcome();

  assert.ok(baseline.calibration.expectedTokS >= 42.90 && baseline.calibration.expectedTokS <= 43.10,
    `supplied-input projection was ${baseline.calibration.expectedTokS} tok/s`);
  assert.ok(baseline.calibration.physicalTokS >= 158.90 && baseline.calibration.physicalTokS <= 159.00,
    `official-peak physical roofline was ${baseline.calibration.physicalTokS} tok/s`);
  assert.ok(baseline.calibration.optimizedTokS >= 96.3 && baseline.calibration.optimizedTokS <= 96.5,
    `latency-aware optimized target was ${baseline.calibration.optimizedTokS} tok/s`);
  assert.equal(baseline.calibration.confidence, 'input-derived');
  assert.equal(baseline.calibration.profileProvenance, 'user-supplied-unverified');
  assert.equal(baseline.metrics[0].byteProfileSource, 'supplied');
  assert.equal(baseline.metrics[0].decodeTimeBreakdown.overheadSource, 'supplied');

  const slowerDevices = app.hooks.getDevices().map(device => ({ ...device, sustainedBandwidthGBps: 400 }));
  app.hooks.setDevices(slowerDevices);
  const slower = app.hooks.getActivePlanOutcome();

  assert.ok(Math.abs(slower.calibration.physicalTokS - baseline.calibration.physicalTokS) < 0.0001,
    'supplied sustained bandwidth must not lower the official-spec physical roofline');
  assert.ok(slower.calibration.expectedTokS >= 39.05 && slower.calibration.expectedTokS <= 39.25,
    `400 GB/s sustained projection was ${slower.calibration.expectedTokS} tok/s`);
  assert.ok(slower.calibration.expectedTokS < baseline.calibration.expectedTokS);

  const payload = app.hooks.buildPlanExport(baseline);
  const imported = app.hooks.parseMeasuredResultPayload(payload);
  assert.equal(payload.execution.profile.provenance, 'user-supplied-unverified');
  assert.ok(payload.prediction.optimizedTarget.decodeTokensPerSecond >= 96.3 && payload.prediction.optimizedTarget.decodeTokensPerSecond <= 96.5);
  assert.ok(payload.prediction.optimizedTarget.latencyAwareRooflineTokensPerSecond >= 96.2 && payload.prediction.optimizedTarget.latencyAwareRooflineTokensPerSecond <= 96.6);
  assert.equal(imported.decodeBytesPerPassGB, 15.3);
  assert.equal(imported.residentWeightsGB, 90);
  assert.equal(imported.decodeOverheadMs, 15.6);
});

test('physical roofline uses the lower of official memory and compute limits', () => {
  const app = loadApp();
  app.hooks.setDevices([buildCustomDevice({
    name: 'Compute-starved lab GPU',
    memoryGB: 64,
    localBandwidthGBps: 10000,
    computeTFlops: { float32: 0.5, float16: 1, bfloat16: 1, int8: 2, fp8: 2, q4: 2 }
  })]);
  setLlmDefaults(app, {
    preset: 'llama3_8b',
    quant: 'q4',
    framework: 'llama_cpp',
    strategy: 'pipeline',
    batchSize: 1,
    seqLength: 2048
  });

  const metric = app.hooks.calculateMetrics()[0];
  const calibration = app.hooks.calculateCurrentCalibration(
    app.hooks.buildEffectiveModelConfig(), [metric], metric.decodeTokensPerSecond, 'pipeline');

  assert.ok(metric.theoreticalMemoryMaxTokensPerSecond > 2000);
  // 2 FLOPs per active parameter (16.1 GFLOP) plus ~1 GFLOP of attention at
  // ~2.2K depth, against 1 TFLOPS peak without kernel losses => ~58.6 tok/s.
  assert.ok(calibration.physicalTokS >= 58.5 && calibration.physicalTokS <= 58.7,
    `compute-bound physical roofline was ${calibration.physicalTokS} tok/s`);
  assert.ok(calibration.expectedTokS <= calibration.optimizedTokS);
  assert.ok(calibration.optimizedTokS < calibration.physicalTokS);
});

test('AI handoff and Plan JSON distinguish estimates, targets, and physical bounds', () => {
  const app = loadApp({ snapshot: loadCalibrationFixture() });
  app.hooks.loadScenarioPreset('b70_x4_dsv4_reap_record');
  const payload = app.hooks.buildPlanExport();
  const handoff = app.hooks.buildAiHandoff(payload);

  assert.equal(payload.schemaVersion, 'mlbottleneck.plan.v2');
  assert.ok(payload.execution.profile.aggregateBytesPerDecodePassGB >= 6.1 && payload.execution.profile.aggregateBytesPerDecodePassGB <= 6.35);
  assert.ok(payload.execution.profile.aggregateResidentWeightsGB >= 104.3 && payload.execution.profile.aggregateResidentWeightsGB <= 104.5);
  assert.equal(payload.execution.profile.exposedNonMemoryOverheadMsPerPass, null);
  assert.equal(payload.execution.profile.provenance, 'planner-estimate');
  assert.equal(payload.hardware.devices[0].officialPeakMemoryBandwidthGBps, 608);
  assert.equal(payload.hardware.devices[0].sustainedMemoryBandwidthGBps, null);
  assert.ok(payload.prediction.primary.decodeTokensPerSecond >= 40.3 && payload.prediction.primary.decodeTokensPerSecond <= 40.7);
  assert.ok(payload.prediction.primary.millisecondsPerToken >= 24.5 && payload.prediction.primary.millisecondsPerToken <= 24.9);
  assert.ok(payload.prediction.primary.benchmarkCorrectionFactor >= 0.64 && payload.prediction.primary.benchmarkCorrectionFactor <= 0.70);
  assert.ok(payload.prediction.optimizedTarget.decodeTokensPerSecond >= 150.2 && payload.prediction.optimizedTarget.decodeTokensPerSecond <= 150.5);
  assert.ok(payload.prediction.optimizedTarget.latencyAwareRooflineTokensPerSecond >= 150.2 && payload.prediction.optimizedTarget.latencyAwareRooflineTokensPerSecond <= 150.5);
  assert.equal(payload.prediction.optimizedTarget.demonstratedEfficiencyOfLatencyAwareRoofline, null);
  assert.equal(payload.prediction.primary.calibrationScope, 'other-precision');
  assert.equal(payload.prediction.optimizedTarget.decodeTokensPerSecond, payload.prediction.optimizedTarget.latencyAwareRooflineTokensPerSecond);
  assert.ok(payload.prediction.physicalRoofline.decodeTokensPerSecond >= 389.3 && payload.prediction.physicalRoofline.decodeTokensPerSecond <= 389.7);
  assert.match(handoff, /40\.5\d+ tok\/s projected real/);
  assert.match(handoff, /150\.3\d+ tok\/s optimized/);
  assert.match(handoff, /389\.5\d+ tok\/s physical roofline/);
  assert.match(handoff, /Profile provenance: planner-estimate/);
  assert.match(handoff, /150\.35\d tok\/s latency-aware roofline/);
  assert.match(handoff, /exact launch command/);

  const imported = app.hooks.parseMeasuredResultPayload(payload);
  assert.equal(imported.isPlanExport, true);
  assert.equal(imported.modelPreset, 'deepseek_v4_flash_reap_180b');
  assert.equal(imported.hardware[0].template, 'Intel Arc Pro B70');
  assert.equal(imported.hardware[0].count, 4);
  assert.equal(imported.runtimeFramework, 'vllm');
  assert.equal(imported.parallelismStrategy, 'tensor');
  assert.equal(imported.executionProfileProvenance, 'planner-estimate');
  assert.equal(imported.decodeBytesPerPassGB, null);
  assert.equal(imported.residentWeightsGB, null);
  assert.equal(imported.decodeOverheadMs, null);
});

test('projected, optimized, and physical rates stay aligned across hardware families', () => {
  const snapshot = loadCalibrationFixture();
  const fixtures = [
    // Pinned against the fixed 2026-08-24 corpus (320 gold rows); measured: 227 tok/s, 60-73 tok/s, 66 tok/s.
    { preset: 'qwen3_8b', hardware: 'RTX 5090', count: 1, quant: 'q4', framework: 'llama_cpp', strategy: 'pipeline', context: 8192, projected: [169.3, 169.5], optimized: [244.3, 244.5], physical: [306.2, 306.7] },
    { preset: 'qwen3.6_35b_a3b', hardware: 'AMD Radeon AI PRO R9700', count: 3, quant: 'int8', framework: 'llama_cpp', strategy: 'pipeline', context: 787, projected: [67.7, 67.9], optimized: [149.8, 150.1], physical: [243.7, 244.1] },
    { preset: 'minimax_m2.7', hardware: 'Intel Arc Pro B70', count: 4, quant: 'q4', framework: 'vllm', strategy: 'tensor', context: 2048, projected: [64.5, 65.1], optimized: [127.5, 127.7], physical: [278.0, 278.4] }
  ];

  for (const fixture of fixtures) {
    const app = loadApp({ snapshot });
    const template = app.hooks.DEVICE_TEMPLATES[fixture.hardware];
    app.hooks.setDevices(Array.from({ length: fixture.count }, (_, index) => ({
      id: index + 1,
      template: fixture.hardware,
      ...JSON.parse(JSON.stringify(template)),
      name: `${template.name} #${index + 1}`
    })));
    setLlmDefaults(app, {
      preset: fixture.preset,
      quant: fixture.quant,
      framework: fixture.framework,
      strategy: fixture.strategy,
      batchSize: 1,
      seqLength: fixture.context
    });
    const calibration = app.hooks.getActivePlanOutcome().calibration;
    assert.ok(calibration.expectedTokS >= fixture.projected[0] && calibration.expectedTokS <= fixture.projected[1],
      `${fixture.hardware} + ${fixture.preset} projected ${calibration.expectedTokS} tok/s`);
    assert.ok(calibration.optimizedTokS >= fixture.optimized[0] && calibration.optimizedTokS <= fixture.optimized[1],
      `${fixture.hardware} + ${fixture.preset} optimized ${calibration.optimizedTokS} tok/s`);
    assert.ok(calibration.physicalTokS >= fixture.physical[0] && calibration.physicalTokS <= fixture.physical[1],
      `${fixture.hardware} + ${fixture.preset} physical ${calibration.physicalTokS} tok/s`);
  }
});
