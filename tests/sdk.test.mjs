// The SDK is the same engine the site runs, wrapped by scripts/build-sdk.mjs.
// `npm test` rebuilds dist/ first, so these tests exercise the shipped bundle.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { loadApp, loadSnapshot } from './load-index-app.mjs';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const distDir = path.join(repoRoot, 'dist');
const require = createRequire(import.meta.url);
const sdk = await import(pathToFileURL(path.join(distDir, 'mlbottleneck-engine.mjs')).href);

test('published config blueprints resolve offline and retain their sources', () => {
  const engine = sdk.createEngine({ snapshot: JSON.parse(fs.readFileSync(path.join(distDir, 'localmaxxing-snapshot.json'), 'utf8')) });
  const models = engine.listModels().filter(model => model.specStatus === 'derived' && model.key === model.hfId);
  assert.ok(models.length > 200);
  for (const model of models) {
    assert.ok(model.specSourceUrl.startsWith('https://huggingface.co/' + model.hfId + '/blob/'));
    const score = engine.scoreModel({ model: model.key, quantization: 'Q4_K_M' });
    assert.ok(score.totalReadGB > 0 && score.residentKvGB >= score.kvReadGB && score.decodeGFlops > 0, model.key);
    assert.ok(Number.isFinite(score.tokensPerTB), model.key);
  }
  const request = { model: 'Qwen/Qwen3-14B', hardware: 'RTX 4090', quantization: 'Q4_K_M' };
  const prediction = engine.predict(request);
  assert.equal(engine.measureModel(request).blueprint.totalParamsB, 14.7683072);
  assert.equal(prediction.ceiling.peers, 0);
  assert.equal(prediction.ceiling.correctionFactor, 1);
  assert.equal(prediction.ceiling.confidence, 'uncalibrated');
  assert.deepEqual(prediction.synthetic, engine.scoreModel(request));
  assert.deepEqual(prediction.synthetic, engine.scoreModel({ ...request, model: 'Qwen3-14B' }));
});

test('cold target traffic and quant break-even time have separate units', () => {
  const engine = sdk.createEngine();
  const model = { totalParamsB: 1, hiddenSize: 256, numHeads: 4, numKVHeads: 2, numLayers: 8, contextLength: 131072 };
  const request = { model, promptTokens: 960, outputTokens: 128, quantization: '4 bpw' };
  const bytesPerPosition = 8 * 2 * 64 * 2 * 2;
  const score = engine.scoreModel(request);
  assert.equal(score.activeWeightReadGB, 0.5);
  assert.equal(score.kvReadGB, bytesPerPosition * 1024 / 1e9);
  assert.equal(score.residentKvGB, bytesPerPosition * 1088 / 1e9);
  assert.equal(score.tokensPerTB, 1000 / (0.5 + score.kvReadGB));
  assert.equal(score.kvCrossoverTokens, Math.ceil(5e8 / bytesPerPosition));
  assert.deepEqual(score, engine.scoreModel({ ...request, batchSize: 8, speculation: { method: 'dflash' } }));
  const windowed = engine.scoreModel({ ...request, model: { ...model, attentionMechanism: 'sliding_window', fullAttentionLayers: 0, slidingWindow: 1024 } });
  assert.equal(windowed.kvCrossoverTokens, null);
  const [base, trial] = engine.compareQuantizations({ ...request, hardware: 'Intel Arc Pro B70' }, ['4 bpw', '3.5 bpw']);
  assert.equal(base.deltaMsPerToken, 0);
  assert.ok(trial.trafficSpeedup > 1 && trial.trafficSpeedup < 4 / 3.5);
  assert.equal(trial.deltaMsPerToken, 1000 / base.expectedDecodeTokS - 1000 / trial.expectedDecodeTokS);
});

test('block schedules, mixed global heads and gated projections survive config import', () => {
  const engine = sdk.createEngine();
  const config = { model_type: 'nemotron_h', num_hidden_layers: 52, hidden_size: 2688, num_attention_heads: 32,
    num_key_value_heads: 2, head_dim: 128, moe_intermediate_size: 1856, n_routed_experts: 128, num_experts_per_tok: 6,
    hybrid_override_pattern: 'MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME' };
  const n = engine.blueprintFromConfig(config, { safetensors: { total: 31577937344 } });
  assert.equal(n.fullAttentionLayers, 6);
  assert.equal(n.activeParamsB, (31577937344 - 23 * 122 * 2 * 2688 * 1856) / 1e9);
  const model = engine.blueprintFromConfig({ hidden_size: 2816, num_hidden_layers: 30, num_attention_heads: 16,
    head_dim: 256, num_key_value_heads: 8, global_head_dim: 512, num_global_key_value_heads: 2,
    sliding_window: 1024, sliding_window_pattern: 6 });
  const b = engine.measureModel({ model, promptTokens: 4000, outputTokens: 96 }).blueprint;
  assert.equal(b.bf16.residentKvBytes, 4 * (25 * 1024 * 256 * 8 + 5 * 4096 * 512 * 2));
  const q = engine.blueprintFromConfig({ model_type: 'qwen3_5_moe_text', num_hidden_layers: 40,
    hidden_size: 2048, vocab_size: 248320, num_attention_heads: 16, num_key_value_heads: 2, head_dim: 256,
    num_experts: 256, num_experts_per_tok: 8, moe_intermediate_size: 512, shared_expert_intermediate_size: 512,
    attn_output_gate: true, linear_num_key_heads: 16, linear_num_value_heads: 32, linear_key_head_dim: 128,
    linear_value_head_dim: 128, layer_types: Array.from({ length: 40 }, (_, i) => i % 4 === 3 ? 'full_attention' : 'linear_attention')
  }, { safetensors: { total: 35951822704 } });
  assert.ok(q.activeParamsB > 2.9 && q.activeParamsB < 3.1);
  assert.ok(Math.abs(q.activeParamsB - q.prefillActiveParamsB - 2048 * 248320 / 1e9) < 1e-9);
});

const qwen4 = {
  model: 'Qwen4-35B-A3B', hardware: 'Intel Arc Pro B70', quantization: 'XeBit4',
  speculation: { method: 'DFlash-2', tokens: 7 }, promptTokens: 128000, outputTokens: 192
};

test('blueprints measure one unquantized target separately from the chosen checkpoint and draft', () => {
  const engine = sdk.createEngine();
  const model = engine.blueprintFromConfig({ text_config: {
    model_type: 'qwen4_moe_text', hidden_size: 2048, num_hidden_layers: 40,
    num_experts: 256, num_experts_per_tok: 8, ngram_vocab_size_base: 10000000
  } });
  const { blueprint: b, reference, selected } = engine.measureModel({ ...qwen4, model });
  const standalone = engine.measureModel({ model: qwen4.model, promptTokens: 128000, outputTokens: 192 });
  assert.deepEqual(standalone, { blueprint: b, reference: null, selected: null });
  assert.equal(b.bf16.checkpointGB, 113.646523686);
  assert.equal(b.bf16.lookupGB, 40.960917504);
  assert.deepEqual([b.activeParamsB, b.linearLayers, b.sparseLayers, b.sparseBudget], [3, 30, 10, 2048]);
  const kv = (tokens, depth) => 10 * (tokens * 2 * 256 * 2 * 2 + Math.ceil(depth / 4) * 128 * 2);
  assert.equal(b.bf16.residentKvBytes, kv(128192, 128192));
  assert.equal(b.bf16.decodeKvReadBytes, kv(2048, 128096));
  assert.ok(b.prefillFlops > 6e9 * b.promptTokens && b.decodeFlopsPerToken > 6e9);
  assert.equal(reference.config.quantization, 'bfloat16');
  assert.equal(reference.config.speculation, null);
  assert.equal(reference.fits, false);
  assert.equal(selected.fits, true);
  assert.equal(selected.memory.hostLookupGB, 40.96);
  assert.equal(selected.memory.modelSizeGB, 21.56);
  assert.equal(selected.arcane, null);
  assert.equal(engine.measureModel({ model: 'MiniCPM5-2B' }).blueprint.totalParamsB, 2.51675648);
  assert.throws(() => engine.measureModel({ model: { ...model, sparseAttention: { ...model.sparseAttention, groupSize: 0 } } }), /groupSize/);
});

test('Arcane reports prompt-specific measurements and bounded interpolation only on matching hardware', () => {
  const snapshot = JSON.parse(fs.readFileSync(path.join(distDir, 'localmaxxing-snapshot.json'), 'utf8'));
  const engine = sdk.createEngine({ snapshot });
  const result = engine.predict(qwen4);
  const { modes } = result.arcane;
  assert.deepEqual(modes.map(row => row.lossy), [false, true, true]);
  assert.deepEqual(modes.map(row => row.short.decodeTokS.toFixed(1)), ['306.1', '333.2', '387.1']);
  assert.equal(modes[0].short.prefillTokS.toFixed(1), '1003.9');
  assert.deepEqual(modes[0].short.samples.map(s => s.decodeTokS), [348.04, 367.59, 202.68]);
  assert.equal(modes[0].atPrompt.source, 'measured');
  assert.equal(modes[0].atPrompt.decodeTokS, 278.3);
  assert.equal(modes[2].atPrompt, null);
  const rate = promptTokens => engine.predict({ ...qwen4, promptTokens }).arcane.modes[0].atPrompt;
  const middle = rate(20480);
  assert.equal(middle.source, 'interpolated');
  assert.ok(Math.abs(middle.decodeTokS - 2 / (1 / rate(8192).decodeTokS + 1 / rate(32768).decodeTokS)) < 1e-8);
  assert.equal(rate(4096), null);
  assert.equal(rate(131072), null);
  for (const change of [
    { hardware: 'RTX 5090' }, { hardware: { template: qwen4.hardware, localBandwidthGBps: 700 } },
    { batchSize: 2 }, { lookupPlacement: 'device' }, { speculation: null }, { quantization: 'XeBit4.9' },
    { speculation: { method: 'dflash', tokens: 3 } }, { model: { preset: qwen4.model, numLayers: 32 } }
  ]) assert.equal(engine.predict({ ...qwen4, ...change }).arcane, null, JSON.stringify(change));
  assert.deepEqual(result.ceiling, sdk.createEngine({ snapshot: { ...snapshot, labCases: [] } }).predict(qwen4).ceiling);
  assert.equal(engine.predict({ ...qwen4, kvCacheCompression: 'q8_kv' }).measured.labTuned, null);
});

test('format comparisons and workload sweeps agree with per-request projections', () => {
  const engine = sdk.createEngine({ snapshot: JSON.parse(fs.readFileSync(path.join(distDir, 'localmaxxing-snapshot.json'), 'utf8')) });
  const profiles = engine.listQuantFormats(qwen4.model).filter(row => row.coreGB);
  assert.equal(profiles.length, 33);
  const rows = engine.compareQuantizations(qwen4, profiles.map(row => row.label));
  assert.deepEqual(rows.filter(row => row.arcane).map(row => row.label), ['XeBit4', 'GSQ-RCO IQ3_S', 'UD-Q4_K_XL']);
  for (const [i, row] of rows.entries()) {
    assert.equal(row.deviceWeightsGB, profiles[i].coreGB);
    assert.equal(row.hostLookupGB, profiles[i].lookupGB);
    assert.ok(row.expectedDecodeTokS > 0 && row.expectedDecodeTokS <= row.physicalDecodeTokS);
  }
  const request = { ...qwen4, hardware: 'RTX 5090', quantization: 'UD-IQ4_XS', promptTokens: 12345 };
  assert.ok(!engine.compareQuantizations(request).some(row => row.label.startsWith('XeBit')));
  const { context, concurrency } = engine.sweep(request, { levels: [1, 2] });
  const current = context.points.find(p => p.isCurrent);
  const prediction = engine.predict(request);
  const [format] = engine.compareQuantizations(request, [request.quantization]);
  assert.equal(current.expectedDecodeTokS, format.expectedDecodeTokS);
  assert.equal(Number(current.expectedDecodeTokS.toFixed(2)), prediction.ceiling.expectedTokensPerSecond);
  assert.equal(Number(concurrency.points[1].expectedPerUserTokS.toFixed(2)), engine.predict({ ...request, batchSize: 2 }).ceiling.expectedTokensPerSecond);
  assert.equal(engine.predict({ model: 'llama3_8b', hardware: 'RTX 4090', quantization: 'EXL2 3.75 bpw' }).config.quantization, 'q3');
  assert.throws(() => engine.predict({ ...qwen4, model: 'llama3_8b' }), /matching profile/);
});

test('invalid catalog names and nonphysical SDK inputs fail with actionable errors', () => {
  const engine = sdk.createEngine();
  const request = { model: 'llama3_8b', hardware: 'RTX 4090' };
  for (const name of ['toString', 'constructor', '__proto__']) {
    for (const field of ['model', 'hardware']) {
      assert.throws(() => engine.predict({ ...request, [field]: name }),
        error => error.name === 'MLBottleneckError' && /Unknown/.test(error.message));
    }
  }
  for (const count of [0, -1, 1.5, Infinity, NaN]) {
    assert.throws(() => engine.predict({ ...request, hardware: { template: 'RTX 4090', count } }), /positive.*integer/i);
  }
  for (const value of [-1, 0, Infinity, NaN]) {
    for (const field of ['memoryGB', 'localBandwidthGBps']) {
      assert.throws(() => engine.predict({ ...request, hardware: { template: 'RTX 4090', [field]: value } }), /positive.*finite/i);
    }
    assert.throws(() => engine.predict({ ...request, model: { preset: 'llama3_8b', totalParamsB: value } }), /positive.*finite/i);
  }
});

test('ESM bundle exposes createEngine, predicts, and matches the page engine exactly', () => {
  const engine = sdk.createEngine();
  assert.equal(typeof engine.predict, 'function');
  assert.equal(engine.version, JSON.parse(fs.readFileSync(path.join(repoRoot, 'package.json'), 'utf8')).version);

  const result = engine.predict({ model: 'qwen3.8_27b', hardware: 'RTX 4090', quantization: 'Q4_K_M', runtime: 'llama_cpp', promptTokens: 2048, outputTokens: 512 });
  assert.ok(result.decode.tokensPerSecond > 20 && result.decode.tokensPerSecond < 60, `27B q4 on a 4090 decodes ${result.decode.tokensPerSecond} tok/s`);
  assert.ok(result.prefill.tokensPerSecond > 1000, `prefill ${result.prefill.tokensPerSecond}`);
  assert.equal(result.fits, true);
  assert.equal(result.config.quantization, 'q4');
  assert.equal(result.config.quantFormat, 'Q4_K_M');
  assert.equal(result.strategy.key, 'pipeline');
  assert.ok(result.ceiling.physicalTokensPerSecond > result.decode.tokensPerSecond);

  // Same numbers as the in-page engine for the same configuration.
  const app = loadApp();
  const hooks = app.hooks;
  const template = hooks.DEVICE_TEMPLATES['RTX 4090'];
  const devices = [{ id: 1, template: 'RTX 4090', ...JSON.parse(JSON.stringify(template)), name: 'RTX 4090 #1' }];
  const config = hooks.normalizeModelConfig({
    ...hooks.MODEL_PRESETS['qwen3.8_27b'], modelPreset: 'qwen3.8_27b', quantizationType: 'q4', quantFormat: 'Q4_K_M', dtype: 'q4',
    runtimeFramework: 'llama_cpp', parallelismStrategy: 'pipeline', optimizationMode: 'none', kvCacheCompression: 'none',
    batchSize: 1, promptTokens: 2048, outputTokens: 512, seqLength: 2560, specMethod: 'mtp', specTokens: null, specAcceptance: null, specDraftRatio: null, specDraftModel: ''
  });
  const pageMetric = hooks.calculateMetricsForConfig(config, devices)[0];
  assert.equal(result.devices[0].decodeTokensPerSecond, Math.round(pageMetric.decodeTokensPerSecond * 100) / 100);
});

test('hardware resolution accepts strings, counts, custom specs, and rejects unknowns', () => {
  const engine = sdk.createEngine();
  const pair = engine.predict({ model: 'llama3.3_70b', hardware: [{ template: 'rtx 3090', count: 2 }], quantization: 'q4', runtime: 'llama_cpp' });
  assert.equal(pair.devices.length, 2);
  assert.equal(pair.devices[0].template, 'RTX 3090');
  assert.equal(pair.fits, true);

  const custom = engine.predict({
    model: { totalParamsB: 8, hiddenSize: 4096, numLayers: 32, numHeads: 32, numKVHeads: 8, intermediateSize: 14336 },
    hardware: { name: 'Lab GPU', memoryGB: 48, localBandwidthGBps: 800, computeTFlops: { float16: 120 } },
    quantization: 'fp16', runtime: 'vllm'
  });
  assert.ok(custom.decode.tokensPerSecond > 20 && custom.decode.tokensPerSecond < 60, `custom 8B fp16 at 800 GB/s: ${custom.decode.tokensPerSecond}`);
  assert.equal(custom.config.model, 'custom');

  assert.throws(() => engine.predict({ model: 'not-a-model', hardware: 'RTX 4090' }), /Unknown model preset/);
  assert.throws(() => engine.predict({ model: 'llama3_8b', hardware: 'Voodoo 3' }), /Unknown hardware template/);
  assert.throws(() => engine.predict({ model: 'llama3_8b', hardware: 'RTX 4090', quantization: 'q7_wild' }), /Unknown quantization/);
});

test('auto strategy, speculation, overflow warnings, and sweeps work through the SDK', () => {
  const engine = sdk.createEngine();
  const auto = engine.predict({ model: 'llama3.3_70b', hardware: { template: 'H100 SXM 80GB', count: 4 }, quantization: 'fp16', runtime: 'vllm' });
  assert.equal(auto.strategy.auto, true);
  assert.ok(['tensor', 'pipeline', 'hybrid_tp_pp', 'data'].includes(auto.strategy.key), auto.strategy.key);

  const plain = engine.predict({ model: 'qwen3.8_27b', hardware: 'RTX 5090', quantization: 'q4', runtime: 'llama_cpp' });
  const spec = engine.predict({ model: 'qwen3.8_27b', hardware: 'RTX 5090', quantization: 'q4', runtime: 'llama_cpp', speculation: { method: 'mtp' } });
  assert.ok(spec.decode.speculationMultiplier > 1.3 && spec.decode.speculationMultiplier < 2.8, `MTP multiplier ${spec.decode.speculationMultiplier}`);
  assert.ok(spec.decode.tokensPerSecond > plain.decode.tokensPerSecond);
  assert.equal(spec.config.speculation.method, 'mtp');

  const spill = engine.predict({ model: 'llama3.3_70b', hardware: 'RTX 4090', quantization: 'q4', runtime: 'llama_cpp' });
  assert.equal(spill.fits, false);
  assert.ok(spill.warnings.some(warning => /spill|system RAM/.test(warning)), spill.warnings.join(' | '));

  // Batch semantics: the aggregate is per-user x batch; per-user falls as the batch grows.
  const single = engine.predict({ model: 'llama3_8b', hardware: 'H100', quantization: 'fp16', runtime: 'vllm', batchSize: 1 });
  const batched = engine.predict({ model: 'llama3_8b', hardware: 'H100', quantization: 'fp16', runtime: 'vllm', batchSize: 64 });
  assert.ok(Math.abs(batched.decode.tokensPerSecond - batched.decode.perUserTokensPerSecond * 64) < 1, 'aggregate = per-user x batch');
  assert.ok(batched.decode.perUserTokensPerSecond < single.decode.perUserTokensPerSecond, 'per-user rate falls with concurrency');
  assert.ok(batched.decode.tokensPerSecond > single.decode.tokensPerSecond * 20, `64 users on an H100 aggregate ${batched.decode.tokensPerSecond} vs single ${single.decode.tokensPerSecond}`);
  assert.ok(batched.decode.perUserTokensPerSecond > 40, `per-user at 64 concurrent: ${batched.decode.perUserTokensPerSecond}`);

  const sweeps = engine.sweep({ model: 'llama3_8b', hardware: 'RTX 4090', quantization: 'q4', runtime: 'llama_cpp' }, { levels: [1, 4, 16] });
  assert.ok(sweeps.context.points.length > 3);
  assert.equal(sweeps.concurrency.points.length, 3);
});

test('speculation reports slowdowns and compares against a separate target-only run', () => {
  const engine = sdk.createEngine();
  const request = { model: 'llama3_8b', hardware: 'RTX 3090', quantization: 'Q4_K_M', runtime: 'llama_cpp', strategy: 'pipeline' };
  const plain = engine.predict(request);
  const slow = engine.predict({ ...request, speculation: { method: 'draft_model', draftRatio: 0.5, acceptance: 0.1 } });
  assert.ok(slow.decode.speculationMultiplier > 0 && slow.decode.speculationMultiplier < 1);
  assert.equal(slow.decode.withoutSpeculation, plain.decode.tokensPerSecond);
  const limited = { ...request, hardware: { template: 'RTX 3090', memoryGB: 8 } };
  const fitsAlone = engine.predict(limited);
  const spill = engine.predict({ ...limited, speculation: { method: 'draft_model', draftRatio: 0.5, acceptance: 0.1 } });
  assert.equal(fitsAlone.fits, true);
  assert.equal(spill.fits, false);
  assert.equal(spill.decode.withoutSpeculation, fitsAlone.decode.tokensPerSecond);
  const missing = engine.predict({ ...request, speculation: { method: 'mtp' } });
  assert.equal(missing.decode.withoutSpeculation, null);
  assert.equal(missing.decode.tokensPerSecond, plain.decode.tokensPerSecond);
});

test('measured comparisons retain KV, speculation and the scope of output parity', () => {
  const snapshot = JSON.parse(fs.readFileSync(path.join(distDir, 'localmaxxing-snapshot.json'), 'utf8'));
  const engine = sdk.createEngine({ snapshot });
  const request = { model: 'qwen3.8_27b', hardware: 'Intel Arc Pro B70', runtime: 'vllm', quantization: 'GPTQ INT4', promptTokens: 128, outputTokens: 128 };
  const spec = { method: 'mtp', tokens: 2 };
  const matched = engine.predict({ ...request, kvCacheCompression: 'fp8_kv', speculation: spec }).measured.nearest;
  assert.equal(matched.tokensPerSecond, 52.2);
  assert.equal(matched.sameSetup, true);
  assert.equal(matched.qualityStatus, 'unchecked');
  assert.equal(matched.kvCacheDtype, 'fp8');
  const fp16 = engine.predict({ ...request, speculation: spec }).measured.nearest;
  assert.notEqual(fp16.tokensPerSecond, 52.2);
  assert.equal(fp16.sameSetup, false);
  const lfm = engine.predict({ model: 'lfm2.5_24b_a2b', hardware: 'Intel Arc Pro B70', quantization: 'Q8_0', runtime: 'llama_cpp' }).measured.labTuned;
  assert.equal(lfm.qualityStatus, 'tokens-matched');
  assert.equal(lfm.sameSetup, true);
  assert.ok(lfm.tokensPerSecond / lfm.baselineTokensPerSecond > 3.28);
  assert.match(lfm.qualityNote, /12 prompts/);
});

test('benchmark evidence makes calibration available; catalogs list models and hardware', () => {
  const snapshot = JSON.parse(fs.readFileSync(path.join(distDir, 'localmaxxing-snapshot.json'), 'utf8'));
  assert.equal(snapshot.goldCases.length, loadSnapshot(null).goldCases.length);
  const engine = sdk.createEngine({ snapshot });
  const result = engine.predict({ model: 'qwen3.6_35b_a3b', hardware: 'AMD Strix Halo (Ryzen AI Max+ 395)', quantization: 'q4', runtime: 'llama_cpp', promptTokens: 512, outputTokens: 128 });
  assert.ok(['strong', 'directional'].includes(result.ceiling.confidence), `confidence ${result.ceiling.confidence}`);
  assert.ok(result.ceiling.peers > 0);

  const uncalibrated = sdk.createEngine().predict({ model: 'qwen3.6_35b_a3b', hardware: 'AMD Strix Halo (Ryzen AI Max+ 395)', quantization: 'q4', runtime: 'llama_cpp' });
  assert.equal(uncalibrated.ceiling.confidence, 'uncalibrated');

  const models = engine.listModels();
  const hardware = engine.listHardware();
  assert.ok(models.length > 80 && models.some(model => model.key === 'qwen3.8_27b'));
  assert.ok(hardware.length > 60 && hardware.some(device => device.key === 'RTX 4090'));
  assert.equal(models.find(model => model.key === 'qwen3.6_27b').supersededBy, 'qwen3.8_27b');
});

test('the evidence snapshot carries the lab rows and predictions expose measured references', () => {
  const snapshot = JSON.parse(fs.readFileSync(path.join(distDir, 'localmaxxing-snapshot.json'), 'utf8'));
  const lab = JSON.parse(fs.readFileSync(path.join(repoRoot, 'data', 'lab-evidence.json'), 'utf8'));
  assert.equal(snapshot.labCases.length, lab.rows.length);
  const engine = sdk.createEngine({ snapshot });

  const b70 = engine.predict({ model: 'ornith_1.5_35b_a3b', hardware: 'Intel Arc Pro B70', quantization: 'Q4_K_M', runtime: 'llama_cpp', promptTokens: 1024, outputTokens: 256 });
  assert.equal(b70.measured.nearest.origin, 'lab');
  assert.equal(b70.measured.nearest.stack, 'lab-baseline');
  assert.equal(b70.measured.nearest.tokensPerSecond, 105.78);
  assert.equal(b70.measured.nearest.sameSetup, true);
  assert.equal(b70.measured.labTuned.stack, 'tuned');
  assert.equal(b70.measured.labTuned.tokensPerSecond, 131.46);
  assert.match(b70.measured.labTuned.url, /github\.com\/steveseguin\/b70-optimization-lab/);
  // The tuned stack sits between the stock projection and the optimized target.
  assert.ok(b70.measured.labTuned.tokensPerSecond > b70.ceiling.expectedTokensPerSecond);
  assert.ok(b70.measured.labTuned.tokensPerSecond <= b70.ceiling.optimizedTokensPerSecond);

  // Community gold rows serve as nearest measured elsewhere; no lab rows exist off Intel.
  const nvidia = engine.predict({ model: 'qwen3.8_27b', hardware: 'RTX 5090', quantization: 'Q4_K_M', runtime: 'llama_cpp', promptTokens: 1024, outputTokens: 256 });
  assert.equal(nvidia.measured.labTuned, null);
  if (nvidia.measured.nearest) assert.equal(nvidia.measured.nearest.origin, 'community');

  // Without evidence there is nothing measured to show.
  assert.deepEqual(sdk.createEngine().predict({ model: 'ornith_1.5_35b_a3b', hardware: 'Intel Arc Pro B70', quantization: 'Q4_K_M', runtime: 'llama_cpp' }).measured, { nearest: null, labTuned: null });
});

test('UMD bundle loads via require() and as a browser global', () => {
  const umdPath = path.join(distDir, 'mlbottleneck-engine.umd.js');
  const viaRequire = require(umdPath);
  assert.equal(typeof viaRequire.createEngine, 'function');
  const sandbox = { self: {} };
  sandbox.self.self = sandbox.self;
  vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(umdPath, 'utf8'), sandbox, { filename: 'mlbottleneck-engine.umd.js' });
  assert.equal(typeof sandbox.self.MLBottleneck.createEngine, 'function');
  const engine = sandbox.self.MLBottleneck.createEngine();
  const result = engine.predict({ model: 'gemma4_26b_a4b', hardware: 'Mac M4 Max (128)', quantization: 'q4', runtime: 'mlx' });
  assert.ok(result.decode.tokensPerSecond > 40 && result.decode.tokensPerSecond < 200, `${result.decode.tokensPerSecond}`);
});

test('dist/ is in sync with engine.js and sdk/api.js', () => {
  const bundle = fs.readFileSync(path.join(distDir, 'mlbottleneck-engine.mjs'), 'utf8');
  const engineSource = fs.readFileSync(path.join(repoRoot, 'engine.js'), 'utf8');
  // A distinctive line from the engine must appear verbatim (indented) in the bundle.
  const probe = engineSource.split('\n').find(line => line.startsWith('const MOE_PREFILL_TOKENS_PER_EXPERT_REF'));
  assert.ok(probe && bundle.includes(`    ${probe}`), 'bundle is stale: run npm run build:sdk');
  assert.ok(bundle.includes('function predict(request = {})'));
});


test('Flash Next mixed checkpoint sizes separate host lookup from GPU weights', () => {
  const engine = sdk.createEngine();
  const request = { model: 'qwen3.8_flash_next', hardware: { template: 'RTX 3090', count: 3 }, runtime: 'llama_cpp', quantization: 'GSQ-RCO IQ3_S', promptTokens: 512, outputTokens: 128 };
  const resident = engine.predict(request);
  const host = engine.predict({ ...request, lookupPlacement: 'ram' });
  assert.equal(resident.memory.checkpointWeightsGB, 83.6);
  assert.equal(host.memory.checkpointWeightsGB, 83.6);
  assert.equal(host.memory.residentWeightsGB, 54.8);
  assert.equal(host.memory.hostLookupGB, 28.8);
  assert.equal(resident.memory.hostLookupGB, 0);
  assert.equal(host.fits, true);
  assert.equal(resident.fits, false);
  assert.ok(host.warnings.some(w => /host RAM/.test(w)));
  for (const hardware of ['Mac M3 Ultra (512)', 'AMD Strix Halo (Ryzen AI Max+ 395)', 'NVIDIA DGX Spark (GB10)']) {
    const unified = engine.predict({ ...request, hardware, lookupPlacement: 'ram' });
    assert.equal(unified.memory.residentWeightsGB, 83.6, hardware);
    assert.equal(unified.memory.hostLookupGB, 0, hardware);
  }
  assert.throws(() => engine.predict({ ...request, model: 'llama3_8b' }), /only for Qwen/);
  assert.throws(() => engine.predict({ ...request, lookupPlacement: 'ssd' }), /lookupPlacement/);
  const old = { model: 'llama3_8b', hardware: 'RTX 4090', runtime: 'llama_cpp' };
  assert.deepEqual(engine.predict(old).decode, engine.predict({ ...old, lookupPlacement: 'ram' }).decode);
});

test('Flash architectures preserve verified KV shape and MXFP4 format identity', () => {
  const engine = sdk.createEngine();
  assert.equal(engine.engine.getQuantFormat('MXFP4').bitsPerWeight, 4.25);
  assert.equal(engine.engine.getQuantFormat('NVFP4').bitsPerWeight, 4.5);
  const glm = engine.predict({ model: 'glm5.3_flash', hardware: { template: 'H200', count: 4 }, quantization: 'FP8', runtime: 'vllm', promptTokens: 2048, outputTokens: 256, includeRaw: true });
  const cacheGB = glm.raw.metrics.reduce((sum, m) => sum + m.residentKvCacheGB, 0);
  assert.ok(Math.abs(cacheGB - 11 * 512 * 2 * 2304 / 1e9) < 1e-9, '11 MLA layers; 512 latent channels and no RoPE channel');
  const ds = engine.predict({ model: 'deepseek_v4.1_flash', hardware: { template: 'H200', count: 8 }, quantization: 'FP8', includeRaw: true });
  assert.equal(ds.raw.config.prefillActiveParamsB, 8);
  assert.equal(ds.raw.config.activeParamsB, 16);
  assert.ok(ds.memory.lookupTableGB >= 196);
  assert.ok(engine.catalogs.RUNTIME_GUIDES.find(r => r.key === 'strata').measured.length > 0);
});
