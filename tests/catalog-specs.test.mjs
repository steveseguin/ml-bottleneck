import test from 'node:test';
import assert from 'node:assert/strict';
import { loadApp } from './load-index-app.mjs';

test('text decode uses active weights and the executed attention layers of new presets', () => {
  const H = loadApp().hooks;
  // Publisher configs and weight indexes. Inkling executes its middle twelve layers three times.
  for (const [key, layers, active, full, sliding, window, kvHeads, dim] of [
    ['inkling2_mini', 48, 5.4, 8, 40, 1024, 8, 128],
    ['lfm3_1.7b', 24, 1.728801536, 6, 5, 256, 4, 128],
    ['lfm2.5_24b_a2b', 40, 2.45, 10, 0, 0, 8, 64],
    ['lfm2.5_8b_a1b', 24, 1.5, 6, 0, 0, 8, 64],
    ['nemotron_nano_12b_v2', 62, 12.310001152, 6, 0, 0, 8, 128],
    ['nemotron3_nano_4b', 42, 4, 4, 0, 0, 8, 128],
    ['nemotron3_nano_30b_a3b', 52, 3.5, 6, 0, 0, 2, 128],
    ['nemotron3.5_lightning_30b_a3b', 52, 3, 6, 0, 0, 2, 128],
    ['nemotron3_super_120b_a12b', 88, 12, 8, 0, 0, 2, 128],
    ['nemotron3_ultra_550b_a55b', 108, 55, 12, 0, 0, 2, 128],
    ['qwen3.5_0.8b', 24, 0.752393024, 6, 0, 0, 2, 256],
    ['qwen3.5_2b', 24, 1.881825088, 6, 0, 0, 2, 256],
    ['qwen3.5_4b', 32, 4.205751296, 8, 0, 0, 4, 256]
  ]) {
    const c = H.normalizeModelConfig({ ...H.MODEL_PRESETS[key], batchSize: 1 });
    assert.equal(c.numLayers, layers, key);
    assert.equal(c.activeParamsB, active, key);
    for (const depth of [128, 32768]) {
      const fp16Bytes = 4 * kvHeads * dim * (full * depth + sliding * Math.min(depth, window));
      assert.equal(H.calculateKVCacheBytes(c, 1, depth), fp16Bytes, key);
      assert.equal(H.calculateKVCacheBytes({ ...c, kvCacheCompression: 'q8_kv' }, 1, depth), fp16Bytes * 8.5 / 16, key);
      assert.equal(H.calculateKVCacheBytes({ ...c, kvCacheCompression: 'fp8_kv' }, 1, depth), fp16Bytes / 2, key);
    }
  }
});

// Primary sources verified 2026-09-05; keep these independent of the presets.
// microsoft/Phi-3-{mini,medium}-4k-instruct and Phi-3-mini-128k-instruct/config.json.
// Google: github.com/google/gemma_pytorch/blob/main/gemma/config.py.
test('Phi-3 and original Gemma dimensions match their published architectures', () => {
  const H = loadApp().hooks;
  for (const [key, layers, heads, kvHeads, headDim, intermediate, context] of [
    ['phi3_14b', 40, 40, 10, 128, 17920, 4096],
    ['phi3_medium_14b', 40, 40, 10, 128, 17920, 4096],
    ['phi3_3.8b', 32, 32, 32, 96, 8192, 4096],
    ['phi3_mini_3.8b', 32, 32, 32, 96, 8192, 131072],
    ['gemma_7b', 28, 16, 16, 256, 24576, 8192],
  ]) {
    const p = H.MODEL_PRESETS[key];
    assert.deepEqual([p.numLayers, p.numHeads, p.numKVHeads, p.headDim, p.intermediateSize, p.contextLength],
      [layers, heads, kvHeads, headDim, intermediate, context], key);
    // At a short context every attention layer has 1024 resident positions.
    const config = H.normalizeModelConfig({ ...p, batchSize: 1, seqLength: 1024 });
    assert.equal(H.calculateKVCacheBytes(config), layers * 2 * kvHeads * headDim * 2 * 1024, `${key} fp16 KV bytes`);
  }
});

// NVIDIA RTX Blackwell architecture whitepaper, tables 3-6. Dense tensor
// FP16/BF16/FP8 with FP32 accumulation, NOT RT TFLOPS or sparse AI TOPS.
test('GeForce Blackwell peaks use the documented arithmetic and accumulation precision', () => {
  const H = loadApp().hooks;
  for (const [key, fp32, fp16, fp8, int8, fp4] of [
    ['RTX 5090', 104.8, 209.5, 419, 838, 1676],
    ['RTX 5080', 56.3, 112.6, 225.1, 450.2, 900.4],
    ['RTX 5070 Ti', 43.9, 87.9, 175.8, 351.5, 703],
    ['RTX 5070', 30.9, 61.7, 123.5, 246.9, 493.9],
    // Derived using vendor core counts/boost clocks and the same SM ratios.
    ['RTX 5060 Ti 16GB', 23.7, 47.4, 94.8, 189.6, 379.2],
    ['RTX 5060 Ti 8GB', 23.7, 47.4, 94.8, 189.6, 379.2],
    ['RTX 5090 SUPRIM SOC', 111.6, 223.3, 446.5, 893.1, 1786.1],
  ]) {
    const c = H.DEVICE_TEMPLATES[key].computeTFlops;
    assert.deepEqual([c.float32, c.float16, c.bfloat16, c.fp8, c.int8, c.q4],
      [fp32, fp16, fp16, fp8, int8, fp4], key);
  }
});

test('RTX 4070 Ti Super uses its own shader peak and dense Ada tensor rates', () => {
  const device = loadApp().hooks.DEVICE_TEMPLATES['RTX 4070 Ti Super'];
  // NVIDIA: 8448 CUDA cores, 2.61 GHz boost; Ada dense FP32-accumulate ratios.
  assert.equal(device.computeTFlops.float32, 44.1);
  assert.equal(device.computeTFlops.float16, 88.2);
  assert.equal(device.computeTFlops.bfloat16, 88.2);
  assert.equal(device.computeTFlops.fp8, 176.4);
  assert.equal(device.computeTFlops.int8, 352.8);
  assert.equal(device.powerWatts, 285);
});

test('Gemma 2 alternates sliding and global attention with the published head dimensions', () => {
  const H = loadApp().hooks;
  // google/gemma_pytorch/gemma/config.py: get_config_for_{2b_v2,9b,27b}.
  for (const [key, layers, kvHeads, headDim, intermediate, parameters] of [
    ['gemma2_2b', 26, 4, 256, 9216, 2614341888],
    ['gemma2_9b', 42, 8, 256, 14336, 9241705984],
    ['gemma2_27b', 46, 16, 128, 36864, 27227128320],
  ]) {
    const p = H.MODEL_PRESETS[key];
    assert.equal(p.totalParamsB, parameters / 1e9, `${key} official safetensors count`);
    assert.equal(p.headDim, headDim, key);
    assert.equal(p.intermediateSize, intermediate, key);
    assert.equal(p.fullAttentionLayers, layers / 2, key);
    assert.equal(p.slidingWindow, 4096, key);
    assert.equal(p.contextLength, 8192, key);
    const config = H.normalizeModelConfig({ ...p, seqLength: 8192, batchSize: 1 });
    assert.equal(H.calculateKVCacheBytes(config), (layers / 2) * (8192 + 4096) * 2 * kvHeads * headDim * 2, key);
  }
});
