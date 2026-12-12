import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

export function loadSnapshot(snapshotPath = process.env.ML_BOTTLENECK_TEST_SNAPSHOT) {
  const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
  const source = fs.readFileSync(snapshotPath || path.join(repoRoot, 'data', 'localmaxxing-snapshot.js'), 'utf8');
  const context = { window: {} };
  vm.createContext(context);
  vm.runInContext(source, context);
  return context.window.LOCALMAXXING_SNAPSHOT;
}

// Numerical pins use a reviewed corpus; live evidence guards still use loadSnapshot().
export function loadCalibrationFixture() {
  return JSON.parse(fs.readFileSync(new URL('./fixtures/calibration-2026-08-24.json', import.meta.url), 'utf8'));
}

// The lab rows the page loads from data/lab-evidence.js (generated from the
// JSON by scripts/stamp-engine.mjs); the JSON is the source of truth here.
export function loadLabEvidence() {
  const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
  return JSON.parse(fs.readFileSync(path.join(repoRoot, 'data', 'lab-evidence.json'), 'utf8'));
}

class FakeClassList {
  constructor() {
    this.classes = new Set();
  }

  add(...values) {
    values.forEach(value => this.classes.add(value));
  }

  remove(...values) {
    values.forEach(value => this.classes.delete(value));
  }

  contains(value) {
    return this.classes.has(value);
  }

  toggle(value) {
    if (this.classes.has(value)) {
      this.classes.delete(value);
      return false;
    }
    this.classes.add(value);
    return true;
  }
}

class FakeCanvasContext {
  scale() {}
  fillRect() {}
  clearRect() {}
  beginPath() {}
  moveTo() {}
  lineTo() {}
  stroke() {}
  fill() {}
  arc() {}
  roundRect() {}
  fillText() {}
  setLineDash() {}
  save() {}
  restore() {}
  closePath() {}
}

class FakeElement {
  constructor(id = '', tagName = 'div') {
    this.id = id;
    this.tagName = tagName.toUpperCase();
    this.value = '';
    this.innerHTML = '';
    this.textContent = '';
    this.children = [];
    this.style = {};
    this.attributes = {};
    this.listeners = new Map();
    this.classList = new FakeClassList();
    this.dataset = {};
    this.checked = false;
    this.disabled = false;
    this.selected = false;
    this.width = 1200;
    this.height = 300;
    this.nextElementSibling = null;
  }

  appendChild(child) {
    this.children.push(child);
    child.parentElement = this;
    if (this.tagName === 'SELECT' && child.selected) {
      this.value = child.value;
    }
    return child;
  }

  addEventListener(type, handler) {
    if (!this.listeners.has(type)) {
      this.listeners.set(type, []);
    }
    this.listeners.get(type).push(handler);
  }

  dispatchEvent(type) {
    for (const handler of this.listeners.get(type) || []) {
      handler({ target: this });
    }
  }

  setAttribute(name, value) {
    this.attributes[name] = value;
  }

  removeAttribute(name) {
    delete this.attributes[name];
  }

  getContext() {
    return new FakeCanvasContext();
  }

  getBoundingClientRect() {
    return { width: 1200, height: 300 };
  }

  querySelector(selector) {
    if (this.id === 'systemAnalysis' && selector === '.rate-value') {
      const match = this.innerHTML.match(/<div class="rate-value">([\s\S]*?)<\/div>/);
      if (match) return { textContent: match[1].replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim() };
    }
    if (this.id === 'systemAnalysis' && selector === '.ceiling-ladder .ladder-row[data-tier="is-engine"] .ladder-value strong') {
      const match = this.innerHTML.match(/<div class="ladder-row" data-tier="is-engine">[\s\S]*?<span class="ladder-value"><strong>([^<]+)<\/strong>/);
      if (match) return { textContent: match[1] };
    }
    return null;
  }

  querySelectorAll() {
    return [];
  }
}

function inferTagName(id) {
  if (['modelPreset', 'quantizationType', 'architectureType', 'routingType', 'attentionMechanism', 'dtype', 'parallelismStrategy', 'optimizationMode', 'runtimeFramework', 'batchSize', 'scenarioPreset', 'modelFilter', 'hardwareFilter', 'quantizationFilter'].includes(id)) {
    return 'select';
  }
  if (['utilizationChart', 'topologyCanvas'].includes(id)) {
    return 'canvas';
  }
  if (id === 'llmTable') {
    return 'table';
  }
  if (id === '__llmTableTbody') {
    return 'tbody';
  }
  if (id === 'loadDevicesBtn') {
    return 'button';
  }
  return 'input';
}

function createDocument(defaultValues) {
  const elements = new Map();
  const domReadyHandlers = [];

  const getElementById = (id) => {
    if (!elements.has(id)) {
      const element = new FakeElement(id, inferTagName(id));
      if (id in defaultValues) {
        element.value = String(defaultValues[id]);
      }
      elements.set(id, element);
    }
    return elements.get(id);
  };

  const document = {
    getElementById,
    createElement(tagName) {
      return new FakeElement('', tagName);
    },
    querySelector(selector) {
      if (selector === '#llmTable tbody') {
        return getElementById('__llmTableTbody');
      }
      return null;
    },
    querySelectorAll(selector) {
      if (selector === 'th[data-sort]' || selector === 'th') {
        return [];
      }
      if (selector === '#modelConfigContent input, #modelConfigContent select') {
        return [...elements.values()].filter(element => element.tagName === 'INPUT' || element.tagName === 'SELECT');
      }
      return [];
    },
    addEventListener(type, handler) {
      if (type === 'DOMContentLoaded') {
        domReadyHandlers.push(handler);
      }
    }
  };

  const requiredIds = [
    'modelPreset', 'quantizationType', 'totalParamsB', 'batchSize', 'promptTokens', 'outputTokens', 'seqLength', 'hiddenSize', 'numLayers',
    'numHeads', 'numKVHeads', 'intermediateSize', 'architectureType', 'activeParamsB', 'numExperts',
    'activeExperts', 'routingType', 'attentionMechanism', 'dtype', 'parallelismStrategy', 'optimizationMode',
    'kvCacheCompression', 'runtimeFramework', 'hoursPerDay', 'costPerKwh', 'systemAnalysis', 'alerts', 'utilizationChart',
    'devices', 'llmTable', '__llmTableTbody', 'modelFilter', 'hardwareFilter', 'quantizationFilter',
    'modelSummary', 'topologyCanvas', 'topologyContainer', 'executionMap', 'executionStrategyControls', 'loadDevicesBtn', 'scenarioPreset'
  ];

  requiredIds.forEach(getElementById);

  return { document, elements, domReadyHandlers };
}

export function loadApp(options = {}) {
  const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
  const html = fs.readFileSync(path.join(repoRoot, 'index.html'), 'utf8');
  const scriptMatches = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
  const script = scriptMatches.at(-1)?.[1];
  if (!script) {
    throw new Error('Unable to locate inline application script in index.html');
  }
  // The physics engine is a separate classic script loaded before the
  // application script; both share one global lexical scope, as in the browser.
  const engineSource = fs.readFileSync(path.join(repoRoot, 'engine.js'), 'utf8');

  const defaultValues = {
    modelPreset: 'llama3_8b',
    quantizationType: 'q4',
    totalParamsB: '400',
    batchSize: '1',
    promptTokens: '16384',
    outputTokens: '4096',
    seqLength: '20480',
    hiddenSize: '16384',
    numLayers: '120',
    numHeads: '128',
    numKVHeads: '8',
    intermediateSize: '32768',
    architectureType: 'transformer',
    activeParamsB: '400',
    numExperts: '1',
    activeExperts: '1',
    routingType: 'auto',
    attentionMechanism: 'auto',
    dtype: 'q4',
    parallelismStrategy: 'auto',
    optimizationMode: 'none',
    kvCacheCompression: 'none',
    runtimeFramework: 'auto',
    hoursPerDay: '8',
    costPerKwh: '0.12',
    modelFilter: '',
    hardwareFilter: '',
    quantizationFilter: ''
  };

  const { document, elements, domReadyHandlers } = createDocument(defaultValues);

  const localStorage = {
    store: new Map(),
    getItem(key) {
      return this.store.has(key) ? this.store.get(key) : null;
    },
    setItem(key, value) {
      this.store.set(key, String(value));
    },
    removeItem(key) {
      this.store.delete(key);
    }
  };

  class FakeChart {
    constructor(ctx, config) {
      this.ctx = ctx;
      this.config = config;
    }
    destroy() {}
    update() {}
  }

  const window = {
    devicePixelRatio: 1,
    addEventListener() {},
    removeEventListener() {}
  };

  const sandbox = {
    window,
    document,
    console,
    localStorage,
    alert() {},
    navigator: { userAgent: 'node' },
    Chart: FakeChart,
    setTimeout() {
      return 0;
    },
    clearTimeout() {},
    Math,
    JSON,
    Number,
    String,
    Array,
    Object,
    parseFloat,
    parseInt,
    isNaN,
    Infinity
  };

  sandbox.globalThis = sandbox;
  window.window = window;
  window.document = document;
  window.localStorage = localStorage;
  window.Chart = FakeChart;
  if (options.snapshot) {
    window.LOCALMAXXING_SNAPSHOT = options.snapshot;
  }
  // Lab evidence loads by default like in the page; pass labEvidence: null to omit it.
  if (options.labEvidence !== null) {
    window.LAB_EVIDENCE = options.labEvidence || loadLabEvidence();
  }

  vm.createContext(sandbox);
  vm.runInContext(engineSource, sandbox, { filename: 'engine.js' });
  vm.runInContext(fs.readFileSync(path.join(repoRoot, 'data', 'model-blueprints.js'), 'utf8'), sandbox, { filename: 'model-blueprints.js' });
  vm.runInContext(fs.readFileSync(path.join(repoRoot, 'sdk', 'benchmarks.js'), 'utf8'), sandbox, { filename: 'benchmarks.js' });
  vm.runInContext(script, sandbox, { filename: 'index.html.inline.js' });
  domReadyHandlers.forEach(handler => handler());

  const hooks = sandbox.window.__mlBottleneckTestHooks;
  if (!hooks) {
    throw new Error('Test hooks were not exposed by the app');
  }

  return {
    hooks,
    sandbox,
    elements,
    setValue(id, value) {
      const element = elements.get(id) || document.getElementById(id);
      element.value = String(value);
      return element;
    },
    applyPreset(modelPreset) {
      this.setValue('modelPreset', modelPreset);
      hooks.updateModelConfigFromPreset();
    }
  };
}
