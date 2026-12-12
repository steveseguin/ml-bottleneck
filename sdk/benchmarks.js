// Shared by the static site and SDK. Only measured decode per user is scored.
// Never send raw plan exports, engine flags, paths, or private device labels.
const VALUE_WORKLOADS = {
    dense: { label: 'Dense', model: 'granite4.1_8b' },
    moe: { label: 'MoE', model: 'gemma4_26b_a4b' },
    vision: { label: 'Image + text', model: 'qwen4_35b_a3b', image: { width: 1024, height: 1024 } },
    // https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct
    large: { label: 'Large dense', model: 'llama3.3_70b', contextLength: 131072 }
};

function rankHardwareValue({ workload = 'dense', prices, cards = 1, promptTokens = 4096, quantization = 'q4' } = {}) {
    if (!Object.hasOwn(VALUE_WORKLOADS, workload) || ![1,2,4,6,8].includes(cards) ||
        !Number.isSafeInteger(promptTokens) || promptTokens < 1 || !['q4','int8','bfloat16'].includes(quantization) ||
        !prices || typeof prices !== 'object') throw Error('Check workload, price map, cards and prompt length.');
    const { model, image } = VALUE_WORKLOADS[workload];
    const preset = MODEL_PRESETS[model];
    const config = normalizeModelConfig({ ...preset, modelPreset: model, runtimeFramework: 'llama_cpp',
        promptTokens, outputTokens: 128, seqLength: promptTokens + 128, batchSize: 1,
        quantizationType: quantization, dtype: quantization, quantFormat: '', kvCacheCompression: 'none',
        optimizationMode: 'none', parallelismStrategy: cards === 1 ? 'pipeline' : 'tensor' });
    const vision = image && analyzeVision(config, image);
    const visualTokens = vision?.estimate?.tokensPerImage || 0;
    config.promptTokens += visualTokens;
    config.seqLength += visualTokens;
    if (config.seqLength > (preset.contextLength || VALUE_WORKLOADS[workload].contextLength)) throw Error('This prompt and reply exceed the model context limit.');
    return Object.entries(prices).map(([template, usd]) => {
        if (!Object.hasOwn(DEVICE_TEMPLATES, template) || !Number.isFinite(usd) || usd <= 0 || usd > 1e8)
            throw Error('Use catalog hardware keys and positive USD prices per card.');
        const devices = Array.from({length: cards}, (_, id) => ({ ...DEVICE_TEMPLATES[template], template, id: id + 1 }));
        const metrics = calculateMetricsForConfig(config, devices);
        const projectorGB = vision?.projectorGB || 0;
        const fits = metrics.every((m,i) => !m.hasOverflow && (m.rawMemoryUtilization ?? m.memoryUtilization) + (i ? 0 : 100 * projectorGB / devices[i].memoryGB) <= 100);
        const ceiling = calculateProjectionBounds(config, metrics, config.parallelismStrategy, devices).physicalTokS;
        const costUSD = cards * usd;
        return { template, cards, costUSD, model, fits, visualTokens, projectorGB,
            idealTokS: fits ? ceiling : null, perThousandUSD: fits ? ceiling * 1000 / costUSD : null };
    }).sort((a,b) => (b.perThousandUSD || 0) - (a.perThousandUSD || 0) || a.costUSD - b.costUSD);
}

function benchmarkGitHub(value) {
    if (!value) return '';
    const link = new URL(value);
    if (link.origin !== 'https://github.com' || link.username || link.password ||
        !/^\/[A-Za-z0-9_.-]+(?:\/[A-Za-z0-9_.-]+)*\/?$/.test(link.pathname))
        throw Error('Use a public https://github.com/ link.');
    return link.origin + link.pathname;
}

function benchmarkRecord(config, devices, measurement, forecast, metrics) {
    const observed = measurement?.decodeTokS;
    if (!Number.isFinite(observed) || observed <= 0 || !(forecast?.optimizedTokS > 0) ||
        !Number.isFinite(forecast.optimizedTokS) || !metrics.every(m => m.decodeTimeBreakdown))
        throw Error('Enter a positive decode rate per user for a language model.');
    const spec = getSpeculationPlan(config);
    const modelId = id => typeof id === 'string' && /^[\w.-]+\/[\w.-]+$/.test(id) ? id : '';
    const preset = Object.hasOwn(MODEL_PRESETS,config.modelPreset) ? config.modelPreset : 'custom';
    const setup = {
        model: modelId(config.hfId) || preset,
        hardware: devices.map(d => [Object.hasOwn(DEVICE_TEMPLATES,d.template) ? d.template : 'Custom',d.memoryGB,d.localBandwidthGBps,d.networkBandwidthGBps,
            d.hostLinkGBps,d.ddr5BandwidthGBps,d.backend,Object.entries(d.computeTFlops || {}).sort(),
            d.sustainedBandwidthGBps,d.kernelOverheadScale,d.pcieGeneration,d.pcieLanes,d.type]),
        architecture: [config.totalParamsB,config.activeParamsB,config.numLayers,config.hiddenSize,config.numHeads,
            config.numKVHeads,config.headDim,config.activeExperts,config.numExperts,config.attentionMechanism,
            config.fullAttentionLayers,config.slidingWindow,config.executedLoop,config.baseActiveParamsB,
            config.lookupParamsB,config.slidingWindowLayers,config.linearAttentionLayers],
        execution: [config.decodeBytesPerPassGB,config.residentWeightsGB,config.decodeOverheadMs],
        quantization: config.quantFormat || config.quantizationType, kv: config.kvCacheCompression || 'none',
        prompt: config.promptTokens, output: config.outputTokens, users: config.batchSize,
        runtime: getFrameworkProfile(config, devices).key, strategy: config.parallelismStrategy,
        transfer: config.transferMode || 'auto', lookup: config.lookupPlacement || 'device', ple: config.pleFormat || '',
        offload: config.cpuMoeLayers || 0, optimization: config.optimizationMode || 'none',
        draft: spec ? [spec.method, spec.draftTokens, modelId(config.specDraftModel) || (config.specDraftModel ? 'custom' : ''),
            spec.acceptance, spec.draftParamsB, config.specDraftRatio] : null,
        task: String(measurement.task || 'General').trim().slice(0,64) || 'General'
    };
    const trial = simulateOptimizations(config, devices, 2).trials[0];
    const stage = {weights:'weight reads',kv:'KV reads',gemm:'matrix math',attention:'attention',
        runtime:'runtime overhead',coordination:'GPU transfers',draft:'drafting'}[trial?.stage];
    const gain = (trial?.expectedTokS / forecast.expectedTokS - 1) * 100;
    const suggestion = observed > forecast.physicalTokS * 1.05 ? 'Check per-user units, hardware and draft acceptance before using this run for calibration.'
        : metrics.some(m=>m.hasOverflow) ? 'Reduce memory spill before tuning kernels.'
        : gain >= 1 ? 'Profile ' + stage + ' first. Doubling that stage models a ' + Math.round(gain) + '% gain over the SDK estimate.'
        : 'Check timing across repeated warm runs.';
    const optional = key => {
        const value = measurement[key];
        if (value == null || value === '') return null;
        if (!Number.isFinite(value) || value <= 0) throw Error('Use positive numbers for optional measurements.');
        return value;
    };
    return { id: globalThis.crypto.randomUUID(), time: new Date().toISOString(), setup: JSON.parse(JSON.stringify(setup)),
        decodeTokS: observed, targetTokS: forecast.optimizedTokS, expectedTokS: forecast.expectedTokS,
        physicalTokS: forecast.physicalTokS, targetPercent: observed * 100 / forecast.optimizedTokS,
        prefillTokS: optional('prefillTokS'), ttftMs: optional('ttftMs'), peakGB: optional('peakGB'),
        build: String(measurement.build || '').trim().slice(0,100), notes: String(measurement.notes || '').trim().slice(0,500),
        github: benchmarkGitHub(measurement.github), suggestion };
}

const HUB_RUN_REPO = 'mlbottleneck-runs';
const HUB_ORIGIN = 'https://huggingface.co';
const HUB_OWNER = /^[a-z0-9][a-z0-9_-]{0,95}$/i;

function validBenchmark(run) {
    const s = run?.setup;
    return typeof run?.id === 'string' && /^[a-f0-9-]{36}$/i.test(run.id) &&
        typeof run.time === 'string' && Number.isFinite(Date.parse(run.time)) &&
        ['ttftMs','peakGB','prefillTokS'].every(k=>run[k]==null || (Number.isFinite(run[k]) && run[k]>0)) &&
        [run.decodeTokS,run.targetTokS,run.expectedTokS,run.physicalTokS].every(v=>Number.isFinite(v) && v > 0) &&
        s && typeof s.model === 'string' && typeof s.quantization === 'string' && typeof s.runtime === 'string' &&
        ['task','kv','strategy','transfer','lookup','optimization','ple'].every(k=>typeof s[k]==='string') &&
        (!s.draft || (Array.isArray(s.draft) && typeof s.draft[0]==='string' && Number.isSafeInteger(s.draft[1]))) &&
        [s.prompt,s.output,s.users].every(v=>Number.isSafeInteger(v) && v > 0) &&
        Array.isArray(s.hardware) && s.hardware.length>0 && s.hardware.every(d=>Array.isArray(d) && typeof d[0] === 'string') &&
        ['notes','build','github','suggestion'].every(k=>typeof run[k] === 'string') &&
        (!run.github || /^https:\/\/github\.com\/[a-z0-9_.\/-]+$/i.test(run.github));
}

function setupKey(run) {
    return JSON.stringify(run.setup);
}

// Calibration is local to an exact setup. Separate runs can have different
// expected speeds after a change to the SDK's evidence snapshot.
function summarizeBenchmarks(runs) {
    if (!Array.isArray(runs) || !runs.length || !runs.every(validBenchmark))
        throw Error('Choose one or more valid benchmark results.');
    const key = setupKey(runs[0]);
    if (runs.some(run=>setupKey(run)!==key) || new Set(runs.map(r=>r.id)).size!==runs.length)
        throw Error('Choose distinct runs from a single setup.');
    const sorted = [...runs].sort((a,b)=>Date.parse(a.time)-Date.parse(b.time));
    const latest = sorted.at(-1);
    const usable = sorted.filter(r=>r.decodeTokS<=r.physicalTokS);
    return {
        sorted, latest, bestTokS: Math.max(...sorted.map(r=>r.decodeTokS)),
        changePercent: (latest.decodeTokS / sorted[0].decodeTokS - 1)*100,
        usableRuns: usable.length,
        medianTokS: median(usable.map(r=>r.decodeTokS)),
        expectedRatio: usable.length>=3 ? median(usable.map(r=>r.decodeTokS/r.expectedTokS)) : null
    };
}

async function benchmarkUser(accessToken, fetcher = globalThis.fetch) {
    if (!accessToken) throw Error('Sign in with Hugging Face first.');
    const r = await fetcher(HUB_ORIGIN + '/oauth/userinfo', { headers:{Authorization:'Bearer '+accessToken}, redirect:'error' });
    if (!r.ok) throw Error('Sign in with Hugging Face again.');
    const owner = (await r.json()).preferred_username;
    if (typeof owner !== 'string' || !HUB_OWNER.test(owner)) throw Error('Hugging Face did not return a username.');
    return owner;
}

async function getBenchmarkChannel(owner, fetcher = globalThis.fetch) {
    if (typeof owner !== 'string' || !HUB_OWNER.test(owner)) throw Error('Enter a Hugging Face username.');
    const repo = owner+'/'+HUB_RUN_REPO;
    const info = await fetcher(HUB_ORIGIN+'/api/datasets/'+repo, {cache:'no-store'});
    if (info.status === 404 || info.status === 401) return null;
    if (!info.ok) throw Error('Could not read the public channel.');
    const meta = await info.json();
    if (meta.private || meta.id?.toLowerCase() !== repo.toLowerCase() || !/^[0-9a-f]{40}$/.test(meta.sha))
        throw Error('This is not a public benchmark channel.');
    const r = await fetcher(HUB_ORIGIN+'/datasets/'+repo+'/raw/'+meta.sha+'/runs.json');
    if (!r.ok || Number(r.headers.get('content-length')) > 2000000) throw Error('Could not read this channel file.');
    const source = await r.text();
    if (source.length > 2000000) throw Error('Channel file too large.');
    const data = JSON.parse(source);
    if (data.schema !== 1 || !Array.isArray(data.runs) || !Array.isArray(data.likes) ||
        !data.runs.every(validBenchmark) || !data.likes.every(key=>typeof key==='string') ||
        new Set(data.runs.map(r=>r.id)).size !== data.runs.length) throw Error('Unknown channel format.');
    return {owner:meta.id.split('/')[0],sha:meta.sha,runs:data.runs,likes:[...new Set(data.likes)]};
}

// One public dataset per author. Read and commit against the same revision.
// Create with initial files atomically. Never replace an unknown repository.
async function updateBenchmarkChannel(accessToken, change, fetcher = globalThis.fetch) {
    const owner = await benchmarkUser(accessToken,fetcher);
    const channel = await getBenchmarkChannel(owner,fetcher);
    const data = {schema:1,runs:channel?.runs || [],likes:channel?.likes || []};
    const result = change(data,owner);
    const json = JSON.stringify(data);
    const bytes = new TextEncoder().encode(json);
    if (bytes.length > 1900000) throw Error('Channel full. Remove old results before publishing more.');
    let raw = '';
    for (let i=0; i<bytes.length; i+=8192) raw += String.fromCharCode(...bytes.subarray(i,i+8192));
    const file = {path:'runs.json',encoding:'base64',content:btoa(raw)};
    const commit = {key:'header',value:{summary:'Update public ML Bottleneck results',parentCommit:channel?.sha}};
    const repo = owner+'/'+HUB_RUN_REPO;
    const response = await fetcher(HUB_ORIGIN + (channel ? '/api/datasets/'+repo+'/commit/main' : '/api/repos/create'), {
        method:'POST', redirect:'error', headers:{Authorization:'Bearer '+accessToken,
            'Content-Type':channel ? 'application/x-ndjson' : 'application/json'},
        body:channel ? JSON.stringify(commit)+'\n'+JSON.stringify({key:'file',value:file})+'\n' :
            JSON.stringify({name:HUB_RUN_REPO,organization:owner,type:'dataset',private:false,files:[file]})
    });
    if (!response.ok) throw Error(response.status === 409 || response.status === 412
        ? 'Channel changed or already exists. Refresh before retrying.' : 'Could not update the public dataset. Check Hugging Face authorization.');
    return {owner,repo,result};
}

function selectBenchmark(record) {
    // Snapshot only the fields the user reviews. Discard integration-specific metadata.
    const fields = 'id time decodeTokS targetTokS expectedTokS physicalTokS targetPercent prefillTokS ttftMs peakGB build notes github suggestion';
    const setupFields = 'model hardware architecture execution quantization kv prompt output users runtime strategy transfer lookup ple offload optimization draft task';
    const pick = (object, keys) => Object.fromEntries(keys.split(' ').map(k => [k, object?.[k]]));
    const run = JSON.parse(JSON.stringify({ ...pick(record,fields), setup:pick(record?.setup,setupFields) }));
    if (!validBenchmark(run)) throw Error('Choose one valid benchmark.');
    return run;
}

async function publishBenchmark(record, accessToken, fetcher) {
    const run = selectBenchmark(record);
    return updateBenchmarkChannel(accessToken, data => {
        if (data.runs.some(r=>r.id===run.id)) throw Error('This run is already public.');
        data.runs.push(run);
        return run.id;
    },fetcher);
}
