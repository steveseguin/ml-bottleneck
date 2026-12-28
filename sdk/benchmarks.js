// Shared by the static site and SDK. Only measured decode per user is scored.
// Never send raw plan exports, engine flags, paths, or private device labels.
const VALUE_WORKLOADS = {
    dense: { label: 'Dense', model: 'granite4.1_8b' },
    moe: { label: 'MoE', model: 'gemma4_26b_a4b' },
    vision: { label: 'Image + text', model: 'qwen4_35b_a3b', image: { width: 1024, height: 1024 } },
    // https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct
    large: { label: 'Large dense', model: 'llama3.3_70b', contextLength: 131072 }
};
const VALUE_CARD_COUNTS = [1, 2, 4, 6, 8];
const VALUE_OUTPUT_TOKENS = 128;

function resolveValueWorkload(key) {
    if (typeof key !== 'string') return null;
    const example = Object.hasOwn(VALUE_WORKLOADS, key) ? VALUE_WORKLOADS[key] : null;
    const model = example?.model || key;
    if (!Object.hasOwn(MODEL_PRESETS, model)) return null;
    const preset = MODEL_PRESETS[model];
    if (preset.isImageGen || preset.isVideoGen || preset.isAudioModel ||
        model === 'large_model_400b' || model === 'very_large_model_1kb') return null;
    const limit = preset.contextLength || preset.maxPositionEmbeddings ||
        (model === VALUE_WORKLOADS.large.model && VALUE_WORKLOADS.large.contextLength);
    const vision = example?.image && analyzeVision({ ...preset, modelPreset: model, seqLength: 0 }, example.image);
    const visualTokens = vision?.estimate?.tokensPerImage || 0;
    const maxPromptTokens = limit ? limit - VALUE_OUTPUT_TOKENS - visualTokens : null;
    return { model, visualTokens, projectorGB: vision?.projectorGB || 0, maxPromptTokens };
}

function rankHardwareValue({ workload = 'dense', prices, cards = 1, promptTokens = 4096, quantization = 'q4', kvCacheCompression = 'none' } = {}) {
    const task = resolveValueWorkload(workload);
    if (!task || (cards !== 'auto' && !VALUE_CARD_COUNTS.includes(cards)) ||
        !Number.isSafeInteger(promptTokens) || promptTokens < 1 || !['q4','int8','bfloat16'].includes(quantization) ||
        !prices || typeof prices !== 'object') throw Error('Check workload, price map, cards and prompt length.');
    if (!['none','q8_kv','q4_kv'].includes(kvCacheCompression)) throw Error('Check the KV cache format.');
    const { model, visualTokens, projectorGB, maxPromptTokens } = task;
    if (maxPromptTokens !== null && promptTokens > maxPromptTokens) throw Error('This prompt and reply exceed the model context limit.');
    const preset = MODEL_PRESETS[model];
    promptTokens += visualTokens;
    const base = normalizeModelConfig({ ...preset, modelPreset: model, runtimeFramework: 'llama_cpp',
        promptTokens, outputTokens: VALUE_OUTPUT_TOKENS, seqLength: promptTokens + VALUE_OUTPUT_TOKENS, batchSize: 1,
        quantizationType: quantization, dtype: quantization, quantFormat: '', kvCacheCompression,
        optimizationMode: 'none' });
    const counts = cards === 'auto' ? VALUE_CARD_COUNTS : [cards];
    return Object.entries(prices).map(([template, usd]) => {
        if (!Object.hasOwn(DEVICE_TEMPLATES, template) || !Number.isFinite(usd) || usd < 0.01 || usd > 1e8)
            throw Error('Use catalog hardware keys and positive USD prices per card.');
        // Check each device after splitting. KV cache and projector memory need not split evenly.
        for (const count of counts) {
            const strategy = count === 1 ? 'pipeline' : 'tensor';
            const config = { ...base, parallelismStrategy: strategy };
            const devices = Array.from({length: count}, (_, id) => ({ ...DEVICE_TEMPLATES[template], template, id: id + 1 }));
            const metrics = calculateMetricsForConfig(config, devices);
            const fits = metrics.every((m,i) => !m.hasOverflow && (m.rawMemoryUtilization ?? m.memoryUtilization) + (i ? 0 : 100 * projectorGB / devices[i].memoryGB) <= 100);
            if (!fits && count !== counts.at(-1)) continue;
            const costUSD = Math.round(count * usd * 100) / 100;
            const offer = { template, cards: count, costUSD, model, fits, visualTokens, projectorGB };
            if (!fits) return { ...offer, expectedTokS: null, idealTokS: null, perThousandUSD: null };
            const idealTokS = calculateProjectionBounds(config, metrics, strategy, devices).physicalTokS;
            const rate = getSystemDecodeRateForMetrics(config, metrics, devices, strategy);
            const expectedTokS = calculateCurrentCalibration(config, metrics, rate, strategy, devices).expectedTokS;
            return { ...offer, expectedTokS, idealTokS, perThousandUSD: idealTokS * 1000 / costUSD };
        }
    }).sort((a,b) => (b.perThousandUSD || 0) - (a.perThousandUSD || 0) || a.costUSD - b.costUSD);
}

function shopHardware({budgetUSD, maxCards=4, rankBy='ideal', ...options}={}) {
    if (!(Number.isFinite(budgetUSD) && budgetUSD>0 && (maxCards==='auto' || (Number.isInteger(maxCards) && maxCards>=1 && maxCards<=8)) &&
        ['ideal','expected'].includes(rankBy))) throw Error('Check budget, card limit and speed metric.');
    const counts=maxCards==='auto' ? ['auto'] : VALUE_CARD_COUNTS.filter(n=>n<=maxCards);
    const rows=counts.flatMap(cards=>rankHardwareValue({...options,cards}))
        .filter(r=>r.fits && r.costUSD<=budgetUSD);
    const key=rankBy==='ideal' ? 'idealTokS' : 'expectedTokS';
    return rows.sort((a,b)=>b[key]-a[key] || a.costUSD-b.costUSD);
}

function benchmarkGitHub(value) {
    if (!value) return '';
    const link = new URL(value);
    if (link.origin !== 'https://github.com' || link.username || link.password ||
        !/^\/[A-Za-z0-9_.-]+(?:\/[A-Za-z0-9_.-]+)*\/?$/.test(link.pathname))
        throw Error('Use a public https://github.com/ link.');
    return link.origin + link.pathname;
}

// Match the effective dimensions used by calculateKVCacheBytes and both
// attention phases. Never fill holes in an archived setup from today's preset.
function benchmarkAttention(config) {
    const mla=config.attentionMechanism==='mla', mix=getAttentionLayerMix(config);
    const sparse=config.sparseAttention;
    if (!mla && mix?.source==='dense' && !sparse && !config.globalHeadDim && !config.globalNumKVHeads) return {};
    const rank=Number(config.kvLoraRank);
    return {attentionGeometry:{
        latent:mla && rank>0 ? [rank,Number(config.qkRopeHeadDim ?? 64),
            Number(config.qkNopeHeadDim)||128,Number(config.vHeadDim)||128] : null,
        layers:mix ? [mix.fullLayers,mix.windowLayers,mix.linearLayers] : null,
        global:mix?.fullLayers ? [Number(config.globalHeadDim)||getHeadDim(config),
            Number(config.globalNumKVHeads)||getKVHeads(config)] : null,
        sparse:sparse ? [sparse.budget,sparse.groupSize,sparse.heads,sparse.headDim] : null
    }};
}

function qualifiedSetup(setup) {
    const mechanism=setup?.architecture?.[9];
    if (!Array.isArray(setup?.architecture)) return false;
    const g=setup.attentionGeometry;
    if (!g) return !['mla','sliding_window','hybrid_linear','hybrid_ssm','state_space'].includes(mechanism);
    const tuple=(values,n)=>values===null || (Array.isArray(values) && values.length===n &&
        values.every(v=>Number.isFinite(v) && v>=0));
    return tuple(g.latent,4) && tuple(g.layers,3) && tuple(g.global,2) && tuple(g.sparse,4);
}

function benchmarkSetup(config,devices,measurement = {}) {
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
        ...benchmarkAttention(config),
        execution: [config.decodeBytesPerPassGB,config.residentWeightsGB,config.decodeOverheadMs],
        ...(config.seqLength>config.promptTokens+config.outputTokens ? {reservedTokens:config.seqLength} : {}),
        ...(config.architectureType!==inferArchitectureType({...config,architectureType:null}) ?
            {architectureType:config.architectureType} : {}),
        quantization: config.quantFormat || config.quantizationType, kv: config.kvCacheCompression || 'none',
        prompt: config.promptTokens, output: config.outputTokens, users: config.batchSize,
        runtime: getFrameworkProfile(config, devices).key, strategy: config.parallelismStrategy,
        transfer: config.transferMode || 'auto', lookup: config.lookupPlacement || 'device', ple: config.pleFormat || '',
        offload: config.cpuMoeLayers || 0, optimization: config.optimizationMode || 'none',
        draft: spec ? [spec.method, spec.draftTokens, modelId(config.specDraftModel) || (config.specDraftModel ? 'custom' : ''),
            spec.acceptance, spec.draftParamsB, config.specDraftRatio] : null,
        task: String(measurement.task || 'General').trim().slice(0,64) || 'General'
    };
    return JSON.parse(JSON.stringify(setup));
}

function benchmarkRecord(config, devices, measurement, forecast, metrics) {
    const observed = measurement?.decodeTokS;
    if (!Number.isFinite(observed) || observed <= 0 || !(forecast?.optimizedTokS > 0) ||
        !Number.isFinite(forecast.optimizedTokS) || !metrics.every(m => m.decodeTimeBreakdown))
        throw Error('Enter a positive decode rate per user for a language model.');
    const setup=benchmarkSetup(config,devices,measurement);
    if (measurement.referenceRuntime) setup.runtime=measurement.referenceRuntime;
    const trial = simulateOptimizations(config, devices, 2).trials[0];
    const stage = {weights:'weight reads',kv:'KV reads',gemm:'matrix math',attention:'attention',
        runtime:'runtime overhead',coordination:'GPU transfers',draft:'drafting'}[trial?.stage];
    const gain = (trial?.expectedTokS / forecast.expectedTokS - 1) * 100;
    const suggestion = observed > forecast.physicalTokS ? 'Check per-user units, hardware and draft acceptance before using this run for calibration.'
        : metrics.some(m=>m.hasOverflow) ? 'Reduce memory spill before tuning kernels.'
        : observed >= forecast.optimizedTokS ? 'Target reached. Verify output quality and repeat with a warm cache.'
        : gain >= 1 ? 'Profile ' + stage + ' first. Doubling that stage models a ' + Math.round(gain) + '% gain over the SDK estimate.'
        : 'Check timing across repeated warm runs.';
    const optional = key => {
        const value = measurement[key];
        if (value == null || value === '') return null;
        if (!Number.isFinite(value) || value <= 0) throw Error('Use positive numbers for optional measurements.');
        return value;
    };
    return { id: globalThis.crypto.randomUUID(), time: new Date().toISOString(), setup,
        decodeTokS: observed, targetTokS: forecast.optimizedTokS, expectedTokS: forecast.expectedTokS,
        physicalTokS: forecast.physicalTokS, targetPercent: observed * 100 / forecast.optimizedTokS,
        prefillTokS: optional('prefillTokS'), ttftMs: optional('ttftMs'), peakGB: optional('peakGB'),
        build: String(measurement.build || '').trim().slice(0,100), notes: String(measurement.notes || '').trim().slice(0,500),
        ...(measurement.technique ? {technique:String(measurement.technique).trim().slice(0,80)} : {}),
        ...(measurement.source ? {source:measurement.source} : {}),
        github: benchmarkGitHub(measurement.github), suggestion };
}

const HUB_RUN_REPO = 'mlbottleneck-runs';
const HUB_ORIGIN = 'https://huggingface.co';
const HUB_OWNER = /^[a-z0-9][a-z0-9_-]{0,95}$/i;

function validForecastFields(run) {
    const s = run?.setup;
    return typeof run?.id === 'string' && /^[a-f0-9-]{36}$/i.test(run.id) &&
        typeof run.time === 'string' && Number.isFinite(Date.parse(run.time)) &&
        [run.targetTokS,run.expectedTokS,run.physicalTokS].every(v=>Number.isFinite(v) && v > 0) &&
        s && typeof s.model === 'string' && typeof s.quantization === 'string' && typeof s.runtime === 'string' &&
        ['task','kv','strategy','transfer','lookup','optimization','ple'].every(k=>typeof s[k]==='string') &&
        (!s.draft || (Array.isArray(s.draft) && typeof s.draft[0]==='string' && Number.isSafeInteger(s.draft[1]))) &&
        [s.prompt,s.output,s.users].every(v=>Number.isSafeInteger(v) && v > 0) &&
        Array.isArray(s.hardware) && s.hardware.length>0 && s.hardware.every(d=>Array.isArray(d) && typeof d[0] === 'string');
}

function validBenchmark(run) {
    return validForecastFields(run) && Number.isFinite(run.decodeTokS) && run.decodeTokS>0 &&
        ['ttftMs','peakGB','prefillTokS'].every(k=>run[k]==null || (Number.isFinite(run[k]) && run[k]>0)) &&
        (run.technique==null || typeof run.technique==='string') && (run.source==null || typeof run.source==='string') &&
        ['notes','build','github','suggestion'].every(k=>typeof run[k] === 'string') &&
        (!run.github || /^https:\/\/github\.com\/[a-z0-9_.\/-]+$/i.test(run.github));
}

function stableJson(value) {
    // JSON object field order varies across exporters.
    return JSON.stringify(value, (_,v)=>v && typeof v==='object' && !Array.isArray(v)
        ? Object.fromEntries(Object.keys(v).sort().map(k=>[k,v[k]])) : v);
}

function setupKey(run) {
    return stableJson(run.setup);
}

// Calibration is local to an exact setup. Separate runs can have different
// expected speeds after a change to the SDK's evidence snapshot.
function summarizeBenchmarks(runs) {
    if (!Array.isArray(runs) || !runs.length || !runs.every(validBenchmark))
        throw Error('Choose one or more valid benchmark results.');
    if (!runs.every(run=>qualifiedSetup(run.setup))) throw Error('Legacy setup has incomplete attention geometry.');
    const key = setupKey(runs[0]);
    if (runs.some(run=>setupKey(run)!==key) || new Set(runs.map(r=>r.id)).size!==runs.length)
        throw Error('Choose distinct runs from a single setup.');
    const sorted = [...runs].sort((a,b)=>Date.parse(a.time)-Date.parse(b.time));
    const latest = sorted.at(-1);
    const usable = sorted.filter(r=>r.source!=='B70 lab' && r.decodeTokS<=r.physicalTokS);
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
    if (!response.ok) {
        if (response.status === 409 || response.status === 412)
            throw Error('Channel changed or already exists. Refresh before retrying.');
        const action = channel ? 'update' : 'create';
        let detail = '';
        try {
            const {error} = await response.json();
            if (typeof error === 'string' && error.length <= 300 && !/bearer|hf_|token|https?:/i.test(error))
                detail = error;
        } catch { /* Some Hub errors have no JSON body. */ }
        if (!detail && [401,403].includes(response.status)) detail = 'Check Hugging Face authorization.';
        if (response.status === 429) detail = 'Wait a few minutes before trying again.';
        const failure = Error(('Hugging Face could not '+action+' the public dataset (HTTP '+response.status+'). '+detail).trim());
        // The public payload can also be uploaded through the Hub's file editor.
        if (response.status===403) Object.defineProperty(failure,'channelDraft',{
            value:{owner,sha:channel?.sha,data}
        });
        throw failure;
    }
    return {owner,repo,result};
}

function selectBenchmark(record) {
    // Snapshot only the fields the user reviews. Discard integration-specific metadata.
    const fields = 'id time decodeTokS targetTokS expectedTokS physicalTokS targetPercent prefillTokS ttftMs peakGB build notes github suggestion technique source';
    const setupFields = 'model hardware architecture attentionGeometry execution reservedTokens architectureType quantization kv prompt output users runtime strategy transfer lookup ple offload optimization draft task';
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

// Preserve the individual workloads. A chart mean is not another run.
function labWorkloads(key = null) {
    return getLabEvidenceRows().filter(row => !key || row.presetKey === key).flatMap(row =>
        (row.samples || [null]).map(sample => ({
            id: row.id + (sample ? '/' + sample.workload : ''),
            model: row.presetKey, hardware: row.hardwareTemplate, cards: row.deviceCount,
            runtime: row.runtimeKey, version: row.engineVersion, stack: row.stack,
            strategy: row.strategy, quantization: row.quantization, lookupPlacement: row.lookupPlacement,
            kvCacheDtype: row.kvCacheDtype, kvCacheCompression: row.kvCacheCompression,
            speculation: row.speculation ? { ...row.speculation } : null,
            suite: row.suite, mode: row.mode, qualityStatus: row.qualityStatus, qualityNote: row.qualityNote,
            workload: sample?.workload ?? null, batchSize: row.batchSize,
            promptTokens: sample?.promptTokens ?? row.promptTokens,
            outputTokens: sample?.outputTokens ?? row.outputTokens,
            prefillTokS: sample?.prefillTokS ?? row.prefillTokS,
            decodeTokS: sample?.decodeTokS ?? row.observedTokS,
            aggregateTokS: sample?.decodeTokS ?? row.aggregateTokS,
            tokensPerStep: sample?.tokensPerStep ?? null,
            steps: sample?.steps ?? null, decodeMs: sample?.decodeMs ?? null,
            stepMs: sample?.steps && sample.decodeMs ? sample.decodeMs / sample.steps : null,
            accepted: sample?.accepted ?? null, proposed: sample?.proposed ?? null,
            url: row.url, note: row.note
        })));
}

// Personal evidence never changes the engine forecast, optimized target or physics.
// A channel counts once, regardless of the number of runs or likes.
function calibrateSetup(setup, forecast, { runs=[], channels=[] }={}) {
    const key=setupKey({setup});
    const seen=new Set();
    function matching(rows) {
        return rows.filter(r=>{
            if (!qualifiedSetup(setup) || !validBenchmark(r) || r.source==='B70 lab' || seen.has(r.id) || setupKey(r)!==key ||
                r.decodeTokS>Math.min(forecast.physicalTokS,r.physicalTokS)) return false;
            seen.add(r.id);
            return true;
        }).sort((a,b)=>Date.parse(b.time)-Date.parse(a.time));
    }
    const own=matching(runs).slice(0,9);
    const owners=new Set(), peers=[];
    for (const channel of channels) {
        const owner=channel?.owner?.toLowerCase();
        if (!owner || !HUB_OWNER.test(owner) || owners.has(owner) || !Array.isArray(channel.runs)) continue;
        owners.add(owner);
        const sample=matching(channel.runs).slice(0,9);
        if (sample.length) peers.push(median(sample.map(r=>r.decodeTokS)));
    }
    const center=median(peers);
    const consistent=peers.filter(speed=>speed>=center/1.25 && speed<=center*1.25);
    const personalTokS=own.length>=3 ? median(own.map(r=>r.decodeTokS)) : null;
    const communityTokS=consistent.length>=3 ? median(consistent) : null;
    return {expectedTokS:forecast.expectedTokS, targetTokS:forecast.optimizedTokS, physicalTokS:forecast.physicalTokS,
        predictedTokS:personalTokS ?? communityTokS ?? forecast.expectedTokS,
        source:personalTokS ? 'personal' : communityTokS ? 'community' : 'engine',
        personalTokS, communityTokS, personalRuns:own.length, contributors:consistent.length};
}

// A time-ordered comparison can show an association, not prove a cause.
// Collapse repeats by build and technique before comparing each transition.
function optimizationHistory(runs) {
    const groups=new Map(), ids=new Set(), changes=[];
    for (const run of runs) {
        if (!validBenchmark(run) || !qualifiedSetup(run.setup) || ids.has(run.id) || run.source==='B70 lab' || run.decodeTokS>run.physicalTokS) continue;
        ids.add(run.id);
        const key=setupKey(run);
        if (!groups.has(key)) groups.set(key,[]);
        groups.get(key).push(run);
    }
    for (const group of groups.values()) {
        const blocks=[];
        for (const run of group.sort((a,b)=>Date.parse(a.time)-Date.parse(b.time))) {
            const technique=run.technique || '';
            if (!blocks.length || run.build!==blocks.at(-1).build || technique!==blocks.at(-1).technique)
                blocks.push({build:run.build,technique,rows:[]});
            blocks.at(-1).rows.push(run);
        }
        for (let i=1;i<blocks.length;i++) {
            const before=blocks[i-1], after=blocks[i], run=after.rows[0];
            const speed=b=>median(b.rows.map(r=>r.decodeTokS));
            const fromTokS=speed(before), toTokS=speed(after);
            changes.push({fromId:before.rows.at(-1).id,toId:run.id,model:run.setup.model,
                hardware:run.setup.hardware.map(d=>d[0]),fromBuild:before.build,toBuild:after.build,
                technique:after.technique, previousTechnique:before.technique,fromTokS,toTokS,
                beforeRuns:before.rows.length,afterRuns:after.rows.length,changePercent:100*(toTokS/fromTokS-1)});
        }
    }
    const techniques=[];
    for (const name of new Set(changes.map(c=>c.technique).filter(Boolean))) {
        const pairs=changes.filter(c=>c.technique===name && !c.previousTechnique && c.fromBuild===c.toBuild);
        if (!pairs.length) continue;
        techniques.push({name, comparisons:pairs.length, improved:pairs.filter(c=>c.changePercent>0).length,
            medianPercent:median(pairs.map(c=>c.changePercent)),models:[...new Set(pairs.map(c=>c.model))],
            hardware:[...new Set(pairs.flatMap(c=>c.hardware))]});
    }
    return {changes,techniques};
}

const EXPERIMENTS={
    weights:'Profile weight bandwidth and compare a fused dequantization kernel at the same precision.',
    kv:'Profile KV traffic and test a more efficient cache layout at the same precision.',
    gemm:'Compare matrix kernels with the same batch and weights.',
    attention:'Compare fused attention kernels at this prompt length.',
    coordination:'Measure transfer time and compare peer access with host staging.',
    runtime:'Measure launch gaps and compare graph capture with eager execution.',
    draft:'Measure accepted tokens per step and test one shorter draft window.'
};

function nextExperiment(config, devices, run, metrics, history=[]) {
    const candidates=history.filter(r=>qualifiedSetup(run.setup) && validBenchmark(r) && r.id!==run.id && setupKey(r)===setupKey(run) &&
        r.decodeTokS<=run.physicalTokS && r.decodeTokS<=r.physicalTokS && r.source!=='B70 lab');
    const previousBestTokS=candidates.length ? Math.max(...candidates.map(r=>r.decodeTokS)) : null;
    const base={previousBestTokS, remainingTokS: Math.max(0,run.targetTokS-run.decodeTokS),
        stage:null, estimatedGainPercent:null, estimatedTokS:null};
    if (run.decodeTokS>run.physicalTokS) return {...base,action:'Check per-user units, hardware and draft acceptance. This result exceeds the modeled ceiling.'};
    if (metrics.some(m=>m.hasOverflow)) return {...base,action:'Eliminate memory spill and measure again before tuning kernels.'};
    const {trials,baselineTokS}=simulateOptimizations(config,devices,2);
    const best=trials[0];
    if (!best || best.expectedTokS<=baselineTokS*1.01 || run.decodeTokS>=run.targetTokS)
        return {...base,action:'Repeat a warm run and check output quality and timing variance.'};
    const estimatedTokS=Math.min(run.targetTokS,run.decodeTokS*best.expectedTokS/baselineTokS);
    return {...base,stage:best.stage,action:EXPERIMENTS[best.stage],estimatedTokS,
        estimatedGainPercent:100*(estimatedTokS/run.decodeTokS-1)};
}

// Normalize decode-only measurements. Combined prompt + generation throughput
// and vLLM aggregate throughput are not interchangeable with per-user decode.
function benchmarkInputText(input) {
    const text=input.trim();
    if (!/^[ \t]*```/m.test(text)) return text;
    const fences=text.split(/^[ \t]*```/m);
    if (fences.length!==3 || !/^(?:json)?[ \t]*\r?\n/i.test(fences[1]) || !/^[ \t]*(?:\r?\n|$)/.test(fences[2]))
        throw Error('Paste one JSON code block for one measured run.');
    return fences[1].replace(/^(?:json)?[ \t]*\r?\n/i,'').trim();
}

const MEASUREMENT_SCHEMA = 'mlbottleneck.measurement.v1';
const MEASUREMENT_LIMITS = {task:64, technique:80, build:100, github:240, notes:500};
const MEASUREMENT_RATES = ['decodeTokS','prefillTokS','ttftMs','peakGB'];

function parseMeasurement(row) {
    const measurement={source:'Measurement'};
    for (const [key,value] of Object.entries(row)) {
        if (key==='schema' || key==='planId') continue;
        if (MEASUREMENT_RATES.includes(key)) {
            if (!Number.isFinite(value) || value<=0) throw Error(key+' must be a positive number.');
        } else if (Object.hasOwn(MEASUREMENT_LIMITS,key)) {
            if (typeof value!=='string' || value.length>MEASUREMENT_LIMITS[key])
                throw Error('Use up to '+MEASUREMENT_LIMITS[key]+' characters for '+key+'.');
        } else throw Error('Unknown measurement field. Include only the measured values and run details.');
        measurement[key]=key==='github' ? benchmarkGitHub(value) : value;
    }
    if (!measurement.decodeTokS) throw Error('Include measured decodeTokS per user.');
    return {source:measurement.source,request:{},measurement,warnings:[]};
}

function parseBenchmark(input) {
    let row=input;
    if (typeof row==='string') {
        const text=benchmarkInputText(row);
        try { row=JSON.parse(text); }
        catch {
            const lines=text.split(/\r?\n/).filter(Boolean);
            if (lines.length>1 && lines.every(line=>line.trim().startsWith('{'))) {
                try { row=lines.map(line=>JSON.parse(line)); } catch { throw Error('Check the benchmark JSON lines.'); }
            } else {
                const decode=text.match(/(?:^|\n)[^\n]*?\beval time\s*=[^\n]*?\/\s*(\d+)\s+runs?[^\n]*?([\d.]+)\s+tokens per second/i);
                const prompt=text.match(/prompt eval time\s*=[^\n]*?\/\s*(\d+)\s+tokens?[^\n]*?([\d.]+)\s+tokens per second/i);
                if (!decode) throw Error('Paste JSON or llama.cpp timing lines.');
                row={timings:{predicted_n:+decode[1],predicted_per_second:+decode[2],
                    prompt_n:prompt ? +prompt[1] : undefined,prompt_per_second:prompt ? +prompt[2] : undefined}};
            }
        }
    }
    if (row?.schema===MEASUREMENT_SCHEMA) return parseMeasurement(row);
    if (Array.isArray(row)) {
        const decode=row.filter(r=>r?.n_gen>0 && r.n_prompt===0 && r.avg_ts>0);
        if (decode.length!==1) throw Error('Select one llama-bench generation row with n_prompt 0.');
        row=decode[0];
    }
    if (!row || typeof row!=='object') throw Error('Choose a benchmark result.');
    const request={},measurement={};
    const warnings=[];
    const assign=(key,value)=>{ if(value!=null && value!=='') request[key]=value; };
    let source;
    if (row.stack && row.model && row.cards && row.id && row.decodeTokS && row.hardware) {
        source='B70 lab';
        if (!Number.isInteger(row.cards)||row.cards<1||row.cards>64) throw Error('Invalid lab card count.');
        const proxy=['arcane','inkling_xe2'].includes(row.runtime);
        Object.assign(request,{model:row.model,hardware:{template:row.hardware,count:row.cards},runtime:proxy?'llama_cpp':row.runtime,
            quantization:row.quantization,strategy:row.strategy,batchSize:row.batchSize,promptTokens:row.promptTokens,
            outputTokens:row.outputTokens,lookupPlacement:row.lookupPlacement,kvCacheCompression:row.kvCacheCompression||'none',
            speculation:row.speculation || null,optimization:row.speculation?'speculative':'none'});
        Object.assign(measurement,{decodeTokS:row.decodeTokS,prefillTokS:row.prefillTokS,build:row.version||row.stack,
            task:[row.workload || row.suite || 'Lab',row.mode].filter(Boolean).join(' / '),
            notes:[row.id,row.qualityStatus].filter(Boolean).join(' ')});
        if (proxy) {
            measurement.referenceRuntime=row.runtime;
            warnings.push(row.runtime+' measurement compared with a llama.cpp estimate.');
        }
        if (row.qualityStatus!=='tokens-matched') warnings.push('Quality '+(row.qualityStatus||'unchecked')+'.');
        if (row.kvCacheCompression==null) warnings.push('KV type unknown. Assuming FP16.');
    } else if (row.n_gen!=null || row.avg_ts!=null) {
        source='llama-bench';
        if (!(row.n_gen>0 && row.n_prompt===0)) throw Error('Use generation only. Prompt and combined benchmark rates cannot score decode.');
        Object.assign(request,{runtime:'llama_cpp',outputTokens:row.n_gen,promptTokens:row.n_depth||1,batchSize:1});
        measurement.decodeTokS=row.avg_ts;
        if (!row.n_depth) warnings.push('Empty context modeled with one input token.');
        if (row.build_commit) measurement.build=row.build_commit;
        const quant=String(row.model_filename || row.model_type || '').match(/(?:^|[-. ])((?:I?Q[2-8]|BF16|F16)(?:_[A-Z0-9]+)*)\b/i);
        if (quant && getQuantFormat(quant[1].toUpperCase())) request.quantization=quant[1].toUpperCase();
    } else if (row.timings?.predicted_per_second || row.predicted_per_second) {
        source='llama.cpp';
        const t=row.timings || row;
        request.runtime='llama_cpp';
        assign('promptTokens',t.prompt_n); assign('outputTokens',t.predicted_n);
        measurement.decodeTokS=t.predicted_per_second;
        if (t.prompt_per_second>0) measurement.prefillTokS=t.prompt_per_second;
    } else if (row.eval_duration!=null && row.eval_count!=null) {
        source='Ollama';
        request.runtime='ollama';
        assign('outputTokens',row.eval_count); assign('promptTokens',row.prompt_eval_count);
        measurement.decodeTokS=row.eval_count*1e9/row.eval_duration;
        if (row.prompt_eval_count>0 && row.prompt_eval_duration>0)
            measurement.prefillTokS=row.prompt_eval_count*1e9/row.prompt_eval_duration;
    } else if (row.mean_tpot_ms!=null || row.median_tpot_ms!=null || row.output_throughput!=null) {
        source='vLLM';
        request.runtime='vllm';
        const tpot=row.median_tpot_ms ?? row.mean_tpot_ms;
        if (!(tpot>0)) throw Error('vLLM needs positive median_tpot_ms or mean_tpot_ms. Aggregate throughput alone cannot score a user.');
        measurement.decodeTokS=1000/tpot;
        const ttft=row.median_ttft_ms ?? row.mean_ttft_ms;
        if (ttft>0) measurement.ttftMs=ttft;
        for (const [key,values] of [['promptTokens',row.input_lens],['outputTokens',row.output_lens]]) {
            if (Array.isArray(values) && values.length) {
                if (values.every(v=>v===values[0])) assign(key,values[0]);
                else warnings.push('Mixed lengths. Check '+key+' against the plan.');
            }
        }
        if (!row.batchSize) warnings.push('Check concurrent users. A concurrency limit is not an observed batch.');
    } else return null;
    if (!Number.isFinite(measurement.decodeTokS) || measurement.decodeTokS<=0) throw Error('Missing a positive decode rate.');
    if (source!=='B70 lab') {
        for (const key of ['model','hardware','quantization','batchSize','promptTokens','outputTokens'])
            if (request[key]==null) assign(key,row[key]);
        if (typeof request.model==='string' && /[\\:]|^\/|\/.*\//.test(request.model)) delete request.model;
        for (const key of ['batchSize','promptTokens','outputTokens'])
            if (request[key]!=null && !(Number.isSafeInteger(request[key]) && request[key]>0)) delete request[key];
    }
    measurement.source=source;
    return {source,request,measurement,warnings};
}

// Compare a single change without blending two distinct setups into one trend.
function compareBenchmarks(before,after) {
    if (!validBenchmark(before) || !validBenchmark(after) || before.id===after.id)
        throw Error('Select two distinct runs.');
    const changes=[];
    for (const field of new Set([...Object.keys(before.setup),...Object.keys(after.setup)])) {
        if (setupKey({setup:before.setup[field]})!==setupKey({setup:after.setup[field]})) changes.push(field);
    }
    if (before.build!==after.build) changes.push('build');
    if ((before.technique||'')!==(after.technique||'')) changes.push('technique');
    const comparable=qualifiedSetup(before.setup) && qualifiedSetup(after.setup) &&
        changes.length<=1 && !['attentionGeometry','hardware','task','model','architecture','architectureType','prompt',
        'users','output','reservedTokens','execution'].includes(changes[0]) &&
        [before,after].every(r=>r.decodeTokS<=r.physicalTokS && r.source!=='B70 lab');
    return {comparable,changes,measuredPercent:100*(after.decodeTokS/before.decodeTokS-1),
        predictedPercent:100*(after.expectedTokS/before.expectedTokS-1),
        savedMsPerToken:1000/before.decodeTokS-1000/after.decodeTokS};
}
