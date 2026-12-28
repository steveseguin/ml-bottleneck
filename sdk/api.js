// ML Bottleneck SDK surface. Concatenated after engine.js by
// scripts/build-sdk.mjs, so every engine function and catalog is in scope.
// Plain classic-script JavaScript: no imports, no DOM.

const SDK_RUNTIMES = ['auto', 'llama_cpp', 'ollama', 'mlx', 'vllm', 'sglang', 'tensorrt_llm', 'exo', 'arcane', 'inkling_xe2'];
const SDK_STRATEGIES = ['auto', 'pipeline', 'tensor', 'data', 'expert', 'sequence', 'context', 'hybrid_tp_pp', 'hybrid_tp_dp'];
const SDK_QUANT_FAMILIES = Object.keys(DTYPE_SIZES);

function sdkError(message) {
    const error = new Error(message);
    error.name = 'MLBottleneckError';
    return error;
}

function sdkClone(value) {
    return JSON.parse(JSON.stringify(value));
}

function sdkRound(value, digits = 2) {
    if (!Number.isFinite(value)) return null;
    const factor = 10 ** digits;
    return Math.round(value * factor) / factor;
}

// Case/space-insensitive catalog lookup: 'rtx 4090', 'RTX-4090', 'RTX 4090'.
function sdkFindKey(catalog, query) {
    if (!query) return null;
    if (Object.hasOwn(catalog, query)) return query;
    const normalize = value => String(value).toLowerCase().replace(/[^a-z0-9]+/g, '');
    const wanted = normalize(query);
    const keys = Object.keys(catalog);
    const exact = keys.find(key => normalize(key) === wanted) ||
        keys.find(key => normalize(catalog[key]?.name || catalog[key]?.label || '') === wanted) ||
        keys.find(key => normalize(catalog[key]?.hfId || '') === wanted);
    if (exact) return exact;
    if (catalog === MODEL_PRESETS && wanted) {
        const alias = keys.find(key => catalog[key].aliases?.some(id => normalize(id) === wanted || normalize(id.split('/').pop()) === wanted));
        if (alias) return alias;
        const byName = keys.filter(key => normalize(catalog[key].hfId?.split('/').pop() || '') === wanted);
        if (byName.length === 1) return byName[0];
    }
    // "H100 SXM 80GB" -> the one entry whose name contains it.
    const partial = keys.filter(key => normalize(catalog[key]?.name || catalog[key]?.label || '').includes(wanted) || normalize(key).includes(wanted));
    return partial.length === 1 ? partial[0] : null;
}

function sdkResolveModel(model) {
    if (typeof model === 'string') {
        const key = sdkFindKey(MODEL_PRESETS, model);
        if (!key) throw sdkError(`Unknown model preset "${model}". Use listModels() or pass an architecture object.`);
        return { ...sdkClone(MODEL_PRESETS[key]), modelPreset: key };
    }
    if (!model || typeof model !== 'object') throw sdkError('predict() needs a model: a preset key or an architecture object.');
    const base = model.preset ? sdkResolveModel(model.preset) : {};
    const { preset, ...overrides } = model;
    const merged = { ...base, ...overrides };
    for (const field of ['totalParamsB', 'hiddenSize', 'numLayers', 'numHeads']) {
        if (!Number.isFinite(Number(merged[field])) || !(Number(merged[field]) > 0)) throw sdkError(`Custom model needs a positive, finite "${field}".`);
    }
    if (merged.sparseAttention) {
        for (const field of ['budget', 'groupSize', 'heads', 'headDim']) {
            const value = merged.sparseAttention[field];
            if (!Number.isSafeInteger(value) || value < 1) throw sdkError(`sparseAttention.${field} must be a positive integer.`);
        }
    }
    return merged;
}

function sdkResolveDevices(hardware) {
    const entries = Array.isArray(hardware) ? hardware : [hardware];
    const devices = [];
    for (const entry of entries) {
        if (!entry) continue;
        const spec = typeof entry === 'string' ? { template: entry } : entry;
        const count = spec.count === undefined ? 1 : Number(spec.count);
        if (!Number.isSafeInteger(count) || count <= 0) throw sdkError('Hardware count must be a positive safe integer.');
        let base;
        if (spec.template) {
            const key = sdkFindKey(DEVICE_TEMPLATES, spec.template);
            if (!key) throw sdkError(`Unknown hardware template "${spec.template}". Use listHardware() or pass memoryGB/localBandwidthGBps/computeTFlops.`);
            base = { template: key, ...sdkClone(DEVICE_TEMPLATES[key]) };
        } else {
            if (!(Number(spec.memoryGB) > 0) || !(Number(spec.localBandwidthGBps) > 0)) {
                throw sdkError('Custom hardware needs memoryGB and localBandwidthGBps (and ideally computeTFlops).');
            }
            base = {
                template: spec.name || 'Custom device',
                name: spec.name || 'Custom device',
                type: spec.type || 'GPU',
                computeTFlops: spec.computeTFlops || { float16: 50 },
                networkBandwidthGBps: spec.networkBandwidthGBps || 8
            };
        }
        const { count: _count, template: _template, ...overrides } = spec;
        const resolved = { ...base, ...overrides };
        for (const key of ['hostLinkGBps','ddr5BandwidthGBps']) {
            if (resolved[key] != null && !(resolved[key] > 0 && Number.isFinite(resolved[key]))) throw sdkError('Invalid ' + key + '.');
        }
        for (const field of ['memoryGB', 'localBandwidthGBps']) {
            if (!Number.isFinite(Number(resolved[field])) || !(Number(resolved[field]) > 0)) {
                throw sdkError(`Hardware needs a positive, finite "${field}".`);
            }
        }
        for (let index = 0; index < count; index += 1) {
            devices.push({
                ...base,
                ...overrides,
                id: devices.length + 1,
                name: `${overrides.name || base.name || base.template} #${devices.length + 1}`
            });
        }
    }
    if (!devices.length) throw sdkError('predict() needs at least one hardware entry.');
    return devices;
}

function sdkResolveQuantization(quantization, model) {
    const raw = quantization == null ? (model.quantizationType || 'q4') : String(quantization);
    if (SDK_QUANT_FAMILIES.includes(raw)) return { quantizationType: raw, quantFormat: '' };
    const format = getQuantFormat(raw, model);
    if (format && !isQuantSupportedForModel(format, model)) {
        throw sdkError(format.label + ' is available only for Qwen checkpoints with a matching profile. Use listQuantFormats(model).');
    }
    if (format) return { quantizationType: format.family, quantFormat: raw };
    const alias = { fp16: 'float16', bf16: 'bfloat16', fp32: 'float32', half: 'float16', '4bit': 'q4', '8bit': 'int8', int4: 'q4' }[raw.toLowerCase()];
    if (alias) return { quantizationType: alias, quantFormat: '' };
    throw sdkError(`Unknown quantization "${raw}". Use a family (${SDK_QUANT_FAMILIES.join(', ')}) or a format label such as Q4_K_M, MXFP4, AWQ.`);
}

function sdkBuildConfig(request) {
    const model = sdkResolveModel(request.model);
    const quant = sdkResolveQuantization(request.quantization, model);
    if (model.ple && (![model.ple.rows,model.ple.width,model.ple.reads].every(n => Number.isSafeInteger(n) && n > 0) ||
        model.ple.width % 32 || !(model.lookupParamsB > 0))) throw sdkError('Invalid PLE geometry.');
    if (request.lookupPlacement != null && !['device', 'ram'].includes(request.lookupPlacement)) throw sdkError('lookupPlacement must be device or ram.');
    const transferMode = request.transferMode || 'auto';
    if (!['auto', 'host', 'p2p'].includes(transferMode)) throw sdkError('transferMode must be auto, host or p2p.');
    const pleFormat = request.ple ? validatePleSelection(model, request.ple) : request.pleFormat;
    if (pleFormat) {
        if (!model.ple) throw sdkError('No PLE table geometry for this model.');
        pleRowBytes(model.ple.width, pleFormat);
    }
    const runtime = request.runtime || 'auto';
    if (!SDK_RUNTIMES.includes(runtime)) throw sdkError(`Unknown runtime "${runtime}". Options: ${SDK_RUNTIMES.join(', ')}.`);
    const strategy = request.strategy || 'auto';
    if (!SDK_STRATEGIES.includes(strategy)) throw sdkError(`Unknown strategy "${strategy}". Options: ${SDK_STRATEGIES.join(', ')}.`);
    const speculation = request.speculation || null;
    if (request.draftWorkload!=null && !['auto','code','math','prose'].includes(request.draftWorkload))
        throw sdkError('Use auto, code, math or prose for draftWorkload.');
    const optimizationMode = request.optimization || (speculation ? 'speculative' : 'none');
    const promptTokens = Math.max(1, parseInt(request.promptTokens, 10) || 2048);
    const outputTokens = Math.max(1, parseInt(request.outputTokens, 10) || 512);
    const reservedTokens=request.reservedTokens ?? promptTokens+outputTokens;
    if (!Number.isSafeInteger(reservedTokens) || reservedTokens<promptTokens+outputTokens)
        throw sdkError('Reserved tokens must fit the prompt and output.');
    return expandLayerLoop(normalizeModelConfig({
        ...model, transferMode, pleFormat,
        quantizationType: quant.quantizationType,
        quantFormat: quant.quantFormat,
        dtype: quant.quantizationType,
        batchSize: Math.max(1, parseInt(request.batchSize, 10) || 1),
        promptTokens,
        outputTokens,
        seqLength: reservedTokens, reservedTokens: request.reservedTokens,
        runtimeFramework: runtime,
        draftWorkload: request.draftWorkload || 'auto',
        parallelismStrategy: strategy,
        optimizationMode,
        kvCacheCompression: request.kvCacheCompression || 'none',
        cpuMoeLayers: Number(request.cpuMoeLayers) > 0 ? Math.round(Number(request.cpuMoeLayers)) : null,
        lookupPlacement: request.lookupPlacement || model.lookupPlacement || 'device',
        specMethod: normalizeSpecMethod(speculation?.method || 'mtp'),
        specTokens: Number.isFinite(speculation?.tokens) ? speculation.tokens : null,
        specAcceptance: Number.isFinite(speculation?.acceptance) ? speculation.acceptance : null,
        specDraftRatio: Number.isFinite(speculation?.draftRatio) ? speculation.draftRatio : null,
        specDraftModel: speculation?.draftModel || ''
    }), request.layerLoop || model.defaultLayerLoop);
}

function sdkSummarizeDevice(metric, device) {
    return {
        name: device.name,
        template: device.template,
        memoryGB: device.memoryGB,
        residentWeightGB: sdkRound(metric.residentWeightSizeGB, 2),
        kvCacheGB: sdkRound(metric.residentKvCacheGB, 2),
        memoryUtilization: sdkRound(metric.rawMemoryUtilization ?? metric.memoryUtilization, 3),
        hasOverflow: Boolean(metric.hasOverflow),
        overflowMode: metric.overflowMode || null,
        decodeTokensPerSecond: sdkRound(metric.decodeTokensPerSecond, 2),
        prefillTokensPerSecond: sdkRound(metric.prefillTokensPerSecond, 1),
        rooflineTokensPerSecond: sdkRound(metric.theoreticalMaxTokensPerSecond, 2),
        dominant: metric.decodeTimeBreakdown?.dominant || null,
        coreBinding: metric.decodeTimeBreakdown?.coreBinding || null,
        decodeBreakdownMs: metric.decodeTimeBreakdown
            ? {
                weightRead: sdkRound(metric.decodeTimeBreakdown.weightReadMs, 3),
                kvRead: sdkRound(metric.decodeTimeBreakdown.kvReadMs, 3),
                compute: sdkRound(metric.decodeTimeBreakdown.computeMs, 3),
                attentionCompute: sdkRound(metric.decodeTimeBreakdown.attentionComputeMs || 0, 3),
                runtime: sdkRound(metric.decodeTimeBreakdown.runtimeMs, 3),
                draft: sdkRound(metric.decodeTimeBreakdown.draftMs || 0, 3),
                coordination: sdkRound(metric.decodeTimeBreakdown.coordinationMs, 3),
                total: sdkRound(metric.decodeTimeBreakdown.totalMs, 3)
            }
            : null
    };
}

// Desktop exports refer to one local reply. Never pass a filename hint to
// createBenchmark or promote it to calibration evidence.
function compareDesktopMeasurement(data, hardware) {
    if (typeof data==='string') {
        if (data.length>16384) throw sdkError('Measurement file is too large.');
        try { data=JSON.parse(data); } catch { throw sdkError('Invalid measurement JSON.'); }
    }
    const keys='schema model quantization firstFileBytes gpu baseline images context promptTokens reusedTokens promptMs outputTokens decodeTokS firstVisibleMs elapsedMs'.split(' ');
    const validInt=(value,min,max)=>Number.isSafeInteger(value) && value>=min && value<=max;
    const validTime=(value,max=86400000)=>Number.isFinite(value) && value>=0 && value<=max;
    if (data?.schema!=='arcane.desktop.measurement.v1' || Object.keys(data).length!==keys.length ||
        !keys.every(k=>Object.hasOwn(data,k)) || !['xe_lpg','b70','unknown'].includes(data.gpu) ||
        typeof data.images!=='boolean' || typeof data.baseline!=='boolean' ||
        !validInt(data.context,1,16777216) || !validInt(data.promptTokens,1,data.context) ||
        !validInt(data.outputTokens,1,data.context-data.promptTokens) ||
        !(data.reusedTokens===null || validInt(data.reusedTokens,0,data.promptTokens)) ||
        !validTime(data.elapsedMs) || !data.elapsedMs ||
        !(data.promptMs===null || validTime(data.promptMs)) ||
        !(data.firstVisibleMs===null || validTime(data.firstVisibleMs,data.elapsedMs)) ||
        !(data.decodeTokS===null || Number.isFinite(data.decodeTokS) && data.decodeTokS>0 && data.decodeTokS<=1e7) ||
        !(data.model===null ? data.quantization===null && data.firstFileBytes===null :
            typeof data.model==='string' && typeof data.quantization==='string' &&
            validInt(data.firstFileBytes,1,Number.MAX_SAFE_INTEGER)))
        throw sdkError('Expected one complete Arcane Desktop v1 measurement.');
    const {promptTokens,outputTokens,context,reusedTokens,promptMs,decodeTokS,firstVisibleMs,elapsedMs}=data;
    const notes=[];
    const measured={promptTokens,outputTokens,context,reusedTokens,promptMs,decodeTokS,firstVisibleMs,elapsedMs,
        freshPromptTokS:reusedTokens===0 && !data.images && promptMs>0 ? sdkRound(1000*promptTokens/promptMs,2) : null};
    const result={measured,model:null,quantization:null,forecast:null,reference:null,notes};
    const entry=Object.entries(MODEL_PRESETS).find(([,m])=>m.hfId===data.model &&
        m.quantProfiles?.some(f=>f.label===data.quantization && f.inventoryHash));
    if (!entry) {
        notes.push('No verified checkpoint for this hint. Showing measurements only.');
        return result;
    }
    const [key,model]=entry;
    result.model=model.hfId;
    result.quantization=data.quantization;
    const format=model.quantProfiles.find(f=>f.label===data.quantization && f.inventoryHash);
    const different=format.firstFileBytes!==data.firstFileBytes;
    if (different) notes.push('First file size differs from the catalog. Checkpoint forecast withheld.');
    if (data.images) notes.push('Image input adds work outside this text comparison.');
    if (reusedTokens!==0) notes.push('Prompt reuse is positive or unknown. Fresh-prompt rates cannot be compared.');
    if (!data.baseline) notes.push('Worker did not confirm single-slot lossless FP16 KV without drafting.');
    if (!hardware) notes.push('Select the hardware you want to compare.');
    if (hardware && !Object.hasOwn(DEVICE_TEMPLATES,hardware)) throw sdkError('Choose a hardware preset.');
    if (hardware && !data.images && data.baseline && reusedTokens===0) {
        const request={model:key,hardware,quantization:data.quantization,runtime:'llama_cpp',
            promptTokens,outputTokens,reservedTokens:context};
        if (hardware===XE1_265K && data.gpu==='xe_lpg')
            result.reference=xe1Reference(model.hfId,data.quantization,data.firstFileBytes);
        else if (hardware===XE1_265K) notes.push('GPU hint differs from Xe-LPG. No Arcane reference used.');
        if (!different) {
            const forecast=predict(request);
            if (forecast.fits && !forecast.synthetic.exceedsModelLimit) {
                result.forecast={hardware,runtime:'llama_cpp',decodeTokS:forecast.decode.tokensPerSecond,
                    promptTokS:forecast.prefill.tokensPerSecond};
                notes.push('The projection uses llama.cpp on the selected device. The Arcane worker and checkpoint are unverified.');
            } else notes.push('Outside device memory or model context limits.');
        }
    }
    return result;
}

function predict(request = {}) {
    const devices = sdkResolveDevices(request.hardware);
    let config = sdkBuildConfig(request);
    let strategyInfo = null;
    if (config.parallelismStrategy === 'auto') {
        strategyInfo = findOptimalStrategy(config, devices);
        config = { ...config, parallelismStrategy: strategyInfo.strategy };
    }
    const strategy = config.parallelismStrategy;
    const metrics = calculateMetricsForConfig(config, devices);
    const decodeRates = metrics.map(metric => metric.decodeTokensPerSecond);
    // Engine system rates are per request; the aggregate is that times the batch.
    const batchSize = Math.max(1, config.batchSize || 1);
    const systemDecode = calculateSystemRateFromDeviceRates(decodeRates, strategy, batchSize, devices, getSystemRateOptions(config));
    const aggregateDecode = systemDecode * batchSize;
    const systemPrefill = getSystemPrefillRateForMetrics(config, metrics, devices, strategy);
    const calibration = calculateCurrentCalibration(config, metrics, systemDecode, strategy, devices);
    const fits = metrics.every(metric => !metric.hasOverflow);
    const primary = metrics[0];
    const warnings = [];
    if (devices.some(d=>d.template===XE1_265K)) {
        if (devices.length!==1) throw sdkError('The 265K profile covers one integrated GPU.');
        warnings.push('Shared memory on a 64 GiB host. The SYCL device limit is not dedicated VRAM. Check free system commit before loading.');
    }
    const limit = config.contextLength || config.maxPositionEmbeddings;
    if (limit && config.seqLength > limit) warnings.push('Prompt and output exceed the model context limit of ' + limit + ' tokens.');
    if (config.baseActiveParamsB) warnings.push('Repeated layers reuse weights and allocate separate KV state per pass. Layer costs are averaged.');
    if (config.transferMode === 'host' && hostStaging(config, devices)) warnings.push('Inter-GPU copies stage through host RAM. A supplied end-to-end overhead replaces modeled decode coordination.');
    const weightLayout = getModelWeightLayout(config, DTYPE_SIZES[config.quantizationType], devices);
    if (XE_PROFILES[config.runtimeFramework]) {
        const issue=xeRuntimeIssue(config,devices);
        if (issue) throw sdkError(issue);
        warnings.push('Experimental Xe2 profile. Check runtime, format and model compatibility before deploying.');
    } else if (/^XeBit/.test(weightLayout.profile || '')) {
        warnings.push('XeBit requires a compatible Xe2 engine. The selected runtime models equivalent weight traffic. Arcane results are reported separately.');
    }
    if (config.performanceNote) warnings.push(config.performanceNote);
    if (weightLayout.hostLookupGB > 0) warnings.push(`Reserve at least ${weightLayout.hostLookupGB.toFixed(1)} GB of host RAM for lookup tables, plus CPU experts and runtime headroom. Enable lookup offload in your runtime. Lookup transfer latency is not included in the speed estimate.`);
    if (config.lookupPlacement === 'ram' && weightLayout.sharedPool) warnings.push('Lookup tables share this device\'s unified/CPU memory pool; host placement does not reduce its memory requirement.');
    if (!fits) {
        const overflowing = metrics.filter(metric => metric.hasOverflow);
        const mode = overflowing[0]?.overflowMode === 'experts' ? 'MoE experts stream from system RAM' : 'weights spill past device memory';
        warnings.push(`${mode} on ${overflowing.length} of ${metrics.length} device(s); decode is bound by the spill bandwidth.`);
    }
    if (primary?.speculation && primary.speculation.supported === false) {
        warnings.push(`Speculative decoding (${primary.speculation.label}) is not available in this runtime; modeled without it.`);
    }
    if (primary?.speculation?.missingModelSupport) {
        warnings.push('This model ships no MTP head; modeled without speculation.');
    }
    const power = calculatePowerAndCost(devices, aggregateDecode, metrics, request.usage || {});
    const plainRate = calibration?.withoutSpeculation?.genericTokS;
    const evidenceTarget = buildEvidenceTarget(config, devices, metrics);
    const draftSweep = getMeasuredDraftSweep(evidenceTarget);
    return {
        fits,
        ...(devices[0]?.template===XE1_265K ? {xe1Reference:xe1Reference(config.hfId,config.quantFormat)} : {}),
        strategy: { key: strategy, label: strategy, reasoning: strategyInfo?.reasoning || null, auto: Boolean(strategyInfo) },
        decode: {
            tokensPerSecond: sdkRound(aggregateDecode, 2),
            msPerToken: systemDecode > 0 ? sdkRound(1000 / systemDecode, 3) : null,
            perUserTokensPerSecond: sdkRound(systemDecode, 2),
            withoutSpeculation: plainRate > 0 ? sdkRound(plainRate * batchSize, 2) : null,
            speculationMultiplier: plainRate > 0 ? sdkRound(systemDecode / plainRate, 3) : null
        },
        prefill: {
            tokensPerSecond: sdkRound(systemPrefill, 1),
            timeToFirstTokenSeconds: systemPrefill > 0 ? sdkRound(config.promptTokens * batchSize / systemPrefill, 3) : null
        },
        ceiling: calibration
            ? {
                physicalTokensPerSecond: sdkRound(calibration.physicalTokS, 2),
                latencyBoundTokensPerSecond: sdkRound(calibration.latencyBoundTokS, 2),
                optimizedTokensPerSecond: sdkRound(calibration.optimizedTokS, 2),
                expectedTokensPerSecond: sdkRound(calibration.expectedTokS, 2),
                engineTokensPerSecond: sdkRound(calibration.genericTokS, 2),
                correctionFactor: sdkRound(calibration.correctionFactor, 3),
                calibrationScope: calibration.calibrationScope,
                calibrationModels: calibration.calibrationModels,
                draftAssumption: primary?.speculation?.effective ? (Number.isFinite(config.specAcceptance)?'supplied-acceptance':'full-acceptance') : null,
                confidence: calibration.confidence,
                peers: calibration.peers,
                verifiedPeers: calibration.verifiedPeers
            }
            : null,
        memory: {
            checkpointWeightsGB: sdkRound(weightLayout.totalGB, 2),
            lookupTableGB: sdkRound(weightLayout.lookupGB, 2),
            hostLookupGB: sdkRound(weightLayout.hostLookupGB, 2),
            activeWeightGB: sdkRound(getDecodeWeightProfile(config, DTYPE_SIZES[config.quantizationType]).aggregateWeightBytes / 1e9, 4),
            modelSizeGB: sdkRound(primary?.modelSizeGB, 2),
            residentWeightsGB: sdkRound(metrics.reduce((sum, metric) => sum + (metric.residentWeightSizeGB || 0), 0), 2),
            kvCacheGB: sdkRound(metrics.reduce((sum, metric) => sum + (metric.residentKvCacheGB || 0), 0), 2),
            availableGB: sdkRound(devices.reduce((sum, device) => sum + (parseFloat(device.memoryGB) || 0), 0), 1)
        },
        synthetic: scoreModelTraffic(config),
        vision: analyzeVision(config),
        arcane: getArcaneComparison(evidenceTarget),
        measured: {
            ...(draftSweep.length ? { draftSweep } : {}),
            nearest: sdkSummarizeMeasuredRun(findNearestMeasuredRun(evidenceTarget)),
            labTuned: sdkSummarizeMeasuredRun(findLabTunedRun(evidenceTarget))
        },
        bottleneck: primary?.decodeTimeBreakdown?.dominant || null,
        power: power ? { watts: sdkRound(power.actualPowerWatts, 0), tdpWatts: sdkRound(power.totalTDP, 0), costPerDay: sdkRound(power.dailyCost, 3), costPer1KTokens: sdkRound(power.costPer1KTokens, 5) } : null,
        devices: metrics.map((metric, index) => sdkSummarizeDevice(metric, devices[index])),
        warnings,
        config: {
            model: config.modelPreset || config.label || 'custom',
            quantization: config.quantizationType,
            quantFormat: config.quantFormat || null,
            kvCacheCompression: config.kvCacheCompression,
            lookupPlacement: weightLayout.placement, pleFormat: config.pleFormat || null, transferMode: config.transferMode,
            runtime: getFrameworkProfile(config, devices).key,
            ...(XE_PROFILES[config.runtimeFramework] ? {draftWorkload:config.draftWorkload,
                yieldModels:primary?.speculation?.yieldModels||0,
                stepMs:primary?.speculation?.effective ? 1000*primary.speculation.tokensPerStep/calibration.expectedTokS : null} : {}),
            batchSize: config.batchSize,
            promptTokens: config.promptTokens,
            outputTokens: config.outputTokens,
            speculation: primary?.speculation ? { method: primary.speculation.method, label: primary.speculation.label, tokensPerStep: sdkRound(primary.speculation.tokensPerStep, 2) } : null
        },
        raw: request.includeRaw ? { config, devices, metrics, strategy: strategyInfo, calibration } : undefined
    };
}

function sweep(request = {}, options = {}) {
    const devices = sdkResolveDevices(request.hardware);
    let config = sdkBuildConfig(request);
    if (config.parallelismStrategy === 'auto') config = { ...config, parallelismStrategy: findOptimalStrategy(config, devices).strategy };
    const strategy = config.parallelismStrategy;
    return {
        context: calculateContextSweep(config, devices, { strategy, maxContext: options.maxContext, calibrate: true }),
        concurrency: calculateConcurrencySweep(config, devices, { strategy, levels: options.levels, calibrate: true })
    };
}

function listQuantFormats(model) {
    const preset = model ? sdkResolveModel(model) : {};
    return getAvailableQuantFormats(preset).map(({ label, family, bitsPerWeight, coreGB, lookupGB, sourceUrl }) => ({
        label, family, bitsPerWeight, coreGB: coreGB ?? null, lookupGB: lookupGB ?? null,
        sourceUrl: sourceUrl || (coreGB ? preset.quantSourceUrl : null)
    }));
}

function compareQuantizations(request = {}, labels = null) {
    const config = sdkBuildConfig(request);
    const devices = sdkResolveDevices(request.hardware);
    if (labels && !Array.isArray(labels)) throw sdkError('Expected an array of quantization labels.');
    try {
        return calculateQuantizationSweep(config, devices, labels);
    } catch (error) {
        throw sdkError(error.message);
    }
}

function measureModel(request = {}) {
    const config = sdkBuildConfig(request);
    const blueprint = measureModelBlueprint(config);
    if (!request.hardware) return { blueprint, reference: null, selected: null };
    const reference = predict({
        model: { ...sdkResolveModel(request.model), nativeBytesPerParam: null, residentWeightsGB: null,
            decodeBytesPerPassGB: null, decodeOverheadMs: null },
        hardware: request.hardware, runtime: request.runtime, strategy: request.strategy,
        layerLoop: request.layerLoop, transferMode: request.transferMode,
        quantization: 'bfloat16', optimization: 'none', lookupPlacement: config.lookupPlacement,
        batchSize: 1, promptTokens: config.promptTokens, outputTokens: config.outputTokens
    });
    return { blueprint, reference, selected: predict(request) };
}

// A measured reference run (community gold row or neural.download lab row)
// in a stable shape; null when nothing on the same model + hardware exists.
function sdkSummarizeMeasuredRun(row) {
    if (!row) return null;
    return {
        tokensPerSecond: sdkRound(row.observedTokS, 2),
        prefillTokensPerSecond: sdkRound(row.prefillTokS, 2),
        mode: row.mode || null,
        version: row.engineVersion || null,
        origin: row.isLab ? 'lab' : 'community',
        stack: row.isLab ? row.stack : 'stock',
        model: row.model,
        hardware: row.hardware,
        deviceCount: row.deviceCount || 1,
        runtime: row.runtimeKey,
        quantization: row.quantization || row.quantKey,
        kvCacheDtype: row.kvCacheDtype || null,
        qualityStatus: row.qualityStatus || 'unchecked',
        qualityNote: row.qualityNote || null,
        baselineTokensPerSecond: row.baselineTokS || null,
        depthTokens: Math.round(row.decodeContextTokens || row.contextLength || 0),
        concurrency: row.batchSize || 1,
        aggregateTokensPerSecond: sdkRound(row.aggregateTokS || row.observedTokS * (row.batchSize || 1), 2),
        speculation: row.speculation ? { method: row.speculation.method, tokens: row.speculation.tokens ?? null, ...(Number.isFinite(row.speculation.acceptance) ? { acceptance: row.speculation.acceptance } : {}) } : null,
        sameSetup: Boolean(row.sameSetup),
        url: row.source || row.url || null,
        note: row.note || null
    };
}

function listModels() {
    return Object.entries(MODEL_PRESETS).map(([key, preset]) => ({
        key,
        label: preset.label || key,
        hfId: preset.hfId || null,
        specStatus: preset.specStatus || null,
        specSourceUrl: preset.specSourceUrl || null,
        totalParamsB: preset.totalParamsB,
        activeParamsB: preset.activeParamsB || preset.totalParamsB,
        isMoE: Boolean(preset.isMoE),
        contextLength: preset.contextLength || null,
        hasVision: preset.hasVision ?? null,
        supersededBy: getPresetSuccessor(key) || null
    }));
}

function listHardware() {
    return Object.entries(DEVICE_TEMPLATES).map(([key, template]) => ({
        key,
        name: template.name || key,
        type: template.type || null,
        memoryGB: template.memoryGB,
        bandwidthGBps: template.localBandwidthGBps,
        computeTFlops: template.computeTFlops || null,
        backend: template.backend || null
    }));
}

function listLabRuns({ model } = {}) {
    return labWorkloads(model == null ? null : sdkResolveModel(model).modelPreset);
}

function sdkTrial(request,measurement) {
    const devices=sdkResolveDevices(request.hardware);
    const config=fixedStrategy(sdkBuildConfig(request),devices);
    const issue=xeRuntimeIssue(config,devices);
    if (issue) throw sdkError(issue);
    const metrics=calculateMetricsForConfig(config,devices);
    const rate=getSystemDecodeRateForMetrics(config,metrics,devices,config.parallelismStrategy);
    const forecast=calculateCurrentCalibration(config,metrics,rate,config.parallelismStrategy,devices);
    if (!forecast || !metrics.every(m=>m.decodeTimeBreakdown)) throw sdkError('Choose a language model.');
    return {config,devices,metrics,forecast,
        run:measurement===undefined ? null : benchmarkRecord(config,devices,measurement,forecast,metrics)};
}

function createApi(version, evidenceDate) {
    return {
        predict,
        compareDesktopMeasurement,
        sweep,
        inspectPleFile,
        exploreSetups,
        applyHardwareProfile,
        rankHardwareValue,
        shopHardware,
        createBenchmark: (request,measurement)=>sdkTrial(request,measurement || {}).run,
        parseBenchmark,
        importBenchmark(input, fallback={}) {
            const parsed=parseBenchmark(input);
            if (!parsed) throw sdkError('Unrecognized benchmark format.');
            const request=parsed.source==='B70 lab' ? parsed.request : {...fallback,...parsed.request};
            const run=sdkTrial(request,parsed.measurement).run;
            return {...parsed,request,run};
        },
        predictPersonal(request, evidence={}) {
            const {devices, config, forecast}=sdkTrial(request);
            return calibrateSetup(benchmarkSetup(config,devices,evidence),forecast,evidence);
        },
        adviseBenchmark(request,measurement,evidence={}) {
            const {run,config,devices,metrics,forecast}=sdkTrial(request,measurement || {});
            return {run, forecast:calibrateSetup(run.setup,forecast,evidence),
                experiment:nextExperiment(config,devices,run,metrics,evidence.runs)};
        },
        evaluateExperiment({run,experiment}, after) {
            const comparison=compareBenchmarks(run,after);
            if (!comparison.comparable || !Number.isFinite(experiment?.estimatedTokS) || !(experiment.estimatedTokS>0))
                throw sdkError('Choose a single-change trial with an estimated speed.');
            return {...comparison, predictedPercent:100*(experiment.estimatedTokS/run.decodeTokS-1),
                predictedTokS:experiment.estimatedTokS, actualTokS:after.decodeTokS,
                errorPercent:100*(after.decodeTokS/experiment.estimatedTokS-1)};
        },
        optimizationHistory,
        compareBenchmarks,
        evaluateLab(options) {
            return summarizeLab(listLabRuns().map(row=>evaluateLabWorkload(row,options?.xeProfiles)),options);
        },
        rankOpportunities(requests, options) {
            return rankCandidates(requests.map(({request,decodeTokS,id})=>{
                const trial=sdkTrial(request);
                return optimizationCandidate(trial,{id,decodeTokS});
            }),options);
        },
        simulateQuant(request, options) {
            return simulateQuant(sdkBuildConfig(request),sdkResolveDevices(request.hardware),options);
        },
        captureForecast(request, task) {
            const {config,devices,forecast}=sdkTrial(request);
            return captureForecast(config,devices,forecast,task,version,evidenceDate);
        },
        compareForecast,
        runOptimizationLoop,
        summarizeBenchmarks,
        publishBenchmark,
        getBenchmarkChannel,
        compareMemoryPaths: request => compareMemoryPaths(sdkBuildConfig(request), sdkResolveDevices(request.hardware)),
        compareStorage: (request, options) => compareStorage(sdkBuildConfig(request), sdkResolveDevices(request.hardware), options),
        analyzeVision: (request, image) => analyzeVision(sdkBuildConfig(request), image),
        loadHuggingFaceModel,
        loadHuggingFaceHardware,
        hardwareFromProfile,
        recommendHardware: (request, options) => recommendHardware(sdkBuildConfig(request),
            request.hardware ? sdkResolveDevices(request.hardware) : [], options),
        simulateOptimizations: (request, speedup) => simulateOptimizations(sdkBuildConfig(request), sdkResolveDevices(request.hardware), speedup),
        planArcaneWorkload: (request, options) => planArcaneWorkload(sdkBuildConfig(request), options),
        scoreModel: (request = {}) => scoreModelTraffic(sdkBuildConfig(request)),
        measureModel,
        compareQuantizations,
        blueprintFromConfig: (config, metadata = {}) => sdkClone(parseHuggingFaceModelMetadata(metadata, config)),
        listQuantFormats,
        listModels,
        listHardware,
        listLabRuns,
        setEvidence: setEngineEvidence,
        runtimes: SDK_RUNTIMES.slice(),
        strategies: SDK_STRATEGIES.slice(),
        quantizations: SDK_QUANT_FAMILIES.slice(),
        speculationMethods: Object.keys(SPECULATION_METHODS),
        catalogs: { MODEL_PRESETS, DEVICE_TEMPLATES, FRAMEWORK_PROFILES: {...FRAMEWORK_PROFILES,...XE_PROFILES}, SPECULATION_METHODS, QUANT_FORMATS, RUNTIME_GUIDES },
        engine: {
            normalizeModelConfig,
            calculateMetricsForConfig,
            calculateSystemRateFromDeviceRates,
            calculateMemoryBreakdown,
            calculateDecodeTokenRate,
            calculateEffectiveBandwidth,
            calculateCurrentCalibration,
            calculateContextSweep,
            calculateConcurrencySweep,
            findOptimalStrategy,
            getSpeculationPlan,
            getSpeculationMemoryBytes,
            getQuantFormat,
            getStoredBytesPerParam,
            getModelWeightLayout,
            getFrameworkProfile,
            buildExecutionPlan,
            getPresetSuccessor
        }
    };
}
