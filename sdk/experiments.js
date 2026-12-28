// Project individual prompts using the same import and calibration path as Explain.
// Lab measurements are only consulted after the forecast has been made.
function evaluateLabWorkload(row,xeProfiles=false) {
    const parsed=parseBenchmark(row);
    const native=xeProfiles===true && Object.hasOwn(XE_PROFILES,row.runtime);
    const trial=sdkTrial(native ? {...parsed.request,runtime:row.runtime,draftWorkload:row.workload||'auto'} : parsed.request);
    const {config,forecast}=trial;
    const spec=trial.metrics[0]?.speculation;
    const proxy=!native && Boolean(parsed.measurement.referenceRuntime);
    const quality=row.qualityStatus;
    const reason=quality==='unresolved' ? 'Unresolved quality' :
        row.mode && row.mode!=='lossless' ? 'Lossy mode' : '';
    const candidate=optimizationCandidate(trial,{
        id:row.id,decodeTokS:row.decodeTokS,proxy,reason,
        uncertain:quality!=='tokens-matched' || !row.kvCacheDtype
    });
    return {...row, ...candidate, proxy,
        forecastTokensPerStep:spec?.effective?spec.tokensPerStep:null,
        forecastStepMs:spec?.effective?1000*spec.tokensPerStep/forecast.expectedTokS:null,
        yieldModels:spec?.yieldModels||0,
        architecture:config.isMoE?'MoE':'Dense',
        architectureType:config.architectureType, forecastRuntime:config.runtimeFramework,
        physicalTokS:forecast.physicalTokS, family:config.quantizationType};
}

// All error percentages use the observed rate as denominator.
function labErrorStats(rows) {
    if (!rows.length) return null;
    const errors=rows.map(r=>r.errorPercent);
    const ratios=rows.map(r=>r.decodeTokS/r.forecastTokS).sort((a,b)=>a-b);
    // Avoid treating every prompt on a heavily tested model as an independent model.
    const models=new Map();
    for (const row of rows) {
        if (!models.has(row.model)) models.set(row.model,[]);
        models.get(row.model).push(Math.abs(row.errorPercent));
    }
    const medians=Array.from(models.values(),median).sort((a,b)=>a-b);
    const n=medians.length;
    // Central sign-test interval for a median. Each binomial tail is at most 5%.
    let tail=0, mass=2**-n, k=0;
    while (k<n/2 && tail+mass<=.05) {
        tail+=mass;
        mass*=(n-k)/(k+1);
        k++;
    }
    return {count:rows.length,medianError:median(errors),
        models:n,modelMedian:median(medians),modelMedianInterval:k ? [medians[k-1],medians[n-k]] : null,
        medianAbsoluteError:median(errors.map(Math.abs)),
        within20:100*errors.filter(v=>Math.abs(v)<=20).length/rows.length,
        proxyCount:rows.filter(r=>r.proxy).length,
        // Empirical percentiles of the selected workloads, not confidence bounds on a new model.
        observedRatio:rows.length<10 ? null : [ratios[Math.floor(rows.length*.1)],ratios[Math.ceil(rows.length*.9)-1]]};
}

function summarizeLab(workloads, {groupBy='model',basis='expected',filter={},...ranking}={}) {
    const dimensions=['model','architecture','architectureType','family','quantization','runtime','cards','hardware','stack','mode','qualityStatus','proxy','batchSize'];
    if (!dimensions.includes(groupBy) || !['expected','target'].includes(basis) ||
        !filter || Object.keys(filter).some(key=>!dimensions.includes(key))) throw Error('Unknown lab comparison.');
    const rows=workloads.filter(row=>Object.entries(filter).every(([key,value])=>row[key]===value)).map(row=>{
        const forecastTokS=basis==='target'?row.targetTokS:row.expectedTokS;
        return {...row,forecastTokS,errorPercent:100*(forecastTokS/row.decodeTokS-1)};
    });
    const grouped=new Map();
    for (const row of rows) {
        const key=String(row[groupBy]??'Unspecified');
        if (!grouped.has(key)) grouped.set(key,[]);
        grouped.get(key).push(row);
    }
    const groups=Array.from(grouped,([key,items])=>({key,...labErrorStats(items)}))
        .sort((a,b)=>b.medianAbsoluteError-a.medianAbsoluteError);
    return {basis,rows,groups,summary:labErrorStats(rows),opportunities:rankCandidates(rows,ranking)};
}

function supportsDecodeTrial(config) {
    return !config.isImageGen && !config.isVideoGen && !config.isAudioModel;
}

function optimizationCandidate({config,devices,metrics,forecast},{id,decodeTokS,proxy=false,uncertain=false,reason=''}) {
    if (!supportsDecodeTrial(config)) throw Error('Choose a language model for a decode trial.');
    if (decodeTokS!==undefined && !(Number.isFinite(decodeTokS) && decodeTokS>0))
        throw Error('Supply a positive measured decode rate per user.');
    const baselineTokS=decodeTokS??forecast.expectedTokS;
    const row={id,model:config.modelPreset,baselineTokS,expectedTokS:forecast.expectedTokS,
        targetTokS:forecast.optimizedTokS,confidence:forecast.confidence,
        limited:proxy || uncertain || forecast.confidence==='uncalibrated',measured:decodeTokS!==undefined};
    if (!reason && baselineTokS>forecast.physicalTokS) reason='Above physical ceiling';
    if (!reason && metrics.some(m=>m.hasOverflow)) reason='Memory spill';
    if (!reason && baselineTokS>=row.targetTokS) reason='Target reached';
    if (reason) return {...row,reason};
    const simulation=simulateOptimizations(config,devices,2);
    const trial=simulation.trials[0];
    if (!trial || !(trial.expectedTokS>simulation.baselineTokS)) return {...row,reason:'No modeled gain'};
    const estimatedTokS=Math.min(row.targetTokS,baselineTokS*trial.expectedTokS/simulation.baselineTokS);
    return {...row,stage:trial.stage,action:EXPERIMENTS[trial.stage],estimatedTokS,
        gainPercent:100*(estimatedTokS/baselineTokS-1),savedMs:1000/baselineTokS-1000/estimatedTokS};
}

// Relative effort is a planning assumption. Callers can supply measured costs instead.
const STAGE_EFFORT={runtime:1,kv:2,weights:3,gemm:3,attention:3,coordination:2,draft:2};
function rankCandidates(rows,{effort={},rankBy='priority'}={}) {
    if (!['priority','gainPercent','savedMs'].includes(rankBy) || !effort ||
        Object.entries(effort).some(([key,v])=>!Object.hasOwn(STAGE_EFFORT,key)||!Number.isFinite(v)||v<=0))
        throw Error('Choose a ranking and positive effort for each stage.');
    return rows.filter(row=>row.gainPercent>0).map(row=>{
        const cost=effort[row.stage]??STAGE_EFFORT[row.stage];
        const weight=row.limited ? .5 : row.confidence==='strong' ? 1 : .75;
        return {...row,effort:cost,weight,priority:row.gainPercent*weight/cost};
    }).sort((a,b)=>b[rankBy]-a[rankBy]);
}

// A private per-call profile keeps mixed storage and active expert reads distinct.
// The extra kernel time is exposed time per emitted token after overlap and drafting.
function simulateQuant(config,devices,{bits,sharedBits=bits,highPercent=0,highBits=16,overheadMs=0}={}) {
    if (!supportsDecodeTrial(config))
        throw Error('Choose a language model for a virtual quant.');
    if (![bits,sharedBits,highBits].every(n=>Number.isFinite(n)&&n>=1&&n<=16) ||
        !Number.isFinite(highPercent)||highPercent<0||highPercent>100||!Number.isFinite(overheadMs)||overheadMs<0)
        throw Error('Use 1 to 16 bits, 0 to 100% and nonnegative overhead.');
    if (config.decodeBytesPerPassGB>0 || config.residentWeightsGB>0)
        throw Error('Clear fixed byte and resident weight overrides before testing a format.');
    const plan=fixedStrategy(config,devices);
    // Presets may report effective active parameters over an already expanded
    // schedule. Undo the layer multiplier for storage, keeping one output head.
    const passes=plan.uniqueLayers ? plan.numLayers/plan.uniqueLayers : 1;
    const head=(plan.vocabSize||0)*plan.hiddenSize/1e9;
    const once=plan.activeParamsB>head ? head : 0;
    const storedActive=once+(plan.activeParamsB-once)/passes;
    const {denseParamsB,expertParamsB}=deriveMoEComposition(plan.uniqueLayers ? {...plan,baseActiveParamsB:storedActive} : plan);
    const native=plan.nativeBytesPerParam>0 ? plan.nativeBytesPerParam*8 : 16;
    const width=n=>n+(highBits-n)*highPercent/100;
    const requested=width(bits);
    const expert=Math.min(native,requested);
    const shared=plan.isMoE ? Math.min(native,width(sharedBits)) : expert;
    const coreGB=(expertParamsB*expert+denseParamsB*shared)/8;
    const effectiveBits=8*coreGB/(expertParamsB+denseParamsB);
    const family=requested>=12?'float16':requested>=7?'int8':'q'+Math.max(2,Math.floor(requested));
    // The lookup belongs to the shared group. An explicitly selected PLE file
    // overrides this estimate in getModelWeightLayout, as for real profiles.
    const lookupGB=(plan.lookupParamsB||0)*Math.max(shared,plan.lookupMinBits||0)/8;
    const profile={label:'Virtual format',family,bitsPerWeight:effectiveBits,coreGB,lookupGB};
    // Uniform formats must use the engine's active parameter count. Stored
    // weights can include unused embeddings, vision towers and lookup tables.
    if (expert!==shared && expertParamsB>0) {
        const output=Math.min(once,denseParamsB);
        profile.packed=[expertParamsB*expert/8*1e9,(denseParamsB-output)*shared/8*1e9,output*shared/8*1e9];
    }
    const trial={...plan,quantProfiles:[profile,...(plan.quantProfiles || [])]};
    const [row]=calculateQuantizationSweep(trial,devices,[profile.label]);
    const withTax=rate=>1000/(1000/rate+overheadMs);
    const expectedDecodeTokS=withTax(row.expectedDecodeTokS);
    const baselineTokS=1000/(1000/row.expectedDecodeTokS+row.deltaMsPerToken);
    return {...row,arcane:null,expectedDecodeTokS,optimizedDecodeTokS:withTax(row.optimizedDecodeTokS),
        effectiveBits,baselineTokS,overheadMs,breakEvenMs:row.deltaMsPerToken,
        deltaMsPerToken:row.deltaMsPerToken-overheadMs,gainPercent:100*(expectedDecodeTokS/baselineTokS-1)};
}

function captureForecast(config,devices,forecast,task,version,evidenceDate) {
    if (!supportsDecodeTrial(config) || !(forecast?.expectedTokS>0 && forecast.optimizedTokS>0))
        throw Error('Select a valid language model plan.');
    return {schema:'mlbottleneck.forecast.v1',id:globalThis.crypto.randomUUID(),time:new Date().toISOString(),
        version:version||null,evidenceDate:evidenceDate||null,setup:benchmarkSetup(config,devices,{task}),
        expectedTokS:forecast.expectedTokS,targetTokS:forecast.optimizedTokS,physicalTokS:forecast.physicalTokS};
}

function validForecast(item) {
    return item?.schema==='mlbottleneck.forecast.v1' && (item.version==null || typeof item.version==='string') &&
        (item.evidenceDate==null || typeof item.evidenceDate==='string') && validForecastFields(item);
}

function compareForecast(snapshot,runs) {
    if (!validForecast(snapshot) || !Array.isArray(runs)) throw Error('Choose a forecast and benchmark records.');
    const key=setupKey(snapshot),seen=new Set();
    const points=[];
    for (const run of runs) {
        if (!qualifiedSetup(snapshot.setup) || !validBenchmark(run) || run.source==='B70 lab' || seen.has(run.id) ||
            Date.parse(run.time)<Date.parse(snapshot.time) || setupKey(run)!==key) continue;
        seen.add(run.id);
        points.push({id:run.id,time:run.time,decodeTokS:run.decodeTokS,build:run.build,
            aboveCeiling:run.decodeTokS>snapshot.physicalTokS,
            vsExpectedPercent:100*(run.decodeTokS/snapshot.expectedTokS-1),targetPercent:100*run.decodeTokS/snapshot.targetTokS});
    }
    points.sort((a,b)=>Date.parse(a.time)-Date.parse(b.time));
    return {snapshot,points,latest:points.at(-1)||null};
}

// A caller owns the runtime and supplies actual measurements. Never run generated
// shell commands or save / publish results inside the loop.
async function runOptimizationLoop(request,measure,{maxRuns=3,signal}={}) {
    if (typeof measure!=='function' || !Number.isInteger(maxRuns) || maxRuns<1 || maxRuns>50)
        throw Error('Provide a measurement callback and a limit of 1 to 50 runs.');
    const {config,devices,forecast,metrics}=sdkTrial(request);
    if (!supportsDecodeTrial(config)) throw Error('Choose a language model for a decode trial.');
    const history=[];
    for (let i=0;i<maxRuns;i++) {
        const previous=history.at(-1);
        signal?.throwIfAborted();
        const measurement=await measure({index:i,expectedTokS:forecast.expectedTokS,targetTokS:forecast.optimizedTokS,
            previous:previous ? sdkClone(previous.run):null,experiment:previous ? sdkClone(previous.experiment):null,signal});
        signal?.throwIfAborted();
        if (measurement==null) break;
        if (measurement.source==='B70 lab' || measurement.referenceRuntime)
            throw Error('Measure the selected plan locally. Lab references cannot be used for trials.');
        const run=benchmarkRecord(config,devices,measurement,forecast,metrics);
        const comparison=previous ? compareBenchmarks(previous.run,run) : null;
        const experiment=nextExperiment(config,devices,run,metrics,history.map(item=>item.run));
        const estimated=previous?.experiment.estimatedTokS;
        history.push({run,experiment,comparison,errorPercent:comparison?.comparable && comparison.changes.length===1 && estimated>0 ?
            100*(run.decodeTokS/estimated-1):null});
        if (!experiment.stage || (comparison && !comparison.comparable)) break;
    }
    return history;
}
