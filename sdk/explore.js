// One inventory is one machine. Enumerate unique subsets without assuming
// that a user owns extra hardware. An optional spare is for draft placement.
function inventoryGroups(inventory) {
    if (!inventory.length || inventory.length>8) throw Error('Choose one to eight devices.');
    const groups=[],seen=new Set();
    for (let mask=1;mask<2**inventory.length;mask++) {
        const indices=inventory.map((_,i)=>i).filter(i=>mask&(1<<i));
        const group=indices.map(i=>inventory[i]);
        if (group.some(d=>plannerBackend(d)!==plannerBackend(group[0]) || (group.length>1 && d.type!=='GPU'))) continue;
        const signature=JSON.stringify(group.map(({id,name,...d})=>d));
        if (seen.has(signature)) continue;
        seen.add(signature);
        groups.push({group,indices});
    }
    return groups.sort((a,b)=>b.group.length-a.group.length);
}

function trialDrafts(config) {
    const modes=[{optimizationMode:'none'}];
    const add=(specMethod,specTokens)=>{
        if (!modes.some(m=>m.specMethod===specMethod && m.specTokens===specTokens))
            modes.push({optimizationMode:'speculative',specMethod,specTokens,
                specAcceptance:config.specMethod===specMethod?config.specAcceptance:null,
                specDraftModel:config.specMethod===specMethod?config.specDraftModel:''});
    };
    if (config.optimizationMode==='speculative') add(config.specMethod,config.specTokens);
    if (config.useMTP || config.mtpModules>0) for (const n of [1,2,3]) add('mtp',n);
    if (config.dflashDraft) for (const n of [3,5,7]) add('dflash',n);
    return modes;
}

// Compare single-request placements. Replica throughput is not additive here.
function searchStrategies(config,devices) {
    const runtime=getFrameworkProfile(config,devices).key;
    const strategies=['pipeline'];
    if (devices.length>1) {
        if (['llama_cpp','vllm','sglang','tensorrt_llm','arcane'].includes(runtime)) strategies.push('tensor');
        if (config.isMoE && ['vllm','sglang'].includes(runtime)) strategies.push('expert');
    }
    return strategies;
}

function* exploreTrials(config,inventory,options={}) {
    if (!supportsDecodeTrial(config)) throw Error('Select a language model.');
    if (config.contextLength && config.seqLength>config.contextLength) throw Error('Reduce input or output to fit the context limit.');
    if (config.residentWeightsGB>0 || config.decodeBytesPerPassGB>0 || Number.isFinite(config.decodeOverheadMs))
        throw Error('Clear fixed execution overrides before comparing different weights and layouts.');
    const {targetTokS=30,prices={},maxCandidates=12000,linkLatencyUs=30,includeOffload=true,
        spare=null,extraCard=false,speedup=2}=options;
    if (!(Number.isFinite(targetTokS)&&targetTokS>0&&Number.isInteger(maxCandidates)&&maxCandidates>=1&&maxCandidates<=50000&&
        Number.isFinite(linkLatencyUs)&&linkLatencyUs>=0&&Number.isFinite(speedup)&&speedup>1) ||
        !prices||Object.values(prices).some(n=>!Number.isFinite(n)||n<=0)) throw Error('Check target, trial limit, speedup and prices.');
    const issue=xeRuntimeIssue(config,inventory);
    if (issue) throw Error(issue);
    const formats=options.formats || [config.quantFormat||config.quantizationType,
        ...(config.quantProfiles||[]).map(q=>q.label),'Q4_K_M','IQ3_S','Q5_K_M','Q8_0','Q2_K'];
    const caches=options.caches || [config.kvCacheCompression||'none','none','q8_kv','q4_kv'];
    if (!Array.isArray(formats)||!formats.length||!Array.isArray(caches)||!caches.length||
        caches.some(k=>!Object.hasOwn(KV_CACHE_COMPRESSION_PROFILES,k))) throw Error('Select known cache and weight formats.');
    const quants=[...new Set(formats)].map(format=>({format,...sdkResolveQuantization(format,config)}));
    const drafts=options.drafting===false?[{optimizationMode:'none'}]:trialDrafts(config);
    const groups=inventoryGroups(inventory);
    const price=group=>group.every(d=>Object.hasOwn(prices,d.template))?group.reduce((n,d)=>n+prices[d.template],0):null;
    const rows=[];
    let checked=0,skipped=0,truncated=false;
    search: for (const q of quants) for (const {group,indices} of groups) {
        const runtime=getFrameworkProfile(config,group).key;
        const backend=plannerBackend(group[0]);
        if (xeRuntimeIssue(config,group) || (/^XeBit/i.test(q.format)&&group.some(d=>!/Arc (Pro )?B\d/i.test(d.template||d.name))) ||
            (runtime==='mlx'&&backend!=='metal') || (runtime==='tensorrt_llm'&&backend!=='cuda')) continue;
        const strategies=searchStrategies(config,group);
        const cpu=includeOffload && config.isMoE && EXPERT_OFFLOAD_RUNTIMES.has(runtime)
            ? [null,Math.ceil((config.uniqueLayers||config.numLayers)/2),config.uniqueLayers||config.numLayers]:[null];
        for (const parallelismStrategy of strategies) for (const kvCacheCompression of new Set(caches))
        for (const draft of drafts) for (const cpuMoeLayers of cpu) {
            if (checked>=maxCandidates) { truncated=true; break search; }
            if (checked++ % 24===0) yield checked;
            const plan={...config,...draft,parallelismStrategy,kvCacheCompression,cpuMoeLayers,
                quantizationType:q.quantizationType,quantFormat:q.quantFormat,dtype:q.quantizationType};
            const metrics=calculateMetricsForConfig(plan,group);
            if (!metrics.length || metrics.some(m=>!m.decodeTimeBreakdown || m.hasOverflow&&m.overflowMode!=='experts' ||
                (!includeOffload&&m.hasOverflow) || draft.optimizationMode==='speculative'&&!m.speculation?.effective)) {skipped++;continue;}
            const raw=getSystemDecodeRateForMetrics(plan,metrics,group,parallelismStrategy);
            const forecast=calculateCurrentCalibration(plan,metrics,raw,parallelismStrategy,group,false);
            if (!(forecast?.expectedTokS>0 && Number.isFinite(forecast.expectedTokS))) {skipped++;continue;}
            const spec=metrics[0].speculation;
            const row={indices,hardware:group.map(d=>d.template||d.name),runtime,format:q.format,kvCacheCompression,
                strategy:parallelismStrategy,cpuMoeLayers:cpuMoeLayers||0,offload:metrics.some(m=>m.hasOverflow),
                speculation:spec?.effective?{method:spec.method,tokens:spec.draftTokens,acceptance:plan.specAcceptance}:null,
                peakMemoryPercent:Math.max(...metrics.map(m=>m.rawMemoryUtilization??m.memoryUtilization)),
                hostLookupGB:getModelWeightLayout(plan,DTYPE_SIZES[plan.quantizationType],group).hostLookupGB,
                expectedTokS:forecast.expectedTokS,physicalTokS:forecast.physicalTokS,
                optimizedTokS:forecast.optimizedTokS,confidence:forecast.confidence,costUSD:price(group)};
            rows.push(row);
        }
    }
    rows.sort((a,b)=>b.expectedTokS-a.expectedTokS);
    const fastest=rows[0]||null;
    const eligible=rows.filter(r=>r.expectedTokS>=targetTokS);
    const cheapest=eligible.filter(r=>r.costUSD!=null).sort((a,b)=>a.costUSD-b.costUSD)[0]||null;
    const fewest=eligible.slice().sort((a,b)=>a.indices.length-b.indices.length)[0]||null;
    const engineering=planEngineering(config,inventory,{spare,extraCard,linkLatencyUs,speedup,prices});
    return {checked,skipped,truncated,targetTokS,fastest,cheapest,fewest,rows,engineering};
}

// Keep non-equivalent engineering hypotheses separate from runnable configurations.
function planEngineering(config,inventory,{spare,extraCard,linkLatencyUs,speedup,prices}) {
    let plan=fixedStrategy(config,inventory);
    if (plan.parallelismStrategy==='data' && plan.batchSize===1) {
        const strategies=searchStrategies(plan,inventory);
        plan={...plan,parallelismStrategy:strategies.includes('tensor')?'tensor':'pipeline'};
    }
    if (xeRuntimeIssue(plan,inventory)) throw Error(xeRuntimeIssue(plan,inventory));
    const {baselineTokS,trials}=simulateOptimizations(plan,inventory,speedup);
    const experiments=[];
    function add(change,expectedTokS,detail={}) {
        if (!Number.isFinite(expectedTokS)||expectedTokS<=0) return;
        experiments.push({change,expectedTokS,gainPercent:100*(expectedTokS/baselineTokS-1),
            savedMs:1000/baselineTokS-1000/expectedTokS,...detail});
    }
    for (const t of trials) add(t.stage,t.expectedTokS,{action:EXPERIMENTS[t.stage]});
    const quant=simulateQuant(plan,inventory,{bits:3});
    if (quant.fits) add('3 bpw',quant.expectedDecodeTokS,{action:'Measure extra kernel time against the savings per token.'});
    if (extraCard && inventory.length<8 && inventory[0].type==='GPU' && inventory.every(d=>d.template===inventory[0].template)) {
        const devices=[...inventory,{...inventory[0],id:inventory.length+1}];
        if (!xeRuntimeIssue(plan,devices)) {
            const choices=searchStrategies(plan,devices).map(strategy=>{
                const candidate={...plan,parallelismStrategy:strategy};
                const metrics=calculateMetricsForConfig(candidate,devices);
                if (metrics.some(m=>m.hasOverflow)) return null;
                const rate=getSystemDecodeRateForMetrics(candidate,metrics,devices,strategy);
                return {strategy,rate:calculateCurrentCalibration(candidate,metrics,rate,strategy,devices).expectedTokS};
            }).filter(Boolean).sort((a,b)=>b.rate-a.rate);
            if (choices.length) add('extra card',choices[0].rate,{action:'Compare '+choices[0].strategy+' on '+devices.length+' cards.',extraUSD:prices[devices[0].template]??null});
        }
    }
    if (spare && inventory.every(d=>plannerBackend(d)===plannerBackend(spare))) {
        const draftPlan=plan.optimizationMode!=='speculative' && plan.dflashDraft ?
            {...plan,optimizationMode:'speculative',specMethod:'dflash',specTokens:7,specDraftModel:'',specAcceptance:null} : plan;
        const split=estimateSeparateDraft(draftPlan,inventory,spare,linkLatencyUs);
        if (split) {
            const metrics=calculateMetricsForConfig(draftPlan,inventory);
            const raw=getSystemDecodeRateForMetrics(draftPlan,metrics,inventory,plan.parallelismStrategy);
            const shared=calculateCurrentCalibration(draftPlan,metrics,raw,plan.parallelismStrategy,inventory).expectedTokS;
            const action=(draftPlan!==plan?'Enable DFlash ×7. ':'')+'Verify draft placement and link latency on '+spare.template+'.';
            add('draft GPU',split.engineTokS*shared/raw,{split,action,extraUSD:prices[spare.template]??null});
        }
    }
    experiments.sort((a,b)=>b.gainPercent-a.gainPercent);
    return {baselineTokS,strategy:plan.parallelismStrategy,speedup,experiments,best:experiments.find(e=>e.gainPercent>0)||null};
}

function exploreSetups(request,options={}) {
    const specs=Array.isArray(request.hardware)?request.hardware:[request.hardware];
    if (specs.length>8 || specs.reduce((sum,s)=>sum+Number(s?.count??1),0)>8 || specs.some(s=>Number(s?.count)>8))
        throw Error('Choose one to eight devices.');
    if (Array.isArray(options.draftGPU) || Number(options.draftGPU?.count)>1) throw Error('Select one draft GPU.');
    const inventory=sdkResolveDevices(specs);
    const spare=options.draftGPU?sdkResolveDevices(options.draftGPU):[];
    if (spare.length>1) throw Error('Select one draft GPU.');
    const search=exploreTrials(sdkBuildConfig(request),inventory,{...options,spare:spare[0]||null});
    let step;
    do { step=search.next(); } while (!step.done);
    return step.value;
}

// Apply to one explicitly selected device. Browser FP32 is a diagnostic,
// not a substitute for a tensor-core throughput specification.
function applyHardwareProfile(hardware,profile) {
    if (!hardware || Array.isArray(hardware) || (hardware.count??1)!==1) throw Error('Choose one device for this profile.');
    if (profile?.schema!=='mlbottleneck.hardware.v1') throw Error('Choose an ML Bottleneck hardware profile.');
    const fields=['ramGBps','gpuGBps','uploadGBps','downloadGBps','storageGBps','fp32TFlops'];
    for (const key of fields) {
        if (Object.hasOwn(profile,key) && (!Number.isFinite(profile[key]) || profile[key]<=0)) throw Error('Invalid '+key+'.');
    }
    const spec=typeof hardware==='string'?{template:hardware}:{...hardware};
    const device=sdkResolveDevices(spec)[0];
    const changes={};
    if (profile.ramGBps) changes.ddr5BandwidthGBps=profile.ramGBps;
    if (device.type==='GPU') {
        if (profile.gpuGBps) changes.sustainedBandwidthGBps=Math.min(device.localBandwidthGBps,profile.gpuGBps);
        if (profile.uploadGBps && profile.downloadGBps) changes.hostLinkGBps=Math.min(profile.uploadGBps,profile.downloadGBps);
    } else if (device.type==='CPU' && profile.ramGBps) {
        changes.sustainedBandwidthGBps=Math.min(device.localBandwidthGBps,profile.ramGBps);
    }
    if (!Object.keys(changes).length && !profile.storageGBps) throw Error('No applicable measurements for this device.');
    return {hardware:{...spec,...changes},changes,storageGBps:profile.storageGBps??null};
}
