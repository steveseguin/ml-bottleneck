import {valid,integer} from './model-work.mjs';

export function replayDecode(sample){
    const total=integer(sample.outputTokens,1,Number.MAX_SAFE_INTEGER,'output count');
    const accepted=integer(sample.accepted,0,sample.proposed,'accepted');
    integer(sample.proposed,accepted,Number.MAX_SAFE_INTEGER,'proposed');
    valid(Number.isFinite(sample.decodeMs)&&sample.decodeMs>0,'Invalid decode window');
    const decode=total-1;
    valid(integer(sample.steps,0,decode,'steps')+accepted===decode,'Inconsistent committed tokens');
    return {workload:sample.workload,promptTokens:sample.promptTokens,decode,accepted,rejected:sample.proposed-accepted,
        tokS:decode*1000/sample.decodeMs,perStep:sample.steps?decode/sample.steps:null};
}
export function servingMetrics(cell){
    const sum=integer(cell.prompt_tokens_sum,1,Number.MAX_SAFE_INTEGER,'prompt tokens');
    const cached=integer(cell.cached_tokens_sum,0,sum,'cache hits');
    const ok=integer(cell.requests_ok,1,cell.requests_total,'success count');
    valid(ok+cell.errors===cell.requests_total&&cell.wall_s>0&&cell.agg_prefill_tok_s>0,'Inconsistent serving counters');
    const fresh=sum-cached;
    const prefill=cell.agg_prefill_tok_s*fresh/sum;
    if(cell.uncached_prefill_tok_s!=null)valid(Math.abs(cell.uncached_prefill_tok_s-prefill)<0.011,'Inconsistent prefill rate');
    return {requestedPerRequest:cell.prompt_tokens_target,actual:sum,cached,fresh,ok,errors:cell.errors,
        aggregateOutputTokS:cell.completion_tokens_sum/cell.wall_s,steadyDecodeTokS:cell.steady_decode_tok_s??null,
        uncachedPrefillTokS:prefill,totalPrefillTokS:cell.agg_prefill_tok_s,
        ttftMs:[cell.ttft_p50_ms,cell.ttft_p95_ms],itlMs:[cell.itl_p50_ms,cell.itl_p95_ms],primed:cell.prime_ok??null};
}
function comparisonFields(report,phase){
    const {target,draft,workload:w,device}=report.input;
    return {targetHash:target.hash,draftHash:w.draftTokens?draft.hash:null,lookupHash:report.lookup?.hash??null,
        lookup:report.lookup?.dtype??null,placement:w.placement,weights:w.weights,kv:w.kv,
        draftFormat:w.draftTokens?w.draftFormat:null,draftTokens:w.draftTokens,mtp:w.dispatch.mtp,dflash2:w.dispatch.dflash2,
        draftHead:w.dispatch.dflash2?w.draftHead??'shortlist':null,
        draftPrefillSkip:w.dispatch.dflash2?w.draftPrefillSkip??false:null,
        devices:w.devices,template:device.template,strategy:w.strategy,quality:w.quality,
        activeExperts:w.activeExperts,expertOffload:w.expertOffload,hostKV:w.hostKV,
        promptTokens:w.promptTokens,outputTokens:w.outputTokens,cacheTokens:w.cacheTokens,
        context:w.context,effectiveContext:w.effectiveContext,slotLimit:w.slotLimit,slots:w.slots,
        batch:w.batch,chunk:w.chunk,sampling:w.sampling,attention:w.dispatch.attention,
        window:phase==='decode'?'first output through last output':phase==='prefill'?'first input through first output':'first input through last output'};
}
export function compareRun(report,run){
    valid(report.status==='conditional','A feasible report is required');
    const missing=[];
    for(const key of ['id','build','runId','deviceId','phase','timing','qualityPassed','tokens','wallUs'])
        if(run[key]==null||run[key]==='')missing.push(key);
    if(run.id!==report.id)missing.push('workload identity');
    if(report.input){
        const expected=comparisonFields(report,run.phase);
        for(const [key,value] of Object.entries(expected)){
            if(run.observed?.[key]!==value)missing.push(key);
        }
        if(run.buildId!==run.build)missing.push('runtime build');
        if(run.observed?.promptMatched!==true)missing.push('input tokens');
        if(run.observed?.scenarioMatched!==true)missing.push('routes, lookup rows and accepted prefixes');
        if(report.lookup?.pairing==='unknown')missing.push('lookup identity');
    }
    if(run.timing!=='unprofiled')missing.push('timing boundaries');
    if(run.qualityPassed!==true)missing.push('output parity');
    const phase=['prefill','decode','total'].includes(run.phase)?report[run.phase]:null;
    if(!phase||run.tokens!==phase.tokens)missing.push('phase token count');
    if(!Number.isFinite(run.wallUs)||run.wallUs<=0)missing.push('elapsed time');
    if(missing.length)return {status:'unmatched',missing,speedup:null};
    const actual=run.tokens*1e6/run.wallUs;
    return {status:run.wallUs<phase.lowerUs?'investigate':'matched',actual,
        speedup:[phase.scheduledTokS/actual,phase.ceilingTokS/actual],runId:run.runId,receipt:run};
}
export function rankExperiments(report,receipts){
    const seen=new Set(),list=report.opportunities.map(candidate=>({...candidate,trials:[]}));
    const builds=new Map();
    for(const r of receipts){
        const candidate=list.find(c=>c.id===r.candidate);
        valid(candidate&&r.workload===report.id&&r.runId&&r.build&&!seen.has(r.runId),'Missing, duplicate or mismatched experiment');
        valid(['simulated','measured'].includes(r.kind)&&Number.isFinite(r.beforeUs)&&r.beforeUs>0&&Number.isFinite(r.afterUs)&&r.afterUs>0,'Invalid trial');
        valid(!builds.has(r.kind)||builds.get(r.kind)===r.build,'Separate trials from different runtime builds');
        builds.set(r.kind,r.build);
        valid(!r.buildId||r.build===r.buildId,'Mismatched runtime build');
        seen.add(r.runId);
        candidate.trials.push({...r,decision:r.qualityPassed===true&&r.afterUs<r.beforeUs?'gain':'reject'});
    }
    return list.map(c=>{
        const trial=c.trials.filter(r=>r.kind==='measured').at(-1)??c.trials.at(-1);
        return {...c,source:trial?.kind??'modeled',rankUs:!trial?c.savedUs:trial.decision==='reject'?null:trial.beforeUs-trial.afterUs};
    }).sort((a,b)=>(b.rankUs??-Infinity)-(a.rankUs??-Infinity));
}
export function labReplay(record){
    if(record.http_6x1){
        const cells=Object.entries(record.http_6x1).flatMap(([key,v])=>v.cells.map(cell=>({key,...servingMetrics(cell)})));
        const wide=[];
        function find(obj){
            if(obj?.off_tps&&obj.on_tps&&obj.off_p95_ms!=null)wide.push({slots:obj.n_slots,throughput:[obj.off_tps,obj.on_tps],p95:[obj.off_p95_ms,obj.on_p95_ms]});
            else if(obj&&typeof obj==='object')Object.values(obj).forEach(find);
        }
        find(record.card0);
        return {cells,wide};
    }
    if(record.live_6x_ep6_gate){
        const {bal_abba_summary:b,p4096_block_profile:p,coherence_regression:q}=record.live_6x_ep6_gate;
        return {profiledSavedMs:(p.off_shexp_s-p.on_shexp_s)*1000,wallSavedMs:b.P4096.off_ms-b.P4096.on_ms,
            decision:q?'reject':'review',retest:'Verify combined output parity before timing.'};
    }
    const row=record.rows?.find(r=>r.id==='nd-arcane-1.6-qwen4-xebit4-1x')??record;
    valid(row.modeSweep,'Unsupported lab record');
    return row.modeSweep.map(mode=>({mode:mode.mode,kv:mode.kvCacheDtype,samples:mode.samples.map(replayDecode)}));
}

// Produce portable, phase-isolated inputs for an external launcher. No jobs run here.
export function prepareRuns(report,build,deviceId){
    valid(report.status==='conditional'&&typeof build==='string'&&build.trim()&&typeof deviceId==='string'&&deviceId.trim(),
        'Pin the runtime build and physical device ID');
    const {workload:w,device,target,draft}=report.input;
    const tokenIds=w.tokenIds??Array.from({length:w.promptTokens},(_,i)=>256+(i*7919+17)%30000);
    const phases=report.decode?['prefill','decode']:['prefill'];
    return {schema:'mlbottleneck.run-set.v1',id:report.id,build,deviceId,workload:w,tokenIds,
        prediction:{prefill:report.prefill,decode:report.decode,total:report.total,profiler:report.profilerVersion},
        promptType:w.tokenIds?'provided':'synthetic diagnostic',target:target.revision,draft:draft?.revision??null,
        warmup:1,repetitions:4,order:['baseline','candidate','candidate','baseline'],reusePrompt:false,
        verify:'Compare every emitted token with the unchanged target. Exclude failed or truncated runs.',
        arms:phases.flatMap(phase=>['unprofiled','trace','counters'].map(timing=>({
            runId:[report.id,build,deviceId,phase,timing].join('/'),id:report.id,build,buildId:build,deviceId,phase,timing,
            expected:comparisonFields(report,phase),
            operations:[...new Set(Object.values(report.examples).filter(e=>e.step.phase===phase).flatMap(e=>e.graph.nodes.map(n=>n.id)))],
            tokens:report[phase].tokens,includeLaunches:true,
            windowDefinition:phase==='decode'?'first output through last output':'first input through first output',
            request:{model:target.model,hardware:{template:device.template,count:w.devices},
                promptTokens:w.promptTokens,outputTokens:w.outputTokens,batchSize:w.batch,
                ...(w.weights==='native'?{}:{quantization:w.weights==='FP16'?'float16':w.weights}),
                ...(w.dispatch.dflash2?{speculation:{method:'dflash2',tokens:w.draftTokens}}:{})}
        })))};
}

export function trafficBreakdown({weights,reads=0,writes=0,timeUs,dramBytes=null,packedBytes=null}){
    valid([weights,reads,writes].every(n=>Number.isFinite(n)&&n>=0)&&Number.isFinite(timeUs)&&timeUs>0,'Invalid traffic sample');
    const bytes=weights+reads+writes;
    for(const n of [packedBytes,dramBytes])valid(n==null||Number.isSafeInteger(n)&&n>=0,'Invalid traffic bytes');
    return {packedBytes,bytes,readBytes:weights+reads,writeBytes:writes,effectiveGBps:bytes/timeUs/1000,dramBytes};
}
