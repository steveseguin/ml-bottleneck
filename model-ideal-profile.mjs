// Automatic model + hardware profiling; uses the same SDK physics and model
// catalog as the planner, without a GPU run or dependence on a runtime trace.
import {solveKernelGraph} from './kernel-critical-path.mjs';
const pos=n=>typeof n==='number'&&Number.isFinite(n)&&n>0;
const finite=n=>typeof n==='number'&&Number.isFinite(n);
const msFromRate=n=>pos(n)?1000/n:null;
const ceilRate=(rate,batch)=>pos(rate)?rate*batch:null;
const positiveInt=n=>Number.isSafeInteger(n)&&n>0;
function theoreticalPrecision(config,device,override) {
    const q=config.quantizationType;
    const precision=override||(['float32','bfloat16','int8','fp8'].includes(q)?q:'float16');
    const rates=device.computeTFlops||{};
    return {precision,tflops:rates[precision],evidence:'Selected hardware arithmetic peak at '+precision+'; packed weight precision is not automatically compute precision.'};
}
function knownDense(config) {
    // A known gated MLP, ordinary MHA/GQA, no sliding/linear/recurrent/sparse
    // attention, no routed experts, no looped layers, no lookup tables.
    const id=String(config.modelPreset||config.hfId||'').toLowerCase();
    return (/^llama3(?:_|\.|-)|^qwen3_(?![0-9]+b_a)/.test(id)||/^meta-llama\/llama-3[.-]/.test(id)||/^qwen\/qwen3-\d+b$/.test(id))
        && !config.isMoE&&!config.hasVision&&!config.sparseAttention&&!config.slidingWindow&&!config.uniqueLayers
        && !config.lookupParamsB&&['grouped_query','multi_head','mha','gqa'].includes(config.attentionMechanism)
        && ['numLayers','hiddenSize','numHeads','numKVHeads','headDim','intermediateSize','vocabSize'].every(k=>positiveInt(config[k]));
}
function denseGraph({config,device,metric,phase,precision,bandwidth,batch}) {
    const {hiddenSize:h,numHeads:heads,numKVHeads:kvHeads,headDim:d,intermediateSize:f,numLayers:L,vocabSize:vocab}=config;
    const q= heads*d, k=kvHeads*d, P=config.promptTokens, depth=metric.decodeContextTokens;
    const rows=phase==='decode'?batch:batch*P;
    const tokens=phase==='decode'?batch:rows;
    const matrices={qkv:h*(q+2*k),out:q*h,gateUp:2*h*f,down:h*f,head:h*vocab};
    const matrixElements=L*(matrices.qkv+matrices.out+matrices.gateUp+matrices.down)+matrices.head;
    const uniform=['float32','float16','bfloat16'].includes(config.quantizationType);
    const weightBytes=uniform?(config.quantizationType==='float32'?4:2):metric.activeWeightSizeGB*1e9/matrixElements;
    if(!pos(weightBytes)||!pos(precision.tflops)||!pos(bandwidth)||!pos(depth))return null;
    const resources=[
        {id:'hbm',unit:'bytes',unitsPerUs:bandwidth*1000,evidence:'Selected device memory capacity; ideal streaming bandwidth.'},
        {id:'matrix',unit:'FLOPs',unitsPerUs:precision.tflops*1e6,evidence:precision.evidence}
    ];
    const nodes=[],groups=new Map();
    function add(id,group,bytes,flops,shape){
        if(!finite(bytes)||bytes<0||!finite(flops)||flops<0)throw new Error('Invalid derived shape work.');
        const demands={hbm:bytes,matrix:flops};
        nodes.push({id,group,dependencies:nodes.length?[nodes[nodes.length-1].id]:[],demands});
        const g=groups.get(group)||{group,instances:0,bytes:0,flops:0,shape};
        g.instances++;g.bytes+=bytes;g.flops+=flops;groups.set(group,g);
    }
    // KV aggregate from the same model/quant/cache physics as the live planner.
    // For prefill, write the persistent KV for P tokens. The minimum HBM read
    // under perfect tiling/fusion isn't known, so don't invent it.
    const cacheBytesPerToken=metric.decodeKvCacheGB*1e9/(depth*L);
    if(!finite(cacheBytesPerToken)||cacheBytesPerToken<0)return null;
    const positions=phase==='decode'?batch*depth:batch*P*(P+1)/2;
    const attentionFlops=4*heads*d*positions;
    const attentionKvBytes=phase==='decode'?cacheBytesPerToken*(depth+1):cacheBytesPerToken*P;
    // Four matrix groups per layer, attention separate; ideal fusion within
    // QKV and gated FFN groups. Tensor weights streamed once per group.
    for(let l=0;l<L;l++){
        add('l'+l+':qkv','QKV projections',matrices.qkv*weightBytes,2*rows*matrices.qkv,[rows,h,q+2*k]);
        add('l'+l+':attention','Attention score/value + KV',attentionKvBytes,attentionFlops,[rows,heads,d,phase==='decode'?depth:P]);
        add('l'+l+':out','Attention output projection',matrices.out*weightBytes,2*rows*matrices.out,[rows,q,h]);
        add('l'+l+':gateup','SwiGLU gate/up projections',matrices.gateUp*weightBytes,2*rows*matrices.gateUp,[rows,h,2*f]);
        add('l'+l+':down','FFN down projection',matrices.down*weightBytes,2*rows*matrices.down,[rows,f,h]);
    }
    // One last-position logit projection per sequence, not all prompt logits.
    add('lm-head','LM head (last token)',matrices.head*weightBytes,2*batch*matrices.head,[batch,h,vocab]);
    const modelGraph={schema:'mlbottleneck.dependency-graph.v1',evidence:'Automatic logical shape graph for a supported plain dense GQA/MHA transformer; not a hardware trace.',resources,nodes};
    const fixed=solveKernelGraph(modelGraph,{tokens});
    const operationGroups=[...groups.values()].map(g=>({...g,memoryFloorUs:g.bytes/resources[0].unitsPerUs,computeFloorUs:g.flops/resources[1].unitsPerUs,
        // All shape instances in a group are equal; separate logical stage.
        fixedStageFloorUs:Math.max(g.bytes/resources[0].unitsPerUs,g.flops/resources[1].unitsPerUs)})).sort((a,b)=>b.fixedStageFloorUs-a.fixedStageFloorUs);
    return {scope:'dense gated full-attention target-only logical shape graph',phase,tokens,weightByteBasis:uniform?'uniform tensor dtype':'planner aggregate packed weight bytes apportioned by matrix elements',
        computePrecision:precision.precision,bandwidthGBps:bandwidth,operationGroups,graph:fixed,
        warnings:['Actual mixed quantization, tensor alignment, embedding/norms, nonlinearities, dequantization, activation traffic, attention vector work and launch costs are not fully represented. Logical shapes are not measured kernel shapes.',
            'Projection/attention/FFN stages are serialized in this fixed graph; more aggressive fusion or inter-layer streaming changes the assumptions. Treat the rate as conditional, not a verified physically attainable target.',
            phase==='prefill'?'Prefill assumes last-token logits only, causal attention, persistent KV writes and perfect tiling; extra KV/activation reads are not counted.':'Decode uses the planner midpoint context and one target token per sequence; no speculative work or acceptance is claimed.']};
}
export function profileIdealModel(request,engine,options={}) {
    if(!request?.model||!request?.hardware)throw new Error('Specify a model and selected hardware.');
    const plan=engine.predict({...request,includeRaw:true});
    const raw=plan.raw,config=raw.config,batch=plan.config.batchSize;
    if(!raw.metrics.every(x=>!x.isImageGen))throw new Error('This profile covers decoder language models; image diffusion uses a different execution graph.');
    const c=plan.ceiling;
    const logicalDecodeFlops=plan.synthetic.decodeGFlops*1e9*batch;
    const logicalPrefillFlops=plan.synthetic.prefillTFlops*1e12*batch;
    const perDevice=raw.metrics.map((m,i)=>{
        const device=raw.devices[i],memoryFloorMs=msFromRate(m.theoreticalMemoryMaxTokensPerSecond),computeFloorMs=pos(m.peakDecodeComputeSeconds)?m.peakDecodeComputeSeconds*1000:null;
        const combined=memoryFloorMs===null||computeFloorMs===null?null:Math.max(memoryFloorMs,computeFloorMs);
        const arithmetic=theoreticalPrecision(config,device);
        // Recover the same modeled per-device work partition used by the
        // planner's physical decode roofline, then apply it to logical prefill
        // FLOPs. A compute-only prefill bound is optimistic (no memory/link).
        const scale=pos(arithmetic.tflops)&&pos(logicalDecodeFlops)&&computeFloorMs!==null
            ?computeFloorMs/1000*arithmetic.tflops*1e12/logicalDecodeFlops:null;
        const prefillFlops=scale!==null&&pos(logicalPrefillFlops)?logicalPrefillFlops*scale:null;
        const prefillFloorMs=prefillFlops!==null&&pos(arithmetic.tflops)?prefillFlops/(arithmetic.tflops*1e9):null;
        return {device:device.name,activeWeightReadGB:m.activeWeightSizeGB,kvReadGB:m.decodeKvCacheGB,
            effectiveBandwidthGBps:m.effectiveBandwidthGBps,peakArithmeticTFlops:arithmetic.tflops??null,modeledComputeShare:scale,logicalPrefillFlops:prefillFlops,prefillComputeOnlyFloorMs:prefillFloorMs,
            targetPassMemoryFloorMs:memoryFloorMs,targetPassComputeFloorMs:computeFloorMs,targetPassPhysicalFloorMs:combined,
            binding:combined===null?'unknown':memoryFloorMs>=computeFloorMs?'memory':'compute',overflow:m.hasOverflow,weightByteBasis:m.byteProfileSource};
    });
    const expected=ceilRate(c?.expectedTokensPerSecond,batch),physical=ceilRate(c?.physicalTokensPerSecond,batch),tuned=ceilRate(c?.optimizedTokensPerSecond,batch);
    const spec=raw.metrics[0].speculation;
    // Existing planner's zero-overhead hardware ceiling assumes every proposed
    // token is accepted with one weight read. Make the fixed accepted yield
    // contrast explicit, then include the modeled DISTINCT routed expert and
    // draft bytes on a single shared device. This is a same-work scenario,
    // not an algorithm-independent bound or measured kernel speed.
    let speculativeBudget=null;
    if(spec?.effective&&pos(spec.draftTokens)&&pos(spec.tokensPerStep)){
        const window=1+spec.draftTokens,yieldTokens=spec.tokensPerStep;
        const sameYieldVerifyOnlyCeilingTokS=pos(physical)?physical*yieldTokens/window:null;
        let sameTrafficRouteAwareCeilingTokS=null,routeAwareMemoryFloorMs=null,verificationComputeFloorMs=null;
        const m=raw.metrics[0];
        if(raw.devices.length===1&&plan.fits&&pos(m.effectiveBandwidthGBps)&&pos(spec.peakWeightScale)&&finite(spec.draftTrafficGB)&&spec.draftTrafficGB>=0&&pos(m.peakDecodeComputeSeconds)&&pos(m.activeModelSizeGB)&&finite(m.activeWeightSizeGB)&&m.activeWeightSizeGB>=0){
            const targetTrafficGB=m.activeModelSizeGB+m.activeWeightSizeGB*(spec.peakWeightScale-1);
            routeAwareMemoryFloorMs=1000*(targetTrafficGB+spec.draftTrafficGB)/m.effectiveBandwidthGBps;
            verificationComputeFloorMs=1000*window*m.peakDecodeComputeSeconds;
            const stepMs=Math.max(routeAwareMemoryFloorMs,verificationComputeFloorMs);
            if(pos(stepMs))sameTrafficRouteAwareCeilingTokS=1000*yieldTokens*batch/stepMs;
        }
        speculativeBudget={draftWindow:window,modeledAcceptedTokensPerStep:yieldTokens,acceptance:spec.acceptance,declaredAcceptance:request.speculation?.acceptance??null,
            sameYieldVerifyOnlyCeilingTokS,sameTrafficRouteAwareCeilingTokS,routeAwareMemoryFloorMs,verificationComputeFloorMs,
            note:'Conditional modeled yield, not measured. Route-aware scenario streams the planner’s estimated distinct target experts and draft bytes at peak bandwidth, permits overlap, omits draft compute/dispatch and does not change the architecture-level physical ceiling.'};
    }
    const autoGraphSupported=knownDense(config)&&raw.devices.length===1&&plan.fits&&!raw.metrics[0].speculation?.effective;
    let detailed=null;
    if(autoGraphSupported){
        const device=raw.devices[0],precision=theoreticalPrecision(config,device,options.computePrecision);
        const bandwidth=options.capacityBasis==='sustained'?device.sustainedBandwidthGBps:device.localBandwidthGBps;
        detailed={decode:denseGraph({config,device,metric:raw.metrics[0],phase:'decode',precision,bandwidth,batch}),prefill:denseGraph({config,device,metric:raw.metrics[0],phase:'prefill',precision,bandwidth,batch})};
    }
    const floors=perDevice.map(d=>d.prefillComputeOnlyFloorMs);
    let prefillComputeFloorMs=null;
    if(floors.every(pos)){
        // Match the planner's ideal aggregation. Independent replicas add rates.
        if(plan.strategy.key==='data')prefillComputeFloorMs=1/floors.reduce((sum,ms)=>sum+1/ms,0);
        else if(plan.strategy.key==='pipeline'&&batch===1)prefillComputeFloorMs=floors.reduce((sum,ms)=>sum+ms,0);
        else prefillComputeFloorMs=Math.max(...floors);
    }
    const prefillComputeCeilingTokS=pos(prefillComputeFloorMs)?1000*config.promptTokens*batch/prefillComputeFloorMs:null;
    const warnings=['Architecture and device-only estimates; no measured kernel performance or actual model loading. Device compute/memory floors describe target passes, not speculative emitted-token rates. The new prefill compute-only ceiling uses the planner work partition and excludes memory and communication. The planner handles topology, cache and speculative assumptions separately.'];
    if(!detailed?.decode||!detailed?.prefill)warnings.push('Detailed automatic shape graph is not established for this model/topology/mode. Report the existing architecture/physics budget rather than inventing unverified per-layer dependencies.');
    if(raw.metrics.some(m=>m.hasOverflow))warnings.push('Model/runtime working set does not fit the selected devices; resident-only bounds are not applicable. Planner spill modeling remains an estimate.');
    if(plan.config.speculation?.method&&raw.metrics.some(m=>m.speculation?.effective))warnings.push('The planner physical ceiling assumes the full draft window is accepted; the tuned target uses supplied acceptance or best case. Neither is a verified emitted-token rate.');
    const requested=request.speculation;
    if(spec?.effective&&((requested?.tokens!=null&&requested.tokens!==spec.draftTokens)||
        (requested?.acceptance!=null&&requested.acceptance!==spec.acceptance))){
        warnings.push(`The planner adjusted the requested speculation settings to ${spec.draftTokens} draft tokens and ${spec.acceptance} first-token acceptance.`);
    }
    return {schema:'mlbottleneck.model-ideal-profile.v1',request:plan.config,strategy:plan.strategy.key,fits:plan.fits,modelEvidence:{status:config.specStatus??null,url:config.specSourceUrl??null,note:config.specNote??null},
        logicalTarget:plan.synthetic,deviceBudgets:perDevice,
        planner:{expectedAggregateDecodeTokS:expected,tuningAggregateDecodeTokS:tuned,physicalAggregateDecodeTokS:physical,
            expectedToTuningGapMsPerToken:pos(expected)&&pos(tuned)?Math.max(0,1000/expected-1000/tuned):null,
            expectedToPhysicalGapMsPerToken:pos(expected)&&pos(physical)?Math.max(0,1000/expected-1000/physical):null,
            expectedPrefillTokS:plan.prefill.tokensPerSecond,prefillComputeOnlyFloorMs:prefillComputeFloorMs,prefillComputeOnlyCeilingTokS:prefillComputeCeilingTokS,confidence:c?.confidence??null},
        speculativeBudget,detailedShapeGraph:detailed,warnings:[...warnings,...plan.warnings]};
}
