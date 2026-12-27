// Public ESM SDK. All computation is local once checkpoint metadata has been collected.
import {checkpoints,digest,verifyMetadata,resolveLookup} from './checkpoint.mjs';
import {inventory,valid,steps,dimensions} from './model-work.mjs';
import {hardware,normalize,allocations,buildStep,schedule,verifySchedule,wideVerifyEligible} from './schedule.mjs';
export {checkpoints,readCheckpoint,verifyMetadata,resolveLookup} from './checkpoint.mjs';
export {readGGUF} from './gguf.mjs';
export {b70LabEvidence,b70LabProfile} from './b70-lab.mjs';
export {labReplay,compareRun,rankExperiments,servingMetrics,replayDecode,prepareRuns,trafficBreakdown} from './profile-evidence.mjs';
export {hardware,verifySchedule,schedule,wideVerifyEligible} from './schedule.mjs';

const policies=[
    {id:'materialized',reuse:false,fused:false,overlap:false},
    {id:'group reads',reuse:true,fused:false,overlap:false},
    {id:'fuse intermediates',reuse:false,fused:true,overlap:false},
    {id:'combine',reuse:true,fused:true,overlap:true}
];
function searchSpace(w,h,a){
    const options=[...policies];
    const combined=policies.at(-1);
    if(a.layers.some(l=>l.kind==='dense'||l.kind==='sparse'))options.push({...combined,tile:256,id:'tile 256'});
    if(h.launchUs>0&&h.persistent)options.push({...combined,persistent:true,id:'persistent stages'});
    if(a.experts)options.push({...combined,recompute:true,id:'recompute transforms'});
    if(w.draftTokens&&w.slots>1)options.push({...combined,split:true,id:'separate output head reads'});
    return options;
}
const pair={qwen4_35b_a3b:'dflash2',inkling2_mini:'inkling_draft',muse_glimmer_30b:'muse_assistant'};
function interval(lower,upper,tokens){
    if(!tokens)return null;
    valid(lower>0&&upper>=lower&&Number.isFinite(upper),'Inconsistent schedule bounds');
    return {lowerUs:lower,upperUs:upper,width:(upper-lower)/lower,tokens,
        scheduledTokS:tokens*1e6/upper,ceilingTokS:tokens*1e6/lower};
}
function simulate(target,draft,w,h,tableBytes,policy,details=false,callback,cutoff=Infinity){
    const memory=allocations(target,draft,w,h,tableBytes);
    const phases={prefill:{lower:0,upper:0},decode:{lower:0,upper:0}};
    const examples={},sequence=[],groups=new Map();
    let elapsed=0,launches=0,traffic=0,criticalUs=0,minimumReads=0,storageBytes=0;
    const affected=new Set();
    for(const step of steps(w)){
        const graph=buildStep(target,draft,w,h,step,policy);
        const result=schedule(graph);
        const phase=phases[step.phase];
        phase.lower+=result.lower;phase.upper+=result.upper;
        // All remaining steps have nonnegative duration. This can eliminate
        // a losing implementation without projecting any unseen work.
        if(phases.prefill.lower+phases.decode.lower>cutoff){
            return {excluded:'minimum exceeds incumbent',lowerUs:phases.prefill.lower+phases.decode.lower,position:step.pos};
        }
        const byId=new Map(graph.nodes.map(node=>[node.id,node]));
        const key=step.phase+'/'+step.width+'/'+(step.last?'last':'body');
        let peak=0;
        for(const event of result.timeline){
            const node=byId.get(event.id);
            traffic+=node.reads+node.writes;
            minimumReads+=node.minimumReadBytes;storageBytes+=node.storageReadBytes;
            if((policy.reuse&&['experts','dense attention','sparse attention','lookup rows','select and dispatch'].includes(node.group))||
                (policy.fused&&(node.tensorGroup||node.group==='residual and gating'))||
                policy.persistent||policy.split&&node.group==='head')affected.add(node.id);
            const r=memory.ranks[node.rank];
            if(node.scratchBytes>r.scratch){
                r.scratch=node.scratchBytes;r.peakOperation=node.id;r.peakWorkspace=node.workspace;
                r.peakAt={phase:step.phase,position:step.pos,startUs:elapsed+event.startUs};
            }
            peak=Math.max(peak,node.scratchBytes);
            if(!details)continue;
            const group=node.group;
            if(!groups.has(group))groups.set(group,{group,us:0,instances:0,flops:0,vectorOps:0,readBytes:0,writeBytes:0,linkBytes:0,slowestUs:0});
            const row=groups.get(group),time=event.endUs-event.startUs;
            row.instances++;row.us+=time;row.flops+=node.flops;row.vectorOps+=node.vectorOps;
            row.readBytes+=node.reads;row.writeBytes+=node.writes;row.linkBytes+=node.transferBytes;
            if(time>row.slowestUs){
                row.slowestUs=time;row.operation=node.id;row.rank=node.rank;
                row.resource=Object.keys(node.demands).sort((a,b)=>node.demands[b]/graph.resources.find(x=>x.id===b).unitsPerUs-
                    node.demands[a]/graph.resources.find(x=>x.id===a).unitsPerUs)[0]??'latency';
            }
        }
        criticalUs+=result.lower;
        if(details){
            // One permanently reserved scratch arena per device, reused between stages.
            // Within a stage, buffers live from start until end of that stage.
            const allocationSet=memory.ranks.map(r=>({...r,peak:r.weights+r.kv+r.state+r.lookup+r.draft+r.scratch}));
            verifySchedule(graph,result.timeline,{ranks:allocationSet},h);
            const issuedRows=step.width*w.slots;
            sequence.push({...step,key,startUs:elapsed,durationUs:result.upper,peakScratchBytes:peak,issuedRows,
                wideXeBitEligible:step.phase==='decode'&&step.width>1&&wideVerifyEligible(w,issuedRows)});
            if(!examples[key])examples[key]={step,graph,...result};
            if(callback)callback({step,graph,...result});
        }
        elapsed+=result.upper;launches+=graph.nodes.length;
    }
    if(w.strategy!=='pipeline')for(const r of memory.ranks.slice(1)){
        r.scratch=memory.ranks[0].scratch;r.peakOperation=memory.ranks[0].peakOperation;
        r.peakWorkspace=memory.ranks[0].peakWorkspace;r.peakAt=memory.ranks[0].peakAt;
    }
    for(const r of memory.ranks)r.peak=r.weights+r.kv+r.state+r.lookup+r.draft+r.scratch;
    memory.hostPeak=Object.values(memory.host).reduce((a,b)=>a+b,0);
    memory.peak=Math.max(...memory.ranks.map(r=>r.peak));
    memory.loadPeakHost=memory.hostPeak+memory.loadStagingBytes;
    memory.hostPeakOperation=memory.loadStagingBytes?'stage largest tensor':'reserve host buffers';
    memory.traffic={minimumReads,modeledReadsAndWrites:traffic,storageBytes,measuredDRAM:null,
        scope:'Per-rank stages. Compulsory reads assume at most one cache capacity survives each boundary. Scratch and writes excluded from the floor.'};
    const fits=memory.peak<=h.vram&&(h.hostBytes==null||memory.loadPeakHost<=h.hostBytes)&&
        (h.scratchLimit==null||memory.ranks.every(r=>r.scratch<=h.scratchLimit));
    memory.placementPolicy=memory.arcane?
        'Reserve full slot KV and state slabs. Use the larger of named Arcane workspaces and modeled stage scratch. Optional kernel buffers excluded.':
        'Reserve all weights, state, KV and peak scratch. Reuse scratch only across serialized operations.';
    return {policy,phases,elapsed,launches,traffic,criticalUs,affected:[...affected],memory,fits,sequence,examples,
        groups:[...groups.values()].sort((a,b)=>b.us-a.us)};
}
function compareCandidates(cases,best,id){
    const base=cases[0];
    return cases.filter(x=>x!==base).map(x=>({
        id:id+'/'+x.policy.id,policy:x.policy,eligible:x.fits,
        savedUs:base.fits&&x.fits?base.elapsed-x.elapsed:null,
        speedup:base.fits&&x.fits?base.elapsed/x.elapsed:null,
        modeledGainRange:base.fits&&x.fits?[(base.phases.prefill.lower+base.phases.decode.lower)/x.elapsed,
            base.elapsed/(x.phases.prefill.lower+x.phases.decode.lower)]:null,
        peakDeltaBytes:x.memory.peak-base.memory.peak,stageCount:x.launches,
        reason:!x.fits?'memory capacity':x.policy.id===best.policy.id?'fastest candidate':'no faster than selected schedule',
        affects:x.affected,trafficBytes:x.traffic,minimumUs:x.criticalUs,baseline:base.policy.id,
        requires:[...(x.policy.fused?['Keep intermediates local']:[]),...(x.policy.reuse?['Group identical reads within a stage']:[]),
            ...(x.policy.persistent?['Persistent dispatch support']:[]),...(x.policy.overlap?['Independent shared and routed expert branches']:[])],
        quality:'Keep placement, arithmetic, routes, acceptance and output tokens fixed.',
        test:'Alternate unchanged and candidate runs. Reject output drift or an end-to-end gain within run variation.'
    })).sort((a,b)=>(b.savedUs??-Infinity)-(a.savedUs??-Infinity));
}
function describe(m,model){
    return {model:m.model,revision:m.revision,hash:m.hash,storedBytes:m.payloadBytes,
        residentBytes:model.resident,parameters:model.parameters,activeParameterUses:model.activeParameters,unresolved:model.unresolved,
        entries:model.entries,groups:Object.fromEntries(model.groups),layers:model.a.layers};
}
// A catalog entry selects a whole workload. Never substitute another board or infer
// a multi-rank profile by multiplying the single-card measurements.
export async function profileFromCatalog(engine,index,id,read,options){
    valid(index.schema==='mlbottleneck.ideal-catalog.v1','Unsupported profile catalog');
    const matches=index.profiles.filter(p=>p.profileId===id);
    valid(matches.length===1&&/^[a-f0-9]{64}$/.test(id),'Expected one pinned profile');
    const p=matches[0],board=index.boards[p.board];
    const json=path=>{
        valid(/^[a-z0-9_-]+(?:\/[a-z0-9_-]+)*\.json$/i.test(path),'Invalid profile path');
        return read(path);
    };
    const topology=await json('topology/'+p.topology+'.json');
    const {device}=await json(board.device);
    const m=await json(topology.measurement);
    valid(p.strategy==='single'&&p.strategy===topology.strategy&&p.strategy===p.workload.strategy&&
        p.gpuCount===1&&topology.devices===1&&p.workload.devices===1&&topology.ranks.length===1&&
        topology.ranks[0].rank===0&&topology.ranks[0].board===p.board&&topology.ranks[0].pci===m.pci&&
        topology.upstream.generation===m.hostPcie.generation&&topology.upstream.lanes===m.hostPcie.lanes,
        'No matching single-GPU topology');
    valid(board.template===device.template&&board.probeSource===m.sha256&&device.lab.sourceSha256===m.sha256&&
        device.lab.pci===m.pci&&board.subsystemVendor===m.subsystemVendor&&board.subsystemDevice===m.subsystemDevice&&
        board.powerCapW===m.powerCapW&&board.maxClockMHz===m.maxClockMHz,'Hardware calibration mismatch');
    const target=await json(p.target),draft=p.draft?await json(p.draft):undefined;
    const result=await profileOffline(engine,{target,draft,device,workload:p.workload},options);
    valid(result.id===id&&result.status==='conditional','Profile has changed. Check its inputs and profiler version.');
    return result;
}

export async function profileOffline(engine,request,{onStep}={}){
    const {target,draft,workload={},device={}}=request;
    await verifyMetadata(target);
    if(draft)await verifyMetadata(draft);
    const muse=target.format==='gguf'&&target.model==='muse15_30b';
    valid(muse||Object.hasOwn(checkpoints,target.model)&&!Object.values(pair).includes(target.model)&&target.format!=='gguf',
        'Supply a supported Safetensors target or pinned Muse 1.5 GGUF. Other GGUF files provide inventory only.');
    valid(!draft||(muse?draft.format==='gguf'&&draft.model==='muse15_dflash':draft.model===pair[target.model]&&draft.format!=='gguf'),
        'Draft and target are incompatible');
    const a=dimensions(target);
    const h=hardware(engine,device.template,device);
    const w=normalize(workload,a,h,!!draft);
    const model=inventory(target,w.weights,w),d=draft?inventory(draft,w.draftFormat):null;
    const lookup=a.q?await resolveLookup(target,request.bf16,w.lookup):null;
    const tableBytes=lookup?lookup.rows*lookup.stride:model.table;
    const input={target,...(draft?{draft}:{}),...(request.bf16?{bf16:request.bf16}:{}),device:h,workload:w};
    const profilerVersion='1.1.0';
    const id=await digest({schema:1,profilerVersion,target:target.hash,draft:draft?.hash,lookup:lookup?.hash,device:h,workload:w});
    const warnings=['Conditional stage estimates. Physical optimum and measured speed are unknown.',
        'Stages reserve their resources exclusively. The profile specifies the assumed rates and delay per stage.',
        'Host bandwidth defaults to the link ceiling. Host processing and allocator overhead are unknown.'];
    if(a.q&&w.runtime==='arcane'&&w.devices===1){
        warnings.push('Pinned Arcane layout with Q8 LM head and full slot allocation. Driver and optional kernel buffers are excluded.');
        if(w.draftTokens)warnings.push('Fixed chain without lookup or adaptive tree drafting. The selected draft head stays fixed. Host selector compute time is unknown.');
    }else if(muse){
        warnings.push('Muse Lossless FP16 KV. Full context and sliding rings are reserved. Logical scratch excludes driver allocations, repack buffers and optional kernels.',
            'Packed bytes come from GGUF headers. One vector operation per unpacked value is a proxy. Matrix throughput and fusion are assumptions.');
        if(w.draftTokens)warnings.push('Fixed DFlash chain with full target head. Tree search and adaptive depth are disabled in this scenario.');
    }else warnings.push('KV and state are reserved to the final depth.');
    if(h.lab?.schema)warnings.push('Lab probes come from different workloads. Empty events are a proxy for stage latency. Cache hits and sustained compute remain assumptions.');
    if(w.devices>1)warnings.push('Parallel estimates use the busiest expert rank, symmetric tensor shards, serialized collectives and no pipeline interleaving.');
    if(w.wide)warnings.push('Arcane wide slots use dense attention. Compare with matching slot settings.');
    if(w.draftTokens)warnings.push('Draft yield is a scenario. Runtime packing and selector costs depend on the draft implementation.');
    if(w.lookup==='BF16'&&a.q)warnings.push('The BF16 table is a size scenario. Its identity and numerical parity have not been established.');
    if(w.weights==='Q4_0'||w.weights==='Q8_0')warnings.push('Uniform block packing is hypothetical. Validate quality before comparing outputs.');
    if(w.placement==='host'&&tableBytes&&h.hostBytes==null)warnings.push('Host memory fit is unverified.');
    const report={schema:'mlbottleneck.offline-profile.v1',id,profilerVersion,input,lookup,inventory:describe(target,model),
        boundaries:{prefill:'first fresh input through first emitted token',decode:'first emitted token through last emitted token',
            total:'first fresh input through last emitted token',excluded:['loading','tokenization']},
        draftInventory:d?describe(draft,d):null,tableBytes,warnings,physicalCeiling:null,expected:null,measured:null};
    if(model.unresolved.length||d?.unresolved.length)return {...report,status:'partial',reason:'Unclassified tensors'};
    if(![h.bandwidth,h.matrix,h.vector,h.vram].every(x=>x>0))return {...report,status:'partial',reason:'Unknown hardware capacity'};
    for(const key of Object.keys(w.lookups??{}))valid(model.groups.has(key+'/lookup mixing'),'Unexpected lookup layer '+key);
    let cases;
    try{cases=searchSpace(w,h,a).map(p=>simulate(model,d,w,h,tableBytes,p));}
    catch(e){if(!e.message.startsWith('Missing hardware capacity'))throw e;return {...report,status:'partial',reason:e.message};}
    const feasible=cases.filter(x=>x.fits).sort((x,y)=>x.elapsed-y.elapsed);
    if(!feasible.length)return {...report,status:'infeasible',reason:'Insufficient memory',memory:cases.sort((x,y)=>x.memory.peak-y.memory.peak)[0].memory};
    // Preserve per-policy schedules for the opportunity comparisons. Only materialize
    // a winning graph if the accumulated lower bound still permits an improvement.
    let winner=null;
    for(const c of cases){
        if(!c.fits)c.excluded='capacity';
        else if(winner&&c.criticalUs>winner.elapsed)c.excluded='minimum time exceeds incumbent';
        else if(!winner||c.elapsed<winner.elapsed)winner=c;
    }
    const best=simulate(model,d,w,h,tableBytes,winner.policy,true,onStep);
    const prefill=interval(Math.min(...feasible.map(x=>x.phases.prefill.lower)),best.phases.prefill.upper,(w.promptTokens-w.cacheTokens)*w.batch);
    const decode=interval(Math.min(...feasible.map(x=>x.phases.decode.lower)),best.phases.decode.upper,(w.outputTokens-1)*w.batch);
    const total=interval(Math.min(...feasible.map(x=>x.phases.prefill.lower+x.phases.decode.lower)),best.phases.prefill.upper+best.phases.decode.upper,w.outputTokens*w.batch);
    const opportunities=compareCandidates(cases,best,id);
    for(const [key,example] of Object.entries(best.examples)){
        example.graph.id=await digest({id,key,graph:example.graph});
    }
    const measurements=best.groups.slice(0,5).map(g=>({group:g.group,stageUs:g.us,resource:g.resource,
        operation:g.operation,workload:id,maximumSavingUs:g.us,modeledUsPerCall:g.us/g.instances,
        measure:'Isolate this shape and compare device time and memory counters with the unprofiled request.'}));
    const busy=best.groups.reduce((s,g)=>s+g.us,0);
    for(const phase of [prefill,decode,total]){
        if(phase?.width>0.05)phase.followUp={limitingStage:measurements[0].group,
            action:'Check the critical path and simultaneous resource use at the observed stage times.'};
    }
    return {...report,status:'conditional',scope:'Finite policy set, fixed logical stages, assumed capacities and routes',
        coverage:{unit:'logical stages',hardwareCounters:false,runtimeDispatch:false,outputParity:false,
            unknown:['individual fused instructions','allocator overhead','cache misses','runtime quality','measured kernel times']},
        policy:best.policy,searchBudget:cases.length,opportunities,memory:best.memory,
        accounting:{stageUs:busy,overlapUs:Math.max(0,busy-best.elapsed),elapsedUs:best.elapsed,
            idleUs:Math.max(0,best.elapsed-busy),unexplainedRuntimeUs:null},
        candidates:cases.map(c=>({id:c.policy.id,feasible:c.fits,phases:c.phases,peak:c.memory.peak,
            exclusion:c.excluded??(c===winner?null:'no faster than selected schedule'),trafficBytes:c.traffic,stages:c.launches})),
        prefill,decode,total,ttftMs:prefill.upperUs/1000,perUserTokS:decode?decode.scheduledTokS/w.batch:null,
        decodeMsPerToken:decode?1000*w.batch/decode.scheduledTokS:null,endToEndMs:total.upperUs/1000,
        operations:best.groups,sequence:best.sequence,examples:best.examples,measurements,
        next:opportunities.find(x=>x.savedUs>0)?.id??'Measure '+best.groups[0]?.group+' at the modeled batch shape'};
}

// Schedule requests together with explicit padding, or run the same arrivals one at a time.
// A wave can start only after each member has arrived. Completed slots leave before the next step.
export async function compareBatches(engine,input,requests){
    await verifyMetadata(input.target);
    if(input.draft)await verifyMetadata(input.draft);
    valid(!input.draft||input.draft.model===pair[input.target.model],'Draft and target are incompatible');
    valid(Array.isArray(requests)&&requests.length>0&&requests.length<=64,'Supply 1..64 arrivals');
    const h=hardware(engine,input.device?.template,input.device);
    const architecture=dimensions(input.target);
    const slots=requests.map(({arrivalUs=0,...request},id)=>{
        valid(Number.isFinite(arrivalUs)&&arrivalUs>=0,'Invalid arrival');
        const w=normalize({...input.workload,...request,batch:1},architecture,h,!!input.draft);
        valid(w.devices===1&&!w.routes&&!w.selections&&!w.lookups,'Arrival simulation requires one card and scenario routing');
        return {id,arrivalUs,w,steps:steps(w)};
    }).sort((a,b)=>a.arrivalUs-b.arrivalUs);
    const anchor=slots[0].w;
    const m=inventory(input.target,anchor.weights,anchor),d=input.draft?inventory(input.draft,anchor.draftFormat):null;
    for(const s of slots){
        for(const key of ['runtime','quality','kv','weights','draftFormat','routing','activeExperts','placement','lookup','expertOffload','hostKV','draftTokens'])
            valid(s.w[key]===anchor[key],'Mixed placement or precision');
    }
    const table=m.a.q?input.target.table.rows*(anchor.lookup==='INT8'?130:256):m.table;
    if(m.a.q)await resolveLookup(input.target,input.bf16,anchor.lookup);
    valid(!m.unresolved.length&&!d?.unresolved.length,'Unclassified tensors');
    function simulateWaves(waveSize){
        let now=0,totalTokens=0,peak=0;
        const users=[],events=[];
        for(let offset=0;offset<slots.length;offset+=waveSize){
            const wave=slots.slice(offset,offset+waveSize);
            now=Math.max(now,...wave.map(s=>s.arrivalUs));
            const work=normalize({...anchor,promptTokens:Math.max(...wave.map(s=>s.w.promptTokens)),
                outputTokens:Math.max(...wave.map(s=>s.w.outputTokens)),tokenIds:null,batch:wave.length},m.a,h,!!d);
            const allocation=allocations(m,d,work,h,table),r=allocation.ranks[0];
            const hostPeak=Object.values(allocation.host).reduce((sum,x)=>sum+x,0)+allocation.loadStagingBytes;
            if(h.hostBytes!=null&&hostPeak>h.hostBytes)return {status:'infeasible',hostPeak};
            const resident=r.weights+r.lookup+r.kv+r.draft+r.state;
            for(const s of wave)users[s.id]={id:s.id,queueUs:now-s.arrivalUs,emitted:0};
            for(const phase of ['prefill','decode']){
                const lists=wave.map(s=>s.steps.filter(x=>x.phase===phase));
                const rounds=Math.max(...lists.map(list=>list.length));
                for(let round=0;round<rounds;round++){
                    const members=lists.flatMap((list,i)=>list[round]?[{slot:wave[i],step:list[round]}]:[]);
                    const width=Math.max(...members.map(x=>x.step.width)),pos=Math.max(...members.map(x=>x.step.pos));
                    const step={phase,width,pos,last:members.some(x=>x.step.last),committed:Math.max(...members.map(x=>x.step.committed))};
                    const graph=buildStep(m,d,{...work,slots:members.length},h,step,policies.at(-1));
                    const timing=schedule(graph);
                    const actualRows=members.reduce((a,x)=>a+x.step.width,0);
                    const issuedRows=width*members.length;
                    const scratch=Math.max(r.scratch,...graph.nodes.map(n=>n.scratchBytes));
                    if(h.scratchLimit!=null&&scratch>h.scratchLimit)return {status:'infeasible',scratch};
                    peak=Math.max(peak,resident+scratch);
                    events.push({phase,startUs:now,durationUs:timing.upper,actualRows,issuedRows,padding:issuedRows-actualRows,
                        slots:members.map(x=>x.slot.id)});
                    now+=timing.upper;
                    for(const {slot,step:part} of members){
                        const user=users[slot.id];
                        if(phase==='prefill'&&!part.last)continue;
                        if(phase==='prefill')user.ttftUs=now-slot.arrivalUs;
                        const committed=phase==='prefill'?1:part.committed;
                        user.emitted+=committed;totalTokens+=committed;
                        user.latencyUs=now-slot.arrivalUs;
                    }
                }
            }
        }
        if(peak>h.vram)return {status:'infeasible',peak};
        return {status:'conditional',peak,users,events,totalTokens,elapsedUs:now-slots[0].arrivalUs,
            tokS:totalTokens*1e6/(now-slots[0].arrivalUs)};
    }
    return {scope:'Padded waves, maximum context in each step, first-come first-served',
        separate:simulateWaves(1),grouped:simulateWaves(slots.length)};
}

export async function sweepOffline(engine,input,variants){
    valid(Array.isArray(variants)&&variants.length>0&&variants.length<=128,'Supply 1..128 scenarios');
    const results=[],baseline=(await profileOffline(engine,input)).id;
    for(const {name,workload,device} of variants){
        const variant={...input,workload:{...input.workload,...workload,baseline},device:device??input.device};
        const r=await profileOffline(engine,variant);
        results.push({name,id:r.id,baseline,status:r.status,reason:r.reason,settings:r.input.workload,device:r.input.device.template,
            candidates:r.candidates,steps:r.sequence?.filter(s=>s.phase==='decode').length,
            peakBytes:r.memory?.peak,ttftMs:r.ttftMs,decode:r.decode,endToEndMs:r.endToEndMs});
    }
    return results;
}

// Re-solve each trial. A change can move the bottleneck or make a placement
// infeasible, so scaling previously reported stage times would be misleading.
export async function sensitivityOffline(engine,input,probes){
    const base=await profileOffline(engine,input);
    valid(base.status==='conditional','Sensitivity requires a feasible baseline');
    const h=base.input.device;
    const axes={
        bandwidth:['GB/s',h.bandwidth],matrix:['TFLOP/s',h.matrix],vector:['TOP/s',h.vector],
        launchUs:['us',h.launchUs],cache:['bytes',h.cache],vram:['bytes',h.vram],
        hostLinkUs:['us',h.hostLinkUs??h.linkUs],hostGBps:['GB/s',h.links.host??h.link],
        hostBandwidth:['GB/s',h.hostBandwidth??h.link],linkUs:['us',h.linkUs],link:['GB/s',h.link]
    };
    const changes=probes??[
        {field:'bandwidth',value:h.bandwidth*0.8},{field:'matrix',value:h.matrix*0.8},
        {field:'vector',value:h.vector*0.8},{field:'launchUs',value:h.launchUs+1},
        {field:'cache',value:h.cache?0:24*2**20},{field:'vram',value:Math.floor(h.vram*0.8)},
        ...(base.operations.some(g=>g.linkBytes)?[
            {field:'hostGBps',value:axes.hostGBps[1]*0.8},{field:'hostLinkUs',value:axes.hostLinkUs[1]+1},
            {field:'hostBandwidth',value:axes.hostBandwidth[1]*0.8},{field:'linkUs',value:h.linkUs+1}]:[])
    ];
    valid(Array.isArray(changes)&&changes.length>0&&changes.length<=64,'Supply 1..64 sensitivity probes');
    for(const {field,value} of changes){
        valid(Object.hasOwn(axes,field)&&Number.isFinite(value)&&value>=0&&
            (value>0||['launchUs','cache','hostLinkUs','linkUs'].includes(field)),'Invalid sensitivity probe '+field);
    }
    function summarize(r){
        return {id:r.id,status:r.status,reason:r.reason??null,peakBytes:r.memory?.peak??null,
            policy:r.policy?.id??null,largestStage:r.operations?.[0].group??null,
            prefillTokS:r.prefill?.scheduledTokS??null,ttftMs:r.ttftMs??null,decodeTokS:r.decode?.scheduledTokS??null,
            decodeMs:r.decode?r.decode.upperUs/1000:null,endToEndMs:r.endToEndMs??null};
    }
    const baseline=summarize(base),trials=[];
    for(const {field,value} of changes){
        const [unit,from]=axes[field];
        const device={...h,provenance:{...h.provenance,[field==='hostGBps'?'links.host':field]:'sensitivity assumption'}};
        if(field==='hostGBps')device.links={...h.links,host:value};
        else device[field]=value;
        if(field==='vram')device.conditions={...h.conditions,measuredUsableBytes:null};
        const r=await profileOffline(engine,{...base.input,device});
        const outcome=summarize(r);
        const delta=key=>outcome[key]==null?null:100*(outcome[key]/baseline[key]-1);
        trials.push({field,unit,from,value,...outcome,deltaPct:{endToEnd:delta('endToEndMs'),
            ttft:delta('ttftMs'),decode:delta('decodeMs')},
            policyChanged:r.status==='conditional'?baseline.policy!==outcome.policy:null});
    }
    const rank=t=>t.status==='infeasible'?Infinity:Math.abs(t.deltaPct.endToEnd??0);
    trials.sort((a,b)=>rank(b)-rank(a));
    return {schema:'mlbottleneck.sensitivity.v1',profilerVersion:base.profilerVersion,baseline,device:h,
        workload:base.input.workload,checkpoint:input.target.hash,draft:input.draft?.hash??null,
        scope:'One assumption at a time. Positive time changes are slower. Probe sizes are scenarios, not confidence intervals.',trials};
}

// Compare implementations under a single numerical contract. A sweep may
// change the problem itself, so never infer a common optimum from a sweep.
export async function optimizeOffline(engine,input,choices){
    valid(Array.isArray(choices)&&choices.length>0&&choices.length<=64,'Supply 1..64 implementation choices');
    const original=await profileOffline(engine,input);
    valid(['conditional','infeasible'].includes(original.status),'Search needs a fully specified model and device');
    const {target,draft,workload:fixed,device:h}=original.input;
    const model=inventory(target,fixed.weights,fixed),d=draft?inventory(draft,fixed.draftFormat):null;
    const candidates=[],allowed=['placement','expertOffload','hostKV','staged','strategy','chunk'];
    let incumbent=original.total?.upperUs??Infinity,winner=original;
    for(const change of choices){
        valid(change&&typeof change==='object'&&!Array.isArray(change)&&Object.keys(change).every(k=>allowed.includes(k)),
            'Use a workload sweep for changes to arithmetic, tokens, routing or quality');
        valid(!fixed.lookups||change.chunk==null||change.chunk===fixed.chunk,'Explicit lookup rows require the original chunks');
        const w=normalize({...fixed,...change,baseline:original.id},model.a,h,!!draft);
        valid(w.wide===fixed.wide&&w.slots===fixed.slots,'Do not change slot grouping or attention semantics');
        let improved=false;
        for(const policy of searchSpace(w,h,model.a)){
            const r=simulate(model,d,w,h,original.tableBytes,policy,false,null,incumbent);
            const candidate={change,policy:policy.id};
            if(r.excluded)candidates.push({...candidate,...r});
            else if(!r.fits)candidates.push({...candidate,excluded:'capacity',peak:r.memory.peak});
            else{
                candidates.push({...candidate,lowerUs:r.criticalUs,upperUs:r.elapsed,peak:r.memory.peak});
                if(r.elapsed<incumbent){incumbent=r.elapsed;improved=true;}
            }
        }
        if(improved)winner=await profileOffline(engine,{...original.input,workload:w});
    }
    const budget=candidates.length+searchSpace(fixed,h,model.a).length;
    if(!winner.total)return {status:'infeasible',candidates,baseline:original.id,budget};
    const lower=Math.min(original.total?.lowerUs??Infinity,...candidates.map(c=>c.lowerUs??Infinity));
    const total=interval(lower,winner.total.upperUs,winner.total.tokens);
    return {status:'conditional',scope:'Supplied implementations with fixed arithmetic and selection scenarios',
        baseline:original.id,budget,candidates,total,winner};
}
