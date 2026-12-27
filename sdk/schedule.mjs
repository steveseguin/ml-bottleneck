import {solveKernelGraph} from '../kernel-critical-path.mjs';
import {integer,valid,attentionSpan,routes} from './model-work.mjs';
import {arcaneLayout,arcaneState,arcaneScratch,arcaneRevision} from './arcane-layout.mjs';
import {museDraftBuffers} from './muse-gguf.mjs';

export function hardware(engine,template='Intel Arc Pro B70',overrides={}){
    const d=engine.catalogs.DEVICE_TEMPLATES[template];
    valid(d,'Unknown hardware '+template);
    const b70=template==='Intel Arc Pro B70';
    const card={schema:'mlbottleneck.hardware.v1',template,source:d.sourceUrl??'engine device catalog',
        revision:engine.version,notes:d.specNote??'Catalog capacities',vram:d.memoryGB*1e9,
        bandwidth:d.localBandwidthGBps,vector:d.computeTFlops.float32,matrix:d.computeTFlops.float16,
        link:d.networkBandwidthGBps,hostBandwidth:null,hostBytes:null,launchUs:0,linkUs:0,hostLinkUs:null,cache:0,persistent:false,
        shapeRates:[],links:{},scratchLimit:null,registerLimit:null,localMemory:null,storageBandwidth:null,
        card:{backend:d.backend,powerWatts:d.powerWatts??null,pcieGeneration:d.pcieGeneration??null,lanes:d.pcieLanes??null,
            nominalClockMHz:b70?2800:null,accelerator:b70?'XMX':null,unsupported:b70?['native FP8 matrix']:[]},
        conditions:{driver:null,compiler:null,build:null,clockMHz:null,powerLimitWatts:null,measuredUsableBytes:null},
        lab:b70?{revision:'11caa64e509d2c7e5ef02a199d4d535da36f434b',file:'results/code-swarm-wave26y.md',
            stage:'XeBit4 whole MoE layer',card:4,rows:[512,1024,1839,2048],beforeUs:[925,1074,1303,1382],
            afterUs:[884,1026,1249,1323],registers:128,spill:0,gateUpEffectiveGBps:528.3,dramGBps:null,
            use:'Reference timings only. Different stage scope from the combined expert projections.'}:null,
        provenance:{vram:'catalog capacity',hostBytes:'unknown',hostBandwidth:'assumed link ceiling',
            bandwidth:'catalog peak GB/s',vector:'catalog FP32 TFLOP/s',matrix:'catalog FP16 TFLOP/s',
            link:'catalog interconnect GB/s',launchUs:'assumed',linkUs:'assumed',hostLinkUs:'inherits linkUs',cache:'assumed',
            localMemory:'unknown',registerLimit:'unknown',storageBandwidth:'unknown',scratchLimit:'unknown',
            ...(b70?{matrix:'derived Xe2 XMX FP16 peak, 183.5 TFLOP/s',
                evidence:'B70 Optimization Lab, Wave 26Y, XeBit4 gate/up 21.674 ms per step. Workload reference only.'}:{})},
        retest:{driver:['launchUs','shapeRates'],card:['bandwidth','matrix','vector','cache','vram','localMemory'],
            host:['hostBytes','hostBandwidth','storageBandwidth','links','linkUs','hostLinkUs'],compiler:['shapeRates','registerLimit']},
        assumptions:['Decimal GB/s and TFLOP/s','Perfect overlap of demands inside each node',
        'Catalog capacity before allocator and OS reservations','Link rate is a ceiling per direction',
        'Zero latency and no cross-operation cache reuse unless specified'],
        unmeasured:['register pressure','occupancy','cache misses','sustained bandwidth','launch latency','host RAM bandwidth'],
        ...overrides};
    valid(typeof card.persistent==='boolean','Invalid persistent kernel eligibility');
    for(const key of ['bandwidth','matrix','vector','link','hostBandwidth','hostBytes','vram','storageBandwidth']){
        if(card[key]!=null)valid(Number.isFinite(card[key])&&card[key]>0,'Invalid hardware '+key);
    }
    for(const key of ['launchUs','linkUs','cache','hostLinkUs']){
        if(key==='hostLinkUs'&&card[key]==null)continue;
        valid(Number.isFinite(card[key])&&card[key]>=0,'Invalid '+key);
    }
    for(const rate of card.shapeRates){
        valid(rate.source&&rate.tflops>0&&Number.isFinite(rate.tflops)&&rate.minRows>=1&&rate.maxRows>=rate.minRows,'Invalid shape measurement');
        valid(rate.unit==null||['matrix','vector'].includes(rate.unit),'Invalid instruction class');
        if(rate.occupancy!=null)valid(rate.occupancy>0&&rate.occupancy<=1,'Invalid occupancy');
        for(const k of ['registers','localBytes','tileRows'])if(rate[k]!=null)integer(rate[k],1,Number.MAX_SAFE_INTEGER,k);
    }
    for(const [key,value] of Object.entries(card.links))valid(Number.isFinite(value)&&value>0,'Invalid link '+key);
    for(const k of ['scratchLimit','registerLimit','localMemory'])if(card[k]!=null)integer(card[k],1,Number.MAX_SAFE_INTEGER,k);
    card.provenance={...card.provenance};
    for(const k of ['vram','matrix','vector','bandwidth','link','cache','hostBytes','hostBandwidth','storageBandwidth','linkUs','hostLinkUs','launchUs','localMemory','registerLimit','scratchLimit']){
        if(Object.hasOwn(overrides,k)&&!overrides.provenance?.[k])card.provenance[k]='user override';
    }
    if(card.conditions?.measuredUsableBytes!=null){
        integer(card.conditions.measuredUsableBytes,1,card.vram,'usable VRAM');
        card.vram=card.conditions.measuredUsableBytes;
        card.provenance.vram='measured usable bytes';
    }
    return card;
}
export function wideVerifyEligible(w,rows){
    return w.wide&&w.wideEnabled&&w.inOrder&&w.verifyScope&&w.draftTokens>0&&
        w.quality==='balanced'&&w.devices===1&&rows>=9&&rows<=64;
}
export function normalize(input,a,h,hasDraft){
    const arcane=a.q&&input.runtime==='arcane'&&(input.devices??1)===1;
    const defaults={promptTokens:4096,outputTokens:128,cacheTokens:0,batch:1,chunk:arcane&&input.context>16384?1024:2048,devices:1,
        strategy:'single',runtime:'ideal',quality:'reference',sampling:'greedy',kv:'FP16',routing:'half',
        draftTokens:hasDraft?7:0,accepted:hasDraft?[Math.min(3,input.draftTokens??7)]:[0],
        draftFormat:a.q&&hasDraft&&input.runtime==='arcane'?'Q4_0':'BF16',lookup:'INT8',placement:'host',
        draftHead:arcane&&hasDraft&&input.draftTokens!==0?'shortlist':'full',draftPrefillSkip:false,
        wideEnabled:true,inOrder:true,verifyScope:true,
        activeExperts:a.active,expertOffload:0,hostKV:false,staged:false,context:arcane?Math.min(8192,a.max):a.max,slotLimit:null,
        tableWarm:true,pageBytes:4096,
        weights:a.q?'XeBit4':a.config.model_type==='llama'?'FP16':'native',tokenIds:null};
    if(a.muse)Object.assign(defaults,{runtime:'arcane',chunk:256,context:8192,
        draftTokens:hasDraft?15:0,draftFormat:'Q4_K_M',draftPrefillSkip:hasDraft});
    const w={...defaults,...input};
    if(a.muse)valid(w.runtime==='arcane'&&w.quality==='reference'&&w.kv==='FP16'&&w.batch===1&&w.devices===1&&
        w.chunk<=256&&!w.hostKV&&!w.cacheTokens&&!w.slotLimit&&w.draftHead==='full'&&!!w.draftTokens===hasDraft,
        'Muse GGUF supports one Arcane Lossless slot, FP16 KV and prompt chunks up to 256');
    const keys=[...Object.keys(defaults),'routes','selections','lookups','proposed','baseline','scenario','slots','wide','dispatch','effectiveContext'];
    for(const k of Object.keys(input))valid(keys.includes(k),'Unknown workload field '+k);
    integer(w.context,1,a.max,'context');
    integer(w.promptTokens,1,w.context,'prompt length');
    integer(w.outputTokens,1,Math.min(8192,w.context-w.promptTokens),'output length');
    integer(w.cacheTokens,0,w.promptTokens-1,'initial KV depth');
    integer(w.batch,1,256,'batch');
    integer(w.chunk,1,8192,'prefill chunk');
    integer(w.pageBytes,1,2**24,'page size');
    integer(w.devices,1,64,'device count');
    integer(w.draftTokens,0,a.config.model_type==='muse_glimmer_text'?15:7,'draft length');
    valid(['same','half','disjoint'].includes(w.routing),'Unknown routing scenario');
    valid(['single','tensor','expert','pipeline','data'].includes(w.strategy),'Unknown placement');
    valid((w.devices===1)===(w.strategy==='single'),'Specify a parallel strategy for multiple GPUs');
    valid(w.strategy!=='data'||w.batch%w.devices===0,'Data parallelism requires equal batches');
    valid(w.strategy!=='expert'||a.experts>0,'No routed experts');
    valid(w.strategy!=='tensor'||a.heads%w.devices===0,'Uneven attention heads');
    valid(w.strategy!=='pipeline'||w.devices<=a.layers.length,'Empty pipeline stages');
    valid(['FP16','BF16'].includes(w.kv)&&w.sampling==='greedy','Only 16-bit KV and greedy sampling are modeled');
    valid(['ideal','arcane'].includes(w.runtime)&&['reference','balanced'].includes(w.quality),'Invalid runtime or quality');
    valid(['INT8','BF16'].includes(w.lookup)&&['host','gpu'].includes(w.placement),'Invalid lookup choice');
    valid(a.muse?w.draftFormat==='Q4_K_M':['BF16','Q4_0','Q8_0'].includes(w.draftFormat),'Invalid draft format');
    valid(a.q?w.weights==='XeBit4':a.config.model_type==='llama'?['native','FP16','Q4_0','Q8_0'].includes(w.weights):w.weights==='native','Unsupported runtime weight conversion');
    valid(typeof w.staged==='boolean'&&typeof w.hostKV==='boolean'&&typeof w.tableWarm==='boolean','Invalid host placement');
    for(const k of ['wideEnabled','inOrder','verifyScope'])valid(typeof w[k]==='boolean','Invalid dispatch guard '+k);
    valid(Number.isFinite(w.expertOffload)&&w.expertOffload>=0&&w.expertOffload<=1&&(!w.expertOffload||a.experts),'Invalid expert offload');
    integer(w.activeExperts,a.active?1:0,a.active,'active experts');
    valid(w.quality!=='reference'||w.activeExperts===a.active,'Pruning changes the numerical contract');
    valid(!w.draftTokens||hasDraft,'Missing draft metadata');
    valid(w.draftHead==='full'||w.draftHead==='shortlist'&&arcane&&w.draftTokens>0,'Incompatible draft head');
    valid(typeof w.draftPrefillSkip==='boolean'&&(!w.draftPrefillSkip||(arcane||a.muse)&&w.draftTokens>0),'Invalid draft prefill skip');
    valid(Array.isArray(w.accepted)&&w.accepted.length>0,'Supply accepted draft prefixes');
    for(const n of w.accepted)integer(n,0,w.draftTokens,'accepted prefix');
    if(w.proposed!=null){
        valid(Array.isArray(w.proposed),'Supply a proposal count per step');
        for(const n of w.proposed)integer(n,0,w.draftTokens,'proposal count');
    }
    for(const key of ['routes','lookups','selections']){
        if(w[key]==null)continue;
        valid(w[key]&&typeof w[key]==='object','Invalid '+key);
        for(const layer of Object.keys(w[key])){
            const l=a.layers.find(l=>String(l.index)===layer);
            valid(l&&(key==='routes'?a.experts>0:key==='lookups'?a.q||a.deep:l.kind==='sparse'),'Unexpected layer in '+key);
        }
    }
    if(w.tokenIds){
        valid(w.tokenIds.length===w.promptTokens,'Token count mismatch');
        for(const id of w.tokenIds)integer(id,0,a.vocab-1,'token ID');
    }
    w.slots=w.batch/(w.strategy==='data'?w.devices:1);
    w.wide=a.q&&w.runtime==='arcane'&&w.slots>1;
    valid(!w.wide||!w.selections,'Wide attention cannot use sparse selections');
    if(w.wide)integer(w.slots,2,w.draftTokens?8:64,'Arcane slots');
    const limit=w.slotLimit??(w.wide?2048:w.context);
    w.effectiveContext=Math.min(w.context,integer(limit,1,a.max,'slot limit'));
    if(arcane&&!w.wide){
        const adjusted=Math.max(256,Math.min(w.context,w.chunk,2048));
        if(adjusted!==w.chunk)w.chunk=adjusted;
    }
    valid(w.promptTokens+w.outputTokens+(w.runtime==='arcane'?w.draftTokens:0)<=w.effectiveContext,'Input and output exceed effective slot capacity');
    const verifyRows=w.slots*(w.draftTokens+1);
    w.dispatch={mtp:!a.q&&w.draftTokens>0&&!!a.config.loop_config,dflash2:(a.q||a.muse)&&w.draftTokens>0,
        attention:w.wide?'dense wide':'configured',verifyRows,wideXeBitEligible:wideVerifyEligible(w,verifyRows),
        observed:null};
    return w;
}

function kvBytes(a,l,depth,wide){
    const c=a.config;
    if(l.kind==='recurrent')return c.linear_num_value_heads*c.linear_value_head_dim*c.linear_key_head_dim*4+
        (2*c.linear_num_key_heads*c.linear_key_head_dim+c.linear_num_value_heads*c.linear_value_head_dim)*(c.linear_conv_kernel_dim-1)*2;
    // Muse allocates two mirrored next-power-of-two rings for the 2048-token window.
    const rows=a.muse&&l.window?8192:l.window?Math.min(l.window,depth):depth;
    if(a.deep)return rows*a.hd*2+(l.ratio?Math.floor(depth/l.ratio)*(a.hd+c.index_head_dim)*2:0);
    return rows*a.kv*a.hd*4+(l.kind==='sparse'&&!wide?Math.floor(depth/4)*c.indexer_head_dim*2:0);
}
function placement(w,a,i){
    return w.strategy==='pipeline'?Math.floor(i*w.devices/a.layers.length):0;
}
// Pinned Arcane DFlash-2 loader, full target head and fast selection.
// The attention window covers 2048 positions. Each physical ring has 4096 slots.
function draftBuffers(draft,w){
    const slots=w.slots,act=slots*8,cand=slots*7,rows=Math.max(w.chunk,8);
    const cap=Math.ceil(draft.a.vocab/(w.strategy==='tensor'?w.devices:1));
    const logits=Math.max(7*cap,Math.min(8388608,cand*(cap+(slots>1&&cap===draft.a.vocab?16384:0))));
    const codebooks=draft.groups.get('root/selector').codebooks;
    const candidateStride=Math.ceil(cand*16*8/64)*64;
    return {ringBytes:slots*5*4096*2*256*2,
        featureBytes:rows*(10240+2048+512)*4,
        activationBytes:act*(5*2048+512+2*2048+512+12288+6144)*4,
        attentionBytes:2*64*32*130*4,frequencies:64*4,
        logitBytes:logits*4,candidateBytes:cand*32*16*8+candidateStride+63+cand*(256+16*16)*4,
        slotBytes:slots>1?(7*act+2*cand)*4:0,
        hostMirror:codebooks+cand*(16*12+16*16*4+256*4)+candidateStride+7*256*4};
}
export function allocations(model,draft,w,h,tableBytes){
    const {a,groups}=model,n=w.devices,tp=w.strategy==='tensor'?n:1,ep=w.strategy==='expert'?n:1;
    const layout=arcaneLayout(a,w)?arcaneState(a,w):null;
    const total=values=>Object.values(values).reduce((s,x)=>s+x,0);
    const maxDepth=w.promptTokens+w.outputTokens-1;
    const ranks=Array.from({length:n},(_,rank)=>({rank,weights:0,kv:0,state:0,draft:0,lookup:0,scratch:0}));
    const host={lookup:w.placement==='host'?tableBytes:0,kv:0,experts:0};
    const buffers=w.draftTokens&&draft?.a.config.dflash_config?(a.muse?museDraftBuffers():draftBuffers(draft,w)):null;
    if(buffers)host.draft=buffers.hostMirror;
    if(layout){
        layout.scratch=arcaneScratch(a,w,layout);
        layout.revision=arcaneRevision;
        const r=ranks[0];
        r.weights=layout.shortlistMap;
        r.state=total(layout.state);
        r.scratch=total(layout.scratch);
        r.peakWorkspace=layout.scratch;r.peakAt={phase:'allocation',position:0,startUs:0};
        r.peakOperation='reserve Arcane working buffers';
        if(w.hostKV)host.kv=total(layout.kv);else r.kv=total(layout.kv);
        host.pleBuffer=layout.chunk*a.config.ple_embed_dim*4;
        host.lookupMetadata=model.entries.filter(t=>t.role==='host metadata').reduce((s,t)=>s+t.runtimeBytes,0);
    }
    for(const [key,g] of groups){
        const layer=key.split('/')[0];
        const pass=layer==='root'?(g.role==='embedding'?0:a.layers.length-1):a.layers.findIndex(l=>l.index===Number(layer));
        const routed=g.role==='experts';
        const offload=routed?Math.floor(g.bytes*w.expertOffload):0;
        host.experts+=offload;
        for(const r of ranks){
            if(w.strategy==='pipeline'&&r.rank!==placement(w,a,pass))continue;
            const fraction=routed&&ep>1?Math.floor((a.experts+ep-1-r.rank)/ep)/a.experts:1/tp;
            r.weights+=Math.ceil((g.bytes-offload)*fraction);
        }
    }
    for(const r of ranks){
        for(const l of a.layers){
            if(layout)break;
            if(w.strategy==='pipeline'&&r.rank!==placement(w,a,l.pass))continue;
            const bytes=Math.ceil(kvBytes(a,l,a.muse?w.effectiveContext:maxDepth,w.wide)*w.slots/(l.kind==='recurrent'?tp:Math.min(tp,a.kv)));
            if(l.kind==='recurrent')r.state+=bytes;
            else if(w.hostKV)host.kv+=bytes;else r.kv+=bytes;
        }
        if(draft&&w.draftTokens)r.draft=draft.resident+(buffers?
            Object.values(buffers).reduce((s,x)=>s+x,0)-buffers.hostMirror:
            w.slots*draft.a.layers.reduce((s,l)=>s+kvBytes(draft.a,l,maxDepth,false),0));
        if(w.placement==='gpu')r.lookup=tableBytes;
    }
    const reservedKV=layout?total(layout.kv):a.layers.reduce((s,l)=>s+(l.kind==='recurrent'?0:kvBytes(a,l,w.effectiveContext,w.wide)),0)*w.batch;
    const largestTensor=Math.max(...[model,draft].filter(Boolean).map(m=>m.entries.reduce((s,t)=>t.role==='table'?s:Math.max(t.runtimeBytes,s),0)));
    const workingSet=Math.min(tableBytes,maxDepth*w.batch*(a.deep?48:16)*w.pageBytes);
    return {ranks,host,arcane:layout,draftBuffers:buffers,reservedKV,lookupWorkingSetUpperBytes:workingSet,
        lookupPages:{reservedBytes:tableBytes,committedBytes:w.placement==='gpu'||w.tableWarm?tableBytes:null,
            workingSetUpperBytes:workingSet,pageBytes:w.pageBytes,assumption:w.tableWarm?'preloaded':'cold, no page reuse across stages'},
        loadStagingBytes:largestTensor,loadPolicy:'One runtime tensor staged in host RAM at a time'};
}
export function verifySchedule(graph,timeline,allocations,h){
    const nodes=new Map(graph.nodes.map(n=>[n.id,n]));
    const capacity=new Map(graph.resources.map(r=>[r.id,r.unitsPerUs]));
    const end=new Map(),free=new Map(),scratchFree=new Map();
    valid(capacity.size===graph.resources.length&&[...capacity.values()].every(x=>Number.isFinite(x)&&x>0),'Invalid capacities');
    if(graph.required)valid(nodes.size===graph.required.length&&graph.required.every(id=>nodes.has(id)),'Missing operation');
    valid(timeline.length===nodes.size&&nodes.size===graph.nodes.length,'Incomplete schedule');
    let elapsed=0;
    for(const {id,startUs,endUs} of timeline){
        const n=nodes.get(id);
        valid(n&&!end.has(id)&&startUs>=0&&Number.isFinite(endUs)&&endUs>=startUs,'Invalid schedule entry');
        valid(endUs-startUs+1e-7>=(n.serialUs??0),'Latency violation');
        if(n.shape)valid(n.shape.length===2&&n.shape.every(x=>Number.isSafeInteger(x)&&x>0),'Invalid shape '+id);
        if(n.inputShapes)valid(n.inputShapes.length===n.dependencies.length,'Missing operand '+id);
        if(n.inputs)valid(n.inputs.length===n.dependencies.length&&n.inputs.every(x=>n.dependencies.includes(x)),'Missing input '+id);
        for(const [i,dep] of n.dependencies.entries()){
            valid(end.has(dep)&&end.get(dep)<=startUs,'Unready input '+dep);
            const parent=nodes.get(dep);
            if(n.inputShapes)valid(parent.output===dep&&String(parent.shape)===String(n.inputShapes[i]),'Input shape mismatch '+id);
            if(parent.rank!==n.rank)valid(parent.to===n.rank&&parent.transferBytes>0,'Missing transfer '+id);
        }
        if(n.transferBytes||n.to!=null){
            const traffic=Object.entries(n.demands).filter(([k])=>k.startsWith('link/')).reduce((s,[,v])=>s+v,0);
            valid(traffic>0&&traffic===n.transferBytes,'Missing transfer '+id);
        }
        if(n.scratchBytes){
            if(n.workspace)valid(Object.values(n.workspace).every(x=>Number.isSafeInteger(x)&&x>=0)&&
                Object.values(n.workspace).reduce((s,x)=>s+x,0)===n.scratchBytes,'Workspace mismatch '+id);
            valid((scratchFree.get(n.rank)??0)<=startUs,'Live scratch overwritten '+id);
            scratchFree.set(n.rank,endUs);
        }
        for(const [key,work] of Object.entries(n.demands)){
            if(work===0)continue;
            valid(startUs>=(free.get(key)??0)&&work>0&&
                (endUs-startUs-(n.serialUs??0)+1e-7)*capacity.get(key)>=work,'Capacity violation '+key);
            free.set(key,endUs);
        }
        if(n.scratchBytes&&allocations){
            const rank=allocations.ranks[n.rank];
            valid(rank&&rank.scratch>=n.scratchBytes&&rank.peak<=h.vram&&
                (h.scratchLimit==null||rank.scratch<=h.scratchLimit),'Memory violation '+id);
            valid(rank.peak===rank.weights+rank.kv+rank.state+rank.lookup+rank.draft+rank.scratch,'Allocation mismatch');
        }
        end.set(id,endUs);elapsed=Math.max(elapsed,endUs);
    }
    return elapsed;
}
export function schedule(graph){
    const timeline=[];
    const result=solveKernelGraph(graph,{timeline,rankLimit:0});
    const upper=verifySchedule(graph,timeline);
    valid(Math.abs(upper-result.exclusiveModeledScheduleUs)<1e-6,'Schedule mismatch');
    return {timeline,lower:result.idealizedLowerTimeUs,upper:result.exclusiveModeledScheduleUs,
        criticalPath:result.criticalPath,resourceBounds:result.resourceBounds};
}

// Each node is a logical stage. Reuse, materialization and collective traffic are implementation choices.
export function buildStep(target,draft,w,h,step,policy){
    const layout=arcaneLayout(target.a,w)?arcaneState(target.a,w):null;
    const scalar=layout||target.a.muse?4:2;
    const nodes=[],resources=new Map(),shapes=new Map(),batch=w.slots,n=w.devices;
    const tp=w.strategy==='tensor'?n:1,ep=w.strategy==='expert'?n:1;
    const rows=batch*step.width,decode=step.phase==='decode',verify=decode&&step.width>1;
    const demandsFor=(id,amount,rate,unit,source=h.source)=>{
        valid(Number.isFinite(rate)&&rate>0,'Missing hardware capacity '+id);
        if(!resources.has(id))resources.set(id,{id,unit,unitsPerUs:rate,evidence:source});
        return {[id]:amount};
    };
    let rank=0,last=null,prefix='target',layer='root',count=rows;
    function add(group,work={}){
        const {bytes=0,writes=0,mac=0,vector=0,host=0,link=0,scratch=0,weights=0,output=target.a.h}=work;
        const id=prefix+'/'+layer+'/'+group;
        valid([bytes,writes,mac,vector,host,link,scratch,weights].every(x=>Number.isFinite(x)&&x>=0),'Unresolved stage cost '+id);
        const demands={},card='gpu'+rank+'/';
        let delay=policy.persistent&&last&&!link&&!host?0:h.launchUs;
        if(bytes+writes)Object.assign(demands,demandsFor(card+'memory',bytes+writes,h.bandwidth*1000,'bytes'));
        const instructions={};
        function issue(unit,amount,peak,label){
            if(!amount)return;
            const shape=h.shapeRates.find(r=>(r.unit??'matrix')===unit&&count>=r.minRows&&count<=r.maxRows&&(!r.group||r.group===group)&&
                (!r.columns||r.columns===output)&&
                (!r.dtype||r.dtype===(work.precision??'16-bit'))&&(!r.registers||h.registerLimit==null||h.registerLimit>=r.registers)&&
                (!r.localBytes||h.localMemory==null||h.localMemory>=r.localBytes));
            const issued=shape?.tileRows?amount*Math.ceil(count/shape.tileRows)*shape.tileRows/count:amount;
            Object.assign(demands,demandsFor(card+unit,issued,peak*1e6,label));
            if(shape){
                const rate=shape.tflops*(shape.occupancy??1);
                instructions[unit]={issued,rate,source:shape.source,registers:shape.registers??null,
                    localBytes:shape.localBytes??null,occupancy:shape.occupancy??null};
                Object.assign(demands,demandsFor(card+unit+'/shape/'+group+'/'+rate,issued,rate*1e6,label,shape.source));
            }
        }
        issue('matrix',mac*2,h.matrix,'FLOPs');
        issue('vector',vector,h.vector,'ops');
        if(work.storage)Object.assign(demands,demandsFor('host/storage',work.storage,h.storageBandwidth*1000,'bytes'));
        if(host||link){
            const key=work.edge??'host';
            const bandwidth=h.links[key]??h.link;
            Object.assign(demands,demandsFor('link/'+key,host+link,bandwidth*1000,'bytes'));
            if(h.links.uplink)Object.assign(demands,demandsFor('shared/uplink',host+link,h.links.uplink*1000,'bytes'));
            if(host||w.staged||work.hostTraffic){
                Object.assign(demands,demandsFor('host/memory',work.hostTraffic??(host||2*link), (h.hostBandwidth??h.link)*1000,'bytes'));
            }
            // The lab H2D value already includes the wait for submission.
            if(host&&key==='host'&&h.hostLinkUs!=null)delay=Math.max(delay,h.hostLinkUs);
            else delay+=h.linkUs;
        }
        const dependencies=work.dependencies??(last?[last]:[]);
        // Any one stage can begin with at most the entire cache already resident.
        // Count only required unique weight rows and the largest individual KV query.
        const required=(work.requiredWeights??weights)+(work.requiredKV??0);
        const minimumReadBytes=Math.max(0,required-h.cache);
        const inputShapes=dependencies.map(dep=>[...shapes.get(dep)]);
        const workspace={activations:Math.ceil(count*target.a.h*4),intermediates:Math.ceil(scratch),
            transfer:work.edge&&link?Math.ceil(link):0};
        const scratchBytes=workspace.activations+workspace.intermediates+workspace.transfer;
        const node={id,group,rank,dependencies,demands,serialUs:delay,shape:[count,output],precision:work.precision??'16-bit',
            inputs:[...dependencies],inputShapes,output:id,storageReadBytes:work.storage??0,instructions,dramCounterBytes:null,
            reads:bytes,writes,weightBytes:weights,minimumReadBytes,flops:2*mac,vectorOps:vector,transferBytes:host+link,
            workspace,scratchBytes,lifetime:'stage',...work.detail};
        if(!Object.values(demands).some(Boolean)&&!delay)node.zeroCost=true;
        shapes.set(id,node.shape);
        nodes.push(node);last=id;return id;
    }
    function transfer(to){
        if(rank===to)return;
        const bytes=count*target.a.h*2;
        add('stage transfer',{link:bytes*(w.staged?2:1),edge:rank+'-'+to,bytes,writes:bytes,detail:{to}});
        rank=to;
    }
    function run(model,isDraft){
        const {a,groups}=model,c=a.config;
        const width=step.width;
        const shard=isDraft?1:tp;
        const hidden=a.h;
        function op(g,stats){
            if(!g)return;
            const routed=!!stats,parts=shard;
            const busiest=stats?.perRank;
            const demand=key=>busiest?Math.max(...busiest.map(r=>r[key])):stats[key];
            const distinct=routed?demand(policy.reuse?'distinct':'executions'):1;
            const activations=routed?demand('executions')/count:1;
            const size=routed?a.experts:1;
            let weights=Math.ceil(g.bytes*distinct/size/parts);
            let mac=(g.mac+g.convolution)*count*activations/size/parts;
            let output=g.role==='embedding'?hidden:(Math.ceil(g.output*activations/size/parts)||hidden);
            if(g.role==='selector'&&c.dflash_config){
                // The two codebooks are row lookups. Only the hidden projection is dense.
                const k=c.dflash_config.selector_top_k,d=c.dflash_config.selector_rank;
                weights=g.bytes-g.codebooks+(layout?0:count*k*g.codebooks/a.vocab);
                output=d;
                mac=count*d*hidden;
            }
            if(g.role==='embedding'){weights=count*hidden*g.bytes/g.params;mac=0;}
            if(g.role==='head' && verify && policy.split)weights*=batch;
            const intermediate=count*output*scalar;
            const activation=count*hidden*scalar;
            const extra=policy.fused||g.role==='embedding'?0:intermediate;
            const host=routed?Math.ceil(weights*w.expertOffload):0;
            const transform=g.transform*activations/size*count*7/parts;
            const replays=policy.recompute&&routed?2:1;
            const unpack=a.muse?(g.role==='embedding'?count*hidden:g.packed??0):g.transform?g.mac*distinct/size/parts:0;
            const detail={tensorGroup:(layer==='root'?'root':a.layers[Number(layer)].index)+'/'+g.role,
                inventory:isDraft&&!['head','draft head'].includes(g.role)?'draft':'target'};
            if(g.role==='target features')detail.targetLayers=c.dflash_config?.target_layer_ids??c.target_layer_ids;
            if(stats)Object.assign(detail,stats);
            const requiredWeights=routed?Math.ceil(g.bytes*demand('distinct')/size/parts):
                g.role==='embedding'?weights/count:g.role==='selector'?g.bytes-g.codebooks:g.bytes/parts;
            const logits=g.role==='head'||g.role==='draft head';
            const readActivation=g.role==='embedding'?0:activation;
            const outputBytes=logits||g.role==='embedding'?intermediate:activation;
            const precision=a.muse?[...new Set(g.ids.map(id=>
                (isDraft&&g.role==='head'?target:model).entries[id].runtimeDtype))].join('+'):undefined;
            add(g.role,{precision,weights,requiredWeights,bytes:weights+readActivation+(logits?0:extra),writes:outputBytes+(logits?0:extra),host,mac,
                vector:count*(g.params-g.mac-g.convolution)*activations/size/parts+transform*replays+unpack,output,
                scratch:Math.ceil(intermediate/replays)+host,detail});
        }
        const root=r=>groups.get('root/'+r);
        if(isDraft){
            prefix='draft';layer='root';count=rows;
            if(!c.dflash_config)op(root('target features'));
            const embedBytes=a.muse?target.groups.get('root/embedding').bytes/target.a.vocab:hidden*2;
            add('shared embedding',{bytes:(policy.reuse?2*batch:rows)*embedBytes,writes:rows*hidden*scalar});
        }else{
            prefix='target';layer='root';count=rows;
            op(root('embedding'));
        }
        const spans=new Map();
        for(const l of a.layers){
            layer=String(l.pass);
            if(!isDraft)transfer(placement(w,a,l.pass));
            const get=role=>groups.get(l.index+'/'+role);
            if(get('lookup mixing')){
                const per=a.q?16:24;
                const stride=a.q?(w.lookup==='INT8'?130:256):264;
                const ids=w.lookups?.[l.index]?.[step.pos];
                if(ids){
                    valid(ids.length===count*per,'Wrong lookup count');
                    for(const [j,i] of ids.entries()){
                        const head=target.lookup?.heads[j%per];
                        integer(i,head?.offset??0,head?head.offset+head.size-1:target.lookupRows[l.index]-1,'lookup row');
                    }
                }
                const touched=ids&&policy.reuse?new Set(ids).size:count*per;
                const payload=touched*stride;
                const pages=ids?new Set(ids.flatMap(i=>[Math.floor(i*stride/w.pageBytes),Math.floor(((i+1)*stride-1)/w.pageBytes)])).size:touched;
                const expanded=count*per*(a.q?128:256)*scalar;
                const cpuExpand=layout&&w.placement==='host';
                add('lookup rows',{bytes:w.placement==='gpu'?payload:0,host:w.placement==='host'?(cpuExpand?expanded:payload):0,
                    hostTraffic:cpuExpand?payload+2*expanded:undefined,
                    storage:w.tableWarm||w.placement==='gpu'?0:Math.min(pages*w.pageBytes,target.table||160003584*stride),
                    writes:expanded,vector:cpuExpand?0:count*per*(a.q?128:256),scratch:cpuExpand?expanded:payload,
                    detail:{touched,sourceBytes:payload,hostExpandedBytes:cpuExpand?expanded:0}});
                op(get('lookup mixing'));
                if(layout)add('lookup history',{bytes:layout.pleBytes*batch,writes:layout.pleBytes*batch,precision:'FP32'});
            }
            op(get('attention input'));op(get('attention projections'));
            const rotaryDim=Math.floor(a.hd*(c.partial_rotary_factor??1));
            if(l.kind!=='recurrent'&&(!a.muse||l.window))add('rotary positions',{vector:count*(a.heads+a.kv)*rotaryDim*3/shard});
            if(l.kind==='recurrent'){
                const conv=get('causal convolution');
                const convIO=count*conv.params*scalar/c.linear_conv_kernel_dim/shard;
                add('causal convolution',{mac:count*conv.params/shard,weights:conv.bytes/shard,bytes:conv.bytes/shard+convIO,
                    writes:convIO,detail:{tensorGroup:l.index+'/causal convolution'}});
                const states=layout?(layout.matrixBytes+layout.convBytes)*batch:kvBytes(a,l,0,false)*batch/shard;
                const inner=c.linear_num_value_heads*c.linear_key_head_dim*c.linear_value_head_dim;
                const replayBytes=layout?.deferred&&verify?layout.replayRowBytes*count:0;
                const operations=layout?7*inner+3*c.linear_num_value_heads*c.linear_value_head_dim:inner*8;
                add('DeltaNet recurrence',{bytes:states,writes:states+replayBytes,vector:count*operations/shard,
                    scratch:layout?0:verify?states*width:states,detail:{stateBytes:states,replayBytes}});
            }else{
                const tag=l.kind+'/'+l.ratio+'/'+l.window;
                if(!spans.has(tag)||w.selections)spans.set(tag,attentionSpan(l,step.pos,width,w.wide,isDraft?null:w.selections));
                let {reads,index}=spans.get(tag);
                if(a.muse&&isDraft)reads=width*(Math.min(step.pos,l.window-1)+width);
                if(!w.wide&&get('indexer')){
                    const ratio=l.ratio||4,dim=c.indexer_head_dim??c.index_head_dim;
                    if(layout&&!index){
                        const kWeights=dim*hidden*2;
                        add('indexer',{weights:kWeights,bytes:kWeights+count*hidden*4,writes:count*dim*4,
                            mac:count*dim*hidden,output:dim,detail:{tensorGroup:l.index+'/indexer',keysOnly:true}});
                    }else op(get('indexer'));
                    const pooled=Math.floor((step.pos+width)/ratio)-Math.floor(step.pos/ratio);
                    if(pooled)add('index pool update',{vector:pooled*batch*dim*ratio,writes:pooled*batch*dim*2});
                    if(index)add('index scores and selection',{bytes:index*batch*dim*2,
                        mac:index*batch*dim*(c.indexer_n_heads??c.index_n_heads),vector:index*batch,scratch:count*2048*4});
                }
                const per=(a.deep?2:4)*a.hd*a.kv/Math.min(shard,a.kv);
                const logical=reads*per*batch;
                const tile=policy.tile??128;
                const tiles=Math.ceil(width/tile);
                // A tiled prefill can share KV within each query tile, never across unrelated sequences.
                const tileReads=a.muse&&l.window?Array.from({length:tiles},(_,j)=>
                    Math.min(step.pos+j*tile,l.window-1)+Math.min(tile,width-j*tile)).reduce((sum,n)=>sum+n,0):
                    tiles*step.pos+tile*tiles*(tiles-1)/2+width;
                // A sparse tile may instead scan its contiguous prefix once, masking unselected blocks.
                // Reserve mask/index scratch below and never charge more than the direct gather path.
                const scan=policy.reuse&&(l.kind==='dense'||l.kind==='sparse'||a.muse)&&tileReads<reads;
                const kv=scan?batch*tileReads*per:logical;
                const cached=policy.reuse&&decode&&!w.hostKV&&kv<=h.cache/a.layers.length?Math.min(kv,step.pos*per*batch):0;
                const scores=reads*batch*a.heads/shard;
                add(l.kind+' attention',{bytes:w.hostKV&&!isDraft?0:kv-cached,writes:per*count,
                    requiredKV:w.hostKV&&!isDraft?0:Math.max(0,Math.ceil(reads/width)-width)*per*batch,
                    host:w.hostKV&&!isDraft?kv+per*count:0,mac:2*scores*a.hd,vector:5*scores,
                    scratch:Math.min(width,tile)*batch*(a.heads*4*(a.hd+2)/shard+(scan&&l.kind==='sparse'?512*4:0)),
                    detail:{logicalKVBytes:logical,cachedBytes:cached,visiblePairs:reads*batch,queryTile:tile,scan}});
            }
            op(get('attention output'));
            if(isDraft&&c.dflash_config)add('attention convolution',{vector:count*hidden*2*2*2,detail:{taps:2,passes:2}});
            if(shard>1)add('attention reduce',{link:count*hidden*2*2*(shard-1)/shard,edge:'collective'});
            op(get('feedforward input'));
            const routed=get('experts');
            if(routed){
                const stats=routes(a,w,l.index,step.pos,width,batch);
                op(get('router'));
                const planBytes=count*w.activeExperts*8;
                const plans=policy.reuse?1:2; // gate/up and down use the same expert-to-token mapping
                const gate=add('select and dispatch',{vector:count*(a.experts+plans*w.activeExperts),bytes:count*a.experts*4,
                    writes:count*w.activeExperts*hidden*scalar+plans*planBytes,scratch:plans*planBytes,
                    link:count*w.activeExperts*hidden*2*(ep-1)/ep,edge:'dispatch',detail:{plans,planBytes}});
                op(routed,stats);
                const routedEnd=last;
                if(policy.overlap&&get('shared expert'))last=gate;
                op(get('shared expert'));
                add('gather and reduce',{dependencies:[...new Set([routedEnd,last])],bytes:count*w.activeExperts*hidden*scalar+planBytes,
                    writes:count*hidden*scalar,vector:count*w.activeExperts*hidden*2,link:count*w.activeExperts*hidden*2*(ep-1)/ep,edge:'combine'});
            }else op(get('feedforward'));
            if(isDraft&&c.dflash_config)add('feedforward convolution',{vector:count*hidden*2*2*2,detail:{taps:2,passes:2}});
            add('residual and gating',{vector:count*(hidden*4+a.ff*5*(a.active?w.activeExperts:1))/shard,
                bytes:policy.fused?0:count*hidden*4,writes:policy.fused?0:count*hidden*2});
            op(get('final mixing'));
            if(shard>1)add('feedforward reduce',{link:count*hidden*2*2*(shard-1)/shard,edge:'collective'});
        }
        layer='root';
        if(!decode&&!step.last)return;
        count=isDraft?batch*(width-1):decode?rows:batch;
        op(root('final mixing'));
        if(isDraft){
            const head=target.groups.get(w.draftHead==='shortlist'?'root/draft head':'root/head');
            if(!c.markov_rank)op(head);
            if(c.dflash_config){
                const k=c.dflash_config.selector_top_k,d=c.dflash_config.selector_rank;
                const logits=count*head.output;
                add('draft top-k',{bytes:logits*scalar,writes:count*k*8,vector:logits,output:k});
                op(root('selector'));
                const scoreOps=count*(k*d+2*k*k*d+k*k);
                if(layout){
                    const copies=count*(k*8+d*4);
                    add('host selector',{host:copies,edge:'deviceToHost',bytes:copies,
                        hostTraffic:copies+count*k*root('selector').codebooks/a.vocab,
                        detail:{hostOps:scoreOps,hostComputeUs:null}});
                }else add('selector scores',{vector:count*(k*d+k*k),mac:count*k*k*d,writes:count*k*k*4});
            }else op(root('selector'));
            add('proposals',{vector:count*16*16,writes:count*4});
            if(a.muse)add('proposal readback',{bytes:count*4,host:count*4,edge:'deviceToHost'});
        }else{
            op(root('head'));
            add('sample',{bytes:count*a.vocab*scalar,vector:count*a.vocab,writes:count*4,scratch:count*a.vocab*scalar});
            if(verify)add('commit and rollback',{vector:rows,writes:batch*step.committed*a.h*2,
                detail:{accepted:step.accepted,committed:step.committed,discarded:step.width-step.committed}});
            if(verify&&layout?.deferred&&step.committed<width){
                count=step.committed;
                for(const l of a.layers)if(l.kind==='recurrent'){
                    layer=String(l.pass);
                    add('DeltaNet replay',{bytes:layout.matrixBytes+layout.replayRowBytes*count,
                        writes:layout.matrixBytes,vector:count*c.linear_num_value_heads*c.linear_value_head_dim*(7*c.linear_key_head_dim+3)});
                }
                layer='root';
            }
        }
    }
    if(verify)run(draft,true);
    run(target,false);
    // The draft's context ring contains only committed target features. The mask block is transient.
    const skipPrompt=!decode&&w.draftPrefillSkip&&step.pos+step.committed<=w.promptTokens-2048;
    if(w.draftTokens&&draft?.a.config.dflash_config&&!skipPrompt&&(!decode||verify&&(layout||!step.last))){
        prefix='draft context';
        const keep=!decode&&w.draftPrefillSkip&&!target.a.muse?Math.min(step.committed,step.pos+step.committed-w.promptTokens+2048):step.committed;
        count=batch*keep;
        const {a,groups}=draft,fc=groups.get('root/target features');
        const targetLayers=a.config.dflash_config.target_layer_ids;
        add('feature projection',{mac:count*fc.mac,vector:fc.packed??0,weights:fc.bytes,bytes:fc.bytes+count*a.h*targetLayers.length*scalar,
            writes:count*a.h*scalar,detail:{targetLayers,inventory:'draft',tensorGroup:'root/target features'}});
        for(const l of a.layers){
            layer=String(l.pass);
            const g=groups.get(l.index+'/attention projections'),dim=2*a.kv*a.hd;
            add('context KV',{mac:count*a.h*dim,weights:g.contextKVBytes,bytes:g.contextKVBytes+count*a.h*scalar,
                writes:count*dim*2,vector:count*dim*4+(a.muse?a.h*dim:0),output:dim,detail:{window:l.window}});
        }
    }
    return {schema:'mlbottleneck.dependency-graph.v1',required:nodes.map(n=>n.id),evidence:'Conditional logical stages for '+step.phase+
        ', '+w.strategy+' placement. Parallel ranks use symmetric per-rank demands.',nodes,resources:[...resources.values()]};
}
