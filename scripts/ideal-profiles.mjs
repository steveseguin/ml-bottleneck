// Build portable, header-only references. Reuse the same profiler as the web worker.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {createEngine} from '../dist/mlbottleneck-engine.mjs';
import {profileFromCatalog,profileOffline,sensitivityOffline} from '../sdk/profiler.mjs';
import {systemFiles} from '../data/ideal-profiles/ep6.mjs';

const [mode,dest]=process.argv.slice(2);
assert(['build','check','export'].includes(mode)&&!!dest===(mode==='export'),
    'Use node scripts/ideal-profiles.mjs build | check | export NEW_DIRECTORY');
const root=fileURLToPath(new URL('../data/ideal-profiles/',import.meta.url));
const read=file=>fs.readFileSync(path.join(root,file));
const json=file=>JSON.parse(read(file));
const hash=data=>createHash('sha256').update(data).digest('hex');
const index=json('index.json'),engine=createEngine();
const safe=s=>typeof s==='string'&&/^[a-z0-9_-]+$/.test(s);
const encode=data=>JSON.stringify(data,null,2)+'\n';
const fixed=x=>Number(x.toFixed(8));
function csv(fields,rows){
    const escape=v=>{
        const s=String(v??'');
        return /[,"\r\n]/.test(s)?'"'+s.replaceAll('"','""')+'"':s;
    };
    return [fields,...rows].map(r=>r.map(escape).join(',')).join('\n')+'\n';
}
function output(file,data){
    assert(Buffer.byteLength(data)<1024**2,'Split large reference file '+file);
    if(mode==='build')fs.writeFileSync(path.join(root,file),data);
    else assert(read(file).equals(Buffer.from(data)),file+' has drifted');
    return hash(data);
}

function tensors(r){
    const rows=[];
    for(const [stack,inv] of [['target',r.inventory],['draft',r.draftInventory]]){
        if(!inv)continue;
        const metadata=r.input[stack].tensors;
        assert.equal(metadata.length,inv.entries.length);
        const groups=metadata.map(()=>[]);
        for(const [name,g] of Object.entries(inv.groups))for(const id of g.ids)groups[id].push(name);
        for(const x of inv.entries){
            const t=metadata[x.id];
            rows.push([stack,x.id,t.name,x.layer,x.role,groups[x.id].join('|'),t.shard,t.offset,t.shape.join('x'),
                t.dtype,t.bytes,x.logicalShape?.join('x'),x.runtimeShape?.join('x'),x.runtimeDtype,
                x.runtimeBytes,x.shared,x.packing&&JSON.stringify(x.packing)]);
        }
    }
    return csv(['inventory','tensor_id','name','layer','role','tensor_group','file','offset_B','file_shape',
        'file_dtype','file_B','logical_shape','runtime_shape_override','runtime_dtype','runtime_B','shared','packing_json'],rows);
}

// Repeated operations share one record only if every exported value matches.
// Step ranges are inclusive. Keep the event ordinal to recover execution order.
function ranges(steps){
    const parts=[];
    for(let i=0;i<steps.length;i++){
        const start=steps[i];
        while(steps[i+1]===steps[i]+1)i++;
        parts.push(steps[i]===start?start:start+'-'+steps[i]);
    }
    return parts.join('|');
}
function recordSchedule(){
    const rows=new Map(),groups=new Map(),experts=new Map(),times=[];
    const budgets={prefill:{},decode:{}};
    let events=0;
    function onStep({step,graph,timeline,upper}){
        const rates=new Map(graph.resources.map(x=>[x.id,x.unitsPerUs]));
        const nodes=new Map(graph.nodes.map(n=>[n.id,n]));
        assert.equal(nodes.size,timeline.length);
        let cursor=0;
        for(const [ordinal,t] of timeline.entries()){
            const n=nodes.get(t.id),[stack,layer,group]=n.id.split('/');
            assert(group===n.group&&n.rank===0&&n.shape.length===2);
            const demand=Object.fromEntries(Object.entries(n.demands).map(([k,v])=>[k,v/rates.get(k)]));
            const time=k=>fixed(demand[k]??0);
            const [binding,maxUs]=Object.entries(demand).sort((a,b)=>b[1]-a[1])[0]??['none',0];
            const us=n.serialUs+maxUs;
            const budget=budgets[step.phase];
            for(const [resource,duration] of Object.entries(demand)){
                budget[resource]=(budget[resource]??0)+duration;
            }
            // Stress assumption for a scalar FP32 path. Share the vector capacity
            // between its MACs and vector work, without applying a blanket slowdown.
            const fp32=(n.flops+n.vectorOps)/rates.get('gpu0/vector');
            budget.fp32SerialUs=(budget.fp32SerialUs??0)+n.serialUs+Math.max(maxUs,fp32);
            // Summing stage costs is valid for these non-overlapping schedules only.
            assert(Math.abs(t.startUs-cursor)<1e-6&&Math.abs(t.endUs-t.startUs-us)<1e-6);
            cursor=t.endUs;
            const inventory=n.tensorGroup?(n.inventory??(stack==='target'?'target':'draft')):'';
            const row=[ordinal,n.id,...n.shape,n.precision,inventory,n.tensorGroup,fixed(us),n.serialUs,binding,
                time('gpu0/memory'),time('gpu0/matrix'),time('gpu0/vector'),time('link/host'),time('host/memory'),
                n.flops,n.vectorOps,n.reads,n.writes,n.weightBytes,n.transferBytes,n.scratchBytes,n.logicalKVBytes,
                n.visiblePairs,n.distinct,n.executions];
            const key=JSON.stringify(row);
            if(!rows.has(key))rows.set(key,{row,steps:[]});
            rows.get(key).steps.push(times.length);
            const id=[step.phase,stack,group].join('/');
            if(!groups.has(id))groups.set(id,{phase:step.phase,stack,group,count:0,us:0,reads:0,writes:0,weights:0,transfer:0});
            const g=groups.get(id);
            g.count++;g.us+=us;g.reads+=n.reads;g.writes+=n.writes;g.weights+=n.weightBytes;g.transfer+=n.transferBytes;
            if(stack==='target'&&group==='experts')experts.set(layer+'/'+n.distinct,n.weightBytes);
            events++;
        }
        assert(Math.abs(cursor-upper)<1e-6);
        times.push(upper);
    }
    function tables(r){
        assert.deepEqual(times,r.sequence.map(s=>s.durationUs));
        const ops=csv(['steps','event','operation','rows','out_width','precision_label','tensor_inventory','tensor_group',
            'modeled_us','fixed_us','binding_rate','memory_us','matrix_us','vector_us','link_us','host_memory_us',
            'matrix_flops','vector_ops','read_B','write_B','weight_B','transfer_B','scratch_B','kv_logical_B',
            'visible_pairs','expert_distinct','expert_executions'],
            Array.from(rows.values(),x=>[ranges(x.steps),...x.row]));
        const sorted=[...groups.values()].sort((a,b)=>b.us-a.us);
        const totals=csv(['phase','stack','group','events','modeled_us','share_phase_pct','us_per_phase_token',
            'read_B','write_B','weight_B','transfer_B'],sorted.map(g=>[g.phase,g.stack,g.group,g.count,fixed(g.us),
            fixed(g.us/r[g.phase].upperUs*100),fixed(g.us/r[g.phase].tokens),g.reads,g.writes,g.weights,g.transfer]));
        const limits={};
        for(const phase of ['prefill','decode']){
            const {fp32SerialUs,...resourceUs}=budgets[phase];
            const resourceFloorUs=Math.max(...Object.values(resourceUs));
            const rate=us=>r[phase].tokens*1e6/us;
            assert(resourceFloorUs<=r[phase].upperUs+1e-5&&Number.isFinite(fp32SerialUs));
            limits[phase]={resourceUs,resourceFloorUs,resourceTokS:rate(resourceFloorUs),
                scheduledTokS:r[phase].scheduledTokS,fp32SerialUs,fp32ProxyTokS:rate(fp32SerialUs)};
        }
        return {ops,sorted,totals,experts,events,limits};
    }
    return {onStep,tables};
}

function projectionBytes(r,experts){
    const rows=[];
    for(const [key,weight] of experts){
        const [layer,count]=key.split('/');
        const ids=r.inventory.groups[layer+'/experts'].ids;
        const parts=new Map();
        for(const id of ids){
            const t=r.input.target.tensors[id];
            const [projection,part]=t.name.split('.').slice(-2);
            if(!parts.has(projection))parts.set(projection,{});
            parts.get(projection)[part]=t.bytes/t.shape[0];
        }
        let total=0;
        for(const [name,{q_pack:q,u_pack:u,d_row:d}] of parts){
            const bytes=q+u+d;
            rows.push([layer,count,name,q,u,d,bytes,bytes*count,fixed(bytes*count/(r.input.device.bandwidth*1000))]);
            total+=bytes*count;
        }
        assert.equal(total,weight);
    }
    return csv(['layer','distinct_experts','projection','per_expert_q_pack_B','per_expert_u_pack_B','per_expert_d_row_B',
        'per_expert_B','weight_B','read_only_us_at_randomized_rate'],rows);
}

async function acceptance(r,target){
    const rows=[];
    const w=r.input.workload;
    assert.equal(r.inventory.hash,target.inventory.hash);
    assert.deepEqual(r.input.device,target.input.device);
    assert.equal(w.promptTokens,target.input.workload.promptTokens);
    assert.equal(w.outputTokens,target.input.workload.outputTokens);
    const routed=r.input.target.format!=='gguf';
    for(const routing of routed?['half','same','disjoint']:[w.routing])for(let n=0;n<=w.draftTokens;n++){
        const workload={...w,routing,accepted:[n]};
        let weights=0,unique=null;
        const trial=await profileOffline(engine,{...r.input,workload},{onStep:({graph,step})=>{
            if(step.phase==='decode')for(const node of graph.nodes)if(node.group==='experts'){
                weights+=node.weightBytes;
                if(step.width===w.draftTokens+1)unique=node.distinct;
            }
        }});
        const seq=trial.sequence.filter(x=>x.phase==='decode');
        const sum=fn=>seq.reduce((s,i)=>s+fn(i),0);
        assert.equal(sum(x=>x.committed),r.decode.tokens);
        rows.push([routed?routing:'dense',unique,n,sum(x=>x.width-1),sum(x=>x.accepted),r.decode.tokens,seq.length,
            seq.filter(x=>x.committed<x.width).length,weights,fixed(trial.decode.upperUs/1000),
            fixed(trial.decode.scheduledTokS),fixed(trial.decode.scheduledTokS/target.decode.scheduledTokS),trial.id]);
    }
    return csv(['routing','full_window_distinct_per_layer','accepted_prefix','proposed','accepted','committed','steps',
        'steps_with_replay','expert_weight_B','decode_ms','decode_tok_s','ratio_to_target_tok_s','scenario_id'],rows);
}

function guide(p,r,groups,limits,validation){
    const link=file=>path.posix.relative(p.path,file);
    const w=r.input.workload;
    const lines=['# '+p.name,'',
        '['+index.boards[p.board].name+']('+link('hardware/'+p.board+'/README.md')+') / '+p.gpuCount+
        ' GPU / '+p.architecture+' / '+p.implementation,'',
        'Modeled with '+p.mode+'. Inference validation is ['+validation.status+'](validation.json).','',
        '| Modeled metric | Value |','| --- | ---: |',
        '| Prefill | '+r.prefill.scheduledTokS.toFixed(2)+' tok/s |',
        '| First token | '+r.ttftMs.toFixed(2)+' ms |',
        '| Decode | '+r.decode.scheduledTokS.toFixed(2)+' tok/s |',
        '| Decode per committed token | '+r.decodeMsPerToken.toFixed(3)+' ms |',
        '| End to end | '+r.endToEndMs.toFixed(2)+' ms |',
        '| Peak per GPU | '+(r.memory.peak/2**30).toFixed(3)+' GiB |',
        '| Peak host allocation | '+(r.memory.hostPeak/2**30).toFixed(3)+' GiB |','',
        w.promptTokens+' fresh tokens, '+w.outputTokens+' output tokens, batch '+w.batch+', '+w.context+
        ' context slots, '+w.kv+' KV, '+w.sampling+' sampling. Prefill includes the first output. Decode covers the remaining '+
        r.decode.tokens+' tokens. Loading and tokenization are excluded.',''];
    if(p.architecture==='qwen4exp')lines.push('Arcane uses '+w.weights+' weights, a Q8 head and a host '+w.lookup+
        ' lookup table. Routing assumption is `'+w.routing+'`. See [projection bytes](expert-weights.csv) and the [Arcane trace map]('+
        link('models/'+p.model+'/arcane-map.csv')+').','');
    if(p.architecture==='muse-glimmer')lines.push('The UD-Q5_K_XL GGUF mixes Q5_K, Q6_K and Q8_0 projections. The 52 layers use 39 sliding windows and 13 full attention layers. The schedule uses 256-token chunks and GPU embeddings. [Compare longer prompts](contexts.csv).','');
    if(p.draft)lines.push('Each full verification assumes '+w.accepted[0]+' accepted drafts out of '+w.draftTokens+
        ' proposals with a '+w.draftFormat+' draft and '+w.draftHead+' head. [Vary acceptance](acceptance.csv) before comparing a different yield.','');
    lines.push('## Throughput assumptions','','| Scenario | Prefill tok/s | Decode tok/s |','| --- | ---: | ---: |');
    for(const [name,key] of [['Resource ceiling','resourceTokS'],['Scheduled stages','scheduledTokS'],['FP32 stress test','fp32ProxyTokS']]){
        lines.push('| '+name+' | '+limits.prefill[key].toFixed(2)+' | '+limits.decode[key].toFixed(2)+' |');
    }
    lines.push('','The resource ceiling assumes perfect overlap between resources for the same work. The stress test moves matrix work to the FP32 vector units. See [per-resource times](bounds.json) and [delay sensitivity](sensitivity.csv).','');
    lines.push('## Largest stage groups','','| Phase | Stack | Group | Time (ms) | Phase share |','| --- | --- | --- | ---: | ---: |');
    for(const phase of ['prefill','decode'])for(const g of groups.filter(g=>g.phase===phase).slice(0,5)){
        lines.push('| '+[phase,g.stack,g.group,(g.us/1000).toFixed(2),(100*g.us/r[phase].upperUs).toFixed(2)+'%'].join(' | ')+' |');
    }
    lines.push('','[All groups](groups.csv) / [Operations](operations.csv) / [Tensors](tensors.csv) / [Memory](memory.json) / [Sensitivity](sensitivity.csv)','',
        'Use [profile.json](profile.json) for the step sequence, policies and assumptions. Check [manifest.json](manifest.json) for checkpoint revisions and hashes. See the [catalog guide]('+
        link('README.md')+') for trace comparison.','');
    return lines.join('\n');
}

function compact(inv){
    if(!inv)return null;
    const {entries,...summary}=inv;
    return {...summary,tensorCount:entries.length};
}
const overview=[];
function comparisonTable(){
    const rows=['| Single Intel B70 | Mode and precision | Validation | First token | Decode | +5 us | +19 us |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: |'];
    for(const {p,r,s,validation} of overview){
        const delay=n=>s.trials.find(x=>x.field==='launchUs'&&Math.abs(x.value-x.from-n)<1e-8).decodeTokS.toFixed(2);
        rows.push('| ['+p.name+']('+p.path+'/PROFILE.md) | '+p.mode+' | ['+validation.status+']('+p.path+
            '/validation.json) | '+r.ttftMs.toFixed(2)+' ms | '+r.decode.scheduledTokS.toFixed(2)+' | '+delay(5)+' | '+delay(19)+' |');
    }
    const doc=read('README.md').toString();
    const updated=doc.replace(/<!-- profiles -->[\s\S]*?<!-- end profiles -->/,
        '<!-- profiles -->\n'+rows.join('\n')+'\n<!-- end profiles -->');
    assert(updated.includes(rows.join('\n')),'Missing catalog table markers');
    output('README.md',updated);
}

function calibratedRates(measurements){
    // Only prior sessions on the same build are eligible. Never pool build revisions.
    const builds=new Map(),sessions=new Set();
    for(const run of measurements){
        assert(!sessions.has(run.session),'Duplicate calibration session');
        sessions.add(run.session);
        if(!builds.has(run.build))builds.set(run.build,[]);
        builds.get(run.build).push(run);
    }
    const rates=[];
    for(const [build,runs] of builds){
        if(runs.length<2)continue;
        const median=key=>{
            const x=runs.map(r=>r[key]).sort((a,b)=>a-b);
            return (x[Math.floor((x.length-1)/2)]+x[Math.floor(x.length/2)])/2;
        };
        rates.push({build,sessions:runs.map(r=>r.session),prefillTokS:median('prefillTokS'),decodeTokS:median('decodeTokS')});
    }
    return rates.length?rates:null;
}

async function build(p){
    assert([p.board,p.topology,p.implementation,p.model,p.variant,p.case].every(safe));
    assert.equal(p.path,['profiles',p.board,p.gpuCount+'gpu',p.implementation,p.model,p.variant].join('/'));
    assert.equal(p.target,'models/'+p.model+'/metadata.json');
    const inputs={},files={};
    const source=file=>{
        inputs[file]=hash(read(file));
        return json(file);
    };
    const write=(file,data)=>{files[file]=output(p.path+'/'+file,data);};
    const schedule=recordSchedule();
    const r=await profileFromCatalog(engine,index,p.profileId,source,mode==='export'?{}:{onStep:schedule.onStep});
    if(mode==='export'){
        fs.writeFileSync(path.join(dest,p.case+'.report.json'),encode(r),{flag:'wx'});
        return;
    }
    const validation=json(p.path+'/validation.json');
    assert.equal(validation.profileId,r.id,'Keep measurements with their original profile');
    assert(Array.isArray(validation.measurements)&&
        (validation.measurements.length?validation.status==='measured':validation.status==='unmeasured'));
    for(const run of validation.measurements){
        assert(run.kind==='measured'&&run.status==='matched'&&run.timing==='unprofiled'&&
            run.board===p.board&&run.profileId===r.id&&run.outputParity==='pass','Unmatched inference record');
        for(const key of ['build','session','evidence'])assert(typeof run[key]==='string'&&run[key].trim());
        for(const key of ['prefillTokS','decodeTokS'])assert(Number.isFinite(run[key])&&run[key]>0);
        assert(Number.isInteger(run.count)&&run.count>=2,'Use repeated measurements');
    }
    const {ops,totals,events,sorted,experts,limits}=schedule.tables(r);
    const probes=source('hardware/'+p.board+'/probes.json');
    const s=await sensitivityOffline(engine,r.input,probes);
    assert.equal(s.baseline.id,r.id);
    overview.push({p,r,s,validation});
    const {input,inventory,draftInventory,examples,memory,measurements,schema,...summary}=r;
    const profile={schema:'mlbottleneck.ideal-summary.v1',...summary,workload:input.workload,
        inventory:compact(inventory),draftInventory:compact(draftInventory),suggestedMeasurements:measurements};
    write('profile.json',encode(profile));
    write('bounds.json',encode({profileId:r.id,mode:p.mode,limits,expected:calibratedRates(validation.measurements),
        scope:'Resource ceilings use the scheduled work. FP32 is a stress assumption. Expected throughput requires independent runtime calibration.'}));
    write('operations.csv',ops);
    write('tensors.csv',tensors(r));
    write('groups.csv',totals);
    write('memory.json',encode(memory));
    write('sensitivity.csv',csv(['field','unit','baseline','trial','decode_tok_s','prefill_tok_s','ttft_ms',
        'end_to_end_ms','delta_end_to_end_pct','scenario_id'],s.trials.map(t=>[t.field,t.unit,t.from,t.value,
        t.decodeTokS,t.prefillTokS,t.ttftMs,t.endToEndMs,t.deltaPct.endToEnd,t.id])));
    if(p.architecture==='qwen4exp'){
        assert.equal(input.workload.runtime,'arcane');
        write('expert-weights.csv',projectionBytes(r,experts));
    }
    if(p.baselineId){
        const target=await profileFromCatalog(engine,index,p.baselineId,source);
        write('acceptance.csv',await acceptance(r,target));
    }
    if(p.architecture==='muse-glimmer'){
        const contexts=[];
        for(const [promptTokens,context] of [[4096,8192],[32768,65536],[65536,131072]]){
            const workload={...input.workload,promptTokens,context};
            const trial=await profileOffline(engine,{...input,workload});
            contexts.push([promptTokens,context,trial.status,trial.memory.peak,trial.ttftMs,
                trial.prefill?.scheduledTokS,trial.decode?.scheduledTokS,trial.id]);
        }
        write('contexts.csv',csv(['prompt','context','status','peak_B','ttft_ms','prefill_tok_s','decode_tok_s','scenario_id'],contexts));
    }
    write('PROFILE.md',guide(p,r,sorted,limits,validation));
    const pin=m=>m?{...index.gguf?.[m.model],repo:m.repo??index.gguf[m.model].repo,
        revision:m.revision??index.gguf[m.model].revision,hash:m.hash}:null;
    const manifest={schema:'mlbottleneck.ideal-manifest.v1',profileId:r.id,profilerVersion:r.profilerVersion,
        board:p.board,topology:p.topology,architecture:p.architecture,implementation:p.implementation,
        target:pin(input.target),draft:pin(input.draft),lookup:r.lookup?.hash??null,
        baselineId:p.baselineId??null,mode:p.mode,runtimeSource:p.runtimeSource??(p.implementation==='arcane'?input.device.lab.runtimeForecastSource:null),
        calibration:index.boards[p.board].probeSource,events,steps:r.sequence.length,
        inputsSha256:inputs,filesSha256:files};
    output(p.path+'/manifest.json',encode(manifest));
    console.log(p.case,events,'events,',r.decode.scheduledTokS.toFixed(2),'modeled tok/s');
}

if(mode==='export')fs.mkdirSync(dest);
for(const key of ['path','case','profileId'])assert.equal(new Set(index.profiles.map(p=>p[key])).size,index.profiles.length);
for(const p of index.profiles)await build(p);
const ep6=index.systems.find(p=>p.case==='dsf41-1214');
if(mode==='export'){
    fs.writeFileSync(path.join(dest,ep6.case+'.report.json'),systemFiles()['profile.json'],{flag:'wx'});
}else{
    if(mode==='build')fs.mkdirSync(path.join(root,ep6.path),{recursive:true});
    for(const [file,data] of Object.entries(systemFiles()))output(ep6.path+'/'+file,data);
    comparisonTable();
    const files=fs.readdirSync(root,{recursive:true,withFileTypes:true})
        .filter(f=>f.isFile()&&f.name!=='SHA256SUMS')
        .map(f=>path.relative(root,path.join(f.parentPath,f.name)).split(path.sep).join('/')).sort();
    output('SHA256SUMS',files.map(f=>hash(read(f))+'  '+f+'\n').join(''));
    console.log(mode,files.length,'files');
}
