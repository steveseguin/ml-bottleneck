import test from 'node:test';
import assert from 'node:assert/strict';
import {createEngine} from '../dist/mlbottleneck-engine.mjs';
import {profileIdealModel} from '../model-ideal-profile.mjs';

const engine=createEngine();
const request={model:'llama3_8b',hardware:'Intel Arc Pro B70',quantization:'Q4_K_M',promptTokens:4096,outputTokens:128,batchSize:1};
test('model + hardware alone generates a phase-specific logical dense operation budget',()=>{
  const report=profileIdealModel(request,engine);
  assert.equal(report.schema,'mlbottleneck.model-ideal-profile.v1');
  const d=report.detailedShapeGraph.decode,p=report.detailedShapeGraph.prefill;
  assert.equal(d.graph.nodeCount,32*5+1);assert.equal(d.tokens,1);assert.equal(p.tokens,4096);
  assert.equal(d.operationGroups.find(x=>x.group==='QKV projections').instances,32);
  assert.deepEqual(d.operationGroups.find(x=>x.group==='QKV projections').shape,[1,4096,6144]);
  assert.equal(d.weightByteBasis,'planner aggregate packed weight bytes apportioned by matrix elements');
  assert.ok(d.graph.conditionalSpeedCeilingTokS>0&&p.graph.conditionalSpeedCeilingTokS>0);
  const deeper=profileIdealModel({...request,promptTokens:32768},engine);
  assert.ok(deeper.detailedShapeGraph.decode.operationGroups.find(x=>x.group==='Attention score/value + KV').bytes>d.operationGroups.find(x=>x.group==='Attention score/value + KV').bytes);
  assert.ok(report.planner.prefillComputeOnlyCeilingTokS>report.planner.expectedPrefillTokS);
});
test('hybrid MoE, speculative and unsupported multi-device graphs fall back to explicit planner physics',()=>{
  const q=profileIdealModel({model:'qwen4_35b_a3b',hardware:'Intel Arc Pro B70',quantization:'XeBit4',runtime:'arcane',promptTokens:4096,outputTokens:128},engine);
  assert.equal(q.detailedShapeGraph,null);assert.ok(q.planner.physicalAggregateDecodeTokS>0);assert.ok(q.deviceBudgets[0].targetPassPhysicalFloorMs>0);
  assert.ok(q.warnings.some(s=>s.includes('not established')));
  const tp=profileIdealModel({...request,hardware:{template:'Intel Arc Pro B70',count:2},strategy:'tensor'},engine);
  assert.equal(tp.detailedShapeGraph,null);assert.equal(tp.deviceBudgets.length,2);assert.ok(tp.planner.prefillComputeOnlyCeilingTokS>0);
  const replicas={...request,quantization:'float16',batchSize:8,runtime:'vllm',strategy:'data'};
  const one=profileIdealModel({...replicas,hardware:'H100'},engine);
  const four=profileIdealModel({...replicas,hardware:{template:'H100',count:4}},engine);
  assert.equal(four.planner.prefillComputeOnlyCeilingTokS,4*one.planner.prefillComputeOnlyCeilingTokS);
  assert.ok(four.planner.prefillComputeOnlyCeilingTokS>four.planner.expectedPrefillTokS);
  const dense=profileIdealModel({...request,hardware:{template:'Intel Arc Pro B70',sustainedBandwidthGBps:400}},engine,{capacityBasis:'sustained'});
  assert.equal(dense.detailedShapeGraph.decode.bandwidthGBps,400);
});
test('profile preserves engine physical ceilings and distinguishes model-only estimates from measurements',()=>{
  const expected=engine.predict(request),report=profileIdealModel(request,engine);
  assert.equal(report.planner.physicalAggregateDecodeTokS,expected.ceiling.physicalTokensPerSecond);
  assert.equal(report.planner.tuningAggregateDecodeTokS,expected.ceiling.optimizedTokensPerSecond);
  assert.equal(report.deviceBudgets[0].targetPassPhysicalFloorMs,Math.max(report.deviceBudgets[0].targetPassMemoryFloorMs,report.deviceBudgets[0].targetPassComputeFloorMs));
  assert.ok(report.warnings[0].includes('no measured'));
  assert.equal(engine.predict(request).ceiling.expectedTokensPerSecond,expected.ceiling.expectedTokensPerSecond);
});

test('fixed speculative yield separates raw maximum acceptance ceiling from modeled routing and draft traffic',()=>{
  const q=profileIdealModel({model:'qwen4_35b_a3b',hardware:'Intel Arc Pro B70',quantization:'XeBit4',runtime:'arcane',promptTokens:4096,outputTokens:128,strategy:'tensor',speculation:{method:'dflash2',tokens:7,acceptance:.7}},engine);
  assert.equal(q.speculativeBudget.draftWindow,8);assert.ok(q.speculativeBudget.modeledAcceptedTokensPerStep<8);
  assert.ok(q.speculativeBudget.sameYieldVerifyOnlyCeilingTokS<q.planner.physicalAggregateDecodeTokS);
  assert.ok(q.speculativeBudget.sameTrafficRouteAwareCeilingTokS<q.speculativeBudget.sameYieldVerifyOnlyCeilingTokS);
  assert.ok(Math.abs(q.speculativeBudget.sameTrafficRouteAwareCeilingTokS-326.18693552522177)<.1);
  assert.ok(q.speculativeBudget.note.includes('not measured'));
  const adjusted=profileIdealModel({...request,speculation:{method:'dflash',tokens:64,acceptance:0}},engine);
  assert.ok(adjusted.warnings.some(s=>s.includes('16 draft tokens')&&s.includes('0.05')));
});

import {readCheckpoint,verifyMetadata,readGGUF,labReplay,servingMetrics,rankExperiments,b70LabProfile,
    compareRun,schedule,verifySchedule} from '../sdk/profiler.mjs';
import {arcaneState,arcaneScratch,arcaneTensor} from '../sdk/arcane-layout.mjs';
import {steps,selectedTokens,routes,attentionSpan,inventory} from '../sdk/model-work.mjs';
import {normalize,hardware,buildStep,wideVerifyEligible} from '../sdk/schedule.mjs';
import {trafficBreakdown} from '../sdk/profile-evidence.mjs';
import fs from 'node:fs';

test('header reader uses only metadata ranges, checks lengths and rejects a modified cache',async()=>{
  const head=Buffer.from(JSON.stringify({a:{dtype:'F16',shape:[1,2],data_offsets:[0,4]}}));
  const size=Buffer.alloc(8);size.writeBigUInt64LE(BigInt(head.length));
  const calls=[];
  const options={source:['example/shapes','1'.repeat(40)],single:true,read(name,start,length){
    calls.push([name,start,length]);
    if(name==='config.json')return {bytes:Buffer.from('{}'),total:2};
    return {bytes:start?head:size,total:12+head.length};
  }};
  const m=await readCheckpoint('fixture',options);
  assert.deepEqual(calls,[['config.json',0,null],['model.safetensors',0,8],['model.safetensors',8,head.length]]);
  assert.equal(m.payloadBytes,4);await verifyMetadata(m);
  m.tensors[0].bytes=5;
  await assert.rejects(verifyMetadata(m),/identity/);
  size.writeBigUInt64LE(2n**40n);
  await assert.rejects(readCheckpoint('fixture',options),/header length/);
  const original=globalThis.fetch;
  try{
    let cancelled=false;
    globalThis.fetch=async url=>url.endsWith('.json')?new Response('{}'):new Response(new ReadableStream({cancel(){cancelled=true;}}));
    await assert.rejects(readCheckpoint('fixture',{...options,read:null}),/Invalid metadata response/);
    assert.equal(cancelled,true);
  }finally{globalThis.fetch=original;}
});

test('GGUF mixed block types, alignment, shared output, split verification and truncation',async()=>{
  const num=(v,n=4)=>{const b=Buffer.alloc(n);if(n===4)b.writeUInt32LE(v);else b.writeBigUInt64LE(BigInt(v));return b;};
  const str=s=>Buffer.concat([num(s.length,8),Buffer.from(s)]);
  const kv=(s,n)=>Buffer.concat([str(s),num(4),num(n)]);
  const shards=['first.gguf','second.gguf'];
  function shard(i){
    const name=i?'blk.0.ffn_down.weight':'token_embd.weight';
    const bytes=Buffer.concat([Buffer.from('GGUF'),num(3),num(1,8),num(3,8),kv('split.count',2),
      kv('split.no',i),kv('split.tensors.count',2),str(name),num(2),num(32,8),num(1,8),num(i?1:2),num(0,8)]);
    return {bytes,total:Math.ceil(bytes.length/32)*32+(i?64:18)};
  }
  const read=(name,start,n)=>{const {bytes,total}=shard(shards.indexOf(name));return {bytes:bytes.subarray(start,start+n),total};};
  const m=await readGGUF('fixture',shards,read);
  assert.equal(m.payloadBytes,82);assert.equal(m.tiedOutput,true);
  const single=(declared,type=39)=>{
    const bytes=Buffer.concat([Buffer.from('GGUF'),num(3),num(1,8),num(3,8),kv('split.count',0),
      kv('split.no',0),kv('split.tensors.count',declared),str('proj'),num(1),num(32,8),num(type),num(0,8)]);
    return {bytes,total:Math.ceil(bytes.length/32)*32+17};
  };
  const reader=parts=>(name,start,n)=>{
    const {bytes,total}=parts[shards.indexOf(name)];
    return {bytes:bytes.subarray(start,start+n),total};
  };
  const merged=await readGGUF('merged',[shards[0]],reader([single(1)]));
  assert.equal(merged.payloadBytes,17);
  assert.equal(merged.tensors[0].dtype,'MXFP4');
  await assert.rejects(readGGUF('merged',[shards[0]],reader([single(2)])),/split/);
  const header=Buffer.concat([Buffer.from('GGUF'),num(3),num(0,8),num(4,8),kv('split.count',2),
    kv('split.no',0),kv('split.tensors.count',1),str('general.architecture'),num(8),str('qwen3next')]);
  const first={bytes:header,total:Math.ceil(header.length/32)*32};
  const second=shard(1);
  second.bytes.writeUInt32LE(1,second.bytes.indexOf('split.tensors.count')+'split.tensors.count'.length+4);
  assert.equal((await readGGUF('split',shards,reader([first,second]))).payloadBytes,64);
  await assert.rejects(readGGUF('split',shards,reader([first,shard(1)])),/totals/);
  await assert.rejects(readGGUF('fixture',shards.slice(0,1),read),/split/);
  await assert.rejects(readGGUF('fixture',shards,()=>({bytes:Buffer.alloc(0),total:0})),/truncated/);
});

test('grouped sparse attention, bounded windows and routing count executions separately from reads',()=>{
  assert.deepEqual([2051,2052,2053].map(selectedTokens),[2051,2048,2049]);
  assert.equal(attentionSpan({kind:'sparse'},2050,3).reads,2051+2048+2049);
  assert.equal(attentionSpan({kind:'sliding',window:2048},2047,3).reads,6144);
  for(const [routing,distinct] of [['same',8],['half',12],['disjoint',16]]){
    assert.deepEqual(routes({experts:256},{routing,activeExperts:8},0,0,2,1),{executions:16,distinct});
  }
  assert.throws(()=>routes({experts:2},{routes:{0:[[1,1]]},activeExperts:2},0,0,1,1),/duplicate/);
});
test('speculation charges rejected steps and caps the final committed prefix',()=>{
  const w={cacheTokens:0,promptTokens:4096,chunk:2048,draftTokens:7};
  for(const [accepted,count,last] of [[0,127,1],[3,32,2],[7,16,2]]){
    const seq=steps({...w,accepted:[accepted],outputTokens:128}).slice(2);
    assert.equal(seq.length,count);assert.equal(seq.reduce((s,x)=>s+x.committed,0),127);
    assert.equal(seq[0].width,8);assert.equal(seq[0].rejected,7-accepted);
    assert.equal(steps({...w,accepted:[accepted],outputTokens:3}).at(-1).committed,last);
  }
  assert.equal(steps({...w,outputTokens:1}).length,2);
});
test('multi-slot Arcane capacity and wide verification eligibility',()=>{
  const a={q:true,active:8,experts:256,config:{},max:1048576};
  const work={runtime:'arcane',batch:8,quality:'balanced'};
  const h=hardware(engine);
  assert.throws(()=>normalize(work,a,h,true),/slot capacity/);
  for(const [batch,draftTokens,eligible] of [[2,3,false],[3,2,true],[8,7,true]]){
    const n=normalize({...work,batch,draftTokens,accepted:[0],slotLimit:8192},a,h,true);
    assert.equal(n.dispatch.wideXeBitEligible,eligible);
    assert.equal(n.dispatch.attention,'dense wide');
  }
  assert.equal(normalize({...work,slotLimit:8192,quality:'reference'},a,h,true).dispatch.wideXeBitEligible,false);
  assert.throws(()=>normalize({...work,batch:9,slotLimit:8192},a,h,true),/slots/);
});

test('offline replay rejects corrupted schedules and bounds exhaustively scheduled resource pairs',()=>{
  const resources=['compute','link'].map(id=>({id,unit:'bytes',unitsPerUs:1,evidence:'fixture'}));
  for(const same of [false,true])for(const serial of [false,true])for(const work of [1500,3000]){
    const graph={schema:'mlbottleneck.dependency-graph.v1',evidence:'fixture',resources,nodes:[
      {id:'a',dependencies:[],demands:{compute:work}},
      {id:'b',dependencies:serial?['a']:[],demands:{[same?'compute':'link']:5000}}]};
    const s=schedule(graph),expected=same||serial?5000+work:5000;
    assert.equal(s.upper,expected);assert(s.lower<=expected);
    const fake=structuredClone(s.timeline);fake[1].endUs-=1;
    assert.throws(()=>verifySchedule(graph,fake),/Capacity/);
  }
});
test('archived lab modes retain token and timing boundaries, cache hits and trial quality',()=>{
  const lab=labReplay(JSON.parse(fs.readFileSync(new URL('../data/lab-evidence.json',import.meta.url))));
  assert.deepEqual(lab[0].samples.map(s=>+s.tokS.toFixed(2)),[348.04,367.59,202.68]);
  const metrics=servingMetrics({prompt_tokens_sum:702464,cached_tokens_sum:534573,requests_ok:96,
    requests_total:96,errors:0,wall_s:12.5247,completion_tokens_sum:24576,agg_prefill_tok_s:103945.41});
  assert.equal(metrics.fresh,167891);assert.equal(+metrics.uncachedPrefillTokS.toFixed(2),24843.26);
  const report={id:'one',status:'conditional',opportunities:[{id:'trial'}],decode:{tokens:10,lowerUs:10,upperUs:11}};
  const run={id:'one',build:'test',deviceId:'B70',runId:'test1',phase:'decode',timing:'unprofiled',qualityPassed:true,tokens:10,wallUs:9};
  assert.equal(compareRun(report,run).status,'investigate');
  assert.equal(compareRun(report,{...run,timing:'profiled'}).status,'unmatched');
  const trial={workload:'one',candidate:'trial',kind:'simulated',runId:'r',build:'abc',qualityPassed:false,beforeUs:10,afterUs:5};
  assert.equal(rankExperiments(report,[trial])[0].rankUs,null);
  assert.throws(()=>rankExperiments(report,[trial,trial]),/duplicate/);
});

test('one-layer dense model matches direct matrix, causal pair and byte counts',()=>{
  const tensors=[];
  const weight=(name,rows,cols)=>{
    tensors.push({name:name+'.weight',shard:'a',offset:tensors.reduce((s,t)=>s+t.bytes,0),dtype:'F16',
      shape:[rows,cols],bytes:rows*cols*2});
  };
  weight('embed_tokens',16,4);
  for(const [key,n] of [['q',4],['k',2],['v',2],['o',4]])weight('layers.0.self_attn.'+key+'_proj',n,4);
  weight('layers.0.mlp.up_proj',8,4);weight('layers.0.mlp.gate_proj',8,4);weight('layers.0.mlp.down_proj',4,8);
  weight('lm_head',16,4);
  const m=inventory({model:'fixture',tensors,config:{model_type:'llama',hidden_size:4,num_attention_heads:2,
    num_key_value_heads:1,num_hidden_layers:1,vocab_size:16,intermediate_size:8,max_position_embeddings:16}});
  const h=hardware(engine);
  assert.equal(m.resident,544);
  for(let width=1;width<=5;width++){
    const w=normalize({promptTokens:width,outputTokens:1},m.a,h,false);
    const graph=buildStep(m,null,w,h,steps(w)[0],{fused:true,reuse:true});
    const sum=key=>graph.nodes.reduce((s,n)=>s+n[key],0);
    let expanded=128;
    for(let t=1;t<=width;t++)expanded+=2*(32+16+96)+16*t;
    assert.equal(sum('flops'),expanded);
    assert.equal(sum('weightBytes'),width*8+64+32+192+128);
    const {timeline,upper,lower}=schedule(graph);
    assert.equal(upper,lower);
    const corrupt=structuredClone(graph);
    corrupt.nodes[0].shape[0]=-1;
    assert.throws(()=>verifySchedule(corrupt,timeline),/shape/);
    corrupt.nodes[0].shape[0]=width+1;
    assert.throws(()=>verifySchedule(corrupt,timeline),/shape mismatch/);
    corrupt.nodes.shift();
    assert.throws(()=>verifySchedule(corrupt,timeline.slice(1)),/Missing operation/);
  }
});

test('B70 measurements replay without changing catalog hardware',()=>{
  const catalog=hardware(engine),h=b70LabProfile(engine);
  assert.equal(h.bandwidth,579.045);
  assert.equal(h.cache,24*2**20);
  assert.equal(h.launchUs,0.52);
  assert(Math.abs(h.links.host-25.7868)<0.001);
  assert(Math.abs(h.hostLinkUs-7.6214)<0.001);
  assert.deepEqual(hardware(engine,h.template,JSON.parse(JSON.stringify(h))),h);
  assert.deepEqual(hardware(engine),catalog);
});

test('Arcane single-card state, scratch and replay match the pinned Qwen4 allocations',()=>{
  const a={h:2048,heads:16,kv:2,hd:256,ff:512,experts:256,active:8,vocab:248320,max:1048576,q:true,
    layers:Array.from({length:40},(_,index)=>({index,kind:index%4===3?'sparse':'recurrent'})),
    config:{linear_num_value_heads:32,linear_num_key_heads:16,linear_key_head_dim:128,linear_value_head_dim:128,
      linear_conv_kernel_dim:4,hc_count:4,hc_lowrank:256,ple_layer_ids:[1],ple_embed_dim:2048,indexer_head_dim:128,
      indexer_n_heads:4,shared_expert_intermediate_size:512}};
  const sum=object=>Object.values(object).reduce((x,y)=>x+y,0);
  for(const draft of [false,true]){
    const w=normalize({runtime:'arcane'},a,hardware(engine),draft),layout=arcaneState(a,w);
    assert.equal(w.effectiveContext,8192);
    assert.equal(sum(layout.state)+sum(layout.kv),draft?343594496:250045952);
    assert.equal(sum(arcaneScratch(a,w,layout)),1006412912);
    assert.equal(layout.shortlistMap,draft?81920*4:0);
    const head=arcaneTensor({name:'lm_head.weight',dtype:'BF16',bytes:a.vocab*a.h*2},'head',a,w);
    assert.equal(head.bytes,540344320);
    if(!draft)continue;
    const seq=steps(w).filter(s=>s.phase==='decode');
    assert.equal(seq.length,32);
    assert.equal(seq.reduce((n,s)=>n+s.width-1,0),218);
    assert.equal(seq.filter(s=>s.width>s.committed).reduce((n,s)=>n+s.committed,0),124);
  }
});

test('wide verification requires every Arcane guard and 9..64 issued rows',()=>{
  const w={wide:true,wideEnabled:true,verifyScope:true,inOrder:true,quality:'balanced',devices:1,draftTokens:7};
  assert.deepEqual([8,9,64,65].map(n=>wideVerifyEligible(w,n)),[false,true,true,false]);
  for(const change of [{inOrder:false},{verifyScope:false},{wide:false},{wideEnabled:false},{devices:2},{quality:'reference'}])
    assert.equal(wideVerifyEligible({...w,...change},16),false);
});

test('independent replay rejects a lost transfer and scratch reuse before completion',()=>{
  const g={resources:[{id:'link/a',unitsPerUs:1},{id:'gpu',unitsPerUs:1}],nodes:[
    {id:'copy',dependencies:[],rank:0,to:1,transferBytes:5,scratchBytes:8,demands:{'link/a':5}},
    {id:'read',dependencies:['copy'],rank:1,scratchBytes:8,demands:{gpu:3}}]};
  const events=[{id:'copy',startUs:0,endUs:5},{id:'read',startUs:5,endUs:8}];
  assert.equal(verifySchedule(g,events),8);
  g.nodes[0].demands={};
  assert.throws(()=>verifySchedule(g,events),/transfer/);
  g.nodes[0].demands={'link/a':5};
  Object.assign(g.nodes[1],{dependencies:[],rank:0});
  assert.throws(()=>verifySchedule(g,[events[0],{...events[1],startUs:2}]),/scratch/);
});

test('runtime traffic counts slot writes and reads separately from packed size and DRAM counters',()=>{
  const packet=trafficBreakdown({packedBytes:21504000,weights:32768000,timeUs:100});
  assert.equal(packet.effectiveGBps,327.68);
  assert.equal(packet.dramBytes,null);
  const slots=64*1024*1024,output=16*1024*1024;
  const sample=trafficBreakdown({weights:1000000,writes:slots+output,reads:slots,timeUs:1200});
  assert.equal(sample.bytes,1000000+2*67108864+16777216);
  assert.equal(sample.dramBytes,null);
});
