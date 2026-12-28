// The SDK is the same engine the site runs, wrapped by scripts/build-sdk.mjs.
// `npm test` rebuilds dist/ first, so these tests exercise the shipped bundle.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { loadApp, loadSnapshot } from './load-index-app.mjs';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const distDir = path.join(repoRoot, 'dist');
const require = createRequire(import.meta.url);
const sdk = await import(pathToFileURL(path.join(distDir, 'mlbottleneck-engine.mjs')).href);

test('PLE readers only inspect headers, reject bad extents and keep core quantization independent', async () => {
  const engine = sdk.createEngine();
  const file = (header, size) => ({size, slice(start, end) {
    assert.equal(start, 0);
    assert.ok(end <= 4096);
    return new Blob([header.subarray(start, end)]);
  }});
  const buf = Buffer.alloc(4096);
  buf.write('XE4NGR1\0');
  [1,1,160003584,0,128,130].forEach((n,i) => buf.writeUInt32LE(n, 8 + 4*i));
  for (let i=0; i<16; i++) {
    buf.writeUInt32LE(10000000, 64 + 8*i);
    buf.writeUInt32LE(i * 10000000, 192 + 8*i);
  }
  const size = 4096 + 160003584 * 130;
  const ple = await engine.inspectPleFile(file(buf, size));
  assert.equal(ple.tableBytes, 20800465920);
  await assert.rejects(engine.inspectPleFile(file(buf, size - 1)), /truncated/);
  buf.writeUInt32LE(0, 64);
  await assert.rejects(engine.inspectPleFile(file(buf, size)), /head extent/);
  const req = {model:'qwen4_35b_a3b', hardware:'Intel Arc Pro B70', quantization:'GSQ-RCO IQ2_S', ple};
  const selected = engine.predict(req);
  assert.equal(selected.memory.hostLookupGB, 20.8);
  assert.equal(selected.memory.residentWeightsGB, 13.39);
  assert.equal(engine.measureModel(req).reference.memory.lookupTableGB, 40.96);
  assert.throws(() => engine.predict({...req, model:'qwen3.8_flash_next', quantization:'q4'}), /dimensions/);
  const gguf = Buffer.alloc(192);
  gguf.write('GGUF'); gguf.writeUInt32LE(3,4); gguf.writeUInt32LE(1,8);
  gguf.writeUInt32LE(27,24); gguf.write('per_layer_token_embd.weight',32);
  [2,160,0,320001536,0,20].forEach((n,i) => gguf.writeUInt32LE(n,59+i*4));
  const iq = await engine.inspectPleFile(file(gguf, 96 + 28800138240));
  assert.equal(iq.format,'IQ4_NL');
  assert.equal(iq.rowBytes,90);
  await assert.rejects(engine.inspectPleFile(file(gguf,192)), /truncated/);
  assert.throws(() => engine.predict({...req, ple:iq}), /dimensions/);
});

test('RCO reads count routed experts, shared tensors and the output projection separately', () => {
  const engine = sdk.createEngine();
  const request = {model:'qwen4_35b_a3b', quantization:'Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf'};
  const score = engine.scoreModel(request);
  assert.equal(score.activeWeightReadGB, (10078912512 * 8/256 + 1442927104 + 349634560)/1e9);
  assert.equal(score.mixedReads.total,2107527680);
  assert.equal(engine.scoreModel({...request,quantization:'Q4_K_M'}).mixedReads,null);
  for (const model of [request.model,'qwen3.8_flash_next']) {
    const formats = engine.listQuantFormats(model).filter(f=>f.label.startsWith('GSQ-RCO'));
    assert.equal(formats.length,4);
    for (const f of formats) {
      const x=engine.scoreModel({model,quantization:f.label}).mixedReads;
      assert.ok(x.experts>x.activeExperts && x.total>x.shared && x.total<x.experts);
    }
  }
});

test('storage separates cold reads, hot weights, page misses and streamed weights', () => {
  const engine=sdk.createEngine();
  const q={model:'qwen4_35b_a3b', hardware:'RTX 4090', quantization:'GSQ-RCO IQ3_S', pleFormat:'Q8_0'};
  const r=engine.compareStorage(q,{hitPercent:50,customGBps:2,customIOPS:10000});
  assert.equal(r.rowReads,16);
  assert.equal(r.rowBytes,136);
  assert.equal(r.misses,8);
  const drive=r.tiers.at(-1);
  assert.equal(drive.readFloorSeconds,r.checkpointGB/2);
  assert.ok(drive.lookupMs>=.8 && drive.lookupMs<.81);
  const hot=engine.compareStorage(q,{hitPercent:100});
  assert.equal(hot.tiers.at(-1).lookupMs,hot.tiers[1].lookupMs);
  assert.ok(hot.tiers.at(-1).decodeTokS>drive.decodeTokS);
  assert.throws(()=>engine.compareStorage(q,{hitPercent:101}),/Percentages/);
  const dense=engine.compareStorage({model:'llama3_8b', hardware:'RTX 4090'},{streamPercent:10});
  assert.equal(dense.misses,0);
  assert.ok(dense.tiers[1].decodeTokS>dense.tiers.at(-1).decodeTokS);
});

test('layer loops share weight residency, repeat KV and compute, and preserve the Inkling preset', () => {
  const engine=sdk.createEngine();
  const request={model:'qwen4_35b_a3b', hardware:'RTX 5090', quantization:'GSQ-RCO IQ3_S'};
  const normal=engine.predict(request);
  const looped=engine.predict({...request,layerLoop:{start:5,count:8,passes:3}});
  assert.equal(looped.synthetic.uniqueLayers,40);
  assert.equal(looped.synthetic.layerPasses,56);
  assert.equal(looped.memory.checkpointWeightsGB,normal.memory.checkpointWeightsGB);
  assert.equal(looped.synthetic.mixedReads.output,normal.synthetic.mixedReads.output);
  assert.ok(Math.abs(looped.synthetic.residentKvGB / normal.synthetic.residentKvGB - 1.4)<1e-6);
  assert.ok(looped.synthetic.prefillTFlops>normal.synthetic.prefillTFlops);
  assert.ok(looped.decode.tokensPerSecond<normal.decode.tokensPerSecond);
  assert.throws(()=>engine.predict({...request,layerLoop:{start:40,count:2,passes:2}}),/range/);
  const ink=engine.scoreModel({model:'inkling2_mini'});
  assert.equal(ink.layerPasses,48);
  assert.equal(ink.uniqueLayers,24);
  const raw={hidden_size:128,num_hidden_layers:4,num_attention_heads:4,num_key_value_heads:2,head_dim:32,
    layer_types:['full_attention','linear_attention','linear_attention','full_attention'],
    loop_config:{core_start:1,core_end:3,num_passes:3}};
  const model=engine.blueprintFromConfig(raw);
  const trace=engine.measureModel({model}).blueprint;
  assert.equal(trace.uniqueLayers,4);
  assert.equal(trace.numLayers,8);
  assert.equal(trace.linearLayers,6);
  assert.equal(trace.fullLayers,2);
  assert.equal(engine.scoreModel({model,layerLoop:{start:1,count:1,passes:1}}).layerPasses,4);
  assert.equal(engine.scoreModel({model:engine.blueprintFromConfig({...raw,loop_config:{...raw.loop_config,is_varloop:true}})}).layerPasses,4);
  assert.equal(engine.scoreModel({model:'inkling2_mini',layerLoop:{start:7,count:12,passes:1}}).layerPasses,24);
});

test('KV fit checks individual shards and P2P staging only changes multi-GPU traffic', () => {
  const engine=sdk.createEngine();
  const request={model:'qwen4_35b_a3b',hardware:{template:'RTX 4090',count:2},strategy:'tensor',runtime:'llama_cpp',quantization:'GSQ-RCO IQ3_S'};
  const result=engine.compareMemoryPaths(request);
  const [direct,host]=result.links;
  assert.ok(host.bandwidthGBps<direct.bandwidthGBps && host.decodeTokS<direct.decodeTokS);
  assert.equal(engine.predict({...request,transferMode:'host'}).decode.perUserTokensPerSecond,Number(host.decodeTokS.toFixed(2)));
  assert.equal(engine.compareMemoryPaths({...request,strategy:'data'}).links.length,0);
  const one={...request,hardware:'RTX 4090',strategy:'pipeline'};
  assert.deepEqual(engine.predict(one).decode,engine.predict({...one,transferMode:'host'}).decode);
  const {kv,maxContextTokens}=engine.compareMemoryPaths(one);
  const fp=kv.find(k=>k.mode==='bf16_kv'), small=kv.find(k=>k.mode==='fp8_kv');
  assert.ok(fp.kvGB>small.kvGB && fp.maxResidentTokens<small.maxResidentTokens);
  assert.ok(small.maxResidentTokens<=maxContextTokens);
  for (const delta of [0,1]) assert.equal(engine.predict({...one,outputTokens:1,promptTokens:fp.maxResidentTokens-1+delta,kvCacheCompression:fp.mode}).fits,!delta);
  assert.ok(engine.predict({...one,promptTokens:maxContextTokens}).synthetic.exceedsModelLimit);
});

test('image processing separates published processor limits and measured B70 cases from text', () => {
  const engine=sdk.createEngine();
  const request={model:'qwen4_35b_a3b',promptTokens:1024,outputTokens:128};
  const v=engine.analyzeVision(request,{width:1920,height:1080,count:2});
  const cases=['qwen4_35b_a3b','qwen3.5_4b','qwen3.8_27b','inkling2_mini','ornith_1.5_35b_a3b','lfm2_vl_1.6b']
    .flatMap(model=>engine.analyzeVision({model}).cases);
  assert.equal(cases.length,22);
  assert.deepEqual(engine.analyzeVision({model:'lfm2_vl_1.6b'}).cases.filter(r=>r.width===1024).map(r=>r.ocrRecall),[1,0]);
  for (const row of cases) {
    for (const key of ['width','height','tokens','encodeMs','imagesPerSecond','prefillMs','decodeTokS']) {
      assert.ok(Number.isFinite(row[key]) && row[key]>0, row.setup+' '+key);
    }
  }
  assert.equal(v.cases.find(r=>r.width===1920).encodeMs,529);
  assert.equal(v.estimate.tokensPerImage,2040);
  assert.equal(v.estimate.totalTokens,5232);
  assert.equal(v.maxImageTokens,16384);
  assert.ok(v.estimate.extraKvGB>0 && v.projectorGB>0.90);
  assert.equal(engine.analyzeVision(request,{width:8192,height:8192}).estimate.tokensPerImage,16384);
  assert.equal(engine.analyzeVision({model:'inkling2_mini'},{width:512,height:512}).estimate.tokensPerImage,169);
  assert.equal(engine.analyzeVision({model:'llama3_8b'},{width:512,height:512}).estimate,null);
});

test('lab runs preserve measured steps, distinct workloads and independent quantized draft sweeps', async () => {
  const snapshot = JSON.parse(fs.readFileSync(path.join(distDir, 'localmaxxing-snapshot.json'), 'utf8'));
  const engine = sdk.createEngine({snapshot});
  const runs = engine.listLabRuns();
  assert.equal(new Set(runs.map(r=>r.id)).size, runs.length);
  assert.equal(runs.filter(r=>r.workload).length,99);
  const oneCard=runs.filter(r=>r.suite==='uniform');
  const mtp={model:'qwen3.8_27b',hardware:'Intel Arc Pro B70',runtime:'vllm',quantization:'AutoRound INT4',speculation:{method:'mtp',tokens:4}};
  assert.equal(engine.predict(mtp).measured.labTuned.tokensPerSecond,92.21);
  assert.equal(engine.predict({...mtp,speculation:null}).measured.labTuned,null);
  assert.equal(oneCard.length,13);
  assert.equal(oneCard.find(r=>r.model==='gemma4_26b_a4b').outputTokens,68);
  assert.equal(oneCard.filter(r=>r.qualityStatus==='unresolved').length,5);
  assert.equal(runs.filter(r=>r.version==='1.7e').length,52);
  const [row] = engine.listLabRuns({model:qwen4.model});
  assert.equal(row.stepMs,732.68/53);
  assert.deepEqual([row.accepted,row.proposed,row.outputTokens],[202,325,256]);
  row.speculation.tokens=12;
  assert.equal(engine.listLabRuns({model:qwen4.model})[0].speculation.tokens,7);
  assert.deepEqual(engine.planArcaneWorkload({...qwen4,speculation:{...qwen4.speculation,draftModel:'other'}}),[]);
  assert.deepEqual(engine.planArcaneWorkload({...qwen4,transferMode:'host'}).map(r=>r.cards),[1]);

  const offline=()=>{throw Error('Unexpected network request')};
  const gguf=await engine.loadHuggingFaceModel('https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/blob/main/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf',offline);
  assert.equal(gguf.quantization,'UD-IQ2_XXS');
  const q={model:gguf.model.modelPreset,quantization:gguf.quantization,lookupPlacement:'ram',runtime:'llama_cpp',
      hardware:{template:'Intel Arc Pro B70',count:6},strategy:'expert',speculation:{method:'dspark',tokens:3}};
  const result=engine.predict(q);
  assert.equal(result.fits,true);
  assert.deepEqual([result.memory.hostLookupGB,result.memory.residentWeightsGB],[135.17,165.3]);
  assert.equal(engine.scoreModel(q).mixedReads.activeExperts,156881387520*6/384);
  assert.deepEqual(result.measured.draftSweep.map(r=>r.decodeTokS),[16.47,20.24,18.53,18.32]);
  for(const change of [{lookupPlacement:'device'},{batchSize:2},{kvCacheCompression:'fp8_kv'},{transferMode:'host'},{quantization:'q2'}])
    assert.equal(engine.predict({...q,...change}).measured.draftSweep,undefined);
  assert.ok(engine.recommendHardware({...q,hardware:undefined},{maxCards:6}).rows.some(r=>r.count===6 && r.fits && r.templates[0]===q.hardware.template));
  const bonsai=await engine.loadHuggingFaceModel('https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/blob/main/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf',offline);
  assert.equal(bonsai.quantization,'PTQ1_0');
  const b=engine.predict({...bonsai,hardware:q.hardware.template,runtime:'llama_cpp',speculation:{method:'mtp',tokens:3}});
  assert.equal(b.memory.modelSizeGB,5.99);
  assert.equal(b.synthetic.mixedReads.total,5704595456);
});

test('private calibration is scoped, ignores duplicates and keeps the optimized target fixed', () => {
  const e=sdk.createEngine();
  const req={model:'llama3_8b',hardware:'RTX 5090',quantization:'q4'};
  const runs=[100,110,120].map(decodeTokS=>e.createBenchmark(req,{decodeTokS,task:'code'}));
  const advice=e.adviseBenchmark(req,{decodeTokS:124,task:'code'},{runs});
  assert.equal(advice.forecast.predictedTokS,110);
  assert.equal(advice.forecast.source,'personal');
  assert.equal(advice.experiment.previousBestTokS,120);
  assert.ok(advice.experiment.estimatedTokS>124);
  assert.equal(advice.forecast.targetTokS,advice.run.targetTokS);
  const after=e.createBenchmark(req,{decodeTokS:135,task:'code',technique:'fused dequant'});
  const checked=e.evaluateExperiment(advice,after);
  assert.equal(checked.actualTokS,135);
  assert.equal(checked.predictedTokS,advice.experiment.estimatedTokS);
  assert.ok(checked.errorPercent<0);
  assert.throws(()=>e.evaluateExperiment(advice,e.createBenchmark(req,{decodeTokS:135,task:'prose'})),/single-change/);
  assert.equal(e.predictPersonal(req,{runs}).source,'engine');
  assert.equal(e.predictPersonal({...req,outputTokens:128},{runs,task:'code'}).source,'engine');
  const bad=e.createBenchmark(req,{decodeTokS:999999,task:'code'});
  assert.equal(e.predictPersonal(req,{task:'code',runs:[runs[0],runs[1],runs[0],bad]}).source,'engine');
  assert.equal(e.adviseBenchmark(req,{decodeTokS:999999}).experiment.stage,null);
  assert.throws(()=>e.createBenchmark(req),/positive/);
  const channels=runs.map((r,i)=>({owner:'lab'+i,runs:[r]}));
  const forecast=selected=>e.predictPersonal(req,{channels:selected,task:'code'});
  assert.equal(forecast(channels).communityTokS,110);
  assert.equal(forecast([...channels,channels[0]]).contributors,3);
  assert.equal(forecast([channels[0],channels[1],{owner:'LAB0',runs:[runs[2]]}]).source,'engine');
  assert.equal(forecast([channels[0],channels[1],{owner:'x',runs:[runs[0]]}]).source,'engine');
  assert.equal(forecast([channels[0],channels[1],{owner:'x',runs:[{...runs[2],decodeTokS:5}]}]).source,'engine');
});

test('one-change comparisons separate quantization from unrelated changes and summarize cross-model trials', () => {
  const e=sdk.createEngine(), runs=[];
  for (const model of ['llama3_8b','granite4.1_8b']) {
    const req={model,hardware:'RTX 5090',quantization:'q4'};
    const a=e.createBenchmark(req,{decodeTokS:80,build:'a'});
    const b=e.createBenchmark(req,{decodeTokS:100,build:'a',technique:'capture'});
    const c=e.createBenchmark({...req,quantization:'int8'},{decodeTokS:70,build:'a'});
    assert.equal(e.compareBenchmarks(a,b).measuredPercent,25);
    assert.deepEqual(e.compareBenchmarks(a,c).changes,['quantization']);
    assert.equal(e.compareBenchmarks(b,c).comparable,false);
    runs.push(a,b);
  }
  const {changes,techniques}=e.optimizationHistory([...runs,...runs]);
  assert.equal(changes.length,2);
  assert.equal(techniques[0].models.length,2);
  assert.equal(techniques[0].improved,2);
  assert.equal(techniques[0].medianPercent,25);
});

test('automatic benchmark formats retain per-user units and distinguish generation from prompt rate', () => {
  const e=sdk.createEngine();
  const fallback={model:'llama3_8b',hardware:'RTX 5090'};
  const llama=e.importBenchmark([{n_prompt:512,n_gen:0,avg_ts:1250},
    {n_prompt:0,n_gen:128,avg_ts:126,model_filename:'weights-Q4_K_M.gguf'}],fallback);
  assert.equal(llama.run.decodeTokS,126);
  assert.equal(llama.run.setup.quantization,'Q4_K_M');
  assert.throws(()=>e.parseBenchmark({n_prompt:128,n_gen:64,avg_ts:180}),/generation only/);
  const timings=e.parseBenchmark('prompt eval time = 40 ms / 256 tokens ( 6400 tokens per second)\neval time = 2000 ms / 128 runs ( 64 tokens per second)');
  assert.equal(timings.measurement.decodeTokS,64);
  assert.equal(timings.measurement.prefillTokS,6400);
  const ollama=e.importBenchmark({eval_count:120,eval_duration:2000000000,prompt_eval_count:80,prompt_eval_duration:40000000},fallback);
  assert.equal(ollama.run.decodeTokS,60);
  assert.equal(ollama.run.prefillTokS,2000);
  assert.equal(ollama.run.setup.runtime,'ollama');
  assert.throws(()=>e.parseBenchmark({output_throughput:700}), /Aggregate/);
  const vllm=e.importBenchmark({mean_tpot_ms:20,mean_ttft_ms:60,output_throughput:700,output_lens:[64,64]},fallback);
  assert.equal(vllm.run.decodeTokS,50);
  assert.equal(vllm.run.ttftMs,60);
  assert.equal(vllm.run.setup.output,64);
  assert.throws(()=>e.parseBenchmark({eval_count:12,eval_duration:0}),/positive/);
});

test('all bundled lab samples import independently without becoming personal training data', () => {
  const e=sdk.createEngine({snapshot:JSON.parse(fs.readFileSync(path.join(distDir,'localmaxxing-snapshot.json'),'utf8'))});
  const rows=e.listLabRuns();
  assert.ok(rows.length>100);
  for (const row of rows) {
    const {run,request,warnings}=e.importBenchmark(row);
    assert.equal(run.setup.runtime,row.runtime);
    assert.equal(run.setup.hardware.length,row.cards);
    assert.equal(run.setup.prompt,row.promptTokens);
    assert.equal(run.setup.users,row.batchSize);
    assert.equal(run.decodeTokS,row.decodeTokS);
    assert.equal(run.source,'B70 lab');
    if (request.runtime!==row.runtime) assert.match(warnings[0],/estimate/);
    assert.equal(e.summarizeBenchmarks([run]).usableRuns,0);
  }
});

test('shopping uses a hard price and memory limit with separate ideal and realistic rankings', () => {
  const e=sdk.createEngine();
  const options={workload:'large',budgetUSD:2000,maxCards:4,prices:{'Intel Arc Pro B70':949,'RTX 5090':1999}};
  const offers=e.shopHardware(options);
  assert.equal(offers.length,1);
  assert.equal(offers[0].costUSD,1898);
  assert.ok(offers[0].expectedTokS>0 && offers[0].expectedTokS<=offers[0].idealTokS);
  assert.equal(e.shopHardware({...options,maxCards:1}).length,0);
  assert.equal(e.shopHardware({...options,budgetUSD:1897}).length,0);
  const fastest=e.shopHardware({...options,workload:'dense',rankBy:'expected'});
  assert.ok(fastest.length>=2 && fastest.every((r,i)=>!i || r.expectedTokS<=fastest[i-1].expectedTokS));
  assert.throws(()=>e.shopHardware({...options,budgetUSD:-1}),/budget/);
});

test('GPU value uses the physical ceiling, total price and resident memory for each workload', () => {
  const engine = sdk.createEngine();
  const prices = { 'Intel Arc Pro B70': 949, 'RTX 5090': 1999 };
  const rows = engine.rankHardwareValue({prices});
  assert.ok(rows[0].perThousandUSD >= rows[1].perThousandUSD);
  for (const r of rows) {
    const p = engine.predict({model:r.model, hardware:r.template, quantization:'q4', runtime:'llama_cpp',
      strategy:'pipeline', promptTokens:4096, outputTokens:128});
    assert.equal(+r.idealTokS.toFixed(2), p.ceiling.physicalTokensPerSecond);
    assert.equal(r.perThousandUSD, r.idealTokS * 1000 / prices[r.template]);
  }
  const large = {workload:'large', prices:{'Intel Arc Pro B70':949}};
  const [single] = engine.rankHardwareValue(large);
  assert.equal(single.fits,false);
  assert.equal(single.perThousandUSD,null);
  const [dual] = engine.rankHardwareValue({...large,cards:2});
  assert.ok(dual.fits && dual.idealTokS>0);
  assert.equal(dual.costUSD,1898);
  const comparison = {workload:'qwen3_30b_a3b',prices:{'Intel Arc Pro B60':999.99,'RTX 5070':899}};
  const auto = engine.rankHardwareValue({...comparison,cards:'auto'});
  assert.equal(auto.length,2);
  for (const [template,cards] of [['Intel Arc Pro B60',1],['RTX 5070',2]]) {
    const row=auto.find(r=>r.template===template);
    assert.equal(row.model,comparison.workload);
    assert.equal(row.cards,cards);
    assert.ok(row.fits);
    assert.deepEqual(row,engine.rankHardwareValue({...comparison,cards}).find(r=>r.template===template));
  }
  assert.deepEqual(engine.shopHardware({...comparison,maxCards:'auto',budgetUSD:1797.99}).map(r=>r.template),['Intel Arc Pro B60']);
  assert.equal(engine.shopHardware({...comparison,maxCards:'auto',budgetUSD:1798}).length,2);
  const [vision] = engine.rankHardwareValue({prices, workload:'vision'});
  assert.equal(vision.visualTokens,1024);
  assert.ok(vision.projectorGB>0);
  const long = {workload:'qwen4_35b_a3b',prices:{'RTX 5090':1999},promptTokens:1000000};
  assert.equal(engine.rankHardwareValue({...long,cards:'auto'})[0].cards,2);
  const [q4] = engine.shopHardware({...long,kvCacheCompression:'q4_kv',maxCards:'auto',budgetUSD:1999});
  assert.equal(q4.cards,1);
  const plan = engine.predict({model:long.workload,hardware:q4.template,quantization:'q4',runtime:'llama_cpp',
    strategy:'pipeline',promptTokens:long.promptTokens,outputTokens:128,kvCacheCompression:'q4_kv'});
  assert.equal(+q4.idealTokS.toFixed(2),plan.ceiling.physicalTokensPerSecond);
  assert.throws(()=>engine.rankHardwareValue({...long,kvCacheCompression:'invalid'}),/KV cache/);
  assert.throws(()=>engine.rankHardwareValue({...long,workload:'large'}),/context/);
  assert.throws(()=>engine.rankHardwareValue({...long,workload:'vision',promptTokens:1048576-1024-127}),/context/);
  assert.doesNotThrow(()=>engine.rankHardwareValue({...long,workload:'vision',promptTokens:1048576-1024-128}));
  assert.throws(()=>engine.rankHardwareValue({prices:{'RTX 4090':0}}), /positive/);
  assert.throws(()=>engine.rankHardwareValue({prices,promptTokens:99999999}), /context/);
});

test('journal compares per-user decode to the prediction and isolates setup changes from build notes', () => {
  const engine = sdk.createEngine();
  const req = {model:'llama3_8b',hardware:'RTX 5090',runtime:'llama_cpp',quantization:'q4',batchSize:2};
  const m = {decodeTokS:80, task:'prose',ttftMs:131,github:'https://github.com/example/run?ignored'};
  const run = engine.createBenchmark(req,m);
  const {ceiling} = engine.predict(req);
  assert.equal(+run.targetTokS.toFixed(2),ceiling.optimizedTokensPerSecond);
  assert.equal(+run.expectedTokS.toFixed(2),ceiling.expectedTokensPerSecond);
  assert.equal(run.targetPercent,8000/run.targetTokS);
  assert.equal(run.github,'https://github.com/example/run');
  assert.deepEqual(run.setup,engine.createBenchmark(req,{...m,decodeTokS:90,build:'v2'}).setup);
  for (const change of [{promptTokens:123},{quantization:'int8'},{hardware:'RTX 4090'},
      {transferMode:'host'}, {hardware:{template:'RTX 5090',sustainedBandwidthGBps:900}},
      {model:{preset:'llama3_8b',decodeOverheadMs:0.3}}]) {
    assert.notDeepEqual(engine.createBenchmark({...req,...change},m).setup,run.setup);
  }
  const matches = [0.6,0.9,0.8,2].map(factor=>engine.createBenchmark(req,{...m,decodeTokS:run.expectedTokS*factor}));
  const stats = engine.summarizeBenchmarks(matches);
  assert.equal(stats.usableRuns,3);
  assert.ok(Math.abs(stats.expectedRatio-0.8)<1e-6);
  assert.equal(engine.summarizeBenchmarks(matches.slice(0,2)).expectedRatio,null);
  assert.throws(()=>engine.summarizeBenchmarks([run,run]), /distinct/);
  assert.throws(()=>engine.summarizeBenchmarks([run,engine.createBenchmark(req,{...m,task:'code'})]), /single setup/);
  const privateHardware = {name:'private host', memoryGB:32,localBandwidthGBps:800};
  const custom = engine.createBenchmark({...req, hardware:privateHardware,
    speculation:{method:'draft_model',draftModel:'/private/model.gguf'}},m);
  assert.doesNotMatch(JSON.stringify(custom.setup),/private/);
  assert.throws(()=>engine.createBenchmark(req,{decodeTokS:-1}),/positive/);
  assert.throws(()=>engine.createBenchmark(req,{...m,github:'https://example.com/'}),/github/);
});

test('publishing sends one selected run, preserves channel history and respects a revision conflict', async () => {
  const engine = sdk.createEngine();
  const req = {model:'llama3_8b',hardware:'RTX 5090'};
  const run = engine.createBenchmark(req,{decodeTokS:120,notes:'selected'});
  const other = engine.createBenchmark(req,{decodeTokS:115,notes:'private'});
  const owner = 'demo', repo = owner+'/mlbottleneck-runs', sha = 'a'.repeat(40);
  let channel, writes=0;
  async function mock(url, options={}) {
    const route = new URL(url).pathname;
    if (route==='/oauth/userinfo') return Response.json({preferred_username:owner});
    if (route==='/api/datasets/'+repo) return channel ? Response.json({id:repo,sha}) : new Response(null,{status:404});
    if (route==='/datasets/'+repo+'/raw/'+sha+'/runs.json') return Response.json(channel);
    assert.equal(options.method,'POST');
    assert.equal(options.headers.Authorization,'Bearer test');
    writes++;
    if (route==='/api/repos/create') {
      const body=JSON.parse(options.body);
      assert.equal(body.private,false);
      assert.equal(body.type,'dataset');
      channel=JSON.parse(Buffer.from(body.files[0].content,'base64'));
      return Response.json({});
    }
    assert.equal(route,'/api/datasets/'+repo+'/commit/main');
    const [header,file]=options.body.trim().split('\n').map(line=>JSON.parse(line));
    assert.equal(header.value.parentCommit,sha);
    const candidate=JSON.parse(Buffer.from(file.value.content,'base64'));
    assert.deepEqual(candidate.runs,[run,other]);
    assert.deepEqual(candidate.likes,channel.likes);
    return new Response(null,{status:409});
  }
  await assert.rejects(engine.publishBenchmark(run,'',mock),/Sign in/);
  await engine.publishBenchmark({...run,internal:other},'test',mock);
  assert.deepEqual(channel.runs,[run]);
  channel.likes.push('demo/'+run.id);
  await assert.rejects(engine.publishBenchmark(run,'test',mock),/already public/);
  await assert.rejects(engine.publishBenchmark(other,'test',mock),/changed/);
  assert.equal(writes,2);
  assert.deepEqual((await engine.getBenchmarkChannel(owner,mock)).runs,[run]);
});

test('Hub model pages load offline and GGUF pages use the base config and selected file', async () => {
  const engine = sdk.createEngine();
  const offline = () => { throw Error('Unexpected network request'); };
  const local = await engine.loadHuggingFaceModel('https://huggingface.co/Qwen/Qwen3-14B/tree/main?x=1', offline);
  assert.equal(local.model.modelPreset, 'Qwen/Qwen3-14B');
  const xe = await engine.loadHuggingFaceModel('https://huggingface.co/SergiioB/Qwen4-35B-A3B-XeBit4', offline);
  assert.equal(xe.model.modelPreset, 'qwen4_35b_a3b');
  assert.equal(xe.quantization,'XeBit4');
  assert.equal(engine.predict({...xe,hardware:'Intel Arc Pro B70'}).memory.hostLookupGB,40.96);
  const group = 'https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF';
  assert.equal((await engine.loadHuggingFaceModel(group,offline)).quantization,null);
  assert.equal((await engine.loadHuggingFaceModel(group+'/blob/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_S.gguf',offline)).quantization,'GSQ-RCO IQ3_S');
  const requests = [];
  const file = await engine.loadHuggingFaceModel('https://huggingface.co/org/example-GGUF/blob/main/example-Q4_K_M.gguf?download=true', async url => {
    requests.push(url);
    return { ok: url.includes('/api/models/'), json: async () => ({ cardData: { base_model: 'Qwen/Qwen3-14B' } }) };
  });
  assert.deepEqual(requests, ['https://huggingface.co/api/models/org/example-GGUF', 'https://huggingface.co/org/example-GGUF/resolve/main/config.json']);
  // Another repository has a verified Q4_K_M for this base. An unrelated
  // conversion can establish only the family, never its exact tensor sizes.
  assert.equal(file.quantization, 'q4');
  assert.ok(!engine.scoreModel(file).mixedReads);
  const generic=await engine.loadHuggingFaceModel('https://huggingface.co/org/example-GGUF/blob/main/example-Q6_K.gguf',
    async url=>({ok:url.includes('/api/models/'),json:async()=>({cardData:{base_model:'Qwen/Qwen3-14B'}})}));
  assert.equal(generic.quantization,'Q6_K');
  assert.deepEqual(file.model, local.model);
  await assert.rejects(engine.loadHuggingFaceModel('https://elsewhere.invalid/org/model', offline), /model page/);
  await assert.rejects(engine.loadHuggingFaceHardware('../foo', offline), /username/);
  await assert.rejects(engine.loadHuggingFaceHardware('owner', async () => ({ ok: true, json: async () => ({}) })), /No public/);
});

test('Hub hardware preserves counts and actual memory, and skips unknown or ambiguous SKUs', async () => {
  const engine = sdk.createEngine();
  const result = await engine.loadHuggingFaceHardware('https://huggingface.co/demo/', async url => {
    assert.equal(url, 'https://huggingface.co/api/users/demo/overview');
    return { ok: true, json: async () => ({ hardwareItems: [
      { sku: ['GPU','NVIDIA','RTX 4090'], num: 2, mem: 24 },
      { sku: ['GPU','NVIDIA','RTX 4090 Laptop GPU'], mem: 16 },
      { sku: ['GPU','Intel','Arc Pro B70'], num: 1, mem: 32, isPrimary: true },
      { sku: ['GPU','AMD','Radeon RX 7900 XTX'], mem: 24 },
      { sku: ['Apple Silicon','-','Apple M4 Max'], mem: 48 },
      { sku: ['GPU','NVIDIA','GB10'], mem: 128 },
      { sku: ['GPU','AMD','Ryzen AI Max+ 395'], mem: 128 }
    ] }) };
  });
  assert.deepEqual(result.hardware.map(d => d.template), ['Intel Arc Pro B70','RTX 4090','RX 7900 XTX','Mac M4 Max (128)','NVIDIA DGX Spark (GB10)','AMD Strix Halo (Ryzen AI Max+ 395)']);
  assert.equal(result.hardware[1].count, 2);
  assert.equal(result.hardware[3].memoryGB, 48);
  assert.deepEqual(result.unmatched, ['NVIDIA RTX 4090 Laptop GPU']);
});

test('hardware search respects inventory, context, latency and per-user throughput', () => {
  const engine = sdk.createEngine();
  const request = { model:'Qwen/Qwen3-14B', quantization:'Q4_K_M', batchSize:2, hardware:['RTX 3090','RTX 4090','Intel Arc Pro B70'] };
  const { rows } = engine.recommendHardware(request, { targetTokS:1 });
  assert.equal(rows.filter(r => r.count === 1).length, 3);
  assert.equal(rows.filter(r => r.count > 1).length, 1);
  assert.ok(rows.every(r => r.owned && r.meetsTarget));
  for (const r of rows) {
    const result = engine.predict({ ...request, hardware:r.templates, strategy:r.strategy });
    assert.equal(+r.expectedTokS.toFixed(2),result.ceiling.expectedTokensPerSecond);
    assert.equal(+r.ttftSeconds.toFixed(3),result.prefill.timeToFirstTokenSeconds);
  }
  assert.ok(engine.recommendHardware(request, { maxCards:1, maxTTFTSeconds:0.001 }).rows.every(r => !r.meetsTarget && r.count === 1));
  assert.match(engine.recommendHardware({ ...request, promptTokens:50000 }).reason, /context/);
  const shopping = engine.recommendHardware({model:request.model}, { maxCards:1, targetTokS:1 });
  assert.ok(shopping.rows.some(r => r.meetsTarget && !r.owned));
  assert.ok(shopping.rows.filter(r => r.meetsTarget).every(r => r.fits && r.memoryGB >= shopping.rows[0].memoryGB));
});

test('simulating faster kernels preserves overlap, per-user units and topology', () => {
  const engine = sdk.createEngine();
  const request = { model:'Qwen/Qwen3-14B', hardware:'RTX 4090', quantization:'Q4_K_M' };
  for (const hardware of ['RTX 4090', ['RTX 4090','RTX 3090']]) {
    const req = { ...request, hardware };
    const same = engine.simulateOptimizations(req,1);
    assert.equal(+same.baselineTokS.toFixed(2),engine.predict(req).ceiling.expectedTokensPerSecond);
    assert.ok(same.trials.every(t => Math.abs(t.savedMsPerToken) < 1e-8));
  }
  const sim = engine.simulateOptimizations(request,2);
  assert.ok(sim.trials.find(t => t.stage === 'weights').savedMsPerToken > 0);
  assert.ok(Math.abs(sim.trials.find(t => t.stage === 'gemm').savedMsPerToken) < 1e-8);
  assert.throws(() => engine.simulateOptimizations(request,0), /Speedup/);
});

test('dedicated drafting accounts for placement and link cost and keeps lab runs distinct', () => {
  const engine = sdk.createEngine({ snapshot: JSON.parse(fs.readFileSync(path.join(distDir,'localmaxxing-snapshot.json'),'utf8')) });
  const q = { model:'qwen4_35b_a3b', hardware:{template:'Intel Arc Pro B70',count:2}, quantization:'XeBit4', speculation:{method:'dflash',tokens:7} };
  const slow = engine.recommendHardware(q,{linkLatencyUs:500}).draftLayouts[0];
  const result = engine.recommendHardware(q);
  const split = result.draftLayouts[0];
  assert.ok(split.memoryGB > 0.79 && split.engineTokS > slow.engineTokS && split.transferMs < slow.transferMs);
  assert.ok(!split.targets.includes(split.draft));
  assert.equal(engine.recommendHardware({...q,batchSize:2}).draftLayouts.length,0);
  assert.equal(engine.recommendHardware({...q,speculation:{method:'mtp'}}).draftLayouts.length,0);
  assert.equal(engine.recommendHardware(q,{maxCards:1}).draftLayouts.length,0);
  assert.equal(engine.planArcaneWorkload(q,{targetTokS:300}).find(r => r.meetsTarget).cards,2);
  assert.equal(engine.planArcaneWorkload(q,{targetTokS:300,workload:'code'})[0].meetsTarget,true);
  assert.ok(engine.planArcaneWorkload(q,{targetTokS:300,workload:'all'}).every(r => !r.meetsTarget));
  assert.equal(engine.planArcaneWorkload({...q,quantization:'Q4_K_M'}).length,0);
  const mixed = { ...q, hardware:['RTX 3090','RTX 4090'], model:'Qwen/Qwen3-14B', quantization:'Q4_K_M', speculation:{method:'draft_model',draftRatio:.01} };
  const layouts = engine.recommendHardware(mixed).draftLayouts;
  assert.equal(layouts.length,2);
  assert.ok(layouts.find(r => r.draft===1).draftMs < layouts.find(r => r.draft===0).draftMs);
});

test('published config blueprints resolve offline and retain their sources', () => {
  const engine = sdk.createEngine({ snapshot: JSON.parse(fs.readFileSync(path.join(distDir, 'localmaxxing-snapshot.json'), 'utf8')) });
  const models = engine.listModels().filter(model => model.specStatus === 'derived' && model.key === model.hfId);
  assert.ok(models.length > 200);
  for (const model of models) {
    assert.ok(model.specSourceUrl.startsWith('https://huggingface.co/' + model.hfId + '/blob/'));
    const score = engine.scoreModel({ model: model.key, quantization: 'Q4_K_M' });
    assert.ok(score.totalReadGB > 0 && score.residentKvGB >= score.kvReadGB && score.decodeGFlops > 0, model.key);
    assert.ok(Number.isFinite(score.tokensPerTB), model.key);
  }
  const request = { model: 'Qwen/Qwen3-14B', hardware: 'RTX 4090', quantization: 'Q4_K_M' };
  const prediction = engine.predict(request);
  assert.equal(engine.measureModel(request).blueprint.totalParamsB, 14.7683072);
  assert.equal(prediction.ceiling.peers, 0);
  assert.equal(prediction.ceiling.correctionFactor, 1);
  assert.equal(prediction.ceiling.confidence, 'uncalibrated');
  assert.deepEqual(prediction.synthetic, engine.scoreModel(request));
  assert.deepEqual(prediction.synthetic, engine.scoreModel({ ...request, model: 'Qwen3-14B' }));
});

test('cold target traffic and quant break-even time have separate units', () => {
  const engine = sdk.createEngine();
  const model = { totalParamsB: 1, hiddenSize: 256, numHeads: 4, numKVHeads: 2, numLayers: 8, contextLength: 131072 };
  const request = { model, promptTokens: 960, outputTokens: 128, quantization: '4 bpw' };
  const bytesPerPosition = 8 * 2 * 64 * 2 * 2;
  const score = engine.scoreModel(request);
  assert.equal(score.activeWeightReadGB, 0.5);
  assert.equal(score.kvReadGB, bytesPerPosition * 1024 / 1e9);
  assert.equal(score.residentKvGB, bytesPerPosition * 1088 / 1e9);
  assert.equal(score.tokensPerTB, 1000 / (0.5 + score.kvReadGB));
  assert.equal(score.kvCrossoverTokens, Math.ceil(5e8 / bytesPerPosition));
  assert.deepEqual(score, engine.scoreModel({ ...request, batchSize: 8, speculation: { method: 'dflash' } }));
  const windowed = engine.scoreModel({ ...request, model: { ...model, attentionMechanism: 'sliding_window', fullAttentionLayers: 0, slidingWindow: 1024 } });
  assert.equal(windowed.kvCrossoverTokens, null);
  const [base, trial] = engine.compareQuantizations({ ...request, hardware: 'Intel Arc Pro B70' }, ['4 bpw', '3.5 bpw']);
  assert.equal(base.deltaMsPerToken, 0);
  assert.ok(trial.trafficSpeedup > 1 && trial.trafficSpeedup < 4 / 3.5);
  assert.equal(trial.deltaMsPerToken, 1000 / base.expectedDecodeTokS - 1000 / trial.expectedDecodeTokS);
});

test('block schedules, mixed global heads and gated projections survive config import', () => {
  const engine = sdk.createEngine();
  const config = { model_type: 'nemotron_h', num_hidden_layers: 52, hidden_size: 2688, num_attention_heads: 32,
    num_key_value_heads: 2, head_dim: 128, moe_intermediate_size: 1856, n_routed_experts: 128, num_experts_per_tok: 6,
    hybrid_override_pattern: 'MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME' };
  const n = engine.blueprintFromConfig(config, { safetensors: { total: 31577937344 } });
  assert.equal(n.fullAttentionLayers, 6);
  assert.equal(n.activeParamsB, (31577937344 - 23 * 122 * 2 * 2688 * 1856) / 1e9);
  const model = engine.blueprintFromConfig({ hidden_size: 2816, num_hidden_layers: 30, num_attention_heads: 16,
    head_dim: 256, num_key_value_heads: 8, global_head_dim: 512, num_global_key_value_heads: 2,
    sliding_window: 1024, sliding_window_pattern: 6 });
  const b = engine.measureModel({ model, promptTokens: 4000, outputTokens: 96 }).blueprint;
  assert.equal(b.bf16.residentKvBytes, 4 * (25 * 1024 * 256 * 8 + 5 * 4096 * 512 * 2));
  const q = engine.blueprintFromConfig({ model_type: 'qwen3_5_moe_text', num_hidden_layers: 40,
    hidden_size: 2048, vocab_size: 248320, num_attention_heads: 16, num_key_value_heads: 2, head_dim: 256,
    num_experts: 256, num_experts_per_tok: 8, moe_intermediate_size: 512, shared_expert_intermediate_size: 512,
    attn_output_gate: true, linear_num_key_heads: 16, linear_num_value_heads: 32, linear_key_head_dim: 128,
    linear_value_head_dim: 128, layer_types: Array.from({ length: 40 }, (_, i) => i % 4 === 3 ? 'full_attention' : 'linear_attention')
  }, { safetensors: { total: 35951822704 } });
  assert.ok(q.activeParamsB > 2.9 && q.activeParamsB < 3.1);
  assert.ok(Math.abs(q.activeParamsB - q.prefillActiveParamsB - 2048 * 248320 / 1e9) < 1e-9);
});

const qwen4 = {
  model: 'Qwen4-35B-A3B', hardware: 'Intel Arc Pro B70', quantization: 'XeBit4',
  speculation: { method: 'DFlash-2', tokens: 7 }, promptTokens: 128000, outputTokens: 192
};

test('blueprints measure one unquantized target separately from the chosen checkpoint and draft', () => {
  const engine = sdk.createEngine();
  const model = engine.blueprintFromConfig({ text_config: {
    model_type: 'qwen4_moe_text', hidden_size: 2048, num_hidden_layers: 40,
    num_experts: 256, num_experts_per_tok: 8, ngram_vocab_size_base: 10000000
  } });
  const { blueprint: b, reference, selected } = engine.measureModel({ ...qwen4, model });
  const standalone = engine.measureModel({ model: qwen4.model, promptTokens: 128000, outputTokens: 192 });
  assert.deepEqual(standalone, { blueprint: b, reference: null, selected: null });
  assert.equal(b.bf16.checkpointGB, 113.646523686);
  assert.equal(b.bf16.lookupGB, 40.960917504);
  assert.deepEqual([b.activeParamsB, b.linearLayers, b.sparseLayers, b.sparseBudget], [3, 30, 10, 2048]);
  const kv = (tokens, depth) => 10 * (tokens * 2 * 256 * 2 * 2 + Math.ceil(depth / 4) * 128 * 2);
  assert.equal(b.bf16.residentKvBytes, kv(128192, 128192));
  assert.equal(b.bf16.decodeKvReadBytes, kv(2048, 128096));
  assert.ok(b.prefillFlops > 6e9 * b.promptTokens && b.decodeFlopsPerToken > 6e9);
  assert.equal(reference.config.quantization, 'bfloat16');
  assert.equal(reference.config.speculation, null);
  assert.equal(reference.fits, false);
  assert.equal(selected.fits, true);
  assert.equal(selected.memory.hostLookupGB, 40.96);
  assert.equal(selected.memory.modelSizeGB, 21.56);
  assert.equal(selected.arcane, null);
  assert.equal(engine.measureModel({ model: 'MiniCPM5-2B' }).blueprint.totalParamsB, 2.51675648);
  assert.throws(() => engine.measureModel({ model: { ...model, sparseAttention: { ...model.sparseAttention, groupSize: 0 } } }), /groupSize/);
});

test('Arcane reports prompt-specific measurements and bounded interpolation only on matching hardware', () => {
  const snapshot = JSON.parse(fs.readFileSync(path.join(distDir, 'localmaxxing-snapshot.json'), 'utf8'));
  const engine = sdk.createEngine({ snapshot });
  const result = engine.predict(qwen4);
  const { modes } = result.arcane;
  assert.deepEqual(modes.map(row => row.lossy), [false, true, true]);
  assert.deepEqual(modes.map(row => row.short.decodeTokS.toFixed(1)), ['306.1', '333.2', '387.1']);
  assert.equal(modes[0].short.prefillTokS.toFixed(1), '1003.9');
  assert.deepEqual(modes[0].short.samples.map(s => s.decodeTokS), [348.04, 367.59, 202.68]);
  assert.equal(modes[0].atPrompt.source, 'measured');
  assert.equal(modes[0].atPrompt.decodeTokS, 278.3);
  assert.equal(modes[2].atPrompt, null);
  const rate = promptTokens => engine.predict({ ...qwen4, promptTokens }).arcane.modes[0].atPrompt;
  const middle = rate(20480);
  assert.equal(middle.source, 'interpolated');
  assert.ok(Math.abs(middle.decodeTokS - 2 / (1 / rate(8192).decodeTokS + 1 / rate(32768).decodeTokS)) < 1e-8);
  assert.equal(rate(4096), null);
  assert.equal(rate(131072), null);
  for (const change of [
    { hardware: 'RTX 5090' }, { hardware: { template: qwen4.hardware, localBandwidthGBps: 700 } },
    { batchSize: 2 }, { lookupPlacement: 'device' }, { speculation: null }, { quantization: 'XeBit4.9' },
    { speculation: { method: 'dflash', tokens: 3 } }, { model: { preset: qwen4.model, numLayers: 32 } }
  ]) assert.equal(engine.predict({ ...qwen4, ...change }).arcane, null, JSON.stringify(change));
  assert.deepEqual(result.ceiling, sdk.createEngine({ snapshot: { ...snapshot, labCases: [] } }).predict(qwen4).ceiling);
  assert.equal(engine.predict({ ...qwen4, kvCacheCompression: 'q8_kv' }).measured.labTuned, null);
});

test('format comparisons and workload sweeps agree with per-request projections', () => {
  const engine = sdk.createEngine({ snapshot: JSON.parse(fs.readFileSync(path.join(distDir, 'localmaxxing-snapshot.json'), 'utf8')) });
  const profiles = engine.listQuantFormats(qwen4.model).filter(row => row.coreGB);
  assert.equal(profiles.length, 33);
  const rows = engine.compareQuantizations(qwen4, profiles.map(row => row.label));
  assert.deepEqual(rows.filter(row => row.arcane).map(row => row.label), ['XeBit4', 'GSQ-RCO IQ3_S', 'UD-Q4_K_XL']);
  for (const [i, row] of rows.entries()) {
    assert.equal(row.deviceWeightsGB, profiles[i].coreGB);
    assert.equal(row.hostLookupGB, profiles[i].lookupGB);
    assert.ok(row.expectedDecodeTokS > 0 && row.expectedDecodeTokS <= row.physicalDecodeTokS);
  }
  const request = { ...qwen4, hardware: 'RTX 5090', quantization: 'UD-IQ4_XS', promptTokens: 12345 };
  assert.ok(!engine.compareQuantizations(request).some(row => row.label.startsWith('XeBit')));
  const { context, concurrency } = engine.sweep(request, { levels: [1, 2] });
  const current = context.points.find(p => p.isCurrent);
  const prediction = engine.predict(request);
  const [format] = engine.compareQuantizations(request, [request.quantization]);
  assert.equal(current.expectedDecodeTokS, format.expectedDecodeTokS);
  assert.equal(Number(current.expectedDecodeTokS.toFixed(2)), prediction.ceiling.expectedTokensPerSecond);
  assert.equal(Number(concurrency.points[1].expectedPerUserTokS.toFixed(2)), engine.predict({ ...request, batchSize: 2 }).ceiling.expectedTokensPerSecond);
  assert.equal(engine.predict({ model: 'llama3_8b', hardware: 'RTX 4090', quantization: 'EXL2 3.75 bpw' }).config.quantization, 'q3');
  assert.throws(() => engine.predict({ ...qwen4, model: 'llama3_8b' }), /matching profile/);
});

test('invalid catalog names and nonphysical SDK inputs fail with actionable errors', () => {
  const engine = sdk.createEngine();
  const request = { model: 'llama3_8b', hardware: 'RTX 4090' };
  for (const name of ['toString', 'constructor', '__proto__']) {
    for (const field of ['model', 'hardware']) {
      assert.throws(() => engine.predict({ ...request, [field]: name }),
        error => error.name === 'MLBottleneckError' && /Unknown/.test(error.message));
    }
  }
  for (const count of [0, -1, 1.5, Infinity, NaN]) {
    assert.throws(() => engine.predict({ ...request, hardware: { template: 'RTX 4090', count } }), /positive.*integer/i);
  }
  for (const value of [-1, 0, Infinity, NaN]) {
    for (const field of ['memoryGB', 'localBandwidthGBps']) {
      assert.throws(() => engine.predict({ ...request, hardware: { template: 'RTX 4090', [field]: value } }), /positive.*finite/i);
    }
    assert.throws(() => engine.predict({ ...request, model: { preset: 'llama3_8b', totalParamsB: value } }), /positive.*finite/i);
  }
});

test('ESM bundle exposes createEngine, predicts, and matches the page engine exactly', () => {
  const engine = sdk.createEngine();
  assert.equal(typeof engine.predict, 'function');
  assert.equal(engine.version, JSON.parse(fs.readFileSync(path.join(repoRoot, 'package.json'), 'utf8')).version);

  const result = engine.predict({ model: 'qwen3.8_27b', hardware: 'RTX 4090', quantization: 'Q4_K_M', runtime: 'llama_cpp', promptTokens: 2048, outputTokens: 512 });
  assert.ok(result.decode.tokensPerSecond > 20 && result.decode.tokensPerSecond < 60, `27B q4 on a 4090 decodes ${result.decode.tokensPerSecond} tok/s`);
  assert.ok(result.prefill.tokensPerSecond > 1000, `prefill ${result.prefill.tokensPerSecond}`);
  assert.equal(result.fits, true);
  assert.equal(result.config.quantization, 'q4');
  assert.equal(result.config.quantFormat, 'Q4_K_M');
  assert.equal(result.strategy.key, 'pipeline');
  assert.ok(result.ceiling.physicalTokensPerSecond > result.decode.tokensPerSecond);

  // Same numbers as the in-page engine for the same configuration.
  const app = loadApp();
  const hooks = app.hooks;
  const template = hooks.DEVICE_TEMPLATES['RTX 4090'];
  const devices = [{ id: 1, template: 'RTX 4090', ...JSON.parse(JSON.stringify(template)), name: 'RTX 4090 #1' }];
  const config = hooks.normalizeModelConfig({
    ...hooks.MODEL_PRESETS['qwen3.8_27b'], modelPreset: 'qwen3.8_27b', quantizationType: 'q4', quantFormat: 'Q4_K_M', dtype: 'q4',
    runtimeFramework: 'llama_cpp', parallelismStrategy: 'pipeline', optimizationMode: 'none', kvCacheCompression: 'none',
    batchSize: 1, promptTokens: 2048, outputTokens: 512, seqLength: 2560, specMethod: 'mtp', specTokens: null, specAcceptance: null, specDraftRatio: null, specDraftModel: ''
  });
  const pageMetric = hooks.calculateMetricsForConfig(config, devices)[0];
  assert.equal(result.devices[0].decodeTokensPerSecond, Math.round(pageMetric.decodeTokensPerSecond * 100) / 100);
});

test('hardware resolution accepts strings, counts, custom specs, and rejects unknowns', () => {
  const engine = sdk.createEngine();
  const pair = engine.predict({ model: 'llama3.3_70b', hardware: [{ template: 'rtx 3090', count: 2 }], quantization: 'q4', runtime: 'llama_cpp' });
  assert.equal(pair.devices.length, 2);
  assert.equal(pair.devices[0].template, 'RTX 3090');
  assert.equal(pair.fits, true);

  const custom = engine.predict({
    model: { totalParamsB: 8, hiddenSize: 4096, numLayers: 32, numHeads: 32, numKVHeads: 8, intermediateSize: 14336 },
    hardware: { name: 'Lab GPU', memoryGB: 48, localBandwidthGBps: 800, computeTFlops: { float16: 120 } },
    quantization: 'fp16', runtime: 'vllm'
  });
  assert.ok(custom.decode.tokensPerSecond > 20 && custom.decode.tokensPerSecond < 60, `custom 8B fp16 at 800 GB/s: ${custom.decode.tokensPerSecond}`);
  assert.equal(custom.config.model, 'custom');

  assert.throws(() => engine.predict({ model: 'not-a-model', hardware: 'RTX 4090' }), /Unknown model preset/);
  assert.throws(() => engine.predict({ model: 'llama3_8b', hardware: 'Voodoo 3' }), /Unknown hardware template/);
  assert.throws(() => engine.predict({ model: 'llama3_8b', hardware: 'RTX 4090', quantization: 'q7_wild' }), /Unknown quantization/);
});

test('auto strategy, speculation, overflow warnings, and sweeps work through the SDK', () => {
  const engine = sdk.createEngine();
  const auto = engine.predict({ model: 'llama3.3_70b', hardware: { template: 'H100 SXM 80GB', count: 4 }, quantization: 'fp16', runtime: 'vllm' });
  assert.equal(auto.strategy.auto, true);
  assert.ok(['tensor', 'pipeline', 'hybrid_tp_pp', 'data'].includes(auto.strategy.key), auto.strategy.key);

  const plain = engine.predict({ model: 'qwen3.8_27b', hardware: 'RTX 5090', quantization: 'q4', runtime: 'llama_cpp' });
  const spec = engine.predict({ model: 'qwen3.8_27b', hardware: 'RTX 5090', quantization: 'q4', runtime: 'llama_cpp', speculation: { method: 'mtp' } });
  assert.ok(spec.decode.speculationMultiplier > 1.3 && spec.decode.speculationMultiplier < 2.8, `MTP multiplier ${spec.decode.speculationMultiplier}`);
  assert.ok(spec.decode.tokensPerSecond > plain.decode.tokensPerSecond);
  assert.equal(spec.config.speculation.method, 'mtp');

  const spill = engine.predict({ model: 'llama3.3_70b', hardware: 'RTX 4090', quantization: 'q4', runtime: 'llama_cpp' });
  assert.equal(spill.fits, false);
  assert.ok(spill.warnings.some(warning => /spill|system RAM/.test(warning)), spill.warnings.join(' | '));

  // Batch semantics: the aggregate is per-user x batch; per-user falls as the batch grows.
  const single = engine.predict({ model: 'llama3_8b', hardware: 'H100', quantization: 'fp16', runtime: 'vllm', batchSize: 1 });
  const batched = engine.predict({ model: 'llama3_8b', hardware: 'H100', quantization: 'fp16', runtime: 'vllm', batchSize: 64 });
  assert.ok(Math.abs(batched.decode.tokensPerSecond - batched.decode.perUserTokensPerSecond * 64) < 1, 'aggregate = per-user x batch');
  assert.ok(batched.decode.perUserTokensPerSecond < single.decode.perUserTokensPerSecond, 'per-user rate falls with concurrency');
  assert.ok(batched.decode.tokensPerSecond > single.decode.tokensPerSecond * 20, `64 users on an H100 aggregate ${batched.decode.tokensPerSecond} vs single ${single.decode.tokensPerSecond}`);
  assert.ok(batched.decode.perUserTokensPerSecond > 40, `per-user at 64 concurrent: ${batched.decode.perUserTokensPerSecond}`);

  const sweeps = engine.sweep({ model: 'llama3_8b', hardware: 'RTX 4090', quantization: 'q4', runtime: 'llama_cpp' }, { levels: [1, 4, 16] });
  assert.ok(sweeps.context.points.length > 3);
  assert.equal(sweeps.concurrency.points.length, 3);
});

test('speculation reports slowdowns and compares against a separate target-only run', () => {
  const engine = sdk.createEngine();
  const request = { model: 'llama3_8b', hardware: 'RTX 3090', quantization: 'Q4_K_M', runtime: 'llama_cpp', strategy: 'pipeline' };
  const plain = engine.predict(request);
  const slow = engine.predict({ ...request, speculation: { method: 'draft_model', draftRatio: 0.5, acceptance: 0.1 } });
  assert.ok(slow.decode.speculationMultiplier > 0 && slow.decode.speculationMultiplier < 1);
  assert.equal(slow.decode.withoutSpeculation, plain.decode.tokensPerSecond);
  const limited = { ...request, hardware: { template: 'RTX 3090', memoryGB: 8 } };
  const fitsAlone = engine.predict(limited);
  const spill = engine.predict({ ...limited, speculation: { method: 'draft_model', draftRatio: 0.5, acceptance: 0.1 } });
  assert.equal(fitsAlone.fits, true);
  assert.equal(spill.fits, false);
  assert.equal(spill.decode.withoutSpeculation, fitsAlone.decode.tokensPerSecond);
  const missing = engine.predict({ ...request, speculation: { method: 'mtp' } });
  assert.equal(missing.decode.withoutSpeculation, null);
  assert.equal(missing.decode.tokensPerSecond, plain.decode.tokensPerSecond);
});

test('measured comparisons retain KV, speculation and the scope of output parity', () => {
  const snapshot = JSON.parse(fs.readFileSync(path.join(distDir, 'localmaxxing-snapshot.json'), 'utf8'));
  const engine = sdk.createEngine({ snapshot });
  const request = { model: 'qwen3.8_27b', hardware: 'Intel Arc Pro B70', runtime: 'vllm', quantization: 'GPTQ INT4', promptTokens: 128, outputTokens: 128 };
  const spec = { method: 'mtp', tokens: 2 };
  const matched = engine.predict({ ...request, kvCacheCompression: 'fp8_kv', speculation: spec }).measured.nearest;
  assert.equal(matched.tokensPerSecond, 52.2);
  assert.equal(matched.sameSetup, true);
  assert.equal(matched.qualityStatus, 'unchecked');
  assert.equal(matched.kvCacheDtype, 'fp8');
  const fp16 = engine.predict({ ...request, speculation: spec }).measured.nearest;
  assert.notEqual(fp16.tokensPerSecond, 52.2);
  assert.equal(fp16.sameSetup, false);
  const lfm = engine.predict({ model: 'lfm2.5_24b_a2b', hardware: 'Intel Arc Pro B70', quantization: 'Q8_0', runtime: 'llama_cpp' }).measured.labTuned;
  assert.equal(lfm.qualityStatus, 'tokens-matched');
  assert.equal(lfm.sameSetup, true);
  assert.ok(lfm.tokensPerSecond / lfm.baselineTokensPerSecond > 3.28);
  assert.match(lfm.qualityNote, /12 prompts/);
});

test('benchmark evidence makes calibration available; catalogs list models and hardware', () => {
  const snapshot = JSON.parse(fs.readFileSync(path.join(distDir, 'localmaxxing-snapshot.json'), 'utf8'));
  assert.equal(snapshot.goldCases.length, loadSnapshot(null).goldCases.length);
  const engine = sdk.createEngine({ snapshot });
  const request = { model: 'qwen3.6_35b_a3b', hardware: 'AMD Strix Halo (Ryzen AI Max+ 395)', quantization: 'q4', runtime: 'llama_cpp', promptTokens: 512, outputTokens: 128 };
  const result = engine.predict(request);
  assert.ok(['strong', 'directional'].includes(result.ceiling.confidence), `confidence ${result.ceiling.confidence}`);
  assert.ok(result.ceiling.peers > 0);

  const uncalibrated = sdk.createEngine().predict(request);
  assert.notEqual(result.ceiling.expectedTokensPerSecond, uncalibrated.ceiling.expectedTokensPerSecond);
  for (const field of ['physicalTokensPerSecond', 'latencyBoundTokensPerSecond', 'optimizedTokensPerSecond']) {
    assert.equal(result.ceiling[field], uncalibrated.ceiling[field], field);
  }
  const multi = engine.predict({ ...request, hardware: { template: request.hardware, count: 2 } });
  assert.equal(multi.ceiling.calibrationScope, 'none');
  assert.equal(uncalibrated.ceiling.confidence, 'uncalibrated');

  const models = engine.listModels();
  const hardware = engine.listHardware();
  assert.ok(models.length > 80 && models.some(model => model.key === 'qwen3.8_27b'));
  assert.ok(hardware.length > 60 && hardware.some(device => device.key === 'RTX 4090'));
  assert.equal(models.find(model => model.key === 'qwen3.6_27b').supersededBy, 'qwen3.8_27b');
});

test('the evidence snapshot carries the lab rows and predictions expose measured references', () => {
  const snapshot = JSON.parse(fs.readFileSync(path.join(distDir, 'localmaxxing-snapshot.json'), 'utf8'));
  const lab = JSON.parse(fs.readFileSync(path.join(repoRoot, 'data', 'lab-evidence.json'), 'utf8'));
  assert.equal(snapshot.labCases.length, lab.rows.length);
  const engine = sdk.createEngine({ snapshot });

  const b70 = engine.predict({ model: 'ornith_1.5_35b_a3b', hardware: 'Intel Arc Pro B70', quantization: 'Q4_K_M', runtime: 'llama_cpp', promptTokens: 1024, outputTokens: 256 });
  assert.equal(b70.measured.nearest.origin, 'lab');
  assert.equal(b70.measured.nearest.stack, 'lab-baseline');
  assert.equal(b70.measured.nearest.tokensPerSecond, 105.78);
  assert.equal(b70.measured.nearest.sameSetup, true);
  assert.equal(b70.measured.labTuned.stack, 'tuned');
  assert.equal(b70.measured.labTuned.tokensPerSecond, 131.46);
  assert.match(b70.measured.labTuned.url, /github\.com\/steveseguin\/b70-optimization-lab/);
  // The tuned stack sits between the stock projection and the optimized target.
  assert.ok(b70.measured.labTuned.tokensPerSecond > b70.ceiling.expectedTokensPerSecond);
  assert.ok(b70.measured.labTuned.tokensPerSecond <= b70.ceiling.optimizedTokensPerSecond);

  // Community gold rows serve as nearest measured elsewhere; no lab rows exist off Intel.
  const nvidia = engine.predict({ model: 'qwen3.8_27b', hardware: 'RTX 5090', quantization: 'Q4_K_M', runtime: 'llama_cpp', promptTokens: 1024, outputTokens: 256 });
  assert.equal(nvidia.measured.labTuned, null);
  if (nvidia.measured.nearest) assert.equal(nvidia.measured.nearest.origin, 'community');

  // Without evidence there is nothing measured to show.
  assert.deepEqual(sdk.createEngine().predict({ model: 'ornith_1.5_35b_a3b', hardware: 'Intel Arc Pro B70', quantization: 'Q4_K_M', runtime: 'llama_cpp' }).measured, { nearest: null, labTuned: null });
});

test('UMD bundle loads via require() and as a browser global', () => {
  const umdPath = path.join(distDir, 'mlbottleneck-engine.umd.js');
  const viaRequire = require(umdPath);
  assert.equal(typeof viaRequire.createEngine, 'function');
  const sandbox = { self: {} };
  sandbox.self.self = sandbox.self;
  vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(umdPath, 'utf8'), sandbox, { filename: 'mlbottleneck-engine.umd.js' });
  assert.equal(typeof sandbox.self.MLBottleneck.createEngine, 'function');
  const engine = sandbox.self.MLBottleneck.createEngine();
  const result = engine.predict({ model: 'gemma4_26b_a4b', hardware: 'Mac M4 Max (128)', quantization: 'q4', runtime: 'mlx' });
  assert.ok(result.decode.tokensPerSecond > 40 && result.decode.tokensPerSecond < 200, `${result.decode.tokensPerSecond}`);
});

test('dist/ is in sync with engine.js and sdk/api.js', () => {
  const bundle = fs.readFileSync(path.join(distDir, 'mlbottleneck-engine.mjs'), 'utf8');
  const engineSource = fs.readFileSync(path.join(repoRoot, 'engine.js'), 'utf8');
  // A distinctive line from the engine must appear verbatim (indented) in the bundle.
  const probe = engineSource.split('\n').find(line => line.startsWith('const MOE_PREFILL_TOKENS_PER_EXPERT_REF'));
  assert.ok(probe && bundle.includes(`    ${probe}`), 'bundle is stale: run npm run build:sdk');
  assert.ok(bundle.includes('function predict(request = {})'));
});


test('Flash Next mixed checkpoint sizes separate host lookup from GPU weights', () => {
  const engine = sdk.createEngine();
  const request = { model: 'qwen3.8_flash_next', hardware: { template: 'RTX 3090', count: 3 }, runtime: 'llama_cpp', quantization: 'GSQ-RCO IQ3_S', promptTokens: 512, outputTokens: 128 };
  const resident = engine.predict(request);
  const host = engine.predict({ ...request, lookupPlacement: 'ram' });
  assert.equal(resident.memory.checkpointWeightsGB, 83.6);
  assert.equal(host.memory.checkpointWeightsGB, 83.6);
  assert.equal(host.memory.residentWeightsGB, 54.8);
  assert.equal(host.memory.hostLookupGB, 28.8);
  assert.equal(resident.memory.hostLookupGB, 0);
  assert.equal(host.fits, true);
  assert.equal(resident.fits, false);
  assert.ok(host.warnings.some(w => /host RAM/.test(w)));
  for (const hardware of ['Mac M3 Ultra (512)', 'AMD Strix Halo (Ryzen AI Max+ 395)', 'NVIDIA DGX Spark (GB10)']) {
    const unified = engine.predict({ ...request, hardware, lookupPlacement: 'ram' });
    assert.equal(unified.memory.residentWeightsGB, 83.6, hardware);
    assert.equal(unified.memory.hostLookupGB, 0, hardware);
  }
  assert.throws(() => engine.predict({ ...request, model: 'llama3_8b' }), /only for Qwen/);
  assert.throws(() => engine.predict({ ...request, lookupPlacement: 'ssd' }), /lookupPlacement/);
  const old = { model: 'llama3_8b', hardware: 'RTX 4090', runtime: 'llama_cpp' };
  assert.deepEqual(engine.predict(old).decode, engine.predict({ ...old, lookupPlacement: 'ram' }).decode);
});

test('Flash architectures preserve verified KV shape and MXFP4 format identity', () => {
  const engine = sdk.createEngine();
  assert.equal(engine.engine.getQuantFormat('MXFP4').bitsPerWeight, 4.25);
  assert.equal(engine.engine.getQuantFormat('NVFP4').bitsPerWeight, 4.5);
  const glm = engine.predict({ model: 'glm5.3_flash', hardware: { template: 'H200', count: 4 }, quantization: 'FP8', runtime: 'vllm', promptTokens: 2048, outputTokens: 256, includeRaw: true });
  const cacheGB = glm.raw.metrics.reduce((sum, m) => sum + m.residentKvCacheGB, 0);
  assert.ok(Math.abs(cacheGB - 11 * 512 * 2 * 2304 / 1e9) < 1e-9, '11 MLA layers; 512 latent channels and no RoPE channel');
  const ds = engine.predict({ model: 'deepseek_v4.1_flash', hardware: { template: 'H200', count: 8 }, quantization: 'FP8', includeRaw: true });
  assert.equal(ds.raw.config.prefillActiveParamsB, 8);
  assert.equal(ds.raw.config.activeParamsB, 16);
  assert.ok(ds.memory.lookupTableGB >= 196);
  assert.ok(engine.catalogs.RUNTIME_GUIDES.find(r => r.key === 'strata').measured.length > 0);
});
