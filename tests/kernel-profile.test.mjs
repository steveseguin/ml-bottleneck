import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {createEngine} from '../dist/mlbottleneck-engine.mjs';
import {analyzeKernelTraces,buildKernelProfile,KERNEL_PROFILE_SCHEMA} from '../kernel-profile.mjs';

const ev=(name,ts,dur,args={},pid=1,cat='gpu_op')=>({ph:'X',name,ts,dur,args,pid,tid:0,cat});
const trace=(...events)=>({traceEvents:events});
const epoch=1770000000000000;
const plan={model:'qwen4_35b_a3b',hardware:{template:'Intel Arc Pro B70',count:1},quantization:'XeBit4',runtime:'arcane',strategy:'tensor',promptTokens:4096,outputTokens:128,batchSize:1};
const engine=createEngine();
const close=(actual, expected)=>assert.ok(Math.abs(actual-expected)<1e-9,`${actual} vs ${expected}`);

test('real-format PTI GPU events group exact names, preserve shape args, and do not count CPU time',()=>{
    const r=analyzeKernelTraces([trace(ev('step (1,2,3)',epoch,10),ev('step (1,2,3)',epoch+10,20),
        ev('step (2,2,3)',epoch+30,4),ev('other',epoch+40,2,{grid:[1,2,3]},1,'kernel'),
        ev('other',epoch+42,3,{grid:[2,2,3]},1,'kernel'),ev('host',epoch,200,{},1,'cpu_op'))]);
    assert.equal(r.schema,KERNEL_PROFILE_SCHEMA); assert.equal(r.eventCount,5);assert.equal(r.ignoredCompleteEvents,1);
    assert.equal(r.operations.length,4);assert.equal(r.deviceSpanUs,45);assert.equal(r.deviceBusyUs,39);assert.equal(r.deviceIdleUs,6);
    assert.equal(r.operations[0].calls,2);assert.equal(r.operations[0].totalDeviceUs,30);
    assert.equal(r.operations[0].floorUs,null);assert.equal(r.operations[0].hypothetical2xSavedUs,15);
});
test('simultaneous copies/ranks do not double-credit time; same operation on multiple ranks unions',()=>{
    const r=analyzeKernelTraces([trace(ev('A',0,100),ev('A',0,80,{},2),ev('B',50,50,{},3),ev('C',100,50))]);
    assert.equal(r.summedDeviceUs,280); assert.equal(r.deviceSpanUs,150); assert.equal(r.deviceBusyUs,150);
    assert.equal(r.overlappingGroupsUs,50);assert.equal(r.exclusiveDeviceUs,100);
    assert.equal(r.operations.find(x=>x.name==='A').exclusiveUs,50);assert.equal(r.operations.find(x=>x.name==='B').exclusiveUs,0);
});
test('reject invalid traces and mixed clock input; explicit phase window excludes initialization',()=>{
    assert.throws(()=>analyzeKernelTraces([trace(ev('CPU',0,1,{},1,'cpu_op'))]),/No positive/);
    assert.throws(()=>analyzeKernelTraces([trace(ev('A',0,1)),trace(ev('B',1,1))]),/alignment/);
    const r=analyzeKernelTraces([trace(ev('init',0,10),ev('decode',10,50),ev('teardown',60,1))],{window:{startUs:10,endUs:60}});
    assert.deepEqual(r.operations.map(x=>x.name),['decode']);assert.equal(r.deviceSpanUs,50);
    assert.throws(()=>analyzeKernelTraces([trace(ev('a',0,10),ev('b',10,10))],{window:{startUs:5,endUs:20}}),/bisects/);
});
test('bounds require exact key and evidence; unknown and inconsistent are not zeros',()=>{
    const t=trace(ev('A',0,100),ev('B',100,50));
    const first=analyzeKernelTraces([t]), a=first.operations.find(x=>x.name==='A').key,b=first.operations.find(x=>x.name==='B').key;
    const r=analyzeKernelTraces([t],{bounds:[{key:a,bytes:4000000,flops:1000000,bandwidthGBps:100,computeTFlops:1,evidence:'synthetic calibrated fixture'},{key:b,floorUs:51,evidence:'mismatched fixture'}]});
    assert.equal(r.operations.find(x=>x.name==='A').floorUs,40);close(r.knownFloorScenarioSavedUs,60);close(r.boundCoverage,2/3);
    assert.equal(r.operations.find(x=>x.name==='B').boundStatus,'inconsistent');assert.equal(r.operations.find(x=>x.name==='B').floorUs,null);
    assert.throws(()=>analyzeKernelTraces([t],{bounds:[{key:'missing',floorUs:10,evidence:'fixture'}]}),/does not match/);
    assert.throws(()=>analyzeKernelTraces([t],{bounds:[{key:a,floorUs:10}]}),/needs evidence/);
    assert.throws(()=>analyzeKernelTraces([t],{bounds:[{key:a,floorUs:10,evidence:'e'},{key:a,floorUs:10,evidence:'e'}]}),/unique/);
});
test('uses existing SDK model forecast and never invents observed speed or new calibration',()=>{
    const t=trace(ev('A',0,1000),ev('B',1000,1000));
    const baseline=engine.predict(plan),r=buildKernelProfile({traces:[t],manifest:{request:plan,phase:'decode'},engine});
    assert.equal(r.modelForecast.expectedAggregateDecodeTokS,baseline.ceiling.expectedTokensPerSecond);
    assert.equal(r.measured,null);
    assert.throws(()=>buildKernelProfile({traces:[t],manifest:{request:plan,phase:'decode',measurement:{phase:'decode',wallMs:2,tokens:4,unprofiled:false}},engine}),/unprofiled/);
    const measurement={phase:'decode',tokens:1,wallMs:2,unprofiled:true,sameWindow:true};
    const actual=buildKernelProfile({traces:[t],manifest:{request:plan,phase:'decode',measurement,bounds:[{key:r.operations[0].key,floorUs:500,evidence:'fixture'}]},engine});
    assert.equal(actual.measured.aggregateTokS,500);close(actual.measured.profileInformationalKnownFloorScenarioTokS,500/(1-.25));
    assert.ok(actual.warnings.some(s=>s.includes('scenario')&&s.includes('physical ceiling'))||actual.modelForecast.physicalAggregateDecodeTokS>=actual.measured.profileInformationalKnownFloorScenarioTokS);
    const wrong=buildKernelProfile({traces:[t],manifest:{request:plan,phase:'decode',measurement:{...measurement,wallMs:200}},engine});
    assert.equal(wrong.measured.scenarioUsable,false);assert.equal(wrong.operations[0].hypothetical2xScenarioTokS,null);
    assert.equal(engine.predict(plan).ceiling.expectedTokensPerSecond,baseline.ceiling.expectedTokensPerSecond);
});
test('capture CLI invokes a simulated unitrace with argv, produces a verified report, refuses overwrite', {skip:process.platform==='win32'},()=>{
    const dir=fs.mkdtempSync(path.join(os.tmpdir(),'mlb-kernel-test-'));
    try{
        const manifest=path.join(dir,'manifest.json'),out=path.join(dir,'out'),fake=path.join(dir,'fake profiler');
        fs.writeFileSync(manifest,JSON.stringify({request:plan,phase:'mixed',buildId:'fixture'}));
        fs.writeFileSync(fake,`#!/usr/bin/env node
const fs=require('node:fs'),path=require('node:path');
const args=process.argv.slice(2);
if (args[0]==='--help') {console.log('--chrome-kernel-logging --output-dir-path');process.exit(0);}
if (args[0]!=='--chrome-kernel-logging'||args[1]!=='--output-dir-path'||args[3]!=='--verbose'||args[4]!=='existing-benchmark'||args[5]!=='literal;not a shell') process.exit(3);
fs.writeFileSync(path.join(args[2],'app.42.json'),JSON.stringify({traceEvents:[{ph:'X',name:'Shape {1; 32}',cat:'gpu_op',ts:100,dur:80,pid:4,tid:0,args:{id:'1'}}]}));
`,{mode:0o700});
        const cli=fileURLToPath(new URL('../scripts/profile-kernels.mjs',import.meta.url));
        const args=[cli,'capture','--manifest',manifest,'--out',out,'--unitrace',fake,'--timeout-s','5','--','existing-benchmark','literal;not a shell'];
        const run=spawnSync(process.execPath,args,{encoding:'utf8'});
        assert.equal(run.status,0,run.stderr);const report=JSON.parse(fs.readFileSync(path.join(out,'kernel-profile.json')));
        assert.equal(report.eventCount,1);assert.equal(report.operations[0].name,'Shape {1; 32}');assert.equal(report.provenance.source,'unitrace-device');
        assert.match(report.provenance.traceSha256[0],/^[0-9a-f]{64}$/);
        const again=spawnSync(process.execPath,args,{encoding:'utf8'});assert.notEqual(again.status,0);
        const file=path.join(out,'raw','app.42.json'),offline=path.join(dir,'offline');
        const analyzed=spawnSync(process.execPath,[cli,'analyze','--manifest',manifest,'--out',offline,file],{encoding:'utf8'});
        assert.equal(analyzed.status,0,analyzed.stderr);assert.equal(JSON.parse(fs.readFileSync(path.join(offline,'kernel-profile.json'))).provenance.source,'chrome-import');
        const dup=spawnSync(process.execPath,[cli,'analyze','--manifest',manifest,'--out',path.join(dir,'dup'),file,file],{encoding:'utf8'});
        assert.notEqual(dup.status,0);assert.match(dup.stderr,/Duplicate trace/);
    } finally {fs.rmSync(dir,{recursive:true,force:true});}
});

test('query adapter uses exact identity and single complete byte rows; no guessing across launches',async()=>{
    const {parseComputeBasicQuery,attachQueryCounters}=await import('../kernel-counter-query.mjs');
    const csv=`=== Device #0 Metrics ===

Kernel, GlobalInstanceId
"shape, A", 1
GpuTime[ns], GPU_MEMORY_BYTE_READ[bytes], GPU_MEMORY_BYTE_WRITE[bytes]
100000, 3000000, 1000000

Kernel, GlobalInstanceId
"shape, A", 2
GpuTime[ns], GPU_MEMORY_BYTE_READ[bytes], GPU_MEMORY_BYTE_WRITE[bytes]
100000, 3000000,

Kernel, GlobalInstanceId
"shape, A", 3
SubDeviceId, GPU_MEMORY_BYTE_READ[bytes], GPU_MEMORY_BYTE_WRITE[bytes]
0, 500, 100
1, 500, 100

Kernel, GlobalInstanceId
"shape, A", 4
GPU_MEMORY_BYTE_READ[bytes], GPU_MEMORY_BYTE_WRITE[bytes]
200,100
GPU_MEMORY_BYTE_READ[bytes], GPU_MEMORY_BYTE_WRITE[bytes]
200,100`;
    const table=parseComputeBasicQuery(csv);
    assert.equal(table.get('1').readBytes,3000000);
    assert.equal(table.get('2'),null);assert.equal(table.get('3'),null);assert.equal(table.get('4'),null);
    const withLink=(id,pid=42,name='shape, A')=>ev(name,Number(id)*100,100,{id:String(id),metrics:`http://localhost:8000/host/0/${pid}/99/${id}`});
    const joined=attachQueryCounters(trace(withLink(1),withLink(2),withLink(3),withLink(4),withLink(5,43)),new Map([['0',csv]]),'42');
    assert.equal(joined.traceEvents[0].mlbottleneckQueryBytes,4000000);
    assert.equal(joined.traceEvents.slice(1).filter(e=>'mlbottleneckQueryBytes'in e).length,0);
    const noMatch=attachQueryCounters(trace(withLink(1,43),withLink(1,42,'wrong name')),new Map([['0',csv]]),'42');
    assert.ok(noMatch.traceEvents.every(e=>!('mlbottleneckQueryBytes'in e)));
    const dup=attachQueryCounters(trace(withLink(1),withLink(1)),new Map([['0',csv]]),'42');
    assert.ok(dup.traceEvents.every(e=>!('mlbottleneckQueryBytes'in e)));
});

test('optional query capture runs a separate arm, joins exact bytes into timing-only report and rejects mismatches',{skip:process.platform==='win32'},()=>{
    const dir=fs.mkdtempSync(path.join(os.tmpdir(),'mlb-query-test-'));
    try{
        const manifest=path.join(dir,'manifest.json'),out=path.join(dir,'out'),fake=path.join(dir,'fake');
        fs.writeFileSync(manifest,JSON.stringify({request:plan,phase:'decode',buildId:'fixture',counterBandwidthGBps:100,counterBandwidthEvidence:'synthetic bandwidth fixture'}));
        fs.writeFileSync(fake,`#!/usr/bin/env node
const fs=require('node:fs'),path=require('node:path'),a=process.argv.slice(2),query=a.includes('--metric-query');
if(a[0]==='--help'){console.log('--output-format <format>');process.exit(0);}
if(a[1]!=='--output-format'||a[2]!=='json')process.exit(3);
const event={ph:'X',name:'shape A',cat:'gpu_op',ts:100,dur:query?500:100,pid:4,tid:0,args:{id:'1'}};
if(query){
 const out=path.join(a[a.indexOf('--result-dir')+1],'unitrace.12','app.42');fs.mkdirSync(out,{recursive:true});
 event.args.metrics='http://localhost:8000/host/0/42/8/1';if(a.includes('different'))event.name='shape B';
 fs.writeFileSync(path.join(out,'chrome_trace.json'),JSON.stringify({traceEvents:[event]}));
 fs.writeFileSync(path.join(out,'metrics_0.csv'),'Kernel, GlobalInstanceId\\n"shape A", 1\\nGPU_MEMORY_BYTE_READ[bytes], GPU_MEMORY_BYTE_WRITE[bytes]\\n3000000,1000000\\n');
}else fs.writeFileSync(path.join(a[a.indexOf('--output-dir-path')+1],'app.42.json'),JSON.stringify({traceEvents:[event]}));
`,{mode:0o700});
        const cli=fileURLToPath(new URL('../scripts/profile-kernels.mjs',import.meta.url));
        const run=spawnSync(process.execPath,[cli,'capture','--manifest',manifest,'--out',out,'--unitrace',fake,'--counter-query','--','existing-benchmark'],{encoding:'utf8'});
        assert.equal(run.status,0,run.stderr);
        const report=JSON.parse(fs.readFileSync(path.join(out,'kernel-profile.json')));
        assert.equal(report.counterQuery.status,'matched');assert.equal(report.counterQuery.automaticBoundCount,1);
        assert.equal(report.operations[0].queryBytesPerCallMin,4000000);
        assert.equal(report.operations[0].meanUs,100);assert.equal(report.operations[0].boundStatus,'query-same-traffic');
        assert.equal(report.operations[0].floorUs,40);close(report.operations[0].knownFloorScenarioSavedUs,60);
        const different=path.join(dir,'different');
        const failed=spawnSync(process.execPath,[cli,'capture','--manifest',manifest,'--out',different,'--unitrace',fake,'--counter-query','--','different'],{encoding:'utf8'});
        assert.equal(failed.status,0,failed.stderr);
        const partial=JSON.parse(fs.readFileSync(path.join(different,'kernel-profile.json')));
        assert.equal(partial.counterQuery.status,'unavailable');assert.match(partial.counterQuery.reason,/keys or call counts differ/);
        assert.equal(partial.operations[0].floorUs,null);assert.equal(partial.operations[0].meanUs,100);
    }finally{fs.rmSync(dir,{recursive:true,force:true});}
});

test('real unitrace-style epoch timestamps retain fractional microsecond launch durations',()=>{
    // Reproduction scaled from B70 lab's unitrace-itt-graph-traced-excerpt.json:
    // epoch timestamp ULP is 0.25 us, but duration fields are independent.
    const r=analyzeKernelTraces([trace(ev('gemm',1792196107661695,3.020),ev('gemm',1792196107717353,1.875),
        ev('tiny',1792196107717360.5,.0625))]);
    assert.equal(r.eventCount,3);
    close(r.operations.find(x=>x.name==='gemm').totalDeviceUs,4.895);
    close(r.operations.find(x=>x.name==='tiny').totalDeviceUs,.0625);
    close(r.summedDeviceUs,4.9575);
});
