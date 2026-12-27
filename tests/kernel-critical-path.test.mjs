import test from 'node:test';
import assert from 'node:assert/strict';
import {solveKernelGraph,compareGraphTraceCoverage} from '../kernel-critical-path.mjs';
import {analyzeKernelTraces,buildKernelProfile} from '../kernel-profile.mjs';
import {createEngine} from '../dist/mlbottleneck-engine.mjs';
const resource=(id,unitsPerUs,unit='bytes')=>({id,unitsPerUs,unit,evidence:'synthetic calibration fixture'});
const node=(id,dependencies,demands,extra={})=>({id,dependencies,demands,...extra});
const graph=(resources,nodes,extra={})=>({schema:'mlbottleneck.dependency-graph.v1',evidence:'synthetic fixed graph',resources,nodes,...extra});
const close=(a,b)=>assert.ok(Math.abs(a-b)<1e-9,`${a} vs ${b}`);
test('critical path accounts for multiple ranks and their shared link, not total kernel time',()=>{
  const g=graph([resource('hbm0',100),resource('hbm1',100),resource('pcie',20)],
    [node('a',[],{hbm0:1000}),node('b',[],{hbm1:2000}),node('c',['a','b'],{pcie:100},{serialUs:1}),node('d',['c'],{hbm0:300})]);
  const r=solveKernelGraph(g,{tokens:1});
  assert.equal(r.graphCriticalPathUs,29);assert.equal(r.resourceFloorUs,20);assert.equal(r.idealizedLowerTimeUs,29);
  assert.equal(r.exclusiveModeledScheduleUs,29);assert.equal(r.exactForIdealizedSchedule,true);close(r.conditionalSpeedCeilingTokS,1e6/29);
  assert.deepEqual(r.criticalPath,['b','c','d']);
});
test('shared memory throughput constrains independent nodes',()=>{
  const g=graph([resource('hbm',100)],[node('a',[],{hbm:1000}),node('b',[],{hbm:2000})]);
  const r=solveKernelGraph(g);
  assert.equal(r.graphCriticalPathUs,20);assert.equal(r.resourceFloorUs,30);
  assert.equal(r.idealizedLowerTimeUs,30);assert.equal(r.exclusiveModeledScheduleUs,30);
});
test('multi-resource nodes can leave an interval rather than fake a precise optimum',()=>{
  const g=graph([resource('a',1),resource('b',1),resource('c',1)],[node('ab',[],{a:4,b:1}),node('bc',[],{b:4,c:1}),node('ca',[],{c:4,a:1})]);
  const r=solveKernelGraph(g);
  assert.equal(r.graphCriticalPathUs,4);assert.equal(r.resourceFloorUs,5);assert.equal(r.idealizedLowerTimeUs,5);
  assert.equal(r.exclusiveModeledScheduleUs,12);assert.equal(r.exactForIdealizedSchedule,false);
});
test('counterfactual rank handles alternative critical paths and never adds isolated gains',()=>{
  const g=graph([resource('hbm0',100),resource('hbm1',100)],[node('a',[],{hbm0:100},{measuredUs:10,group:'one'}),node('b',[],{hbm1:100},{measuredUs:10,group:'two'}),node('c',['a','b'],{hbm0:100},{measuredUs:5,group:'serial'})]);
  const r=solveKernelGraph(g);
  assert.equal(r.measuredGraph.dependencyCriticalPathUs,15);
  assert.deepEqual(r.measuredGraph.rankedGroups.map(x=>[x.group,x.criticalPathSavedUs]),[['serial',4],['one',0],['two',0]]);
  const same=solveKernelGraph({...g,nodes:g.nodes.map(n=>n.id==='a'||n.id==='b'?{...n,group:'both'}:n)});
  assert.equal(same.measuredGraph.rankedGroups[0].group,'both');assert.equal(same.measuredGraph.rankedGroups[0].criticalPathSavedUs,9);
});
test('refuses cycles, unknown resource, missing work, inconsistent measured duration and missing provenance',()=>{
  const r=[resource('x',1)];
  assert.throws(()=>solveKernelGraph(graph(r,[node('a',['b'],{x:1}),node('b',['a'],{x:1})])),/cycle/);
  assert.throws(()=>solveKernelGraph(graph(r,[node('a',[],{y:1})])),/unknown resource/);
  assert.throws(()=>solveKernelGraph(graph(r,[node('a',[],{})])),/Unmodeled node/);
  assert.throws(()=>solveKernelGraph(graph([{...r[0],evidence:''}],[node('a',[],{x:1})])),/evidence/);
  assert.equal(solveKernelGraph(graph(r,[node('a',[],{x:5},{measuredUs:2})])).measuredGraph,null);
  assert.equal(solveKernelGraph(graph(r,[node('a',[],{x:5})])).missingMeasuredNodes,1);
});
test('trace coverage by exact reported keys, explicit host-only nodes, no rate from incomplete model graph',()=>{
  const traces=[[{ph:'X',cat:'gpu_op',name:'A',ts:0,dur:20},{ph:'X',cat:'gpu_op',name:'B',ts:20,dur:30}]];
  const ops=analyzeKernelTraces(traces).operations;
  const ka=ops.find(o=>o.name==='A').key,kb=ops.find(o=>o.name==='B').key;
  const g=graph([resource('hbm',100),resource('host',1,'launches')],
    [node('host',[],{host:1},{hostOnly:true}),node('a',['host'],{hbm:1000},{traceKey:ka}),node('b',['a'],{hbm:1000},{traceKey:kb})],{tokens:1,traceSha256:['a'.repeat(64)]});
  assert.equal(compareGraphTraceCoverage(g,ops).exactCallCoverage,true);
  const engine=createEngine(),request={model:'qwen4_35b_a3b',hardware:'Intel Arc Pro B70',quantization:'XeBit4',runtime:'arcane'};
  const r=buildKernelProfile({traces,manifest:{request,phase:'decode',dependencyGraph:g},engine,provenance:{traceSha256:g.traceSha256}});
  assert.equal(buildKernelProfile({traces,manifest:{request,phase:'decode',dependencyGraph:g},engine,provenance:{traceSha256:['b'.repeat(64)]}}).dependencyGraph.conditionalSpeedCeilingTokS,null);
  assert.equal(r.dependencyGraph.idealizedLowerTimeUs,21);close(r.dependencyGraph.conditionalSpeedCeilingTokS,1e6/21);
  const mismatch=buildKernelProfile({traces,manifest:{request,phase:'decode',dependencyGraph:{...g,nodes:g.nodes.slice(0,2)}},engine});
  assert.equal(mismatch.dependencyGraph.traceCoverage.exactCallCoverage,false);assert.equal(mismatch.dependencyGraph.conditionalSpeedCeilingTokS,null);
  assert.throws(()=>buildKernelProfile({traces,manifest:{request,phase:'decode',dependencyGraph:g,measurement:{phase:'decode',tokens:2,wallMs:0.05,sameWindow:true,unprofiled:true}},engine}),/token counts disagree/);
});

test('repeated shapes map unique trace IDs or ordinal, not counts alone',async()=>{
  const {bindGraphTraceMeasurements}=await import('../kernel-critical-path.mjs');
  const t=[[{ph:'X',cat:'gpu_op',name:'X',ts:0,dur:12,pid:1,tid:1},{ph:'X',cat:'gpu_op',name:'X',ts:15,dur:17,pid:1,tid:1}]];
  const {launches}=analyzeKernelTraces(t,{includeLaunches:true});
  assert.equal(launches.length,2);assert.equal(launches[1].traceOrdinal,1);
  const key=launches[0].traceKey;
  const good=graph([resource('mem',1)],[node('a',[],{mem:2},{traceKey:key,traceId:launches[0].traceId}),node('b',['a'],{mem:3},{traceKey:key,traceOrdinal:1})]);
  const matched=bindGraphTraceMeasurements(good,launches);
  assert.equal(matched.coverage.exactCallCoverage,true);
  assert.deepEqual(matched.boundGraph.nodes.map(n=>n.measuredUs),[12,17]);
  const duplicate=bindGraphTraceMeasurements({...good,nodes:[good.nodes[0],{...good.nodes[1],traceOrdinal:0}]},launches);
  assert.equal(duplicate.coverage.exactCallCoverage,false);
  const ambiguous=bindGraphTraceMeasurements({...good,nodes:[{...good.nodes[0],traceId:undefined},good.nodes[1]]},launches);
  assert.equal(ambiguous.coverage.exactCallCoverage,false);
  const second=analyzeKernelTraces(t,{includeLaunches:true,window:{startUs:15,endUs:32}}).launches;
  assert.equal(second[0].traceOrdinal,1);
  assert.equal(second[0].startUs,0);
  const bind=fields=>bindGraphTraceMeasurements({...good,nodes:[{...good.nodes[0],traceId:undefined,...fields}]},second);
  assert.equal(bind({traceOrdinal:0}).coverage.exactCallCoverage,false);
  assert.equal(bind({}).coverage.exactCallCoverage,false);
  assert.equal(bind({traceOrdinal:1}).coverage.exactCallCoverage,true);
  assert.equal(bind({traceId:launches[1].traceId}).boundGraph.nodes[0].measuredUs,17);
});

test('small graphs bracket every optimal exclusive schedule under exhaustive ready-node orderings',()=>{
  const resources=[resource('a',1),resource('b',1)];
  for(let mask=0;mask<64;mask++){
    let bit=0;
    const nodes=Array.from({length:4},(_,i)=>{
      const deps=[];
      for(let j=0;j<i;j++)if(mask&(1<<bit++))deps.push('n'+j);
      return node('n'+i,deps,[{a:2},{b:5},{a:2,b:3},{a:4}][i]);
    });
    const g=graph(resources,nodes);
    function minimum(finished,available){
      if(Object.keys(finished).length===nodes.length)return Math.max(...Object.values(finished));
      const orders=[];
      for(const n of nodes){
        if(n.id in finished||n.dependencies.some(d=>!(d in finished)))continue;
        const demands=Object.keys(n.demands);
        const end=Math.max(0,...demands.map(k=>available[k]),...n.dependencies.map(d=>finished[d]))+Math.max(...Object.values(n.demands));
        const next={...available};
        for(const key of demands)next[key]=end;
        orders.push(minimum({...finished,[n.id]:end},next));
      }
      return Math.min(...orders);
    }
    const optimum=minimum({},{a:0,b:0}),result=solveKernelGraph(g);
    assert.ok(result.idealizedLowerTimeUs<=optimum&&optimum<=result.exclusiveModeledScheduleUs);
  }
});
