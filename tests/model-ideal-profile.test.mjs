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
