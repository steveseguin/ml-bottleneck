import test from 'node:test';
import assert from 'node:assert/strict';
import {createEngine} from '../dist/mlbottleneck-engine.mjs';

test('attention geometry separates exact calibration, history, comparisons and saved forecasts',()=>{
    const e=createEngine();
    const request=(overrides={})=>({model:{...e.catalogs.MODEL_PRESETS['glm4.7_flash'],
        kvLoraRank:512,qkRopeHeadDim:64,...overrides},hardware:'H100',quantization:'q4',
        promptTokens:8192,outputTokens:128});
    const make=(options,build='a')=>e.createBenchmark(request(options),{decodeTokS:20,build});
    const snapshot=e.captureForecast(request());
    const a=make(), b=make({kvLoraRank:1024}), c=make({qkRopeHeadDim:128});
    assert.deepEqual(a.setup.attentionGeometry.latent,[512,64,128,128]);
    assert.deepEqual(a.setup,make({qkRopeHeadDim:undefined,qkNopeHeadDim:128,vHeadDim:128}).setup);
    const runs=[a,make(),make()];
    assert.equal(e.predictPersonal(request(),{runs}).personalTokS,20);
    assert.equal(e.compareForecast(snapshot,runs).points.length,3);
    for (const other of [b,c,make({vHeadDim:256}),make({qkNopeHeadDim:64})]) {
        assert.notDeepEqual(a.setup,other.setup);
        assert.throws(()=>e.summarizeBenchmarks([a,other]),/single setup/);
        assert.equal(e.compareBenchmarks(a,other).comparable,false);
        assert.equal(e.predictPersonal(request(),{runs:[other]}).personalRuns,0);
        assert.equal(e.compareForecast(snapshot,[other]).points.length,0);
    }
    const legacy=[make(),make({},'b'),make({},'b')];
    for (const row of legacy) delete row.setup.attentionGeometry;
    const old=structuredClone(snapshot);
    delete old.setup.attentionGeometry;
    assert.equal(e.compareForecast(old,legacy).points.length,0);
    assert.equal(e.compareBenchmarks(legacy[0],legacy[1]).comparable,false);
    assert.throws(()=>e.summarizeBenchmarks(legacy),/Legacy/);
    assert.equal(e.optimizationHistory(legacy).changes.length,0);
    assert.equal(e.predictPersonal(request(),{runs:legacy}).personalRuns,0);
    const standard=e.createBenchmark({...request(),model:'llama3_8b'},{decodeTokS:20});
    assert.equal(Object.hasOwn(standard.setup,'attentionGeometry'),false);
    const global=(overrides={})=>e.createBenchmark({...request(),model:{...e.catalogs.MODEL_PRESETS.gemma4_12b,
        globalHeadDim:512,globalNumKVHeads:2,...overrides}},{decodeTokS:10});
    assert.notDeepEqual(global().setup,global({globalHeadDim:256}).setup);
    assert.notDeepEqual(global().setup,global({globalNumKVHeads:4}).setup);
});
