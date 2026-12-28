import test from 'node:test';
import assert from 'node:assert/strict';
import {createEngine} from '../dist/mlbottleneck-engine.mjs';

const e=createEngine(),hardware='Intel Core Ultra 7 265K (Xe-LPG)';
const receipt={schema:'arcane.desktop.measurement.v1',model:'Qwen/Qwen4-35B-A3B',quantization:'UD-Q4_K_XL',
    firstFileBytes:24719106144,gpu:'xe_lpg',baseline:true,images:false,context:32768,promptTokens:50,
    reusedTokens:0,promptMs:1590.38,outputTokens:64,decodeTokS:9.534,firstVisibleMs:1603.19,elapsedMs:8221};
const compare=(extra={})=>e.compareDesktopMeasurement({...receipt,...extra},hardware);

test('Desktop measurements are optional and never silently become exact calibration',()=>{
    const r=compare();
    assert.deepEqual(r,e.compareDesktopMeasurement(JSON.stringify(receipt),hardware));
    assert.equal(r.model,receipt.model);
    assert.equal(r.measured.freshPromptTokS,31.44);
    assert.equal(r.forecast.runtime,'llama_cpp');
    assert.equal(r.forecast.hardware,hardware);
    assert.deepEqual(r.reference.decodeTokS,[9.53,9.55]);
    for (const change of [{images:true},{baseline:false},{reusedTokens:1},{reusedTokens:null},
            {model:null,quantization:null,firstFileBytes:null},{firstFileBytes:123}]) {
        assert.equal(compare(change).forecast,null);
        assert.equal(compare(change).reference,null);
    }
    assert.equal(compare({reusedTokens:25}).measured.freshPromptTokS,null);
    assert.equal(compare({decodeTokS:null}).measured.decodeTokS,null);
    assert.equal(compare({gpu:'unknown'}).reference,null);
    assert.equal(e.compareDesktopMeasurement(receipt).forecast,null);
    const gemma=compare({model:'google/gemma-4-12B-it',quantization:'Q8_0',firstFileBytes:12669645728});
    assert.equal(gemma.forecast,null);
    assert.ok(gemma.reference);
    assert.match(gemma.notes.join(' '),/size differs/);
    for (const change of [{context:113},{reusedTokens:51},{outputTokens:1.5},{decodeTokS:'10'},
            {decodeTokS:Infinity},{promptMs:-1},{firstVisibleMs:8500},{notes:'private'},{baseline:1},{schema:'v2'}])
        assert.throws(()=>compare(change),/Desktop/);
    assert.throws(()=>e.compareDesktopMeasurement('x'.repeat(17000)),/large/);
    assert.throws(()=>e.compareDesktopMeasurement(receipt,'toString'),/hardware/);
});
test('32K reservation affects memory and exact setup without moving decode depth',()=>{
    const req={hardware,model:'qwen4_35b_a3b',quantization:receipt.quantization,promptTokens:50,outputTokens:64};
    const reserved={...req,reservedTokens:32768};
    const a=e.predict(req), b=e.predict(reserved);
    assert.ok(b.fits);
    assert.equal(b.synthetic.residentKvGB,0.69206016);
    assert.ok(b.synthetic.residentKvGB>200*a.synthetic.residentKvGB);
    assert.equal(a.synthetic.kvReadGB,b.synthetic.kvReadGB);
    assert.equal(a.decode.tokensPerSecond,b.decode.tokensPerSecond);
    assert.equal(a.prefill.tokensPerSecond,b.prefill.tokensPerSecond);
    assert.equal(e.createBenchmark(reserved,{decodeTokS:10}).setup.reservedTokens,32768);
    assert.throws(()=>e.predict({...req,reservedTokens:113}),/Reserved/);
    assert.throws(()=>e.predict({...req,runtime:'arcane'}),/Xe2|B70/);
    assert.equal(e.predict({...req,hardware:'Intel Arc Pro B70'}).xe1Reference,undefined);
    assert.equal(e.predict({...req,quantization:'q4'}).xe1Reference,null);
    assert.deepEqual(a.xe1Reference,compare().reference);
});
