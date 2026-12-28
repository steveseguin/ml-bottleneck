// Verify the SDK against the lab's public, content-free run records.
// No inference, network, third-party packages or model weights required.
import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import {createEngine} from '../dist/mlbottleneck-engine.mjs';

const {schema,machine,models}=JSON.parse(readFileSync(process.argv[2]));
assert.equal(schema,'arcane.windows.xe1.samples.v1');
const hardware='Intel Core Ultra 7 265K (Xe-LPG)';
const engine=createEngine(),device=engine.catalogs.DEVICE_TEMPLATES[hardware];
assert.equal(machine.pci,'8086:7d67');
assert.equal(machine.cu,64);
assert.equal(machine.probe.length,3);
assert.equal(device.memoryGB,machine.globalBytes/1e9);
for (const [key,rate] of Object.entries({read128GBps:device.localBandwidthGBps,
        read512GBps:device.sustainedBandwidthGBps,fp32TF:device.computeTFlops.float32,fp16TF:device.computeTFlops.float16})) {
    const samples=machine.probe.flatMap(p=>p[key]).sort((a,b)=>a-b);
    assert.ok(machine.probe.every(p=>p[key].length===11));
    assert.equal(samples.length,33);
    assert.ok(samples.every(n=>Number.isFinite(n) && n>0));
    assert.equal(machine.medians[key],samples[16]);
    assert.equal(rate,samples[16]);
}
assert.equal(models.length,4);
const names=new Set();
const round=x=>Number(x.toFixed(2));
for (const {model,format,firstFileBytes,runs} of models) {
    names.add(model);
    const [prose,code,held]=runs;
    assert.deepEqual(runs.map(r=>r.case),['prose','code','long']);
    assert.equal(new Set(runs.map(r=>r.worker)).size,1);
    for (const row of runs) {
        assert.ok(Number.isSafeInteger(row.promptTokens) && row.promptTokens>0);
        assert.ok([row.promptMs,row.decodeMs,row.firstTokenMs,row.elapsedMs].every(n=>Number.isFinite(n) && n>0));
        assert.ok(row.elapsedMs>=row.firstTokenMs);
        assert.ok(Array.isArray(row.ids) && row.ids.every(n=>Number.isSafeInteger(n) && n>=0));
        assert.equal(row.ids.length,64);
        assert.equal(row.outputTokens,64);
        assert.equal(row.decodeSteps,63);
        assert.equal(row.context,32768);
        assert.match(row.worker,/^[0-9a-f]{64}$/);
    }
    const key=Object.keys(engine.catalogs.MODEL_PRESETS).find(k=>engine.catalogs.MODEL_PRESETS[k].hfId===model);
    assert.ok(key,model);
    const {xe1Reference:r}=engine.predict({model:key,quantization:format,hardware,
        promptTokens:prose.promptTokens,outputTokens:64,reservedTokens:32768});
    assert.equal(r.firstFileBytes,firstFileBytes);
    const range=f=>[prose,code].map(f).sort((a,b)=>a-b);
    assert.deepEqual(r.promptTokens,range(x=>x.promptTokens));
    assert.deepEqual(r.prefillTokS,range(x=>round(1000*x.promptTokens/x.promptMs)));
    assert.deepEqual(r.decodeTokS,range(x=>round(1000*x.decodeSteps/x.decodeMs)));
    const pooled=126000/(prose.decodeMs+code.decodeMs),observed=63000/held.decodeMs;
    assert.equal(r.estimatedDecodeTokS,round(pooled));
    assert.deepEqual(r.validation,{promptTokens:held.promptTokens,observedDecodeTokS:round(observed),
        errorPercent:round(100*(pooled/observed-1))});
    console.log(model,format,round(pooled),'estimated',round(observed),'held out');
}
assert.equal(names.size,4);
