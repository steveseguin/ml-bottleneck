import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {createEngine} from '../dist/mlbottleneck-engine.mjs';
import {listGGUF} from '../scripts/gguf-listings.mjs';

const load=name=>JSON.parse(fs.readFileSync(new URL('../data/checkpoints/'+name+'.json',import.meta.url)));
const engine=createEngine();
const presets=engine.catalogs.MODEL_PRESETS;
const catalog=load('catalog');
const close=(a,b)=>assert.ok(Math.abs(a-b)<1e-8,a+' != '+b);

test('inventory accounts for every preset and separates complete files from Hub metadata',()=>{
    const keys=catalog.rows.flatMap(r=>r.keys).concat(catalog.unresolved);
    assert.deepEqual(keys.sort(),Object.keys(presets).sort());
    assert.equal(new Set(catalog.rows.map(r=>r.repo.toLowerCase())).size,catalog.rows.length);
    for (const r of catalog.rows) {
        if (r.source!=='unavailable') assert.match(r.revision,/^[a-f0-9]{40}$/);
        if (r.source==='headers') {
            assert.ok(r.shards>0 && r.headerBytes>=8*r.shards && r.tensorCount>0 && r.payloadBytes>0,r.repo);
        } else assert.equal(r.payloadBytes,undefined,r.repo);
        for (const key of r.keys) {
            const score=engine.scoreModel({model:key,promptTokens:32640,outputTokens:128,quantization:'q4'});
            assert.ok(Number.isFinite(score.totalReadGB)&&score.totalReadGB>0,key);
        }
    }
});

test('pinned GGUFs conserve tensor bytes and charge only selected experts per token',async()=>{
    const seen=new Set();
    assert.ok(catalog.profiles.length>=36);
    for (const p of catalog.profiles) {
        const model=presets[p.key],f=model.quantProfiles.find(t=>t.label===p.label);
        const id=p.key+' '+p.label;
        assert.equal(model.hfId,p.target);
        assert.ok(!seen.has(id));seen.add(id);
        assert.equal(f.inventoryHash,p.hash);
        assert.deepEqual(p.packed,f.packed);
        const [experts,shared,output]=p.packed;
        assert.equal(p.payloadBytes,experts+shared+output+p.lookup+p.input+p.auxiliary);
        const fileSize=p.files.reduce((sum,[,bytes])=>sum+bytes,0);
        assert.ok(fileSize>=p.payloadBytes+p.headerBytes);
        assert.ok(fileSize-p.payloadBytes-p.headerBytes<=(p.tensorCount+p.files.length)*32);
        const req={model:p.key,promptTokens:32640,outputTokens:128};
        const s=engine.scoreModel({...req,quantization:p.label});
        close(s.checkpointGB,p.payloadBytes/1e9);
        close(s.lookupGB,p.lookup/1e9);
        close(s.activeWeightReadGB,(shared+output+(experts?experts*model.activeExperts/model.numExperts:0))/1e9);
        if (p.lookup) assert.ok(s.lookupReadGB>0 && s.lookupReadGB<0.001);
        assert.ok(!engine.scoreModel({...req,quantization:f.family}).mixedReads);
        for (const [file,,digest] of p.files) {
            assert.match(digest,/^[0-9a-f]{64}$/);
            const uri='https://huggingface.co/'+p.repo+'/blob/'+p.revision+'/'+file;
            assert.equal((await engine.loadHuggingFaceModel(uri)).quantization,p.label);
            close(engine.scoreModel({...req,quantization:file.split('/').pop()}).checkpointGB,s.checkpointGB);
        }
    }
});

test('sidecars, unrelated files and other pinned revisions cannot identify a verified target',async()=>{
    const p=catalog.profiles.find(r=>r.target.includes('Glimmer')&&r.label==='Q8_0');
    const file=p.files[0][0];
    const url='https://huggingface.co/'+p.repo+'/blob/';
    for(const name of ['mmproj-'+file,'dflash-'+file,'wrong-Q8_0.gguf']) {
        assert.equal((await engine.loadHuggingFaceModel(url+p.revision+'/'+name)).quantization,null);
        assert.ok(!engine.scoreModel({model:p.key,quantization:name}).mixedReads);
    }
    assert.equal((await engine.loadHuggingFaceModel(url+'a'.repeat(40)+'/'+file)).quantization,null);
});

test('Hub download listings require complete split sets and exclude common sidecars',()=>{
    const make=rfilename=>({rfilename,size:750});
    const first=make('model-00001-of-00002.gguf');
    assert.deepEqual(listGGUF([first,make('dflash-thing.gguf'),make('mmproj-thing.gguf')]),[]);
    assert.deepEqual(listGGUF([make('model-00002-of-00002.gguf'),first]),[[first.rfilename,1500,2]]);
    for (const [repo,revision,entries] of load('files')) {
        const row=catalog.rows.find(r=>r.repo===repo);
        assert.equal(row.revision,revision);
        assert.equal(row.ggufFiles,entries.length);
        for (const [name,size,n] of entries) {
            assert.ok(name.toLowerCase().endsWith('.gguf') && size>0 && n>=1);
        }
    }
});

test('EP6 display uses paired unprofiled measurements only',()=>{
    const run=load('ep6');
    assert.equal(run.timings,'unprofiled');
    assert.equal(new Set(run.rows.map(r=>r.record)).size,run.rows.length);
    for (const r of run.rows) {
        assert.equal(r.runs,3);
        assert.equal(r.outputTokens,32);
        assert.equal(r.inputTokens,2048);
        assert.ok(r.firstMs>0 && r.decodeMs>0);
        assert.ok(run.rows.some(s=>s.replay===r.replay&&s.mode!==r.mode&&r.build===s.build));
    }
});
