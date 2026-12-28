// Interpret the staged directories with the same reader as the offline profiler.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {readGGUF} from '../sdk/gguf.mjs';

export function projectionBytes(meta, model) {
    const {config:c, tensors} = meta;
    const arch = c['general.architecture'];
    const field = name => c[arch + '.' + name];
    const layers = field('block_count') - (field('nextn_predict_layers') || 0);
    assert.equal(layers, model.numLayers);
    assert.equal(field('embedding_length'), model.hiddenSize);
    assert.equal(field('expert_count') || 0, model.isMoE ? model.numExperts : 0);
    assert.equal(field('expert_used_count') || 0, model.isMoE ? model.activeExperts : 0);
    let experts=0, shared=0, output=0, lookup=0, auxiliary=0, input=0;
    const routed = new Set(), seen = new Set();
    for (const {name, shape, bytes} of tensors) {
        const block = /^blk\.(\d+)\./.exec(name);
        if (block && Number(block[1]) >= layers) { auxiliary += bytes; continue; }
        if (block) seen.add(Number(block[1]));
        if (name === 'per_layer_token_embd.weight') {
            if (model.ple) assert.deepEqual(shape, [model.ple.rows, model.ple.width]);
            lookup += bytes;
        } else if (name === 'output.weight' || (meta.tiedOutput && name === 'token_embd.weight')) {
            assert.equal(shape.at(-1),model.hiddenSize);
            output += bytes;
        } else if (name === 'token_embd.weight') input += bytes;
        else if (name.includes('_exps.')) {
            assert.ok(block && shape.length===3 && shape[0]===model.numExperts);
            routed.add(Number(block[1]));
            experts += bytes;
        } else shared += bytes;
    }
    assert.equal(seen.size, layers);
    assert.equal(routed.size, model.isMoE ? layers : 0);
    assert.ok(output > 0 && shared > 0 && (input > 0 || meta.tiedOutput));
    assert.equal(experts+shared+output+lookup+input+auxiliary, meta.payloadBytes);
    return {packed:[experts,shared,output], lookup, input, auxiliary};
}

export async function profileGGUF(dir, job, model) {
    const {repo,revision,label,files} = job;
    assert.match(revision,/^[0-9a-f]{40}$/);
    const sources = new Map(files.map(f=>{
        assert.match(f.header,/^[a-f0-9]{64}\.gguf-header$/);
        return [f.rfilename, {bytes:fs.readFileSync(path.join(dir,f.header)),total:f.size}];
    }));
    const m=await readGGUF(job.target,[...sources.keys()],(name,at,n)=>{
        const {bytes,total}=sources.get(name);
        return {bytes:bytes.subarray(at,at+n),total};
    });
    for(const f of m.files) assert.equal(f.headerBytes,sources.get(f.shard).bytes.length);
    const {packed,lookup,input,auxiliary}=projectionBytes(m,model);
    fs.writeFileSync(path.join(dir,files[0].header+'.parsed'), JSON.stringify(m));
    const core=m.payloadBytes-lookup;
    const count=m.tensors.filter(t=>t.name!=='per_layer_token_embd.weight')
        .reduce((s,t)=>s+t.shape.reduce((a,b)=>a*b,1),0);
    const family=label==='Q8_0'?'int8':label.includes('Q5')?'q5':'q4';
    const sourceUrl='https://huggingface.co/'+repo+'/blob/'+revision+'/'+files[0].rfilename;
    return {
        profile:{label,family,coreGB:core/1e9,lookupGB:lookup/1e9,packed,
            firstFileBytes:files[0].size, filenames:files.map(f=>f.rfilename.split('/').pop()),
            bitsPerWeight:Number((core*8/count).toFixed(5)),sourceUrl,inventoryHash:m.hash},
        evidence:{repo,revision,label,hash:m.hash,headerBytes:m.metadataBytes,payloadBytes:m.payloadBytes,
            tensorCount:m.tensors.length,types:[...new Set(m.tensors.map(t=>t.dtype))].sort(),
            input,auxiliary,lookup,packed,files:files.map(f=>[f.rfilename,f.size,f.sha256])}
    };
}
