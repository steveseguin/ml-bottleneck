// A capacity cross-check against independent Hub file lengths. No latency claims.
import fs from 'node:fs';
import assert from 'node:assert/strict';
import {createEngine} from '../dist/mlbottleneck-engine.mjs';
const e=createEngine();
const {rows,profiles,unresolved}=JSON.parse(fs.readFileSync('data/checkpoints/catalog.json','utf8'));
const headers=rows.filter(r=>r.source==='headers');
const unique=[...new Map(headers.map(r=>[(r.canonical||r.repo).toLowerCase()+'@'+r.revision,r])).values()];
const sum=(items,fn)=>items.reduce((n,r)=>n+fn(r),0);
const count=(list,check)=>list.filter(check).length;
const presets=sum(rows,r=>r.keys.length)+unresolved.length;
console.log(presets+' planner presets, '+sum(headers,r=>r.keys.length)+' with Safetensors directories, '+
    unresolved.length+' without a source mapping.');
console.log(count(rows,r=>r.community)+' community models, '+count(rows,r=>r.community&&r.revision)+' pinned, '+
    count(headers,r=>r.community)+' fully inventoried.');
console.log(unique.length+' distinct inventories, '+sum(unique,r=>r.shards)+' shards, '+
    sum(unique,r=>r.tensorCount).toLocaleString('en-US')+' tensors.');
console.log(count(rows,r=>r.ranks)+' trending, '+count(rows,r=>r.ranks&&r.keys.length)+' mapped to a preset, '+
    count(headers,r=>r.ranks)+' fully inventoried.');
console.log(profiles.length+' GGUFs across '+new Set(profiles.map(r=>r.key)).size+' models and '+
    sum(profiles,r=>r.files.length)+' files.');
console.log('Total directory bytes '+(sum(unique,r=>r.headerBytes)+sum(profiles,p=>p.headerBytes))+
    ', aggregate tensor bytes '+(sum(unique,r=>r.payloadBytes)+sum(profiles,p=>p.payloadBytes))+'.');
const results=profiles.map(p=>{
    const model=p.key, f=e.catalogs.MODEL_PRESETS[model].quantProfiles.find(q=>q.label===p.label);
    const measured=sum(p.files,file=>file[1]);
    const estimate=quantization=>e.scoreModel({model,quantization}).checkpointGB*1e9;
    const exact=estimate(p.label);
    assert.ok(Math.abs(exact-p.payloadBytes)<1);
    assert.ok(Math.abs(measured-exact-p.headerBytes)<=(p.tensorCount+p.files.length)*32);
    const error=n=>100*Math.abs(n/measured-1);
    return {family:error(estimate(f.family)),profile:error(exact)};
});
for(const k of ['family','profile']) {
    const series=results.map(r=>r[k]).sort((a,b)=>a-b);
    const pct=q=>series[Math.ceil(q*series.length)-1].toFixed(3)+'%';
    console.log(k+' absolute difference from published file length, median '+pct(.5)+', p90 '+pct(.9)+', max '+pct(1));
}
