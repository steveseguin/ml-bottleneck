#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import {profileOffline,readCheckpoint,readGGUF,verifyMetadata,checkpoints,labReplay,compareRun,
  rankExperiments,sweepOffline,compareBatches,prepareRuns,optimizeOffline,sensitivityOffline,b70LabProfile} from '../sdk/profiler.mjs';
import {createEngine} from '../dist/mlbottleneck-engine.mjs';
import {profileIdealModel} from '../model-ideal-profile.mjs';

function localReader(directory){
  return (name,start,length)=>{
    if(path.basename(name)!==name)throw new Error('Use a file name relative to the checkpoint directory.');
    const fd=fs.openSync(path.join(directory,name),'r');
    try{
      const total=fs.fstatSync(fd).size;
      const n=length??total;
      if(n>32*1024*1024||n+start>total)throw new Error('Invalid metadata range in '+name);
      const bytes=Buffer.alloc(n);
      if(fs.readSync(fd,bytes,0,n,start)!==n)throw new Error('Truncated header');
      return {bytes,total};
    }finally{fs.closeSync(fd);}
  };
}
const json=file=>JSON.parse(fs.readFileSync(file,'utf8'));
function save(file,record){
  const data=JSON.stringify(record)+'\n';
  const stat=fs.statfsSync(path.dirname(file));
  if(stat.bavail*stat.bsize<Buffer.byteLength(data))throw new Error('Insufficient free space');
  const fd=fs.openSync(file,'wx');
  try{fs.writeFileSync(fd,data);}finally{fs.closeSync(fd);}
}
async function main(){
  const [mode,...args]=process.argv.slice(2);
  if(mode==='--sensitivity'||mode==='--lab-profile'){
    const [source,out,probes]=args;
    if(!source||!out||args.length>(mode==='--sensitivity'?3:2))throw new Error('Use '+mode+' REPORT.json NEW_OUTPUT.json');
    const engine=createEngine(),record=json(source),input=record.input??record;
    if(mode==='--lab-profile'&&input.device?.template&&input.device.template!=='Intel Arc Pro B70')
      throw new Error('The lab profile only applies to Intel Arc Pro B70');
    const r=mode==='--sensitivity'?await sensitivityOffline(engine,input,probes?json(probes):undefined):
      await profileOffline(engine,{...input,device:b70LabProfile(engine)});
    save(out,r);
    console.log(JSON.stringify(r.trials?r.trials.map(({field,value,status,deltaPct})=>({field,value,status,deltaPct})):
      {id:r.id,status:r.status,decode:r.decode?.scheduledTokS,ttftMs:r.ttftMs}));
    return;
  }
  if(mode==='--prepare'){
    save(args[3],prepareRuns(json(args[0]),args[1],args[2]));
    return;
  }
  if(mode==='--sweep'||mode==='--arrivals'||mode==='--optimize'){
    const s=json(args[0]);
    const fn=mode==='--sweep'?sweepOffline:mode==='--optimize'?optimizeOffline:compareBatches;
    save(args[2],await fn(createEngine(),s.input??s,json(args[1])));
    return;
  }
  if(['--lab','--compare','--rank'].includes(mode)){
    const record=json(args[0]);
    const result=mode==='--lab'?labReplay(record):mode==='--compare'?compareRun(record,json(args[1])):rankExperiments(record,json(args[1]));
    console.log(JSON.stringify(result,null,2));
    return;
  }
  if(mode==='--collect'||mode==='--gguf'){
    const [model,out,dir,...shards]=args;
    if(!model||!out||!Object.hasOwn(checkpoints,model)&&mode==='--collect')
      throw new Error('Use --collect MODEL NEW_METADATA.json [LOCAL_DIR]. Models: '+Object.keys(checkpoints).join(', '));
    if(fs.existsSync(out))throw new Error('Choose a new metadata file');
    const data=mode==='--gguf'?await readGGUF(model,shards,localReader(dir)):
      await readCheckpoint(model,dir?{read:localReader(dir)}:{});
    await verifyMetadata(data);
    save(out,data);
    console.log(JSON.stringify({model,tensors:data.tensors.length,metadataBytes:data.metadataBytes,cachedBytes:fs.statSync(out).size,payloadBytes:data.payloadBytes,hash:data.hash}));
    return;
  }
  if(mode==='--offline'){
    const [file,out,...extras]=args;
    if(!file||!out||extras.length>2)throw new Error('Use --offline TARGET_OR_REPORT.json NEW_REPORT.json [OPTIONS.json] [DRAFT.json]');
    const saved=json(file);
    const input=saved.input??(saved.target?saved:{target:saved});
    const options=extras[0]?json(extras[0]):{};
    const request={...input,bf16:options.bf16??input.bf16,workload:{...input.workload,...options.workload},
      device:options.device??input.device,draft:extras[1]?json(extras[1]):input.draft};
    const report=await profileOffline(createEngine(),request);
    save(out,report);
    console.log(JSON.stringify({id:report.id,status:report.status,reason:report.reason,peakBytes:report.memory?.peak,
      prefill:report.prefill,decode:report.decode,next:report.next,report:out,
      peakAnalyzerKiB:process.resourceUsage().maxRSS,temporaryFileBytes:0,reportBytes:fs.statSync(out).size}));
    return;
  }
  const [planFile,outFile,...rest]=process.argv.slice(2);
  if(!planFile||!outFile||rest.length)throw new Error('Usage: node scripts/profile-model.mjs PLAN.json NEW_REPORT.json');
  const plan=JSON.parse(fs.readFileSync(planFile,'utf8'));
  const snapshot=JSON.parse(fs.readFileSync(new URL('../dist/localmaxxing-snapshot.json',import.meta.url),'utf8'));
  const engine=createEngine({snapshot});
  const report=profileIdealModel(plan.request??plan,engine,plan.options??{});
  fs.writeFileSync(outFile,JSON.stringify(report,null,2)+'\n',{flag:'wx'});
  console.log(JSON.stringify({model:report.request.model,hardware:report.deviceBudgets.map(x=>x.device),planner:report.planner,logicalShapeGraph:!!report.detailedShapeGraph,report:outFile},null,2));
}
main().catch(e=>{console.error(e.message);process.exitCode=1;});
