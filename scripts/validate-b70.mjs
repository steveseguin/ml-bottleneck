#!/usr/bin/env node
// Run only on a host with local checkpoints. The other modes never start a launcher.
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import {fileURLToPath} from 'node:url';
import {createHash,randomUUID} from 'node:crypto';
import {spawnSync} from 'node:child_process';
import {isDeepStrictEqual as same} from 'node:util';
import {checkpoints,readCheckpoint,verifyMetadata} from '../sdk/checkpoint.mjs';
import {prepareRuns,compareRun} from '../sdk/profile-evidence.mjs';

const usage='node scripts/validate-b70.mjs plan|simulate|run|import REPORTS NEW_DIRECTORY [CONFIG.json for run | PREVIOUS_DIRECTORY for import]';
const names=['llama','qwen','three'];
const source='11caa64e509d2c7e5ef02a199d4d535da36f434b';
const script=name=>fileURLToPath(new URL(name,import.meta.url));
const hash=data=>createHash('sha256').update(data).digest('hex');
const check=(ok,msg)=>{if(!ok)throw new Error(msg);};
const read=file=>JSON.parse(fs.readFileSync(file,'utf8'));
const save=(file,x)=>fs.writeFileSync(file,JSON.stringify(x,null,2)+'\n',{flag:'wx'});
const lines=(text,regex,field)=>{
    const hits=[...text.matchAll(regex)];
    check(hits.length===1,'Missing or duplicate '+field);
    return hits[0];
};

async function loadCases(dir){
    const cases={};
    for(const name of names){
        const data=fs.readFileSync(path.join(dir,name+'.report.json'));
        const report=JSON.parse(data);
        const {target,draft,device,workload:w}=report.input;
        const dense=name==='llama',spec=name==='three';
        check(report.schema==='mlbottleneck.offline-profile.v1'&&report.status==='conditional'&&
            report.prefill?.tokens===4096&&report.decode?.tokens===127&&/^[0-9a-f]{64}$/.test(report.id),
            'Expected a frozen 4096/128 profile for '+name);
        check(target.model===(dense?'llama3_8b':'qwen4_35b_a3b')&&
            (spec?draft?.model==='dflash2':!draft)&&w.weights===(dense?'FP16':'XeBit4')&&
            w.draftTokens===(spec?7:0)&&w.dispatch.mtp===false&&w.dispatch.dflash2===spec&&
            (dense||w.placement==='host'&&w.lookup==='INT8'&&w.activeExperts===8)&&
            !w.hostKV&&!w.expertOffload&&w.kv==='FP16'&&w.sampling==='greedy'&&w.quality==='reference'&&
            !w.cacheTokens&&w.promptTokens===4096&&w.outputTokens===128&&w.batch===1&&w.devices===1&&
            device.template==='Intel Arc Pro B70','Incompatible reference settings for '+name);
        for(const m of [target,draft].filter(Boolean)){
            await verifyMetadata(m);
            check(same([m.repo,m.revision],checkpoints[m.model]),'Unexpected pinned revision for '+name);
        }
        cases[name]={report,sha256:hash(data)};
    }
    const a=cases.qwen.report.input,b=cases.three.report.input;
    check(a.target.hash===b.target.hash&&same(a.device,b.device)&&
        ['chunk','context','slotLimit','tokenIds','runtime','routing','tableWarm'].every(k=>same(a.workload[k],b.workload[k])),
        'Use the same target, prompt, hardware and runtime settings in both Qwen4 reports');
    return cases;
}

function plan(cases,config,session=randomUUID()){
    const trials={},schedule=[];
    for(const name of names){
        const {report,sha256}=cases[name];
        const buildId=name==='llama'?config.denseBuild:config.build;
        const t=prepareRuns(report,buildId,config.deviceId);
        const {arms,...settings}=t;
        trials[name]={...settings,sha256,arms:arms.filter(a=>a.timing==='unprofiled')};
    }
    const add=(name,warmup=false)=>{
        const key=String(schedule.length+1).padStart(2,'0')+'-'+name;
        schedule.push({key,name,warmup,runId:session+'/'+key});
    };
    add('llama',true);
    for(let i=0;i<4;i++)add('llama');
    add('qwen',true);add('three',true);
    // Counterbalance startup drift. Each Qwen4 arm gets four timed repetitions.
    for(const key of 'ABBABAAB')add(key==='A'?'qwen':'three');
    return {schema:'mlbottleneck.validation.v1',session,referenceSource:source,
        kind:config.kind,deviceId:config.deviceId,profile:config.profile,card:config.card,trials,schedule};
}

function request(plan,job){
    const t=plan.trials[job.name];
    return {...job,id:t.id,kind:plan.kind,card:plan.card,deviceId:t.deviceId,buildId:t.build,
        reportSha256:t.sha256,workload:t.workload,targetRevision:t.target,draftRevision:t.draft,
        tokenIds:t.tokenIds,expected:t.arms[0].expected,windows:Object.fromEntries(t.arms.map(a=>[a.phase,a.windowDefinition]))};
}

// No read extends past the Safetensors or lookup header. Payload identity requires
// a separate trusted checkpoint manifest on the machine running inference.
async function checkLocal(metadata,directory){
    check(typeof directory==='string'&&path.isAbsolute(directory),'Use absolute local checkpoint directories');
    const local=await readCheckpoint(metadata.model,{read(name,start,length){
        const fd=fs.openSync(path.join(directory,name),'r');
        try{
            const total=fs.fstatSync(fd).size,n=length??total;
            check(n<=32*1024*1024&&start+n<=total,'Invalid local metadata size');
            const bytes=Buffer.alloc(n);
            check(fs.readSync(fd,bytes,0,n,start)===n,'Truncated '+name);
            return {bytes,total};
        }finally{fs.closeSync(fd);}
    }});
    check(metadata.hash===local.hash,'Local metadata does not match '+metadata.model);
}

async function preflight(cases,cfg){
    check(Number.isSafeInteger(cfg.card)&&cfg.card>=0&&['none','trace','counters'].includes(cfg.profile),'Invalid card or profile');
    for(const name of names){
        const adapter=cfg.adapters?.[name];
        if(adapter){
            check(Array.isArray(adapter)&&adapter.length&&adapter.every(v=>typeof v==='string'&&v.length),
                'Provide an executable argument array for '+name);
            continue;
        }
        const {target,draft,workload:w}=cases[name].report.input;
        check(w.context<=16384&&w.context===w.effectiveContext,'Use an explicit single-slot context such as 8192 for '+name);
        if(name==='llama')await checkLocal(target,cfg.llama);
        else{
            check(w.runtime==='arcane'&&w.chunk>=256&&w.chunk<=2048,'Use a single-card Arcane workload and supported chunk size');
            if(draft)check(!w.draftHead||w.draftHead==='shortlist','Use the starting XeBit4 shortlist for native runs');
            if(draft)check(!w.draftPrefillSkip,'Native comparison requires full draft prefill');
            check(path.isAbsolute(cfg.arcane)&&fs.statSync(cfg.arcane).isFile(),'Specify the local b70_engine binary');
            if(draft)await checkLocal(draft,cfg.draft);
            if(!draft||cfg.adapters?.qwen)await checkLocal(target,cfg.qwen);
        }
    }
    if(!cfg.adapters?.qwen||!cfg.adapters?.three){
        const binary=hash(fs.readFileSync(cfg.arcane));
        check(!cfg.arcaneSha256||cfg.arcaneSha256===binary,'Arcane binary hash mismatch');
        cfg.build+='@sha256:'+binary;
    }
}

function launcher(cfg,req,file){
    const threads=String(Math.max(1,Math.min(2,Math.floor(os.availableParallelism()/2))));
    const env={...process.env,OMP_NUM_THREADS:threads,MKL_NUM_THREADS:threads,OPENBLAS_NUM_THREADS:threads,
        B70_PLE_THREADS:threads,HF_HUB_OFFLINE:'1',TRANSFORMERS_OFFLINE:'1'};
    if(cfg.adapters?.[req.name])return {argv:[...cfg.adapters[req.name],file],env};
    if(req.name==='llama')return {argv:[cfg.python??'python3',script('validate-dense.py'),cfg.llama,file],env};
    const w=req.workload;
    const argv=[cfg.arcane,'--model',cfg.qwen,'--ple',path.join(cfg.qwen,'ngram_int8_row128.bin'),
        '--no-ple-vram','--card',String(req.card),'--slots','1','--ctx',String(w.context),
        '--mode','lossless','--kv','f16','--temp','0','--mtp','0','--tokens',req.tokenIds.join(','),'--gen',String(w.outputTokens)];
    Object.assign(env,{B70_XEBIT4_BF16_BA:'0',B70_XEBIT4_BF16_HC:'0',B70_XEBIT4_BF16_LMH:'0',
        B70_PREFILL_CHUNK:String(w.chunk),B70_MTP_SHORTLIST:'81920',B70_DCGDN:'1',B70_LOOKUP_N:'0'});
    if(w.draftTokens){
        argv.push('--dflash',cfg.draft,'--spec',String(w.draftTokens));
        Object.assign(env,{B70_DF2_WEIGHTS:{BF16:'bf16',Q4_0:'q4',Q8_0:'q8'}[w.draftFormat],B70_DF2_P_MIN:'0',
            B70_DF2_ADAPTIVE:'0',B70_DF2_FAST_ADAPT:'0',B70_DF2_TREE_ADAPT:'0',B70_DDTREE:'0',
            B70_DF2_PREFILL_SKIP:'0',B70_DF2_STATS:'1'});
    }
    return {argv,env,arcane:true};
}

function receipt(req){
    const {kind,id,buildId,deviceId,runId,reportSha256,tokenIds,windows}=req;
    return {kind,id,buildId,deviceId,runId,reportSha256,tokenIds,windows};
}

function parseArcane(req,stdout,stderr){
    const pref=lines(stdout,/^PREFILL\s+(\d+) tok in ([\d.]+) ms \([^)]+\)\r?$/gm,'fresh prefill');
    const dec=lines(stdout,/^DECODE\s+(\d+) tok in ([\d.]+) ms \([^)]+\) \[(.+)\]\r?$/gm,'decode');
    const ids=lines(stdout,/^TOKENS ([0-9,]+)\r?$/gm,'generated tokens')[1].split(',').map(Number);
    const startup=lines(stderr,/^\[b70_engine\] Loaded .*arch=qwen4exp MoE 256x8,.* on card\(s\) (.+) \(TP=1\) \| ctx=(\d+) slots=1 kv=f16 mode=lossless mtp=0( spec=dflash2\(k=7\))? \| VRAM=([\d.]+) GiB/gm,'single-card Lossless Qwen4 startup');
    const card=startup[1].match(/^(\d+)(?: \[([0-9a-f:.]+)\])?$/i);
    check(card&&Number(card[1])===req.card,'Arcane loaded a different card');
    if(/^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$/i.test(req.deviceId))
        check(card[2]?.toLowerCase()===req.deviceId.toLowerCase(),'Missing or mismatched PCI address');
    const spec=req.name==='three';
    check(+pref[1]===4096&&+dec[1]===128&&ids.length===128,'Early stop, restored cache or incomplete output');
    check(+startup[2]===req.workload.context&&Boolean(startup[3])===spec&&
        dec[3].startsWith('kv=f16, tp=1, slots=1, '+(spec?'dflash2=7,':'mtp=0,'))&&dec[3].endsWith('mode=lossless'),
        'Resolved runtime settings differ from the request');
    let acceptance=null;
    if(spec){
        const settings=lines(stderr,/^\[b70_engine\] DFlash-2 attached: spec=7 dcgdn=1 .*lm_head=(\S+) .*p_min=0\.000 adaptive=0 tree_adapt=0 lookup_n=0 .*ddtree=off/gm,'fixed DFlash-2 chain');
        const packing=lines(stderr,/^\[b70_engine\] DFlash-2 drafter .* weights=(\w+),/gm,'draft packing');
        check(/^shortlist(?:\+widen)?\(81920\/rank0\)$/.test(settings[1]),'Expected the 81920-row XeBit4 draft shortlist');
        check(packing[1]===({Q4_0:'q4_0_p',Q8_0:'q8_0_p',BF16:'bf16'})[req.workload.draftFormat],'Unexpected draft precision');
        const totals=lines(dec[3],/steps=(\d+), .*accept=(\d+)\/(\d+)/g,'DFlash acceptance totals');
        const widened=stderr.match(/\bmtp_shortlist passes=\d+ widened_passes=(\d+)/);
        acceptance={steps:+totals[1],accepted:+totals[2],proposed:+totals[3],head:settings[1],
            widenedPasses:widened?Number(widened[1]):null};
        check(acceptance.accepted<=acceptance.proposed&&acceptance.proposed<=7*acceptance.steps&&
            acceptance.steps+acceptance.accepted===127,'Inconsistent speculative token accounting');
    }
    // Arcane exposes aggregate acceptance only. Do not silently copy requested
    // routes, positions, lookup rows or acceptance prefixes into observations.
    return {...receipt(req),prefillUs:+pref[2]*1000,decodeUs:+dec[2]*1000,outputIds:ids,acceptance,
        cardLabel:startup[1],allocatedGiB:+startup[4],observed:{promptTokens:+pref[1],outputTokens:+dec[1],
            cacheTokens:0,effectiveContext:+startup[2],activeExperts:8,devices:1,slots:1,quality:'reference',
            draftTokens:spec?7:0,draftFormat:spec?req.workload.draftFormat:null,mtp:false,dflash2:spec,kv:'FP16',
            draftHead:spec?'shortlist':null,...(spec?{}:{draftPrefillSkip:null})}};
}

function simulate(req){
    const dense=req.name==='llama';
    const factor=1+Number(req.key.slice(0,2))/100;
    return {...receipt(req),observed:{...req.expected,scenarioMatched:true},
        outputIds:Array.from({length:128},(_,i)=>i+(dense?300:500)),
        prefillUs:400000*factor,decodeUs:(dense?4000000:req.name==='three'?500000:900000)*factor};
}

function analyze(plan,cases,records){
    const references={},samples=[],errors=[];
    check(Array.isArray(records)&&records.length===plan.schedule.length,'Missing or extra receipts');
    for(const [i,job] of plan.schedule.entries()){
        const req=request(plan,job),r=records[i],report=cases[job.name].report;
        for(const [key,v] of Object.entries(receipt(req)))
            check(same(r[key],v),job.key+' receipt mismatch: '+key);
        const ids=r.outputIds,vocab=report.input.target.config.text_config?.vocab_size??report.input.target.config.vocab_size;
        check(Array.isArray(ids)&&ids.length===128&&ids.every(t=>Number.isInteger(t)&&t>=0&&t<vocab),
            job.key+' invalid or incomplete emitted token IDs');
        const control=job.name==='three'?'qwen':job.name;
        references[control]??=ids;
        const mismatch=ids.findIndex((v,i)=>references[control][i]!==v);
        if(mismatch!==-1)errors.push(job.key+' differs from '+control+' at token '+mismatch);
        const sample={key:job.key,runId:req.runId,warmup:job.warmup,qualityPassed:mismatch===-1,
            acceptance:r.acceptance??null,allocatedGiB:r.allocatedGiB??null};
        for(const arm of plan.trials[job.name].arms){
            const wallUs=r[arm.phase+'Us'];
            check(Number.isFinite(wallUs)&&wallUs>0,job.key+' invalid '+arm.phase+' time');
            const observed={...r.observed,promptMatched:true,window:r.windows[arm.phase]};
            const result=compareRun(report,{...arm,runId:req.runId+'/'+arm.phase,qualityPassed:sample.qualityPassed,wallUs,observed});
            const conflicts=Object.keys(arm.expected).filter(k=>Object.hasOwn(observed,k)&&!same(observed[k],arm.expected[k]));
            if(conflicts.length)errors.push(job.key+' resolved setting mismatch: '+conflicts.join(', '));
            sample[arm.phase]={wallUs,tokens:arm.tokens,tokS:arm.tokens*1e6/wallUs,
                status:result.status,missing:result.missing,speedup:result.speedup};
        }
        samples.push(sample);
    }
    const summary={};
    for(const name of names){
        const rows=samples.filter(s=>!s.warmup&&s.key.endsWith('-'+name));
        const stats=field=>{
            const values=rows.map(s=>s[field].tokS).sort((a,b)=>a-b);
            return {median:(values[1]+values[2])/2,min:values[0],max:values[3]};
        };
        const predicted=plan.trials[name].prediction;
        summary[name]={count:rows.length,prefillTokS:stats('prefill'),decodeTokS:stats('decode'),
            frozenRates:{prefillTokS:predicted.prefill.scheduledTokS,decodeTokS:predicted.decode.scheduledTokS},
            comparable:rows.every(s=>s.prefill.status==='matched'&&s.decode.status==='matched')};
    }
    const status=errors.length?'rejected':samples.some(s=>[s.prefill,s.decode].some(p=>p.status==='investigate'))?'investigate':
        Object.values(summary).every(s=>s.comparable)?'matched':'unmatched';
    return {kind:plan.kind,status,session:plan.session,errors,samples,summary:errors.length?null:summary};
}

function execute(command,log){
    const [exe,...args]=command.argv;
    const result=spawnSync(exe,args,{env:command.env,encoding:'utf8',shell:false,windowsHide:true,
        timeout:command.timeout??600000,maxBuffer:16*1024*1024});
    fs.writeFileSync(log+'.stderr',result.stderr??'',{flag:'wx'});
    fs.writeFileSync(log+'.stdout',result.stdout??'',{flag:'wx'});
    if(result.error)throw result.error;
    check(result.status===0,'Launcher failed. Inspect '+log+'.stderr');
    return result;
}

// Native one-shot launchers include loading and both phases. Keep that span
// explicitly mixed and never use instrumented throughput for wall comparisons.
function collectProfiles(cfg,plan,out){
    const profiles={};
    for(const name of names){
        const t=plan.trials[name];
        const req=request(plan,{key:'profile-'+name,name,warmup:false,runId:plan.session+'/profile-'+name});
        const file=path.join(out,'profile-'+name+'.json'),manifest=file+'.manifest.json';
        const capture=path.join(out,'profile-'+name);
        save(file,req);
        save(manifest,{request:t.arms[0].request,buildId:t.build,phase:'mixed',includeLaunches:true,
            id:t.id,runId:req.runId,deviceId:t.deviceId});
        const cmd=launcher(cfg,req,file);
        const argv=[process.execPath,script('profile-kernels.mjs'),'capture','--manifest',manifest,'--out',capture];
        if(cfg.profile==='counters')argv.push('--counter-query');
        if(cfg.unitrace)argv.push('--unitrace',cfg.unitrace);
        argv.push('--',...cmd.argv);
        execute({argv,env:cmd.env,timeout:1300000},capture);
        const report=read(path.join(capture,'kernel-profile.json'));
        profiles[name]={runId:req.runId,id:t.id,phase:report.phase,events:report.eventCount,
            directory:path.basename(capture),counterStatus:report.counterQuery?.status??null};
    }
    return profiles;
}

async function main(){
    const [mode,dir,destination,arg,...rest]=process.argv.slice(2);
    if(mode==='--help'){console.log(usage);return;}
    check(['plan','simulate','run','import'].includes(mode)&&dir&&destination&&
        !!arg===['run','import'].includes(mode)&&!rest.length,usage);
    const cases=await loadCases(dir),out=path.resolve(destination);
    let run,cfg;
    if(mode==='import'){
        const saved=read(path.join(arg,'plan.json'));
        check(['measured','simulated'].includes(saved.kind),'Cannot import an unexecuted plan');
        run=plan(cases,{...saved,build:saved.trials.qwen.build,denseBuild:saved.trials.llama.build},saved.session);
        check(same(run,saved),'The saved plan does not match these frozen reports');
    }else{
        if(mode==='run'){
            cfg={card:0,profile:'none',...read(arg),kind:'measured'};
            for(const k of ['deviceId','build','denseBuild'])check(typeof cfg[k]==='string'&&cfg[k].trim(),'Pin '+k);
            await preflight(cases,cfg);
        }else{
            cfg={card:0,profile:'none',deviceId:'offline',build:source,denseBuild:'offline',
                kind:mode==='plan'?'planned':'simulated'};
        }
        run=plan(cases,cfg);
    }
    fs.mkdirSync(out);
    save(path.join(out,'plan.json'),run);
    if(mode==='plan'){
        console.log('Prepared '+run.schedule.length+' requests. No launcher invoked.');
        return;
    }
    const records=[];
    for(const job of run.schedule){
        const req=request(run,job),base=path.join(out,job.key),file=base+'.request.json';
        save(file,req);
        let result;
        if(mode==='import')result=read(path.join(arg,job.key+'.receipt.json'));
        else if(mode==='simulate')result=simulate(req);
        else{
            const cmd=launcher(cfg,req,file);
            const {stdout,stderr}=execute(cmd,base);
            result=cmd.arcane?parseArcane(req,stdout,stderr):JSON.parse(stdout);
        }
        records.push(result);
        save(base+'.receipt.json',result);
    }
    const report=analyze(run,cases,records);
    save(path.join(out,'summary.json'),report);
    console.log(JSON.stringify({kind:report.kind,status:report.status,summary:report.summary,errors:report.errors}));
    if(report.status!=='matched')process.exitCode=2;
    if(mode==='run'&&cfg.profile!=='none'&&report.status!=='rejected'){
        const profiles=collectProfiles(cfg,run,out);
        save(path.join(out,'profiles.json'),profiles);
        if(Object.values(profiles).some(p=>p.counterStatus==='unavailable')){
            console.error('Incomplete counter coverage. Check profiles.json and the kernel reports.');
            process.exitCode=2;
        }
    }
}
main().catch(e=>{console.error(e.message);process.exitCode=1;});
