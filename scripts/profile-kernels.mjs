#!/usr/bin/env node
// Invoke only on the machine with the GPU and an already working workload.
// No model downloads, driver installs, shell expansion, permissions or CI dispatch.
import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {spawn,spawnSync} from 'node:child_process';
import {createEngine} from '../dist/mlbottleneck-engine.mjs';
import {buildKernelProfile,analyzeKernelTraces} from '../kernel-profile.mjs';
import {attachQueryCounters} from '../kernel-counter-query.mjs';
import {solveKernelGraph} from '../kernel-critical-path.mjs';

const usage = `Usage:
  node scripts/profile-kernels.mjs capture --manifest workload.json --out NEW_DIRECTORY [--unitrace /path/to/unitrace] [--timeout-s 600] [--counter-query] -- PROGRAM ARG...
  node scripts/profile-kernels.mjs analyze --manifest workload.json --out NEW_DIRECTORY TRACE.json [TRACE2.json ...]
Manifest: { "request": { "model": "...", "hardware": "...", "quantization": "...", "runtime": "..." }, "phase": "decode" }
See docs/kernel-profiling.md. The capture command does not download or install anything.`;

const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const readJson = file => { const bytes=fs.readFileSync(file); return {json:JSON.parse(bytes),sha256:hash(bytes)}; };
function parse(args) {
    const [mode,...rest]=args;
    if (!['capture','analyze'].includes(mode)) throw new Error(usage);
    const options={}, positional=[];
    for(let i=0;i<rest.length;i++){
        const arg=rest[i];
        if(arg==='--'){ positional.push(...rest.slice(i+1));break; }
        if(arg.startsWith('--')){
            const key=arg.slice(2);
            if(key==='counter-query'){if(options[key])throw new Error('Duplicate --counter-query');options[key]=true;continue;}
            if(!['manifest','out','unitrace','timeout-s'].includes(key)||key in options||i+1===rest.length||rest[i+1].startsWith('--')) throw new Error('Invalid option: '+arg);
            options[key]=rest[++i];
        } else {
            if(mode==='capture') throw new Error('Separate workload argv with --.');
            positional.push(arg);
        }
    }
    if(!options.manifest||!options.out||!positional.length) throw new Error(usage);
    if(mode==='capture'&&(!rest.includes('--')||positional[0].startsWith('-'))) throw new Error('Separate workload argv with --.');
    if(mode==='analyze'&&('unitrace' in options||'timeout-s' in options||'counter-query' in options)) throw new Error('Capture options are invalid for analyze.');
    const timeout=Number(options['timeout-s']??600);
    if(!Number.isInteger(timeout)||timeout<1||timeout>86400) throw new Error('timeout-s must be an integer from 1 to 86400.');
    return {mode,options,positional,timeout};
}
function capture(command,args,timeout) {
    return new Promise((resolve,reject)=>{
        const posix=process.platform!=='win32';
        const child=spawn(command,args,{stdio:'inherit',shell:false,detached:posix,windowsHide:true});
        let stopping=false, escalation;
        let reason=null;
        function signal(sig) {
            if(!child.pid)return;
            try { if(posix) process.kill(-child.pid,sig);else child.kill(sig); }
            catch(e){ if(e.code!=='ESRCH') console.error('Could not signal profiler process:',e.message); }
        }
        function stop(why) {
            if(stopping)return; stopping=true;reason=why;signal('SIGTERM');
            escalation=setTimeout(()=>signal('SIGKILL'),3000);escalation.unref();
        }
        const timer=setTimeout(()=>stop('Capture timed out'),timeout*1000);
        const onInt=()=>stop('Capture interrupted'),onTerm=()=>stop('Capture terminated');
        process.on('SIGINT',onInt);process.on('SIGTERM',onTerm);
        function cleanup(){clearTimeout(timer);clearTimeout(escalation);process.removeListener('SIGINT',onInt);process.removeListener('SIGTERM',onTerm);}
        child.on('error',err=>{cleanup();reject(err);});
        child.on('close',(code,sig)=>{if(stopping&&posix) signal('SIGKILL');cleanup();if(reason||code!==0)reject(new Error(reason||`Profiler/workload failed: ${code??sig}`));else resolve();});
    });
}
function queryTraces(dir) {
    const files=[];
    for(const entry of fs.readdirSync(dir,{withFileTypes:true})){
        const file=path.join(dir,entry.name);
        if(entry.isDirectory())files.push(...queryTraces(file));
        else if(entry.isFile()&&entry.name==='chrome_trace.json')files.push(file);
    }
    return files;
}
function readQueryTrace(traceFile) {
    const {json,sha256}=readJson(traceFile),dir=path.dirname(traceFile);
    const pid=path.basename(dir).match(/\.(\d+)$/)?.[1];
    const deviceCsvs=new Map(),csvHashes=[];
    for(const entry of fs.readdirSync(dir,{withFileTypes:true})){
        const match=entry.name.match(/^metrics_(\d+)\.csv$/);
        if(!entry.isFile()||!match)continue;
        const bytes=fs.readFileSync(path.join(dir,entry.name));
        csvHashes.push(hash(bytes));deviceCsvs.set(match[1],bytes.toString('utf8'));
    }
    return {json:attachQueryCounters(json,deviceCsvs,pid??''),sha256,csvHashes};
}
async function main() {
    if(process.argv.slice(2).includes('--help') && process.argv.length===3) { console.log(usage);return; }
    const {mode,options,positional,timeout}=parse(process.argv.slice(2));
    const {json:manifest,sha256:manifestSha}=readJson(options.manifest);
    // Validate model plan up front (before launching arbitrary expensive workloads).
    const engine=createEngine({snapshot:JSON.parse(fs.readFileSync(new URL('../dist/localmaxxing-snapshot.json',import.meta.url),'utf8'))});
    if(!manifest?.request?.model||!manifest?.request?.hardware||!['prefill','decode','mixed'].includes(manifest.phase)) throw new Error('Manifest must identify model, hardware and phase.');
    engine.predict(manifest.request);
    if(manifest.dependencyGraph!==undefined)solveKernelGraph(manifest.dependencyGraph);
    const output=path.resolve(options.out);
    fs.mkdirSync(output); // exclusive: never mix old captures or overwrite results
    let files=positional;
    const unitrace=options.unitrace??'unitrace';
    const traceArgs=['--chrome-kernel-logging'];
    if(mode==='capture') {
        const raw=path.join(output,'raw');fs.mkdirSync(raw);
        // Perfetto builds default to protobuf. JSON-only builds lack this flag.
        // Check once before running the workload, never retry a capture.
        const help=spawnSync(unitrace,['--help'],{encoding:'utf8',windowsHide:true,timeout:10000});
        if(help.error)throw help.error;
        if(/--output-format\b/.test(help.stdout+'\n'+help.stderr))traceArgs.push('--output-format','json');
        await capture(unitrace,[...traceArgs,'--output-dir-path',raw,'--verbose',...positional],timeout);
        files=fs.readdirSync(raw,{withFileTypes:true}).filter(x=>x.isFile()&&x.name.endsWith('.json')).map(x=>path.join(raw,x.name)).sort();
        if(!files.length) throw new Error('No Chrome JSON traces produced. Check unitrace and device activity.');
    }
    const inputs=files.map(readJson);
    if(new Set(inputs.map(x=>x.sha256)).size!==inputs.length) throw new Error('Duplicate trace bytes: refusing to double count.');
    // All files produced by one local unitrace invocation use its epoch timeline.
    // Offline imports instead require the user to affirm aligned=true explicitly.
    const captureManifest={...manifest,aligned:mode==='capture'||manifest.aligned===true};
    const provenance={source:mode==='capture'?'unitrace-device':'chrome-import',manifestSha256:manifestSha,traceSha256:inputs.map(x=>x.sha256),
        capturedAt:new Date().toISOString(),engineVersion:engine.version};
    let report=buildKernelProfile({traces:inputs.map(x=>x.json),manifest:captureManifest,engine,provenance});
    if(options['counter-query']){
        // Preserve the timing-only arm. A separate opt-in query capture may
        // significantly perturb launch timings; it contributes bytes only.
        const query={status:'unavailable'};
        if(manifest.window)query.reason='Counter replay requires a phase-isolated launcher without a timestamp window.';
        else try{
            const queryDir=path.join(output,'query');
            await capture(unitrace,[...traceArgs,'--result-dir',queryDir,'--metric-query','--group','ComputeBasic','--verbose',...positional],timeout);
            const qFiles=queryTraces(queryDir);
            if(!qFiles.length)throw new Error('No query-mode Chrome traces produced.');
            const qInputs=qFiles.map(readQueryTrace);
            if(new Set(qInputs.map(x=>x.sha256)).size!==qInputs.length)throw new Error('Duplicate query trace.');
            query.traceSha256=qInputs.map(x=>x.sha256);query.counterSha256=qInputs.flatMap(x=>x.csvHashes);
            const q=analyzeKernelTraces(qInputs.map(x=>x.json),{aligned:true,trustedQueryCounters:true});
            const qByKey=new Map(q.operations.map(x=>[x.key,x]));
            // Never join a changed workload across timing and counter arms.
            if(q.invalidDeviceEvents||report.invalidDeviceEvents||q.operations.length!==report.operations.length||report.operations.some(r=>qByKey.get(r.key)?.calls!==r.calls))throw new Error('Query arm operation keys or call counts differ from timing arm.');
            const supplied=new Set((manifest.bounds??[]).map(x=>x.key));
            const autoBounds=[];
            query.operations=q.operations.map(r=>({key:r.key,matchedCalls:r.queryMatchedCalls,calls:r.calls,bytesPerCallMin:r.queryBytesPerCallMin,bytesPerCallMax:r.queryBytesPerCallMax}));
            query.matchedCalls=query.operations.reduce((n,r)=>n+r.matchedCalls,0);
            const bandwidth=manifest.counterBandwidthGBps;
            if(query.matchedCalls===0)throw new Error('No query rows matched a unique exact launch, name, process and device.');
            if(typeof bandwidth==='number'&&Number.isFinite(bandwidth)&&bandwidth>0&&typeof manifest.counterBandwidthEvidence==='string'&&manifest.counterBandwidthEvidence.trim()){
                for(const r of query.operations){
                    if(r.matchedCalls!==r.calls||!r.bytesPerCallMin||r.bytesPerCallMin!==r.bytesPerCallMax||supplied.has(r.key))continue;
                    autoBounds.push({key:r.key,floorUs:r.bytesPerCallMin/(bandwidth*1000),evidence:'PTI query uniform read+write bytes, same-traffic bandwidth scenario: '+manifest.counterBandwidthEvidence});
                }
            }
            report=buildKernelProfile({traces:inputs.map(x=>x.json),manifest:{...captureManifest,bounds:[...(manifest.bounds??[]),...autoBounds]},engine,provenance});
            const automatic=new Set(autoBounds.map(x=>x.key));
            for(const op of report.operations){
                const c=qByKey.get(op.key);op.queryMatchedCalls=c.queryMatchedCalls;op.queryBytesPerCallMin=c.queryBytesPerCallMin;op.queryBytesPerCallMax=c.queryBytesPerCallMax;
                if(automatic.has(op.key)&&op.boundStatus==='provided')op.boundStatus='query-same-traffic';
            }
            query.status='matched';query.automaticBoundCount=report.operations.filter(r=>r.boundStatus==='query-same-traffic').length;
            report.warnings.push('Counter query ran separately. Only identical operation keys/counts and exact query identities were used; deterministic same-workload launcher is required. Same-traffic bandwidth scenarios are not irreducible physical limits.');
        }catch(e){query.reason=e.message;report.warnings.push('Optional counter enrichment unavailable: '+e.message);}
        report.counterQuery=query;
    }
    fs.writeFileSync(path.join(output,'kernel-profile.json'),JSON.stringify(report,null,2)+'\n',{flag:'wx'});
    console.log(`Captured/loaded ${report.eventCount} GPU events, ${report.operations.length} operations, ${(report.deviceSpanUs/1000).toFixed(2)} ms device span.`);
    const rows=ops=>ops.slice(0,12).map(r=>({operation:r.name.slice(0,100),calls:r.calls,exclusiveMs:(r.exclusiveUs/1000).toFixed(3),bound:r.boundStatus,
        knownFloorSavedMs:r.knownFloorScenarioSavedUs===null?null:(r.knownFloorScenarioSavedUs/1000).toFixed(3),hypothetical2xMs:(r.hypothetical2xSavedUs/1000).toFixed(3)}));
    console.log('Screening rank: hypothetical 2x improvement (not a bound)');console.table(rows(report.operations));
    const known=report.operations.filter(r=>r.knownFloorScenarioSavedUs!==null).sort((a,b)=>b.knownFloorScenarioSavedUs-a.knownFloorScenarioSavedUs);
    if(known.length){console.log('Separate calibrated-floor scenario rank:');console.table(rows(known));}
    if(report.dependencyGraph)console.log('Conditional graph timing enclosure (microseconds):',report.dependencyGraph.idealizedLowerTimeUs,'to',report.dependencyGraph.exclusiveModeledScheduleUs,'; trace call coverage:',report.dependencyGraph.traceCoverage.exactCallCoverage?'complete':'incomplete');
    console.log('Report: '+path.join(output,'kernel-profile.json'));
}
main().catch(error=>{console.error(error.message);process.exitCode=1;});
