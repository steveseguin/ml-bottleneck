// PTI unitrace query-mode CSV adapter. Query reports one row per launch (or
// per sub-device); only the single complete row case is used as byte evidence.
// Time-based sampling and ambiguous joins are intentionally not supported here.
// Format documented in intel/pti-gpu tools/unitrace/src/levelzero/ze_metrics.h.

function csv(line) {
    const fields=[];let value='',quoted=false;
    for(let i=0;i<line.length;i++){
        const c=line[i];
        if(c==='"'){
            if(quoted&&line[i+1]==='"'){value+='"';i++;}
            else quoted=!quoted;
        } else if(c===','&&!quoted){fields.push(value.trim());value='';}
        else value+=c;
    }
    if(quoted)return null;
    fields.push(value.trim());return fields;
}
const validId=id=>typeof id==='string'&&/^\d+$/.test(id);
const validNumber=s=>typeof s==='string'&&s.trim()!==''&&Number.isFinite(Number(s))&&Number(s)>=0?Number(s):null;

/** Recognizes self-contained per-instance PTI CSV query blocks, not a name-only aggregate. */
export function parseComputeBasicQuery(text) {
    const rows=new Map();let block=null;
    function finish(){
        if(!block)return;
        const {id,name,header,samples}=block;block=null;
        if(!validId(id)||!name||!header)return;
        const read=header.indexOf('GPU_MEMORY_BYTE_READ[bytes]'),write=header.indexOf('GPU_MEMORY_BYTE_WRITE[bytes]');
        // Reject multiple samples/tiles; no assumptions about tile accumulation.
        const row=samples.length===1&&!header.includes('SubDeviceId')&&samples[0]?.length===header.length?samples[0]:null;
        const result=row&&read>=0&&write>=0?{name,readBytes:validNumber(row[read]),writeBytes:validNumber(row[write])}:null;
        if(rows.has(id))rows.set(id,null);else rows.set(id,result&&result.readBytes!==null&&result.writeBytes!==null?result:null);
    }
    for(const line of String(text).split(/\r?\n/)){
        if(!line.trim())continue;
        if(line.trim().startsWith('===')){finish();continue;}
        const fields=csv(line);
        if(fields?.join(',')==='Kernel,GlobalInstanceId'){finish();block={id:null,name:null,header:null,samples:[]};continue;}
        if(!block)continue;
        if(block.id===null){block.name=fields?.[0]??'';block.id=fields?.length===2?fields[1]:'';}
        else if(!block.header)block.header=fields;
        else block.samples.push(fields);
    }
    finish();return rows;
}

// The link is a *local metric identity*, not a URL to fetch. It ends in
// /device_id/host_pid/kernel_id/global_instance_id. Match exact ID, name,
// device and process file association. No name-only matching or cross-run joins.
export function attachQueryCounters(trace, deviceCsvs, hostPid) {
    const es=Array.isArray(trace)?trace:trace.traceEvents;
    if(!Array.isArray(es))return trace;
    const tables=new Map([...deviceCsvs].map(([id,text])=>[String(id),parseComputeBasicQuery(text)]));
    const seen=new Map();
    function identity(e){
        if(e.ph!=='X'||e.cat!=='gpu_op')return null;
        const parts=typeof e.args?.metrics==='string'&&e.args.metrics.match(/\/(\d+)\/(\d+)\/(\d+)\/(\d+)$/);
        if(!parts||parts[2]!==String(hostPid)||String(e.args?.id)!==parts[4])return null;
        return {device:parts[1],id:parts[4],key:parts[1]+':'+parts[4]};
    }
    for(const e of es){const id=identity(e);if(id)seen.set(id.key,(seen.get(id.key)||0)+1);}
    const events=es.map(e=>{
        // Raw trace event args never constitute trusted counter values.
        const clean={...e};delete clean.mlbottleneckQueryBytes;
        const id=identity(e);
        if(!id||seen.get(id.key)!==1)return clean;
        const row=tables.get(id.device)?.get(id.id);
        if(!row||row.name!==e.name)return clean;
        return {...clean,mlbottleneckQueryBytes:row.readBytes+row.writeBytes};
    });
    return Array.isArray(trace)?events:{...trace,traceEvents:events};
}
