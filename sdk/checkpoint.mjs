// Only metadata crosses this boundary. A local reader must return the requested slice and file size.
export const checkpoints = {
    llama3_8b: ['NousResearch/Meta-Llama-3-8B','315b20096dc791d381d514deb5f8bd9c8d6d3061'],
    qwen4_35b_a3b: ['SergiioB/Qwen4-35B-A3B-XeBit4','f44c78a9f754dbbc2dc7d3dc88e6c47fc1a01918'],
    dflash2: ['RadixArk/Qwen4-35B-A3B-Dflash2','162f0a55c9d0649a91eaf7d4514df15f6c5c95c8'],
    muse_glimmer_30b: ['meta-models/Muse-Glimmer-30B','1b461a261934254dc8f8a1cdce71687c72498b50'],
    muse_assistant: ['meta-models/Muse-Glimmer-30B-Assistant','c676cce91658f9568aaf264a416211e2782735b7'],
    inkling_draft: ['thinkingmachines/Inkling-2-Mini','5703cc202c340ac1bfcaa761345d5fd4cfc1d21c'],
    inkling2_mini: ['thinkingmachines/Inkling-2-Mini','5703cc202c340ac1bfcaa761345d5fd4cfc1d21c'],
    'deepseek_v4.1_flash': ['deepseek-ai/DeepSeek-V4.1-Flash','314113f8a7dadb388215396ba5fbee2c610a04d6']
};

const limit = 32 * 1024 * 1024;
// SHA-256 of the normalized inventory including config, shard boundaries and lookup layout.
// These identify metadata only. A payload digest cannot be verified from a header.
const pinnedHashes={
    muse_assistant:'a244302b2998153f7aaffd97b49651eeccdf990d918efdb557b7e6d436a1c14f',
    inkling_draft:'db00566490956f25ff92cf96331a9587ebf68af35a1f336b036bd22d0e3bb5ff',
    llama3_8b:'533dbb02c8602324f9c7bb8931388efcc4d35fb6166108090dfbcd39b23b36c9',
    dflash2:'2d566337ce0a37a17bf221ee00dfd9c3f7b7a6f9d7f661fda9a3f1a79cd62c7a',
    qwen4_35b_a3b:'b69cc1479cb361f2071f2276e79e2701a1063a338400c190dc91470ede5f52a4',
    muse_glimmer_30b:'e4a1fa904f1910b8b2ce87fda0e0ece67ea3e4e0232f7b5a974d3d6107540af5',
    inkling2_mini:'8f11a4b9c0b42451a51fe5e4759b449cb6f55dffc2286bf282e952d4a41e0581',
    'deepseek_v4.1_flash':'53df20f0efe10dfa5058e2225811b9fafe0e950745a7776e0ba9115fbae3047d'
};
const decoder = new TextDecoder('utf-8',{fatal:true});
const sizes = {F64:8,F32:4,F16:2,BF16:2,I64:8,I32:4,I16:2,I8:1,U64:8,U32:4,U16:2,U8:1,BOOL:1,F8_E4M3:1,F8_E5M2:1,F8_E8M0:1};
const safe = n => Number.isSafeInteger(n) && n >= 0;
function check(ok,reason) { if (!ok) throw new Error(reason); }
export async function digest(value) {
    const bytes = new TextEncoder().encode(JSON.stringify(value));
    const hash = await globalThis.crypto.subtle.digest('SHA-256',bytes);
    return Array.from(new Uint8Array(hash), x=>x.toString(16).padStart(2,'0')).join('');
}
async function remote(url,start,length) {
    const range = length != null;
    const response = await fetch(url,{cache:'no-store',headers:range?{Range:'bytes='+start+'-'+(start+length-1)}:{}});
    const total = range ? Number(response.headers.get('content-range')?.split('/')[1]) : null;
    const declared = response.headers.get('content-length');
    if (!response.ok || (range && (response.status!==206 || !safe(total) || start+length>total ||
        response.headers.get('content-range')!=='bytes '+start+'-'+(start+length-1)+'/'+total ||
        (declared!=null && Number(declared)!==length))) || Number(declared)>limit) {
        await response.body?.cancel();
        throw new Error('Invalid metadata response ('+response.status+'). Supply saved metadata for '+url);
    }
    const reader=response.body.getReader(), chunks=[];
    let size=0;
    try {
        while(true) {
            const {done,value}=await reader.read();
            if(done)break;
            size+=value.length;
            check(size <= (length??limit),'Oversized metadata response');
            chunks.push(value);
        }
    } finally { await reader.cancel(); }
    const bytes=new Uint8Array(size);
    let pos=0;
    for(const part of chunks){bytes.set(part,pos);pos+=part.length;}
    return {bytes,total:total??size};
}
function parseHeader(bytes) {
    const text=decoder.decode(bytes);
    // Safetensors top-level names must be unique even before JSON.parse collapses duplicate keys.
    const keys=new Set();
    let depth=0;
    for(const m of text.matchAll(/"(?:[^"\\]|\\.)*"|[{}\[\]]/g)){
        const token=m[0];
        if(token.startsWith('"')){
            if(depth!==1)continue;
            const key=JSON.parse(token);
            check(!keys.has(key),'Duplicate tensor '+key);
            keys.add(key);
        } else depth+=token==='{'||token==='['?1:-1;
    }
    return JSON.parse(text);
}
function lookup(bytes,total) {
    const d=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
    const u32=p=>d.getUint32(p,true), u64=p=>Number(d.getBigUint64(p,true));
    const rows=u64(16), stride=u32(28);
    check(decoder.decode(bytes.slice(0,8))==='XE4NGR1\0' && u32(8)===1 && u32(12)===1 &&
        u32(24)===128 && stride===130 && safe(rows) && rows>0 && total===4096+rows*stride,'Invalid lookup header or size');
    const heads=Array.from({length:16},(_,i)=>({offset:u64(192+8*i),size:u64(64+8*i)}));
    for(const [i,h] of heads.entries()) check(h.size>0 && h.offset+h.size<=(heads[i+1]?.offset??rows),'Invalid lookup range');
    return {dtype:'INT8',rows,stride,width:128,heads,bytes:total,offset:4096,bos:u64(32)};
}
export async function readCheckpoint(model,options={}) {
    const [repo,revision]=options.source??checkpoints[model]??[];
    check(/^[\w.-]+\/[\w.-]+$/.test(repo) && /^[0-9a-f]{40}$/.test(revision),'Pin a checkpoint and revision');
    const root='https://huggingface.co/'+repo+'/resolve/'+revision+'/';
    const requests=[], files=[], tensors=[], seen=new Set();
    async function read(name,start=0,length=null){
        check(/^[\w.-]+$/.test(name) && (length==null ? name.endsWith('.json') : safe(length)&&length>0&&length<=limit),'Invalid metadata request');
        const {bytes,total}=await (options.read?options.read(name,start,length):remote(root+name,start,length));
        check(bytes instanceof Uint8Array && bytes.length<=(length??limit) && safe(total) &&
              bytes.length===(length??total) && start+bytes.length<=total,'Truncated metadata '+name);
        requests.push({name,start,length:bytes.length,total});
        return {bytes,total};
    }
    const json=async name=>JSON.parse(decoder.decode((await read(name)).bytes));
    const rootConfig=await json('config.json');
    const config=model==='inkling_draft'?rootConfig.mtp_config:rootConfig;
    const index=options.single || ['dflash2','muse_assistant','inkling_draft'].includes(model)?null:await json('model.safetensors.index.json');
    const isXe=config.quantization_config?.format_version==='xebit_qwen4/1' || repo===checkpoints.qwen4_35b_a3b[0];
    const manifest=isXe?await json('tensor_sha256_manifest.json'):null;
    const shards=index?[...new Set(Object.values(index.weight_map))].sort():[model==='inkling_draft'?'mtp.safetensors':'model.safetensors'];
    const torch={BF16:'bfloat16',F32:'float32',F16:'float16',U16:'uint16',U8:'uint8',I8:'int8',I32:'int32',I16:'int16',I64:'int64'};
    for(const shard of shards){
        check(shard.endsWith('.safetensors'),'Invalid shard name');
        const prefix=await read(shard,0,8);
        const n=Number(new DataView(prefix.bytes.buffer,prefix.bytes.byteOffset).getBigUint64(0,true));
        check(safe(n)&&n>0&&n<=limit&&n+8<=prefix.total,'Invalid header length');
        const header=await read(shard,8,n);
        check(header.total===prefix.total,'Shard length changed');
        const entries=Object.entries(parseHeader(header.bytes)).filter(([k])=>k!=='__metadata__');
        entries.sort((a,b)=>a[1].data_offsets[0]-b[1].data_offsets[0]);
        let offset=8+n;
        for(const [name,{shape,dtype,data_offsets:[a,b]}] of entries){
            check(!seen.has(name)&&(!index||index.weight_map[name]===shard),'Duplicate or misplaced tensor '+name);
            seen.add(name);
            const elements=shape.reduce((v,x)=>v*x,1);
            check(shape.every(safe)&&safe(elements)&&Object.hasOwn(sizes,dtype),'Invalid shape or dtype '+dtype+' on '+name);
            check(safe(a)&&safe(b)&&a+8+n===offset&&b-a===elements*sizes[dtype],'Invalid tensor extent '+name);
            if(manifest){
                const row=manifest.tensors[name];
                check(row?.dtype==='torch.'+torch[dtype]&&String(row.shape)===String(shape),'Manifest mismatch '+name+' '+dtype);
            }
            tensors.push({name,shard,shape,dtype,offset,bytes:b-a});
            offset+=b-a;
        }
        check(offset===header.total,'Unexplained bytes in '+shard);
        files.push({shard,headerBytes:n+8,bytes:offset});
    }
    check(seen.size && (!index||seen.size===Object.keys(index.weight_map).length) &&
        (!manifest||seen.size===manifest.num_tensors&&seen.size===Object.keys(manifest.tensors).length),'Incomplete inventory');
    let table=null;
    if(isXe){
        const r=await read('ngram_int8_row128.bin',0,4096);
        table=lookup(r.bytes,r.total);
    }
    const metadata={schema:'mlbottleneck.checkpoint.v1',model,repo,revision,config,files,tensors,table,
        payloadBytes:tensors.reduce((s,t)=>s+t.bytes,0),requests,metadataBytes:requests.reduce((s,r)=>s+r.length,0)};
    const record={...metadata,hash:await digest(metadata)};
    checkPin(record);
    return record;
}
function checkPin({model,repo,revision,hash}){
    if(repo&&pinnedHashes[model]&&checkpoints[model]?.[0]===repo&&checkpoints[model][1]===revision)
        check(hash===pinnedHashes[model],'Inventory does not match pinned checkpoint '+model);
}
export async function verifyMetadata(record){
    const {hash,...metadata}=record;
    check(metadata.schema==='mlbottleneck.checkpoint.v1'&&hash===await digest(metadata),'Metadata identity mismatch');
    checkPin(record);
    return record;
}

// The loader prefers a local BF16 file. The reference workload explicitly chooses INT8.
export async function resolveLookup(target,bf16,override){
    check(target.model==='qwen4_35b_a3b'&&target.table?.width===128,'Missing Qwen4 lookup metadata');
    const dtype=override??(bf16?'BF16':'INT8');
    check(['INT8','BF16'].includes(dtype),'Invalid lookup format');
    if(dtype==='INT8')return {...target.table,hash:target.hash,path:'ngram_int8_row128.bin',pairing:'same revision'};
    const {rows,width}=target.table;
    if(!bf16)return {dtype,rows,width,stride:256,hash:null,path:null,pairing:'unknown'};
    await verifyMetadata(bf16);
    const t=bf16.tensors.find(t=>t.name==='per_layer_token_embd.weight');
    const file=bf16.files.find(f=>f.shard===t?.shard);
    check(bf16.format==='gguf'&&t?.dtype===dtype&&String(t.shape)===String([rows,width])&&
        t.bytes===rows*width*2&&t.offset>=file?.headerBytes&&t.offset+t.bytes<=file.bytes,'Incompatible BF16 lookup table');
    return {dtype,rows,width,stride:256,hash:bf16.hash,path:t.shard,pairing:'unknown',offset:t.offset,bytes:file.bytes};
}
