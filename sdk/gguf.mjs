// GGUF v2/3, little endian. Read exact fields so even the final header read stops before weights.
import {digest} from './checkpoint.mjs';
const blocks = {
    0:['F32',1,4], 1:['F16',1,2], 2:['Q4_0',32,18], 3:['Q4_1',32,20],
    6:['Q5_0',32,22], 7:['Q5_1',32,24], 8:['Q8_0',32,34], 9:['Q8_1',32,36],
    10:['Q2_K',256,84], 11:['Q3_K',256,110], 12:['Q4_K',256,144], 13:['Q5_K',256,176],
    14:['Q6_K',256,210], 15:['Q8_K',256,292], 16:['IQ2_XXS',256,66], 17:['IQ2_XS',256,74],
    18:['IQ3_XXS',256,98], 19:['IQ1_S',256,50], 20:['IQ4_NL',32,18], 21:['IQ3_S',256,110],
    22:['IQ2_S',256,82], 23:['IQ4_XS',256,136],24:['I8',1,1],25:['I16',1,2],
    26:['I32',1,4],27:['I64',1,8],28:['F64',1,8],30:['BF16',1,2],
    39:['MXFP4',32,17] // ggml block_mxfp4: one scale + 16 packed bytes
};
const types=['Uint8','Int8','Uint16','Int16','Uint32','Int32','Float32','Uint8',null,null,'BigUint64','BigInt64','Float64'];
function requireField(test,msg){if(!test)throw new Error('GGUF: '+msg);}
export async function readGGUF(model,shards,read){
    const files=[],tensors=[],names=new Set(),splits=new Set(),config={};
    const decoder=new TextDecoder('utf-8',{fatal:true});
    let expected;
    for(const shard of shards){
        let pos=0,total;
        async function take(n){
            requireField(Number.isSafeInteger(n)&&n>=0&&n<=16777216&&pos+n<=268435456,'invalid metadata length');
            const r=await read(shard,pos,n);
            total??=r.total;
            requireField(total===r.total&&Number.isSafeInteger(total)&&r.bytes.length===n&&pos+n<=total,'truncated header');
            pos+=n;
            return new DataView(r.bytes.buffer,r.bytes.byteOffset,n);
        }
        async function value(type,depth=0){
            if(type===8){
                const s=await take(await value(10));
                return decoder.decode(s);
            }
            if(type===9){
                const item=await value(4),n=await value(10);
                requireField(!depth&&n<=2000000,'invalid array');
                const a=[];
                for(let i=0;i<n;i++)a.push(await value(item,1));
                return a;
            }
            requireField(types[type],'unsupported field type '+type);
            const data=await take([1,1,2,2,4,4,4,1,0,0,8,8,8][type]);
            return Number(data['get'+types[type]](0,true));
        }
        requireField(await value(4)===0x46554747&&[2,3].includes(await value(4)),'invalid magic or version');
        const count=await value(10),fields=await value(10);
        requireField(count<=1000000&&fields<100000,'invalid counts');
        const kv=Object.create(null);
        for(let i=0;i<fields;i++){
            const key=await value(8);
            requireField(!Object.hasOwn(kv,key),'duplicate metadata');
            kv[key]=await value(await value(4));
            if(!key.startsWith('tokenizer.')&&!key.startsWith('split.')&&key!=='__proto__'){
                requireField(!Object.hasOwn(config,key)||JSON.stringify(config[key])===JSON.stringify(kv[key]),'inconsistent shard metadata');
                config[key]=kv[key];
            }
        }
        const split=kv['split.no']??0;
        // Some merged Qwen GGUFs retain split.no=0 and split.count=0.
        // Only accept that sentinel for a complete, single-file directory.
        const merged=kv['split.count']===0&&kv['split.no']===0&&kv['split.tensors.count']===count;
        requireField((merged?1:kv['split.count']??1)===shards.length&&Number.isInteger(split)&&split>=0&&split<shards.length&&!splits.has(split),'invalid split');
        // llama.cpp --no-tensor-first stores the tokenizer in a standalone first shard.
        requireField(count>0||(split===0&&shards.length>1&&kv['split.tensors.count']>0&&kv['general.architecture']),'empty shard');
        splits.add(split);
        expected??=kv['split.tensors.count'];
        requireField(kv['split.tensors.count']==null||expected===kv['split.tensors.count'],'different tensor totals');
        const rows=[];
        for(let i=0;i<count;i++){
            const name=await value(8),rank=await value(4);
            requireField(rank>0&&rank<=4&&!names.has(name),'duplicate tensor or invalid rank');
            names.add(name);
            const shape=[];
            for(let j=0;j<rank;j++)shape.unshift(await value(10));
            const [dtype,block,size]=blocks[await value(4)]??[];
            requireField(dtype&&shape.every(n=>n>0&&Number.isSafeInteger(n))&&shape.at(-1)%block===0,'unsupported type or misaligned row '+name);
            const bytes=shape.reduce((a,b)=>a*b,1)/block*size;
            requireField(Number.isSafeInteger(bytes),'tensor too large');
            rows.push({name,shard,dtype,block,shape,bytes,offset:await value(10)});
        }
        const alignment=kv['general.alignment']??32;
        requireField(alignment>0&&alignment<=65536&&Number.isInteger(Math.log2(alignment)),'alignment');
        const align=n=>Math.ceil(n/alignment)*alignment,base=align(pos);
        let end=base;
        for(const t of rows.sort((a,b)=>a.offset-b.offset)){
            t.offset+=base;
            requireField(align(end)===t.offset,'overlap or missing bytes');
            end=t.offset+t.bytes;tensors.push(t);
        }
        requireField(end<=total&&total<=align(end),'file size');
        files.push({shard,headerBytes:pos,bytes:total,padding:total-pos-rows.reduce((s,t)=>s+t.bytes,0)});
    }
    requireField(files.length&&(expected==null||expected===names.size),'missing shard');
    const metadata={schema:'mlbottleneck.checkpoint.v1',format:'gguf',model,config,files,tensors,
        tiedOutput:!names.has('output.weight')&&names.has('token_embd.weight'),
        payloadBytes:tensors.reduce((s,t)=>s+t.bytes,0),metadataBytes:files.reduce((s,f)=>s+f.headerBytes,0)};
    return {...metadata,hash:await digest(metadata)};
}
