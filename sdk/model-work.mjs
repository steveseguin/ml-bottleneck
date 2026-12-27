// Logical dimensions and storage are independent of device placement.
import {arcaneLayout,arcaneTensor,shortlistRows} from './arcane-layout.mjs';
import {museConfig,museTensor} from './muse-gguf.mjs';
const product=a=>a.reduce((x,y)=>x*y,1);
export function valid(ok,message){if(!ok)throw new Error(message);}
export function integer(n,min,max,name){
    valid(Number.isSafeInteger(n)&&n>=min&&n<=max,'Invalid '+name+' ('+min+'..'+max+')');
    return n;
}
export function dimensions(m){
    const muse=m.format==='gguf',q=m.model==='qwen4_35b_a3b',deep=m.model==='deepseek_v4.1_flash';
    const c=muse?museConfig(m):m.config.text_config??m.config;
    const h=c.hidden_size, heads=c.num_attention_heads, hd=c.head_dim??h/heads;
    const order=Array.from({length:c.num_hidden_layers},(_,i)=>i);
    if(c.loop_config){
        const {core_start:a,core_end:b,num_passes}=c.loop_config;
        const middle=order.slice(a,b);
        for(let pass=1;pass<num_passes;pass++)order.splice(b,0,...middle);
    }
    const layers=order.map((index,i)=>{
        const recurrent=c.layer_types?.[index]==='linear_attention';
        const local=c.local_layer_ids?.includes(index)||c.layer_types?.[index]==='sliding_attention';
        const ratio=c.compress_ratios?.[index]??0;
        return {index,pass:i,kind:recurrent?'recurrent':q?'sparse':local?'sliding':deep?'latent':'dense',
            window:local?(c.sliding_window??c.sliding_window_size):deep?c.sliding_window:null,ratio};
    });
    return {h,heads,hd,kv:c.num_key_value_heads,vocab:c.vocab_size,experts:c.num_experts??c.n_routed_experts??0,
        active:c.num_experts_per_tok??0,ff:c.moe_intermediate_size??c.intermediate_size,layers,
        max:c.max_position_embeddings??c.model_max_length,q,deep,muse,config:c};
}
function category(name,layer){
    if(/^(?:mtp\.|lm_head_draft|aligner\.|image_|vision\.|model\.(?:visual\.|vision_))/.test(name))return 'inactive';
    if(/attn_res\./.test(name))return 'final mixing';
    if(/engram\.embed/.test(name))return 'table';
    if(/\.experts\./.test(name))return 'experts';
    if(/shared_expert/.test(name))return 'shared expert';
    if(/(?:mlp|ffn)\.gate\./.test(name))return 'router';
    if(/\.ple\.|\.engram\./.test(name))return 'lookup mixing';
    if(/\.indexer\./.test(name))return 'indexer';
    if(/\.linear_attn\.conv1d\./.test(name))return 'causal convolution';
    if(/\.linear_attn\.out_proj|\.(?:self_attn|attn)\.(?:o_proj|wo_|wo\.)/.test(name))return 'attention output';
    if(/\.mlp_hyper|\.hc_ffn|post_attention_layernorm|pre_feedforward|\.(?:ffn_norm|mlp_norm|mlp_sconv)\./.test(name))return 'feedforward input';
    if(/\.attn_hyper|\.hc_attn|input_layernorm|attn_norm|attention_conv/.test(name))return 'attention input';
    if(/\.mlp|\.ffn/.test(name))return 'feedforward';
    if(layer!=null&&/\.(?:self_attn|linear_attn|attn|attn_sconv|controllers|[qkv]_input_norm)\./.test(name))return 'attention projections';
    if(/(?:^|\.)(embed_tokens|embed)\./.test(name))return 'embedding';
    if(/^(?:lm_head|head)\.|\.unembed\./.test(name))return 'head';
    if(/candidate_selector|markov_head/.test(name))return 'selector';
    if(/^(?:fc\.|hidden_norm\.|encoder\.|fuse_weight|mask_embed)/.test(name))return 'target features';
    if(/dflare_norm/.test(name))return 'attention input';
    if(/norm|hyper_connection|attn_res|middle_cycle/.test(name))return 'final mixing';
    return 'unresolved';
}
function logical(t,names,c){
    const {name,shape}=t;
    if(name.endsWith('.q_pack')){
        const stem=name.slice(0,-7),u=names.get(stem+'.u_pack'),d=names.get(stem+'.d_row');
        const k=shape.at(-2)*8,n=shape.at(-1),outer=shape.slice(0,-2);
        valid(t.dtype==='I32'&&u?.dtype==='U16'&&d?.dtype==='F32'&&
            String(u.shape)===String([...outer,k/64,n])&&String(d.shape)===String([...outer,n]),'XeBit4 group mismatch '+name);
        const ff=c.moe_intermediate_size,h=c.hidden_size;
        let expected;
        if(/experts\.gate_up_proj/.test(name))expected=[c.num_experts,2*ff,h];
        if(/experts\.down_proj/.test(name))expected=[c.num_experts,h,ff];
        if(/self_attn\.q_proj/.test(name))expected=[c.num_attention_heads*c.head_dim*2,h];
        if(/self_attn\.[kv]_proj/.test(name))expected=[c.num_key_value_heads*c.head_dim,h];
        if(/self_attn\.o_proj/.test(name))expected=[h,c.num_attention_heads*c.head_dim];
        if(/linear_attn\.in_proj_qkv/.test(name))expected=[2*c.linear_num_key_heads*c.linear_key_head_dim+c.linear_num_value_heads*c.linear_value_head_dim,h];
        if(/linear_attn\.in_proj_z/.test(name))expected=[c.linear_num_value_heads*c.linear_value_head_dim,h];
        if(/linear_attn\.out_proj/.test(name))expected=[h,c.linear_num_value_heads*c.linear_value_head_dim];
        if(/shared_expert\.(gate|up)_proj/.test(name))expected=[c.shared_expert_intermediate_size,h];
        if(/shared_expert\.down_proj/.test(name))expected=[h,c.shared_expert_intermediate_size];
        const matrix=[...outer,n,k];
        valid(!expected||String(expected)===String(matrix),'Invalid matrix '+name);
        return matrix;
    }
    if(/\.(?:d_row|u_pack|scale)$|weight_(?:scale|amax|outer_scale_denominator)$|ngram_heads|layer_multipliers/.test(name))return null;
    if(/\.experts\./.test(name)&&['I8','U8'].includes(t.dtype))return [...shape.slice(0,-1),shape.at(-1)*2];
    return shape;
}
// Arcane 11caa64, qwen4_dflash2.hpp. Only the large projections use Q4_0_P.
function runtimeLayout(m,t,shape,matrix,format){
    let bytes=t.bytes,dtype=t.dtype;
    if(m.model==='dflash2'){
        if(!matrix)return {dtype:'F32',bytes:product(shape)*4};
        if(t.name.endsWith('_codebook'))dtype='Q8_0';
        else if(format==='Q4_0'&&/\.(?:self_attn\.[qo]|mlp\.(?:gate|up|down))_proj\.weight$/.test(t.name)){
            valid(shape[0]%32===0&&shape[1]%256===0,'Invalid draft block dimensions');
            dtype='Q4_0_P';
        }else if(format==='Q4_0'||format==='Q8_0')dtype='Q8_0_P';
    }else if(matrix&&shape.at(-1)%32===0&&['Q4_0','Q8_0'].includes(format))dtype=format;
    else if(format==='FP16'&&dtype==='BF16')dtype='F16';
    if(dtype.startsWith('Q4_0')||dtype.startsWith('Q8_0')){
        valid(shape.at(-1)%32===0,'Incomplete quantization block');
        bytes=product(shape)/32*(dtype.startsWith('Q4')?18:34);
    }
    return {dtype,bytes};
}
export function inventory(m,format,w){
    const a=dimensions(m),names=new Map(m.tensors.map(t=>[t.name,t]));
    const arcane=arcaneLayout(a,w);
    valid(names.size===m.tensors.length,'Duplicate inventory names');
    const groups=new Map(),entries=[],unresolved=[],lookupRows={};
    let resident=0,table=0,parameters=0;
    for(const [id,t] of m.tensors.entries()){
        const gg=a.muse?museTensor(t):null;
        const match=gg?t.name.match(/^blk\.(\d+)\./):t.name.match(/(?:^|\.)layers\.(\d+)\./);
        const layer=match?Number(match[1]):null,original=gg?.role??category(t.name,layer);
        const override=arcane?arcaneTensor(t,original,a,w):null;
        const role=override?.role??original;
        const shape=gg?.shape??logical(t,names,a.config);
        const matrix=shape&&shape.length>=2&&!/conv1d|base_kernel|sconv\.weight$/.test(t.name)&&!(gg&&t.name.endsWith('_conv_base'));
        const {dtype,bytes,runtimeShape}=override??runtimeLayout(m,t,shape,matrix,format);
        let packing=null;
        if(gg&&t.block>1)packing={block:t.block,bytesPerBlock:t.bytes*t.block/product(shape)};
        if(t.name.endsWith('.q_pack')){
            const q=m.config.quantization_config,k=shape.at(-1);
            valid(q?.format_version==='xebit_qwen4/1'&&q.group_size===16&&q.had_block===128&&
                k%q.had_block===0&&q.hadamard_sign_sha256[k]?.length===64,'Unsupported XeBit4 transform '+t.name);
            packing={bits:4,group:q.group_size,groupsPerRow:k/q.group_size,block:q.had_block,
                padding:0,signHash:q.hadamard_sign_sha256[k],scale:t.name.slice(0,-7)+'.d_row',
                packedFactors:t.name.slice(0,-7)+'.u_pack'};
        }
        entries.push({id,role,layer,logicalShape:shape,runtimeDtype:dtype,...(runtimeShape?{runtimeShape}:{}),packing,runtimeBytes:role==='inactive'?0:bytes,
            storage:t.shard+'@'+t.offset,shared:layer!==null&&!!a.config.loop_config&&
                layer>=a.config.loop_config.core_start&&layer<a.config.loop_config.core_end});
        if(role==='unresolved')unresolved.push(t.name);
        if(role==='inactive'||role==='host metadata')continue;
        if(role==='table'){table+=bytes;lookupRows[layer]=shape?.[0]??lookupRows[layer];continue;}
        resident+=bytes;
        const key=(layer??'root')+'/'+role;
        if(!groups.has(key))groups.set(key,{role,ids:[],bytes:0,mac:0,params:0,output:0,transform:0,contextKVBytes:0,codebooks:0,convolution:0});
        const group=groups.get(key);
        group.ids.push(id);group.bytes+=bytes;
        if(t.name.endsWith('_codebook')||gg&&/^selector_(predecessor|successor)/.test(t.name))group.codebooks+=bytes;
        if(/\.ple\.conv1d\.weight$/.test(t.name))group.convolution+=product(shape);
        if(/self_attn\.[kv]_proj\.weight$/.test(t.name)||gg&&/\.attn_[kv]\.weight$/.test(t.name))group.contextKVBytes+=bytes;
        if(!shape)continue;
        const count=role==='draft head'?shortlistRows*a.h:product(shape);
        parameters+=count;group.params+=count;
        if(matrix){
            group.mac+=count;
            group.output+=role==='draft head'?shortlistRows:product(shape.slice(0,-1));
            if(gg&&packing)group.packed=(group.packed??0)+count;
            else if(packing)group.transform+=shape.at(-1)*(shape.length===3?shape[0]:1);
        }
    }
    for(const {index,kind} of a.layers){
        const has=role=>groups.has(index+'/'+role);
        valid(has('attention projections')&&has('attention output')&&(has('feedforward')||has('experts')),'Incomplete layer '+index);
        if(kind==='sparse'&&!(arcane&&(w.wide||w.effectiveContext<=2051)))valid(has('indexer'),'Missing sparse indexer');
        if(a.experts)valid(has('router')&&has('experts'),'Missing expert tensors');
    }
    if(!['dflash2','muse_assistant','muse15_dflash','inkling_draft'].includes(m.model))valid(groups.has('root/head')&&groups.has('root/embedding'),'Missing embedding or output head');
    let activeParameters=0;
    for(const [key,g] of groups){
        const layer=key.split('/')[0];
        const passes=layer==='root'?1:a.layers.filter(l=>l.index===Number(layer)).length;
        const n=g.role==='draft head'?0:g.role==='embedding'?a.h:g.role==='experts'?g.params*(w?.activeExperts??a.active)/a.experts:g.params;
        activeParameters+=n*passes;
    }
    return {a,groups,entries,resident,table,parameters,activeParameters,unresolved,lookup:m.table,lookupRows};
}
export function selectedTokens(t){return Math.min(Math.floor(t/4),512)*4+t%4;}
export function attentionSpan(layer,start,count,wide=false,selections){
    let reads=0,index=0;
    const end=start+count;
    for(let t=start+1;t<=end;t++){
        let n=t;
        if(layer.kind==='sparse'&&!wide){
            n=selectedTokens(t);
            if(t>=2052)index+=Math.floor(t/4);
            const picks=selections?.[layer.index]?.[t];
            if(picks){
                valid(picks.length===Math.min(512,Math.floor(t/4))&&new Set(picks).size===picks.length,'Invalid sparse blocks');
                for(const i of picks)integer(i,0,Math.floor(t/4)-1,'block');
            }
        }else if(layer.kind==='latent'){
            const blocks=layer.ratio?Math.floor(t/layer.ratio):0;
            index+=blocks;
            n=Math.min(t,layer.window)+Math.min(512,blocks);
        }else if(layer.window)n=Math.min(t,layer.window);
        reads+=n;
    }
    return {reads,index};
}
export function routes(a,w,layer,start,width,batch){
    const k=w.activeExperts,n=a.experts,explicit=w.routes?.[layer];
    const stride={same:0,half:Math.ceil(k/2),disjoint:k}[w.routing];
    if(!explicit&&w.strategy!=='expert'){
        const distinct=Math.min(n,k+(batch*width-1)*stride);
        return {distinct,executions:batch*width*k};
    }
    const ids=new Set(),perRank=w.strategy==='expert'?Array.from({length:w.devices},()=>({executions:0,distinct:0})):null;
    for(let i=0;i<width*batch;i++){
        const row=explicit?explicit[start*batch+i]:Array.from({length:k},(_,j)=>((start*batch+i)*stride+j)%n);
        valid(row?.length===k&&new Set(row).size===k,'Missing or duplicate expert route');
        for(const id of row){
            integer(id,0,n-1,'expert');
            if(perRank){
                const rank=perRank[id%w.devices];
                rank.executions++;
                if(!ids.has(id))rank.distinct++;
            }
            ids.add(id);
        }
    }
    return {distinct:ids.size,executions:batch*width*k,...(perRank?{perRank}:{})};
}
export function steps(w){
    const result=[];
    let pos=w.cacheTokens;
    while(pos<w.promptTokens){
        const width=Math.min(w.chunk,w.promptTokens-pos);
        result.push({phase:'prefill',pos,width,committed:width,last:pos+width===w.promptTokens});
        pos+=width;
    }
    let remaining=w.outputTokens-1,i=0;
    while(remaining){
        // Arcane qwen4_graph.hpp:14204-22. A chain stops before the first
        // sparse row, the final token or the end of the allocated context.
        const chain=w.runtime==='arcane'&&w.dispatch?.dflash2&&!w.wide;
        const cap=chain?Math.min(w.draftTokens,remaining-1,w.effectiveContext-pos-1,
            pos<2051&&w.weights==='XeBit4'?2050-pos:w.draftTokens):w.draftTokens;
        const proposals=w.proposed?.[i]??cap;
        integer(proposals,0,cap,'draft length');
        const prefix=w.accepted[i%w.accepted.length];
        const accepted=chain&&w.proposed?.[i]==null?Math.min(proposals,prefix):proposals?prefix:0;
        integer(accepted,0,proposals,'accepted prefix');
        const committed=Math.min(remaining,accepted+1);
        const tentativeEnd=pos+1+proposals;
        result.push({phase:'decode',pos,width:1+proposals,committed,accepted,rejected:proposals-accepted,
            tentativeEnd,committedEnd:pos+committed,discarded:tentativeEnd-pos-committed,last:remaining===committed});
        pos+=committed;remaining-=committed;i++;
    }
    return result;
}
