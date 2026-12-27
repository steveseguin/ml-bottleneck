// Arcane 11caa64, arcane/src/models/qwen4_graph.hpp. Keep the loader's
// physical representation separate from the source checkpoint and ideal DAG.
export const arcaneRevision='11caa64e509d2c7e5ef02a199d4d535da36f434b';
export const shortlistRows=81920;
export function arcaneLayout(a,w){
    return a.q&&w?.runtime==='arcane'&&w.devices===1;
}

// Lines 3596-99 and 3640-4058, device.hpp:1379-83.
// The optional shortlist remains resident after switching to the full head.
export function arcaneTensor(t,role,a,w){
    const name=t.name;
    if(name.startsWith('lm_head_draft.')&&w.draftTokens){
        const runtimeShape=t.shape.slice();
        runtimeShape[runtimeShape.length-1]=shortlistRows;
        return {dtype:t.dtype,bytes:t.bytes*shortlistRows/a.vocab,runtimeShape,role:'draft head'};
    }
    if(role==='inactive')return null;
    if(role==='indexer'&&(w.wide||w.effectiveContext<=2051))return {role:'inactive',dtype:t.dtype,bytes:0};
    if(/ngram_heads|layer_multipliers/.test(name))return {role:'host metadata',dtype:t.dtype,bytes:t.bytes};
    if(t.dtype!=='BF16')return null;
    if(role==='head'||/\.(input_mix_weight_(down|up)|block_inject_weight|in_proj_[ab])\.weight$/.test(name))
        return {dtype:'Q8_0_P',bytes:t.bytes/2/32*34};
    if(/norm|conv1d|\.A_log$|\.dt_bias$|\.shared_expert_gate\./.test(name))
        return {dtype:'F32',bytes:t.bytes*2};
    return null;
}

// Lines 23-38, 3432-39, 3813, 3873-74, 4353-62, 4549-82.
// SSM reserves FP32 even when the active arithmetic uses half storage.
export function arcaneState(a,w){
    const c=a.config;
    const recurrent=a.layers.filter(l=>l.kind==='recurrent').length;
    const attention=a.layers.length-recurrent;
    const rows=w.effectiveContext,slots=w.slots,slabs=slots*(1+w.draftTokens);
    const deferred=slots===1&&w.draftTokens>0;
    const channels=c.linear_num_value_heads*c.linear_value_head_dim;
    const qk=c.linear_num_key_heads*c.linear_key_head_dim;
    const matrix=channels*c.linear_key_head_dim;
    const conv=(2*qk+channels)*(c.linear_conv_kernel_dim-1);
    const history=a.h*c.hc_count*9;
    const pool=rows>2051&&!w.wide;
    const blocks=Math.ceil(rows/4)+1;
    const chunk=Math.min(2048,Math.max(256,Math.min(w.chunk,rows)));
    const kv={keysAndValues:attention*slots*rows*a.kv*a.hd*4,
        rawIndex:pool?attention*Math.max(1024,chunk+75)*c.indexer_head_dim*4:0,
        pooledIndex:pool?attention*blocks*c.indexer_head_dim*2:0};
    const state={ssm:recurrent*matrix*4*(deferred?2:slabs),convolution:recurrent*conv*4*slabs,
        ple:history*c.ple_layer_ids.length*4*slabs,
        replay:deferred?recurrent*8*(2*qk+channels+2*c.linear_num_value_heads)*4:0};
    return {kv,state,chunk,blocks,pool,slabs,deferred,convBytes:conv*4,pleBytes:history*4,replayRowBytes:(2*qk+channels+2*c.linear_num_value_heads)*4,
        matrixBytes:matrix*(w.quality==='balanced'?2:4),shortlistMap:w.draftTokens?shortlistRows*4:0};
}

// Named, simultaneously allocated arrays at lines 4607-4705 for a single
// card. Optional kernel workspaces and driver allocations require a trace.
export function arcaneScratch(a,w,layout){
    const c=a.config,h=a.h,hc=c.hc_count,m=layout.chunk,q=a.heads*a.hd,k=a.kv*a.hd;
    const n=c.linear_num_value_heads,v=n*c.linear_value_head_dim;
    const qk=c.linear_num_key_heads*c.linear_key_head_dim,cap=Math.max(8,layout.slabs);
    return {
        tokenAndArgmax:4*(m+2*64+2*cap+8+2*cap*128+128+4),
        hidden:4*m*(3*h+3*hc*h+2*c.hc_lowrank+2*hc),
        ple:4*m*(c.ple_embed_dim+3*hc*h+h),
        attention:4*m*(5*q+2*k),
        index:layout.pool?4*m*((c.indexer_n_heads+1)*c.indexer_head_dim+layout.blocks+512):0,
        delta:4*m*(4*qk+5*v+4*n),
        experts:4*m*(4*Math.max(a.ff,c.shared_expert_intermediate_size)+a.experts+2*a.active+a.active*a.ff+h),
        logits:4*cap*a.vocab
    };
}
