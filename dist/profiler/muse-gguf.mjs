// Arcane Muse Glimmer 1.5, fixed single-card Lossless path at 79821b20.
// These pins cover the GGUF inventory, including the tensor directory and file size.
// Payload identity is checked separately on the machine holding the weights.
const pins={
    muse15_30b:'2baed0ad0498ea4f1907432cf6c5a6f17c3234a246972636c80241a99381d9cb',
    muse15_dflash:'a1a0d0f3d1f75998c795dfa1f89716d775ca222f6d0184cbc5bac56d956f2993'
};
export function museConfig(m){
    if(m.format!=='gguf'||!Object.hasOwn(pins,m.model)||m.hash!==pins[m.model])
        throw Error('Expected the pinned Muse Glimmer 1.5 GGUF headers');
    const draft=m.model==='muse15_dflash',prefix=m.config['general.architecture']+'.';
    const field=name=>m.config[prefix+name];
    return {model_type:'muse_glimmer_text',hidden_size:field('embedding_length'),num_hidden_layers:field('block_count'),
        max_position_embeddings:field('context_length'),intermediate_size:field('feed_forward_length'),
        num_attention_heads:field('attention.head_count'),num_key_value_heads:field('attention.head_count_kv'),
        head_dim:field('attention.key_length'),vocab_size:202048,sliding_window:field('attention.sliding_window'),
        layer_types:field('attention.sliding_window_pattern').map(local=>local?'sliding_attention':'full_attention'),
        ...(draft?{dflash_config:{selector_top_k:field('selector_top_k'),selector_rank:field('selector_rank'),
            target_layer_ids:field('target_layers')}}:{})};
}
const roles={
    token_embd:'embedding',output:'head',output_norm:'final mixing',
    attn_norm:'attention input',attn_q:'attention projections',attn_k:'attention projections',
    attn_v:'attention projections',attn_q_norm:'attention projections',attn_k_norm:'attention projections',
    attn_gate:'attention projections',attn_output:'attention output',post_attention_norm:'attention output',
    ffn_norm:'feedforward input',ffn_gate:'feedforward',ffn_up:'feedforward',ffn_down:'feedforward',
    post_ffw_norm:'feedforward',attn_conv_base:'attention input',attn_conv_proj:'attention input',
    ffn_conv_base:'feedforward input',ffn_conv_proj:'feedforward input',
    fc:'target features','enc.output_norm':'target features',selector_hidden:'selector',
    selector_predecessor:'selector',selector_successor:'selector'
};
export function museTensor(t){
    const name=t.name.replace(/^blk\.\d+\./,'').replace(/\.weight$/,'');
    // The target stores even vectors as four-dimensional tensors.
    const shape=t.shape.slice();
    while(shape.length>1&&shape[0]===1)shape.shift();
    return {role:roles[name]??'unresolved',shape};
}
export function museDraftBuffers(){
    // Five FP16 K/V rings and the feature gather buffer. Other temporary
    // allocations are accounted for by the schedule's peak logical workspace.
    return {ringBytes:5*4096*2*1024*2,featureBytes:512*5*6656*4,hostMirror:0};
}
