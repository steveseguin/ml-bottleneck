import {createEngine} from './dist/mlbottleneck-engine.mjs';

const $=id=>document.getElementById(id);
const engine=createEngine();
const presets=engine.catalogs.MODEL_PRESETS;
const number=value=>Number.isFinite(value)?value.toFixed(2):'—';
function add(parent,tag,text='',href) {
    const el=document.createElement(tag);
    el.textContent=text;
    if (href) el.href=href;
    parent.append(el);
    return el;
}

function showRuns(data) {
    const body=$('runs').tBodies[0];
    const lab='https://github.com/steveseguin/b70-optimization-lab/tree/main/data/inference-results/ep6/';
    for (const run of data.rows.filter(r=>r.mode==='balanced').reverse()) {
        const tr=add(body,'tr');
        add(add(tr,'td'),'a',run.label==='Reference'?run.label:'Wave '+run.label,lab+run.replay);
        add(tr,'td',run.build);
        for (const r of [run,data.rows.find(r=>r.replay===run.replay&&r.mode==='lossless')]) {
            add(tr,'td',number(r.firstMs)+' ms');
            add(tr,'td',number((r.outputTokens-1)*1000/r.decodeMs));
        }
    }
}

function explore({rows,profiles,unresolved,sampledAt},files) {
    if (sampledAt) $('scope').append(' Trending sample from '+new Date(sampledAt).toLocaleDateString(
        'en',{day:'numeric',month:'short',year:'numeric',timeZone:'UTC'})+' UTC.');
    const inventories=new Set(rows.filter(r=>r.source==='headers').map(r=>(r.canonical||r.repo).toLowerCase()+'@'+r.revision));
    const stats=[[profiles.length,'GGUF formats'],[inventories.size,'Safetensors inventories'],
        [rows.filter(r=>r.ranks).length,'Trending code repos'],[rows.flatMap(r=>r.keys).length+unresolved.length,'Planner presets']];
    for (const [value,label] of stats) {
        const el=add($('stats'),'div');
        add(el,'b',value);
        el.append(label);
    }
    const byId=new Map(rows.map(r=>[r.repo,r]));
    const exact=profiles.map(p=>({...byId.get(p.target),profile:p,key:p.key}));
    const plans=rows.flatMap(r=>r.keys.map(key=>({...r,key}))).concat(
        unresolved.map(key=>({repo:presets[key].label||key,key,source:'unmapped'})));
    const rank=r=>Math.min(...Object.values(r.ranks));
    const downloads=files.flatMap(([repo,revision,variants])=>variants.map(([file,size,parts])=>({repo,revision,file,size,parts})));
    const lists={gguf:exact,files:downloads,plan:plans,trend:rows.filter(r=>r.ranks).sort((a,b)=>rank(a)-rank(b)),
        community:rows.filter(r=>r.community),headers:rows.filter(r=>r.source==='headers'),all:rows};
    const params=new URLSearchParams(location.search);
    const view=params.get('view');
    if (Object.hasOwn(lists,view)) $('filter').value=view;
    $('q').value=params.get('q')||'';
    for (const id of ['device','context']) {
        if ([...$(id).options].some(o=>o.value===params.get(id))) $(id).value=params.get(id);
    }
    const perPage=20;
    let start=0;
    function renderRow(body,r) {
        const p=r.profile,key=r.key||r.keys?.[0],model=presets[key];
        const tr=add(body,'tr'),name=add(tr,'td');
        const link=r.revision?'https://huggingface.co/'+r.repo+'/tree/'+r.revision:null;
        add(name,link?'a':'span',r.repo,link);
        if (r.file) {
            add(name,'small',r.parts===1?'Single file':r.parts+' shards combined');
            const path=r.file.split('/').map(encodeURIComponent).join('/');
            add(add(tr,'td'),'a',r.file,'https://huggingface.co/'+r.repo+'/blob/'+r.revision+'/'+path);
            add(tr,'td',number(r.size/1e9));
            return;
        }
        const labels={headers:'Safetensors',hub:'Hub count',config:'Config only',listing:'Listing only',
            unavailable:'Unavailable',unmapped:'No source mapping'};
        const ranks=Object.entries(r.ranks||{}).map(([group,n])=>group+' #'+n).join(' · ');
        const detail=p?p.tensorCount.toLocaleString()+' tensors · '+p.types.join(' / '):
            [labels[r.source],r.params?number(r.params/1e9)+'B elements':'',ranks].filter(Boolean).join(' · ');
        add(name,'small',detail);
        const format=add(tr,'td');
        if (!model) {
            const variants=profiles.filter(item=>item.repo===r.repo);
            if (variants.length || r.ggufFiles) {
                const link=add(format,'button',variants.length?variants.length+' verified':r.ggufFiles+' GGUF sizes');
                link.onclick=()=>{
                    $('filter').value=variants.length?'gguf':'files';
                    $('q').value=r.repo;
                    render();
                };
            } else format.textContent='Inventory only';
            add(tr,'td',r.payloadBytes?number(r.payloadBytes/1e9):'—');
            for (let i=0;i<3;i++) add(tr,'td','—');
            return;
        }
        const hardware=$('device').value,output=128,prompt=Number($('context').value)-output;
        const runtime='llama_cpp',lookup=model.lookupPlacement||'device';
        const quantization=p?.label||'q4';
        const req={model:key,hardware,quantization,runtime,promptTokens:prompt,outputTokens:output,lookupPlacement:lookup};
        const result=engine.predict(req);
        const s=result.synthetic;
        const params=new URLSearchParams({from:'value',model:key,hardware,quant:result.config.quantization,
            format:p?.label||'',prompt,output,runtime,batch:1,count:1,lookup,kv:'none'});
        add(format,'a',p?.label||'Generic Q4','./?'+params+'#plan');
        if (p) add(add(format,'small'),'a','Verified GGUF',
            'https://huggingface.co/'+p.repo+'/blob/'+p.revision+'/'+p.files[0][0]).className='verified';
        else add(format,'small',r.key&&r.key!==r.repo?r.key:'Estimated size');
        if (p?.optionalFiles) {
            for (const [file,bytes] of p.optionalFiles) add(format,'small',
                '+ '+number(bytes/1e9)+' GB '+(file.startsWith('dflash')?'draft':'vision'));
        }
        const weights=add(tr,'td',number(s.checkpointGB));
        if (s.lookupGB>0) add(weights,'small',number(s.lookupGB)+' lookup · '+lookup);
        add(tr,'td',number(s.activeWeightReadGB));
        add(tr,'td',number(s.residentKvGB));
        const issue=s.exceedsModelLimit?'Context limit':!result.fits?'Doesn’t fit':null;
        const speed=add(tr,'td',issue||number(result.decode.tokensPerSecond));
        if (!issue) add(speed,'small',result.ceiling?.confidence||'Estimated');
    }
    const scope=$('scope').textContent;
    function render(reset=true) {
        const fileView=$('filter').value==='files';
        $('models').classList.toggle('files',fileView);
        $('scope').textContent=fileView?
            'Published file sizes only. Split totals require every shard. Links open the first file. Disk sizes include metadata and do not predict runtime memory or speed.':scope;
        for (const id of ['device','context']) $(id).disabled=fileView;
        const cells=$('models').tHead.rows[0].cells;
        cells[1].textContent=fileView?'File / first shard':'Format / plan';
        cells[2].textContent=fileView?'Disk · GB':'Weights · GB';
        for (let i=3;i<cells.length;i++) cells[i].hidden=fileView;
        if (reset) start=0;
        const q=$('q').value.trim().toLowerCase();
        const matches=lists[$('filter').value].filter(r=>[r.repo,r.key,r.file,r.profile?.repo,r.profile?.label,...(r.keys||[])]
            .join(' ').toLowerCase().includes(q));
        const body=$('models').tBodies[0];
        body.replaceChildren();
        for (const row of matches.slice(start,start+perPage)) renderRow(body,row);
        const headings=[...$('models').tHead.rows[0].cells].map(cell=>cell.textContent);
        for (const row of body.rows) for (const cell of row.cells) cell.dataset.field=headings[cell.cellIndex];
        const url=new URL(location.href);
        url.search=new URLSearchParams({view:$('filter').value,q:$('q').value,
            device:$('device').value,context:$('context').value});
        if (location.search || q || $('filter').value!=='gguf' || $('device').selectedIndex || $('context').selectedIndex)
            history.replaceState(null,'',url);
        $('count').textContent=matches.length?(start+1)+'–'+Math.min(start+perPage,matches.length)+' of '+matches.length:
            'No matches in this view. Try All sources.';
        $('prev').disabled=start===0;
        $('next').disabled=start+perPage>=matches.length;
    }
    $('prev').onclick=()=>{start-=perPage;render(false)};
    $('next').onclick=()=>{start+=perPage;render(false)};
    $('q').oninput=()=>render();
    for (const id of ['device','context','filter']) $(id).onchange=()=>render(id==='filter');
    render();
}

async function load(file) {
    const res=await fetch('data/checkpoints/'+file+'.json');
    if (!res.ok) throw Error(file+' unavailable');
    return res.json();
}
try {
    const [catalog,replays,files]=await Promise.all([load('catalog'),load('ep6'),load('files')]);
    showRuns(replays);
    explore(catalog,files);
} catch (error) {
    $('count').textContent='Unable to load checkpoint data. Reload the page to try again.';
    console.error(error);
}
