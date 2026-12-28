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

const xeDevice='Intel Core Ultra 7 265K (Xe-LPG)';
function desktop(profiles) {
    const select=$('compareDevice'), input=$('measurement'), panel=$('comparison');
    for (const value of [xeDevice,...Object.keys(engine.catalogs.DEVICE_TEMPLATES).filter(k=>k!==xeDevice).sort()])
        add(select,'option',value);
    const span=values=>values.join('–');
    for (const p of profiles.filter(p=>/gemma|Qwen4|Muse/.test(p.target))) {
        const {xe1Reference:r}=engine.predict({hardware:xeDevice,model:p.key,quantization:p.label,
            reservedTokens:32768,promptTokens:48,outputTokens:64});
        if (!r) continue;
        const row=add($('xeRuns').tBodies[0],'tr');
        for (const text of [r.model.split('/')[1],r.format,span(r.promptTokens),span(r.prefillTokS),span(r.decodeTokS)])
            add(row,'td',text);
        add(row,'td',number(r.estimatedDecodeTokS));
        add(row,'td',number(r.validation.observedDecodeTokS)+' · '+r.validation.promptTokens+' in');
    }
    let generation=0;
    async function draw() {
        const id=++generation;
        panel.replaceChildren();
        const file=input.files[0];
        if (!file) return;
        try {
            if (file.size>16384) throw Error();
            const text=await file.text();
            if (id!==generation) return;
            const r=engine.compareDesktopMeasurement(text,select.value);
            const m=r.measured;
            const rate=n=>n==null?'unknown':number(n)+' tok/s';
            const ms=n=>n==null?'unknown':Math.round(n).toLocaleString()+' ms';
            add(panel,'strong',(r.model||'Unidentified model')+' '+(r.quantization||''));
            add(panel,'p',m.promptTokens+' in · '+m.outputTokens+' out · '+m.context.toLocaleString()+
                ' context · '+(m.reusedTokens??'unknown')+' reused');
            add(panel,'strong','Desktop decode '+rate(m.decodeTokS)+' · Fresh prompt '+rate(m.freshPromptTokS));
            add(panel,'p','First visible text '+ms(m.firstVisibleMs)+' · Prompt '+ms(m.promptMs)+' · Total '+ms(m.elapsedMs));
            if (r.reference) add(panel,'p','Arcane 265K short-run estimate '+rate(r.reference.estimatedDecodeTokS)+
                '. Measured '+span(r.reference.decodeTokS)+
                ' tok/s with '+span(r.reference.promptTokens)+' prompt tokens and 64 outputs.');
            if (r.forecast) add(panel,'strong','llama.cpp projected decode '+rate(r.forecast.decodeTokS)+
                ' · Projected prompt '+rate(r.forecast.promptTokS));
            add(panel,'p',r.notes.join(' ')+' No calibration records saved.');
        } catch {
            panel.textContent='Could not read this measurement. Choose a Desktop v1 JSON file up to 16 KiB.';
        }
    }
    input.onchange=select.onchange=draw;
    $('clearMeasurement').onclick=()=>{input.value='';select.value='';draw()};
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
        if (result.xe1Reference) add(add(speed,'small'),'a','Arcane · short runs','#xe1');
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
    desktop(catalog.profiles);
} catch (error) {
    $('count').textContent='Unable to load checkpoint data. Reload the page to try again.';
    console.error(error);
}
