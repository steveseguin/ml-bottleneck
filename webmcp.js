// Register after the planner initializes. Regular forms work without WebMCP.
(() => {
    const context=document.modelContext || navigator.modelContext;
    if (!context?.registerTool) return;

    const string=(description,maxLength=120)=>({type:'string',description,maxLength,minLength:1});
    const integer=(description,maximum)=>({type:'integer',description,minimum:1,maximum});
    const choice=values=>({type:'string',enum:values});

    async function register(name,description,properties,required,execute,readOnly=true) {
        await context.registerTool({
            name, description,
            inputSchema:{type:'object',properties,required,additionalProperties:false},
            annotations:{readOnlyHint:readOnly,consequentialHint:false},
            async execute(args={}) {
                if (!args || typeof args!=='object' || Array.isArray(args) ||
                    required.some(key=>!Object.hasOwn(args,key))) throw Error('Check required fields for '+name+'.');
                for (const [key,value] of Object.entries(args)) {
                    if (!Object.hasOwn(properties,key)) throw Error('Unknown field for '+name+'.');
                    const spec=properties[key];
                    if (spec.enum ? !spec.enum.includes(value) : spec.type==='string' ?
                        typeof value!=='string' || !value.trim() || value.length>spec.maxLength :
                        !Number.isFinite(value) || value<spec.minimum || value>spec.maximum || value<=spec.exclusiveMinimum ||
                        (spec.type==='integer' && !Number.isInteger(value))) throw Error('Invalid '+key+'.');
                }
                const result=await execute(args);
                // Earlier implementations use MCP text content.
                return context===document.modelContext ? result : {content:[{type:'text',text:JSON.stringify(result)}]};
            }
        });
    }

    function forecast({model,hardware,cards=1,draftMethod,draftTokens,...request}) {
        if (!Object.hasOwn(MODEL_PRESETS,model) || !Object.hasOwn(DEVICE_TEMPLATES,hardware) ||
            hardware==='Custom') throw Error('Use exact preset keys from search_catalog.');
        if (draftTokens && !draftMethod) throw Error('Select a draft method with draftTokens.');
        if (draftMethod) request.speculation={method:draftMethod,tokens:draftTokens};
        const result=predict({...request,model,hardware:{template:hardware,count:cards}});
        const {fits,config,strategy,decode,prefill,ceiling,memory,bottleneck,warnings}=result;
        return {kind:'estimate',model,hardware,cards,fits,config,strategy,decode,prefill,ceiling,memory,bottleneck,warnings};
    }

    function matches(query,values) {
        const normalize=value=>value.toLowerCase().replace(/[^a-z0-9]+/g,'');
        const text=normalize(values.join(' '));
        return query.trim().split(/\s+/).every(term=>text.includes(normalize(term)));
    }
    function search({query}) {
        const models=Object.entries(MODEL_PRESETS)
            .filter(([key,m])=>matches(query,[key,m.label,m.hfId]))
            .slice(0,12).map(([key,m])=>({key,label:m.label,hfId:m.hfId,parametersB:m.totalParamsB,
                activeB:m.activeParamsB,context:m.contextLength,vision:m.hasVision}));
        const hardware=Object.entries(DEVICE_TEMPLATES)
            .filter(([key,d])=>key!=='Custom' && !d.hidden && matches(query,[key,d.name]))
            .slice(0,12).map(([key,d])=>({key,memoryGB:d.memoryGB,bandwidthGBps:d.localBandwidthGBps}));
        return {models,hardware};
    }

    function prepare(args) {
        const plan=currentBenchmarkPlan();
        const payload={schema:MEASUREMENT_SCHEMA,...args};
        const parsed=parseMeasuredResultPayload(payload);
        const text=JSON.stringify(payload,null,2);
        const field=document.getElementById('resultJson');
        if (hasRunInput() && field.value!==text) throw Error('An existing run needs review. Ask the user to save or clear it first.');
        switchWorkspace('explain',{focus:true});
        if (!hasRunInput()) {
            field.value=text;
            field.dataset.prepared='true';
            updateResultImportPreview();
            renderResultInterpretation(parsed.observedTokS,payload);
        }
        return {state:'awaiting_review',planId:plan.planId,action:'Review the setup and measurement in Explain, then select Save run. Nothing was saved or published.'};
    }

    const measurement={
        planId:string('Exact ID from get_plan or the copied prompt.',8),
        decodeTokS:{type:'number',exclusiveMinimum:0,description:'Measured output tokens/s per user, excluding prefill and first token.'},
        prefillTokS:{type:'number',exclusiveMinimum:0,description:'Prompt tokens/s'},
        ttftMs:{type:'number',exclusiveMinimum:0,description:'Time to first token in milliseconds'},
        peakGB:{type:'number',exclusiveMinimum:0,description:'Peak memory in GB'}
    };
    for (const [key,limit] of Object.entries(MEASUREMENT_LIMITS))
        measurement[key]=string(key==='github'?'Public GitHub URL':'Optional run '+key,limit);

    function active(planId) {
        if (currentBenchmarkPlan().planId!==planId) throw Error('The active plan changed. Call get_plan again.');
        return getActivePlanOutcome();
    }

    function advise({planId,decodeTokS,beforeTokS}) {
        const {modelConfig,calibration,metrics}=active(planId);
        const advice=rate=>nextExperiment(modelConfig,devices,{setup:benchmarkSetup(modelConfig,devices),
            decodeTokS:rate,targetTokS:calibration.optimizedTokS,physicalTokS:calibration.physicalTokS},metrics);
        const previous=beforeTokS && advice(beforeTokS);
        return {planId,decodeTokS,targetTokS:calibration.optimizedTokS,experiment:advice(decodeTokS),
            changePercent:beforeTokS?100*(decodeTokS/beforeTokS-1):null,
            vsPriorTrialEstimatePercent:previous?.estimatedTokS?100*(decodeTokS/previous.estimatedTokS-1):null};
    }

    const tools=[
        register('get_plan','Read the current hardware and model setup, plan ID and estimated decode speeds in tokens/s per user.',{},[],currentBenchmarkPlan),
        register('search_catalog','Find model or hardware preset keys for forecast_inference. Search one name at a time.',
            {query:string('Model or device name')},['query'],search),
        register('forecast_inference','Estimate memory, speed and bottleneck for a setup without changing the plan.',{
            model:string('Model preset key'),hardware:string('Hardware preset key'),cards:integer('Identical devices',16),
            quantization:string('Weight format such as q4, Q4_K_M or BF16'),runtime:choice(SDK_RUNTIMES),
            draftMethod:choice(Object.keys(SPECULATION_METHODS)),draftTokens:integer('Draft tokens per step',16),
            draftWorkload:choice(['auto','code','math','prose']),
            promptTokens:integer('Input tokens per user',4194304),outputTokens:integer('Output tokens per user',4194304),
            batchSize:integer('Concurrent users',1024),strategy:choice(['auto','tensor','pipeline']),
            kvCacheCompression:choice(Object.keys(KV_CACHE_COMPRESSION_PROFILES)),transferMode:choice(['auto','host','p2p'])
        },['model','hardware','quantization'],forecast),
        register('find_lab_runs','Find measured Intel Arc lab workloads. These are public reference runs, never personal measurements.',
            {query:string('Model, hardware, runtime or quantization')},['query'],({query})=>{
                const rows=labWorkloads().filter(r=>matches(query,[r.model,getModelPresetLabel(r.model),r.hardware,r.runtime,r.quantization,r.workload]));
                return {matches:rows.length,runs:rows.slice(0,10)};
            }),
        register('simulate_quant','Estimate a virtual weight format on the active plan without changing it.',{
            planId:measurement.planId,bits:{type:'number',minimum:1,maximum:16,description:'Packed bits per weight, including scales'},
            sharedBits:{type:'number',minimum:1,maximum:16,description:'Bits for shared MoE weights'},
            highPercent:{type:'number',minimum:0,maximum:100,description:'Percent retained at 16 bits'},
            overheadMs:{type:'number',minimum:0,description:'Extra exposed milliseconds per output token'}
        },['planId','bits'],({planId,...options})=>simulateQuant(active(planId).modelConfig,devices,options)),
        register('advise_benchmark','Suggest the next experiment from a measured per-user rate. Optionally compare one change on the identical setup. Does not save.',{
            planId:measurement.planId,decodeTokS:measurement.decodeTokS,
            beforeTokS:{...measurement.decodeTokS,description:'Previous measured decode tokens/s per user before the change'}
        },['planId','decodeTokS'],advise),
        register('prepare_benchmark','Fill Explain with one measured run for the current plan. Stop for user review. Never saves or publishes.',
            measurement,['planId','decodeTokS'],prepare,false)
    ];
    Promise.allSettled(tools).then(results=>{
        if (results.every(r=>r.status==='fulfilled')) document.getElementById('toolStatus').textContent='WebMCP ready';
    });
})();
