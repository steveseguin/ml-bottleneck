// Conditional idealized scheduling bounds. These are mathematical results for
// the supplied graph AND resource assumptions, not guarantees about silicon or
// the best possible rewrite. No external dependencies or hidden hardware guesses.
const SCHEMA='mlbottleneck.dependency-graph.v1';
const finite=n=>typeof n==='number'&&Number.isFinite(n);
const positive=n=>finite(n)&&n>0;
const compare=(a,b)=>a<b?-1:a>b?1:0;

function prepare(graph) {
    if(!graph||graph.schema!==SCHEMA||!Array.isArray(graph.resources)||!Array.isArray(graph.nodes)||!graph.nodes.length)throw new Error('Provide a dependency graph with schema '+SCHEMA+', resource capacities and nodes.');
    if(graph.nodes.length>100000)throw new Error('Dependency graph exceeds 100,000 nodes.');
    if(typeof graph.evidence!=='string'||!graph.evidence.trim())throw new Error('Dependency graph needs workload/graph provenance.');
    const resources=new Map(),nodes=new Map();
    for(const r of graph.resources){
        if(!r||typeof r.id!=='string'||!r.id||resources.has(r.id)||!positive(r.unitsPerUs)||typeof r.unit!=='string'||!r.unit||typeof r.evidence!=='string'||!r.evidence.trim())throw new Error('Each resource needs a unique id, positive capacity, unit and evidence.');
        resources.set(r.id,{...r,totalWork:0});
    }
    for(const n of graph.nodes){
        if(!n||typeof n.id!=='string'||!n.id||nodes.has(n.id)||!Array.isArray(n.dependencies)||new Set(n.dependencies).size!==n.dependencies.length)throw new Error('Each node needs a unique id and explicit dependency list.');
        if(n.demands==null||typeof n.demands!=='object'||Array.isArray(n.demands))throw new Error('Node '+n.id+' needs explicit demands (use {} for a declared marker).');
        const serial=n.serialUs??0;
        if(!finite(serial)||serial<0)throw new Error('Invalid serial latency on '+n.id);
        const demandEntries=Object.entries(n.demands);
        let workUs=0;
        const require=[];
        for(const [id,amount] of demandEntries){
            if(!resources.has(id)||!finite(amount)||amount<0)throw new Error('Invalid or unknown resource demand on '+n.id+': '+id);
            if(amount>0){require.push(id);const r=resources.get(id);r.totalWork+=amount;if(!finite(r.totalWork))throw new Error('Resource demand overflows.');workUs=Math.max(workUs,amount/r.unitsPerUs);}
        }
        const floor=serial+workUs;
        if(!finite(floor))throw new Error('Operation floor overflows on '+n.id);
        if(floor===0&&n.zeroCost!==true)throw new Error('Unmodeled node '+n.id+': provide work/serial latency or explicitly declare zeroCost marker.');
        if(n.zeroCost===true&&floor>0)throw new Error('zeroCost node carries work: '+n.id);
        const measured=n.measuredUs;
        if(measured!==undefined&&(!finite(measured)||measured<0))throw new Error('Invalid measuredUs on '+n.id);
        nodes.set(n.id,{id:n.id,group:typeof n.group==='string'&&n.group?n.group:n.id,dependencies:n.dependencies,children:[],floorUs:floor,measuredUs:measured??null,resources:require,traceKey:typeof n.traceKey==='string'?n.traceKey:null});
    }
    for(const n of nodes.values())for(const dep of n.dependencies){
        if(dep===n.id||!nodes.has(dep))throw new Error('Missing or self dependency '+dep+' on '+n.id);
        nodes.get(dep).children.push(n.id);
    }
    const remaining=new Map([...nodes].map(([id,n])=>[id,n.dependencies.length]));
    const ready=[...nodes.values()].filter(n=>n.dependencies.length===0).map(n=>n.id).sort(compare);
    const order=[];
    for(let i=0;i<ready.length;i++){
        const id=ready[i];order.push(id);
        for(const child of nodes.get(id).children){const r=remaining.get(child)-1;remaining.set(child,r);if(r===0)ready.push(child);}
    }
    if(order.length!==nodes.size)throw new Error('Dependency graph contains a cycle.');
    return {nodes,resources,order};
}
function longest(nodes,order,duration,details=false) {
    const finish=new Map(),prior=details?new Map():null;
    let total=0,end=null;
    for(const id of order){
        const n=nodes.get(id);let start=0,parent=null;
        for(const d of n.dependencies){const f=finish.get(d);if(f>start){start=f;parent=d;}}
        const done=start+duration(n);
        if(!finite(done))throw new Error('Critical path duration overflows.');
        finish.set(id,done);if(prior)prior.set(id,parent);
        if(done>total){total=done;end=id;}
    }
    const path=[];
    if(prior)for(let id=end;id!==null;id=prior.get(id))path.push(id);
    return {totalUs:total,path:path.reverse(),finish};
}
// A concrete conservative *modeled* schedule: reserve each named resource
// exclusively while a node runs (even during its serial latency). This never
// overbooks modeled capacities; real hardware concurrency/launch overhead is
// not asserted. This is an upper bound for the idealized scheduling problem,
// not an upper bound on real GPU time.
function exclusiveSchedule(nodes,order,timeline) {
    const free=new Map(),finish=new Map();let total=0;
    for(const id of order){
        const n=nodes.get(id);let start=0;
        for(const dep of n.dependencies)start=Math.max(start,finish.get(dep));
        for(const r of n.resources)start=Math.max(start,free.get(r)||0);
        const end=start+n.floorUs;finish.set(id,end);
        if(timeline)timeline.push({id,startUs:start,endUs:end});
        for(const r of n.resources)free.set(r,end);
        total=Math.max(total,end);
    }
    return total;
}

export function solveKernelGraph(graph,{tokens,rankLimit=128,timeline}={}) {
    if(tokens!==undefined&&(!Number.isSafeInteger(tokens)||tokens<=0))throw new Error('tokens must be a positive aggregate token count for this exact graph.');
    if(!Number.isSafeInteger(rankLimit)||rankLimit<0||rankLimit>1000)throw new Error('rankLimit must be 0..1000.');
    const {nodes,resources,order}=prepare(graph);
    const lower=longest(nodes,order,n=>n.floorUs,true);
    const capacity=[...resources.values()].map(r=>({id:r.id,unit:r.unit,unitsPerUs:r.unitsPerUs,totalWork:r.totalWork,floorUs:r.totalWork/r.unitsPerUs,evidence:r.evidence})).sort((a,b)=>b.floorUs-a.floorUs||compare(a.id,b.id));
    const resourceFloorUs=capacity[0]?.floorUs??0;
    const lowerUs=Math.max(lower.totalUs,resourceFloorUs);
    const scheduleUs=exclusiveSchedule(nodes,order,timeline);
    if(!positive(lowerUs)||!finite(scheduleUs))throw new Error('Graph has no modeled work.');
    // Floating summation may shift a mathematical equality by a few ulps.
    if(scheduleUs+Math.max(1e-9,lowerUs*1e-12)<lowerUs)throw new Error('Modeled schedule violates the capacity/critical-path bound.');
    const upperUs=Math.max(lowerUs,scheduleUs);
    const rate=t=>tokens===undefined?null:tokens*1e6/t;
    const warnings=['Bounds are conditional on this fixed DAG, resource capacities and declared work. Kernel fusion, cache reuse, sparsity and changed dependency/traffic assumptions define a different graph.', 'The modeled schedule assumes each node reaches its own lower bound while reserving the named resources. This is not a guaranteed realizable GPU runtime.'];
    let measured=null;
    const missing=[...nodes.values()].filter(n=>n.measuredUs===null).length;
    const inconsistent=[...nodes.values()].filter(n=>n.measuredUs!==null&&n.measuredUs+1e-9<n.floorUs).map(n=>n.id);
    if(missing||inconsistent.length){
        if(missing)warnings.push(`${missing} graph nodes lack measured durations; no measured critical path or per-group gain is inferred.`);
        if(inconsistent.length)warnings.push(`${inconsistent.length} measured node durations beat declared floors; validate units/work/capacity before ranking.`);
    }else{
        const baseline=longest(nodes,order,n=>n.measuredUs,true);
        const groups=new Map();
        for(const n of nodes.values())groups.set(n.group,(groups.get(n.group)||0)+Math.max(0,n.measuredUs-n.floorUs));
        const candidates=[...groups].filter(([,gap])=>gap>0).sort((a,b)=>b[1]-a[1]||compare(a[0],b[0]));
        // Exact single-group counterfactual longest paths, *not* sum of individual
        // gains; alternate paths can become critical after the first improvement.
        const evaluated=candidates.slice(0,rankLimit).map(([group,gap])=>{
            const after=longest(nodes,order,n=>n.group===group?n.floorUs:n.measuredUs).totalUs;
            return {group,summedNodeGapUs:gap,criticalPathSavedUs:Math.max(0,baseline.totalUs-after),counterfactualCriticalPathUs:after};
        }).sort((a,b)=>b.criticalPathSavedUs-a.criticalPathSavedUs||b.summedNodeGapUs-a.summedNodeGapUs||compare(a.group,b.group));
        measured={dependencyCriticalPathUs:baseline.totalUs,path:baseline.path,rankedGroups:evaluated,omittedGroups:Math.max(0,candidates.length-evaluated.length)};
        warnings.push('Measured-duration critical path neglects unmodeled contention and host gaps. Counterfactual path savings are non-additive and are not measured end-to-end speedups.');
    }
    return {schema:'mlbottleneck.conditional-graph-bound.v1',evidence:graph.evidence,nodeCount:nodes.size,resourceCount:resources.size,
        graphCriticalPathUs:lower.totalUs,criticalPath:lower.path,resourceFloorUs:resourceFloorUs,resourceBounds:capacity,
        idealizedLowerTimeUs:lowerUs,exclusiveModeledScheduleUs:upperUs,conditionalSpeedCeilingTokS:rate(lowerUs),exclusiveModeledScheduleTokS:rate(upperUs),
        exactForIdealizedSchedule:Math.abs(upperUs-lowerUs)<=Math.max(1e-9,lowerUs*1e-12),
        measuredGraph:measured,missingMeasuredNodes:missing,inconsistentMeasuredNodes:inconsistent,warnings};
}

/** Report graph-to-trace coverage without claiming physical/algorithmic equivalence. */
export function compareGraphTraceCoverage(graph,operations) {
    const actual=new Map(operations.map(r=>[r.key,r.calls])),mapped=new Map();let unassociated=0;
    for(const n of graph.nodes){
        if(typeof n.traceKey==='string')mapped.set(n.traceKey,(mapped.get(n.traceKey)||0)+1);
        else if(n.zeroCost!==true&&n.hostOnly!==true)unassociated++;
    }
    let matched=0,unmappedCalls=0,extraGraphNodes=0;
    for(const [key,calls] of actual){const count=mapped.get(key)||0;matched+=Math.min(calls,count);unmappedCalls+=Math.max(0,calls-count);}
    for(const [key,count] of mapped)extraGraphNodes+=Math.max(0,count-(actual.get(key)||0));
    return {matchedCalls:matched,unmappedCalls,extraGraphNodes,unassociatedNodes:unassociated,
        exactCallCoverage:unmappedCalls===0&&extraGraphNodes===0&&unassociated===0,
        warning:'Call coverage checks identities/counts, not correctness of semantic dependencies or work assumptions.'};
}

/** Match each modeled GPU node to one observed launch, preserving actual duration.
 * Graph topology and resource work remain explicit inputs. Repeated shapes must
 * carry traceId or the per-shape traceOrdinal exported from this exact capture.
 */
export function bindGraphTraceMeasurements(graph,launches) {
    if(!graph||!Array.isArray(graph.nodes)||!Array.isArray(launches))throw new Error('Graph and launch evidence are required.');
    const byId=new Map(),byKey=new Map();
    for(const x of launches){
        if(byId.has(x.traceId))throw new Error('Duplicate launch identity.');
        byId.set(x.traceId,x);
        if(!byKey.has(x.traceKey))byKey.set(x.traceKey,new Map());
        byKey.get(x.traceKey).set(x.traceOrdinal,x);
    }
    const used=new Set();let unassociated=0,ambiguous=0,durationMismatch=0;
    const nodes=graph.nodes.map(n=>{
        if(!n||typeof n!=='object')throw new Error('Invalid graph node.');
        if(n.hostOnly===true||n.zeroCost===true){
            if(n.traceId!==undefined||n.traceKey!==undefined)throw new Error('Host-only or zero-cost marker must not claim a GPU launch.');
            return n.zeroCost===true&&n.measuredUs===undefined?{...n,measuredUs:0}:{...n};
        }
        if(typeof n.traceKey!=='string'){unassociated++;return {...n};}
        let matched=null;
        if(typeof n.traceId==='string'){
            matched=byId.get(n.traceId);
            if(matched?.traceKey!==n.traceKey||(n.traceOrdinal!==undefined&&n.traceOrdinal!==matched.traceOrdinal))matched=null;
        }else if(Number.isSafeInteger(n.traceOrdinal)&&n.traceOrdinal>=0)matched=byKey.get(n.traceKey)?.get(n.traceOrdinal);
        else if(n.traceOrdinal===undefined&&byKey.get(n.traceKey)?.size===1){
            const only=byKey.get(n.traceKey).values().next().value;
            if((only.traceKeyCalls??1)===1)matched=only;
        }
        if(!matched||used.has(matched.traceId)){ambiguous++;return {...n};}
        if(n.measuredUs!==undefined&&Math.abs(n.measuredUs-matched.measuredUs)>Math.max(1e-9,matched.measuredUs*1e-9)){
            durationMismatch++;return {...n};
        }
        used.add(matched.traceId);
        return {...n,measuredUs:matched.measuredUs};
    });
    const coverage={matchedCalls:used.size,unmappedCalls:launches.length-used.size,extraGraphNodes:ambiguous,unassociatedNodes:unassociated,durationMismatchNodes:durationMismatch,
        exactCallCoverage:used.size===launches.length&&ambiguous===0&&unassociated===0&&durationMismatch===0,
        warning:'Unique launch IDs, reported shapes and measured durations are matched; semantic dependency edges and irreducible work must still be supplied/verified.'};
    return {boundGraph:{...graph,nodes},coverage};
}
