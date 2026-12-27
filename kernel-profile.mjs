// Browser/Node, no dependencies. Device traces use Chrome timestamps in microseconds.
// This is deliberately separate from the analytical planner: a trace is evidence for
// ONE model/workload/build, not a new calibration constant for every workload.
import {solveKernelGraph,bindGraphTraceMeasurements} from './kernel-critical-path.mjs';

export const KERNEL_PROFILE_SCHEMA = 'mlbottleneck.kernel-profile.v1';
const DEVICE_CATEGORIES = new Set(['gpu_op', 'kernel', 'gpu_kernel', 'gpu_memcpy', 'gpu_memset']);
const finite = n => typeof n === 'number' && Number.isFinite(n);
const positive = n => finite(n) && n > 0;
const aggregate = (n,batch) => positive(n) ? n*batch : null;
const cmp = (a,b) => a < b ? -1 : a > b ? 1 : 0;
const quantile = (sorted, q) => sorted[Math.floor((sorted.length-1)*q)];

// PTI unitrace embeds the Level Zero launch shape in the name; preserve it verbatim.
// Other Chrome trace exporters may put shape/grid/block in args. Never coalesce
// different reported shapes merely because the function name is identical.
function shapeKey(event) {
    const args = event.args || {};
    const shape = {};
    for (const key of Object.keys(args).sort()) {
        if (/^(input dims|input shapes|grid|block|grid size|block size|group count|group size|work group size|global work size|local work size|shape|shapes|dtype|input dtype|input type)$/i.test(key)) shape[key] = args[key];
    }
    return JSON.stringify([event.cat, event.name, shape]);
}

function intervals(events, start, end, groups) {
    // Union by *operation key*, not by GPU or event count. Two ranks executing the
    // same operation together count once. Distinct work overlapping in time is not
    // assigned to either candidate. This is not a dependency/critical-path model.
    const edges = [];
    for (const e of events) {
        edges.push([e.start,e.key,1],[e.end,e.key,-1]);
    }
    edges.sort((a,b)=>a[0]-b[0]);
    let previous = start, busy = 0;
    const active = new Map();
    for (let i=0; i<edges.length;) {
        const time = edges[i][0], elapsed = time-previous;
        if (active.size) busy += elapsed;
        if (active.size === 1) groups.get(active.keys().next().value).exclusiveUs += elapsed;
        for (; i<edges.length && edges[i][0]===time; i++) {
            const [, key, delta] = edges[i];
            const count = (active.get(key)||0)+delta;
            if (count) active.set(key,count); else active.delete(key);
        }
        previous = time;
    }
    return {busyUs:busy, idleUs:end-start-busy};
}

function boundFor(entry, group) {
    if (!entry) return {floorUs:null, boundStatus:'unknown', evidence:null};
    if (typeof entry.evidence !== 'string' || !entry.evidence.trim()) throw new Error(`Bound for ${group.name} needs evidence (measured device + workload provenance).`);
    let floor = null;
    if (positive(entry.floorUs)) floor = entry.floorUs;
    else if (finite(entry.bytes) && entry.bytes >= 0 && finite(entry.flops) && entry.flops >= 0 && positive(entry.bandwidthGBps) && positive(entry.computeTFlops)) {
        floor = Math.max(entry.bytes/(entry.bandwidthGBps*1000), entry.flops/(entry.computeTFlops*1e6));
    } else throw new Error(`Invalid bound for ${group.name}: supply positive floorUs OR bytes, flops and calibrated rates.`);
    // A bound higher than an actually observed launch means the assumed work/rates
    // do not describe this shape. Refuse it rather than making the kernel look fast.
    if (!positive(floor) || floor > group.minUs) return {floorUs:null,boundStatus:'inconsistent',evidence:entry.evidence};
    return {floorUs:floor,boundStatus:'provided',evidence:entry.evidence};
}

/** Analyze one trace or several aligned traces from a SINGLE invocation/host. */
export function analyzeKernelTraces(traces, options={}) {
    if (!Array.isArray(traces) || traces.length===0) throw new Error('Provide at least one Chrome device trace.');
    if (traces.length>1 && options.aligned !== true) throw new Error('Multiple traces require explicit same-invocation clock alignment.');
    const all = [];
    let ignoredCompleteEvents=0, invalidDeviceEvents=0;
    for (const [traceIndex,trace] of traces.entries()) {
        const events = Array.isArray(trace) ? trace : trace?.traceEvents;
        if (!Array.isArray(events)) throw new Error('Unsupported trace: expected Chrome traceEvents (microseconds).');
        for (const [eventIndex,e] of events.entries()) {
            if (!e || e.ph !== 'X') continue;
            if (!DEVICE_CATEGORIES.has(e.cat)) { ignoredCompleteEvents++; continue; }
            if (typeof e.name !== 'string' || !e.name.trim() || !finite(e.ts) || !positive(e.dur)) { invalidDeviceEvents++; continue; }
            all.push({name:e.name,key:shapeKey(e),category:e.cat,start:e.ts,duration:e.dur,traceId:traceIndex+':'+eventIndex,pid:e.pid??null,tid:e.tid??null,counterBytes:options.trustedQueryCounters===true&&finite(e.mlbottleneckQueryBytes)&&e.mlbottleneckQueryBytes>=0?e.mlbottleneckQueryBytes:null});
        }
    }
    if (all.length===0) throw new Error('No positive-duration GPU device events found (unitrace gpu_op / Chrome kernel categories).');
    const first = all.reduce((n,e)=>Math.min(n,e.start),Infinity);
    // Chrome traces carry epoch-sized timestamps and fractional microsecond
    // durations separately. Adding duration to epoch before rebasing loses
    // precision (0.25 µs ULP at current dates) and can erase short kernels.
    for(const e of all){e.start-=first;e.end=e.start+e.duration;if(!finite(e.end)||e.end<=e.start)throw new Error('Device timestamp range is too large to represent launch durations.');}
    const last = all.reduce((n,e)=>Math.max(n,e.end),0);
    // Relative to first device event, not wall-clock epoch. Only include complete
    // events inside a chosen phase, and fail if the window cuts a device operation.
    const window=options.window;
    if (window && (!finite(window.startUs) || !finite(window.endUs) || window.startUs<0 || window.endUs<=window.startUs)) throw new Error('Invalid window: use relative startUs/endUs.');
    const start=window ? window.startUs : 0, end=window ? window.endUs : last;
    if (start<0 || end>last || !(end>start)) throw new Error('Window outside captured device span.');
    const events=all.filter(e=>e.start<end && e.end>start);
    if (!events.length) throw new Error('Selected window contains no device events.');
    if (events.some(e=>e.start<start || e.end>end)) throw new Error('Window bisects a GPU event. Select complete launches for shape statistics.');
    let launches;
    if(options.includeLaunches===true){
        // Number each shape across the original capture. Moving the window
        // changes relative times but must never change a launch's identity.
        const ordinals=new Map(), counts=new Map();
        for(const e of all){
            counts.set(e.key,(counts.get(e.key)||0)+1);
            if(e.start<start)ordinals.set(e.key,(ordinals.get(e.key)||0)+1);
        }
        launches=events.slice().sort((a,b)=>a.start-b.start||cmp(a.traceId,b.traceId)).map(e=>{
            const ordinal=ordinals.get(e.key)||0;
            ordinals.set(e.key,ordinal+1);
            return {traceId:e.traceId,traceKey:e.key,traceOrdinal:ordinal,traceKeyCalls:counts.get(e.key),
                name:e.name,pid:e.pid,tid:e.tid,startUs:e.start-start,measuredUs:e.duration};
        });
    }
    const groups=new Map();
    for(const e of events) {
        // Rebase epoch-sized times before taking sums.
        e.start-=start; e.end-=start;
        let g=groups.get(e.key);
        if (!g) { g={key:e.key,name:e.name,category:e.category,durations:[],counterBytes:[],totalDeviceUs:0,exclusiveUs:0};groups.set(e.key,g); }
        const duration=e.duration; g.durations.push(duration); g.totalDeviceUs+=duration; if(e.counterBytes!==null)g.counterBytes.push(e.counterBytes);
    }
    const spanUs=end-start;
    const {busyUs,idleUs}=intervals(events,0,spanUs,groups);
    const bounds=new Map();
    if (options.bounds !== undefined) {
        if (!Array.isArray(options.bounds)) throw new Error('bounds must be an array of exact operation-key entries.');
        for (const entry of options.bounds) {
            if (!entry || typeof entry.key!=='string' || bounds.has(entry.key)) throw new Error('Each bound needs a unique exact operation key.');
            if (!groups.has(entry.key)) throw new Error('Bound key does not match an operation in the selected window.');
            bounds.set(entry.key,entry);
        }
    }
    const operations=[...groups.values()].map(g=>{
        const sorted=g.durations.sort((a,b)=>a-b), count=sorted.length;
        const stats={minUs:sorted[0],p50Us:quantile(sorted,.5),p95Us:quantile(sorted,.95),meanUs:g.totalDeviceUs/count};
        const completeCounters=g.counterBytes.length===count;
        const byteMinimum=completeCounters?g.counterBytes.reduce((n,x)=>Math.min(n,x),Infinity):null;
        const byteMaximum=completeCounters?g.counterBytes.reduce((n,x)=>Math.max(n,x),-Infinity):null;
        // Query capture is a separate evidence arm. The CLI transfers verified
        // uniform-traffic bounds to the timing-only arm after shape/count checks.
        const bound=boundFor(bounds.get(g.key),{...g,...stats});
        // Exclusive device time is a screening proxy: no double-credit across
        // overlapped ranks/ops. For unknown floors, only show a labeled 2x scenario.
        // A fixed proportional reduction is not a proven end-to-end speedup.
        const recoverableFraction=bound.floorUs===null ? null : Math.max(0,1-bound.floorUs/stats.meanUs);
        return {key:g.key,name:g.name,category:g.category,calls:count,...stats,totalDeviceUs:g.totalDeviceUs,
            exclusiveUs:g.exclusiveUs,exclusiveShare:g.exclusiveUs/spanUs,queryMatchedCalls:g.counterBytes.length,queryBytesPerCallMin:byteMinimum,queryBytesPerCallMax:byteMaximum,...bound,
            knownFloorScenarioSavedUs:recoverableFraction===null?null:g.exclusiveUs*recoverableFraction,
            hypothetical2xSavedUs:g.exclusiveUs/2};
    });
    operations.sort((a,b)=>b.hypothetical2xSavedUs-a.hypothetical2xSavedUs||cmp(a.key,b.key));
    const sum=(rows,key)=>rows.reduce((a,x)=>a+(x[key]??0),0);
    const known=operations.filter(x=>x.floorUs!==null);
    const warnings=['Exclusive GPU time avoids double-counting simultaneous work; it is a screening proxy, not a proven critical path. Unattributed host/idle time is not claimed as a gain.', 'Without a per-shape measured bound, 2x savings are hypothetical and not a physical estimate.'];
    if (invalidDeviceEvents) warnings.push(`${invalidDeviceEvents} invalid or zero-duration GPU events were excluded; inspect capture completeness before trusting coverage.`);
    if (operations.some(x=>x.boundStatus==='inconsistent')) warnings.push('At least one supplied bound exceeds a measured launch; it was rejected.');
    if (options.trustedQueryCounters===true) warnings.push('Query counters require exact launch association and complete uniform bytes for same-traffic bandwidth scenarios; other calls have unknown counter floors. A same-traffic scenario is not an irreducible physical bound.');
    if (traces.length>1) warnings.push('All supplied traces must share an invocation and clock; cross-host or differently anchored traces are unsupported.');
    return {schema:KERNEL_PROFILE_SCHEMA,traceCount:traces.length,eventCount:events.length,ignoredCompleteEvents,invalidDeviceEvents,
        window:{startUs:start,endUs:end},deviceSpanUs:spanUs,deviceBusyUs:busyUs,deviceIdleUs:idleUs,
        summedDeviceUs:sum(operations,'totalDeviceUs'),exclusiveDeviceUs:sum(operations,'exclusiveUs'),
        overlappingGroupsUs:Math.max(0,busyUs-sum(operations,'exclusiveUs')),
        boundCoverage:busyUs?sum(known,'exclusiveUs')/busyUs:null,
        knownFloorScenarioSavedUs:known.length?sum(known,'knownFloorScenarioSavedUs'):null,operations,warnings,...(launches?{launches}:{})};
}

/** Combine a measured trace with the existing analytical SDK. Never mutate global calibration. */
export function buildKernelProfile({traces,manifest,engine,provenance={},trustedQueryCounters=false}) {
    if (!manifest || !manifest.request || !manifest.request.model || !manifest.request.hardware) throw new Error('Manifest request must identify a model and hardware (SDK PredictRequest).');
    if (!['prefill','decode','mixed'].includes(manifest.phase)) throw new Error('Manifest phase must be prefill, decode or mixed.');
    const profile=analyzeKernelTraces(traces,{aligned:manifest.aligned,window:manifest.window,bounds:manifest.bounds,trustedQueryCounters,includeLaunches:manifest.includeLaunches===true||manifest.dependencyGraph!==undefined});
    const expected=engine.predict(manifest.request);
    const batch=expected.config.batchSize;
    const modelForecast={config:expected.config,strategy:expected.strategy.key,fits:expected.fits,confidence:expected.ceiling?.confidence??null,
        // Decode ladder is per user. Prefill and aggregate decode share total-token semantics.
        expectedPerUserDecodeTokS:expected.ceiling?.expectedTokensPerSecond??null,
        expectedAggregateDecodeTokS:aggregate(expected.ceiling?.expectedTokensPerSecond,batch),
        tuningAggregateDecodeTokS:aggregate(expected.ceiling?.optimizedTokensPerSecond,batch),
        physicalAggregateDecodeTokS:aggregate(expected.ceiling?.physicalTokensPerSecond,batch),
        modeledPrefillTokS:expected.prefill.tokensPerSecond};
    let measured=null;
    if (manifest.measurement!==undefined) {
        const m=manifest.measurement;
        if (!m || !positive(m.wallMs) || !Number.isSafeInteger(m.tokens) || m.tokens<1 || m.phase!==manifest.phase || manifest.phase==='mixed' || m.unprofiled!==true || m.sameWindow!==true) throw new Error('Measurement requires same-phase unprofiled wallMs, positive total tokens, and sameWindow=true; mixed capture has no comparable token rate.');
        const wallUs=m.wallMs*1000;
        // Trace and uninstrumented times differ. Use the trace's DISTRIBUTION as a
        // fraction of its span; don't subtract profiled microseconds from wall time.
        const rate=m.tokens*1e6/wallUs;
        const traceToWallRatio=profile.deviceSpanUs/wallUs;
        const canProject=traceToWallRatio>=0.8 && traceToWallRatio<=1.2 && !profile.invalidDeviceEvents;
        // When spans disagree, the capture may cover loading or only part of execution.
        // Refuse scenario throughput instead of silently normalizing arbitrary phases.
        const gain=saved=>canProject ? rate/(1-Math.min(.999999,saved/Math.max(wallUs,profile.deviceSpanUs))) : null;
        const scenario=profile.boundCoverage>0?gain(profile.knownFloorScenarioSavedUs):null;
        measured={aggregateTokS:rate,tokens:m.tokens,wallMs:m.wallMs,traceToWallRatio,scenarioUsable:canProject,
            profileInformationalKnownFloorScenarioTokS:scenario,
            expectedRatio: manifest.phase==='decode' && positive(modelForecast.expectedAggregateDecodeTokS) ? rate/modelForecast.expectedAggregateDecodeTokS : manifest.phase==='prefill' && positive(modelForecast.modeledPrefillTokS) ? rate/modelForecast.modeledPrefillTokS : null};
        for (const row of profile.operations) {
            row.hypothetical2xScenarioTokS=gain(row.hypothetical2xSavedUs);
            row.knownFloorScenarioTokS=row.knownFloorScenarioSavedUs===null?null:gain(row.knownFloorScenarioSavedUs);
        }
        if (!canProject) profile.warnings.push('Profiled device span differs materially from the matched unprofiled wall time, or the trace has invalid events. No scenario token rates were projected.');
        if (manifest.phase==='decode' && positive(modelForecast.physicalAggregateDecodeTokS) && (rate>modelForecast.physicalAggregateDecodeTokS || scenario>modelForecast.physicalAggregateDecodeTokS)) profile.warnings.push('Measured or scenario rate exceeds the analytical physical ceiling. Reconcile workload/model assumptions before calibration.');
    }
    let dependencyGraph=null;
    if(manifest.dependencyGraph!==undefined){
        const graph=manifest.dependencyGraph;
        // Validate structure independently, then bind real per-launch durations.
        const {boundGraph,coverage}=bindGraphTraceMeasurements(graph,profile.launches);
        const solved=solveKernelGraph(boundGraph);
        const tokens=graph.tokens;
        if(tokens!==undefined&&(!Number.isSafeInteger(tokens)||tokens<1))throw new Error('Dependency graph tokens must be a positive aggregate integer.');
        if(tokens!==undefined&&measured&&tokens!==measured.tokens)throw new Error('Dependency graph and measured phase token counts disagree.');
        const haveTraceIdentity=Array.isArray(provenance.traceSha256)&&provenance.traceSha256.length>0;
        const identityMatched=haveTraceIdentity&&Array.isArray(graph.traceSha256)&&graph.traceSha256.length===provenance.traceSha256.length&&graph.traceSha256.every((sha,i)=>sha===provenance.traceSha256[i]);
        const canProject=coverage.exactCallCoverage&&identityMatched&&!profile.invalidDeviceEvents&&manifest.phase!=='mixed'&&tokens!==undefined;
        dependencyGraph={...solved,traceCoverage:{...coverage,identityMatched},measuredGraph:coverage.exactCallCoverage&&identityMatched?solved.measuredGraph:null,
            conditionalSpeedCeilingTokS:canProject?tokens*1e6/solved.idealizedLowerTimeUs:null,
            exclusiveModeledScheduleTokS:canProject?tokens*1e6/solved.exclusiveModeledScheduleUs:null};
        if(!canProject)dependencyGraph.warnings.push('A model-level rate requires complete declared graph/trace call coverage, matching source SHA256 identities, a phase-isolated capture and matching aggregate token count.');
        if(canProject&&measured&&solved.idealizedLowerTimeUs>measured.wallMs*1000)dependencyGraph.warnings.push('Declared graph floor exceeds the measured unprofiled phase time; resolve graph/work/capacity disagreement before interpreting its ceiling.');
        if(canProject&&manifest.phase==='decode'&&positive(modelForecast.physicalAggregateDecodeTokS)&&dependencyGraph.conditionalSpeedCeilingTokS>modelForecast.physicalAggregateDecodeTokS)dependencyGraph.warnings.push('Graph ceiling and architecture planner ceiling disagree; reconcile fixed work, speculation and resource assumptions.');
    }
    // The launch order and names do not identify model operations. Join explicit
    // bindings only after verifying that they describe these exact trace files.
    let run=null;
    if(manifest.expected){
        const {id,runId,buildId,deviceId,timing,expected,operations,bindings=[]}=manifest;
        if(!id||!runId||!deviceId||!buildId||!expected.targetHash||!profile.launches||
            !['trace','counters'].includes(timing)||!Array.isArray(operations)||!operations.length)
            throw new Error('Incomplete profiling arm identity or unsupported timing.');
        const known=new Set(operations),launches=new Map(profile.launches.map(l=>[l.traceId,l]));
        if(known.size!==operations.length||!Array.isArray(bindings))throw new Error('Invalid operation list.');
        if(bindings.length&&(!provenance.traceSha256?.length||
            JSON.stringify(manifest.traceSha256)!==JSON.stringify(provenance.traceSha256)))
            throw new Error('Launch binding trace identity mismatch.');
        for(const {traceId,traceKey,operation} of bindings){
            const launch=launches.get(traceId);
            if(!launch||launch.traceKey!==traceKey||launch.operation||!known.has(operation))
                throw new Error('Missing, mismatched or duplicate launch binding.');
            launch.operation=operation;
        }
        run={id,runId,deviceId,buildId,timing,expected,operations,unmappedLaunches:launches.size-bindings.length};
    }
    if(manifest.includeLaunches!==true)delete profile.launches;
    return {...profile,phase:manifest.phase,request:manifest.request,buildId:manifest.buildId??null,
        modelForecast,measured,dependencyGraph,provenance,...(run?{run}:{})};
}
