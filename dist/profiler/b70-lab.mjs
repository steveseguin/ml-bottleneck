// Optional B70 sensitivity scenario. No model throughput observations are used as inputs.
import {hardware} from './schedule.mjs';

const legacy='archive/own-xpu-runtime-legacy/';
const round19=legacy+'data/dsv41-bringup-20261109/round19-';
const packet=legacy+'stage2/packet';
const streamDir='experiments/deepseek-v4-flash-reap-xpu-b70/';
const stream={
    source:streamDir+'data/b70-bandwidth-recovery-investigation-20260720.json',
    method:streamDir+'scripts/b70-stream-bandwidth.cpp',
    access:'4 GiB incompressible streaming read, WG 128, 4 waves/CU',
    bytes:4294967296,seconds:65,clockMHz:2800,powerLimitWatts:230,driver:null,
    meanWatts:[174.89,183.38,177.67,182.48],
    eventMedianGBps:[582.829,576.473,577.806,579.072],
    wallGBps:[577.377,573.017,574.215,575.638],
    singleCard5sGBps:584.863,
    scope:'Effective read rates. Mixed traffic and counter-measured DRAM rates remain unknown.'
};
const launch={
    sources:[1,2,3].map(i=>round19+'rp-r'+i+'-out.txt'),
    method:legacy+'engine/tools/bench/bench_route_pick.cpp',
    probe:'V7 empty kernel, one workgroup, in-order SYCL queue',eventsPerRun:200,
    p10Us:[0.42,0.52,0.42],medianUs:[0.52,0.52,0.52],p90Us:[1.98,1.35,1.04],
    scope:'Device command start to end. CPU submission, queue delay and host synchronization are excluded.'
};
const cache={
    sources:[1,2].map(i=>round19+'rep2/logs/out-l'+i+'.txt'),
    method:round19+'rep2/dots/bench_lat.cpp',
    bytes:24*2**20,computeUnits:256,maxClockMHz:2800,freeGiBAtProbe:31.84,
    probe:'BW3@64',workingSetBytes:5898240,hotMedianUs:[2.4,2.4],coldMedianUs:[10.73,10.73],
    scope:'SYCL global memory cache capacity. The zero-filled probe illustrates reuse only.'
};
const host={
    sources:['a','b'].map(s=>packet+'55-feasibility/evidence-copy/h2d-r2'+s+'-summary.json'),
    method:packet+'55-feasibility/h2d/summarize.py',
    card:2,pci:'0000:43:00.0',copyQueue:0,samplesPerCell:30,clockResolutionNs:52,
    // Pinned contiguous H2D batches. Columns correspond to bytes and device-envelope
    // median microseconds for each of the two independent measurement runs.
    envelope:[
        [7884800,312.416,312.416],
        [9856000,389.74,389.48],
        [11827200,464.724,465.088],
        [13798400,539.162,540.956],
        [15769600,598.806,605.176],
        [17740800,642.798,633.594],
        [19712000,701.818,702.624],
        [9318400,368.524,368.524],
        [11648000,459.862,459.654],
        [13977600,543.582,548.496],
        [16307200,620.568,630.604],
        [18636800,683.566,699.504],
        [20966400,740.48,741.754],
        [23296000,819.104,819.26]
    ],
    small:{
        source:packet+'87t-transfer-micro/RESULT.json',method:packet+'87t-transfer-micro/microbench.cpp',
        probe:'hidden/import_us',card:2,bytes:5120,samples:200,medianUs:7.819995516911149,p90Us:8.436007192358375,
        busyMedianUs:9.828989277593791,busyP90Us:10.860007023438811
    },
    scope:'Small transfers include host handoff and completion wait. Bulk timing uses the copy queue. Interpolating these different paths is an assumption.'
};
const matrix={
    source:'experiments/ltx25-b70/notes/gemm-ceiling-and-block-decomposition.md',
    method:'experiments/ltx25-b70/scripts/gemm-peak-probe.py',
    card:3,dtype:'BF16',warmup:8,iterations:30,mixedCopyGBps:527.8,
    shapes:[
        {m:256,k:4096,n:4096,meanUs:71,tflops:121.1},
        {m:256,k:4096,n:16384,meanUs:266,tflops:129},
        {m:256,k:16384,n:4096,meanUs:387,tflops:88.9},
        {m:26,k:4096,n:4096,meanUs:54,tflops:16.1}
    ],
    denseSquareRangeTFLOPS:[145,156],squareSizes:[4096,8192],
    xebit4:{source:'arcane/include/kernels/quant/xe2_xebit4.hpp',card:4,
        kernel:'EsimdXeBit4XmxKernel<4,4,2,128,true>',groups:['gdn_qkv_gate','gdn_out','qsa_qkv'],
        approximateTFLOPS:76,registers:128,spillBytes:0,localBytes:0,rows:null},
    scope:'Reference only. Rounded PyTorch GEMM wall timings and Arcane kernel estimates have different arithmetic and stage boundaries.'
};
const experts={
    source:'results/code-swarm-wave26y.md',card:4,driver:'NEO 26.44',compiler:'IGC 2.43.9',
    layer:{scope:'Complete XeBit4 MoE layer, Zipf 0.8 cold ABBA',rows:[512,1024,1839,2048],
        beforeUs:[925,1074,1303,1382],afterUs:[884,1026,1249,1323]},
    gateUp:{scope:'Profiled gate/up only',tokens:3676,steps:2,beforeMsPerStep:23.490,afterMsPerStep:21.674,
        effectiveGBps:528.3,dramGBps:null}
};

function median(values){
    const sorted=[...values].sort((a,b)=>a-b),mid=Math.floor(sorted.length/2);
    return sorted.length%2?sorted[mid]:(sorted[mid-1]+sorted[mid])/2;
}
const rates=host.envelope.flatMap(([bytes,a,b])=>[bytes/a/1000,bytes/b/1000]);
const hostGBps=median(rates);
const applied={
    bandwidth:stream.eventMedianGBps.reduce((sum,x)=>sum+x,0)/stream.eventMedianGBps.length,
    launchUs:median(launch.medianUs),cache:cache.bytes,
    hostGBps,hostLinkUs:host.small.medianUs-host.small.bytes/(1000*hostGBps)
};

export const b70LabEvidence={
    schema:'mlbottleneck.b70-lab.v1',repository:'steveseguin/b70-optimization-lab',
    revision:'11caa64e509d2c7e5ef02a199d4d535da36f434b',
    stream,cache,launch,host,matrix,experts,applied
};

export function b70LabProfile(engine){
    const card=hardware(engine,'Intel Arc Pro B70');
    const catalogPeaks={bandwidth:card.bandwidth,link:card.link,matrix:card.matrix,vector:card.vector};
    return hardware(engine,card.template,{
        ...card,lab:{...structuredClone(b70LabEvidence),catalogPeaks},
        bandwidth:applied.bandwidth,launchUs:applied.launchUs,cache:applied.cache,
        links:{host:applied.hostGBps},hostLinkUs:applied.hostLinkUs,
        provenance:{...card.provenance,evidence:'B70 lab scenario, '+b70LabEvidence.revision,
            bandwidth:'Mean of four read-event medians in GB/s applied to stage reads and writes',
            cache:'Device-reported capacity in bytes',launchUs:'Median empty-device event used per modeled launch',
            'links.host':'Median effective pinned bulk H2D rate in GB/s',
            hostLinkUs:'Idle 5120-byte host wait less bulk transfer time, in microseconds'},
        assumptions:[
            ...card.assumptions.filter(s=>!s.startsWith('Zero latency')),
            'Composite of separate lab probes. Clock and power conditions apply only to the associated measurement.',
            'Read-only stream bandwidth also applied to writes. Cache capacity does not guarantee hits.',
            'One empty device event per modeled launch. Host transfer delay includes the host wait and can overlap launch costs.',
            'Use the bulk H2D slope outside its measured size range. Peer and D2H latency remain at the catalog default.'
        ],
        unmeasured:['per-stage occupancy and spills','cache misses','sustained mixed traffic','CPU dispatch overhead',
            'host RAM bandwidth','D2H and peer latency','matched matrix and vector rates','usable VRAM on deployment host']
    });
}
