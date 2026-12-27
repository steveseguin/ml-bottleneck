import type { Engine } from '../mlbottleneck-engine.js';
export type Model = 'llama3_8b'|'qwen4_35b_a3b'|'inkling2_mini'|'muse_glimmer_30b'|'deepseek_v4.1_flash'|'dflash2'|'muse_assistant'|'inkling_draft';
export const checkpoints: Record<Model,[string,string]>;
type RecordData = Record<string,unknown>;
export type Reader = (name:string,start:number,length:number|null)=>Promise<{bytes:Uint8Array,total:number}>|{bytes:Uint8Array,total:number};
export interface Metadata extends RecordData {
    schema:'mlbottleneck.checkpoint.v1';
    model:string; hash:string; payloadBytes:number; metadataBytes:number;
    tensors:{name:string; shape:number[]; dtype:string; offset:number; bytes:number; shard:string}[];
}
export interface Workload {
    promptTokens?:number; outputTokens?:number; batch?:number; chunk?:number; cacheTokens?:number;
    devices?:number; strategy?:'single'|'tensor'|'expert'|'pipeline'|'data';
    runtime?:'arcane'|'ideal'; quality?:'reference'|'balanced'; sampling?:'greedy';
    slotLimit?:number|null; context?:number; kv?:'FP16'|'BF16'; activeExperts?:number;
    draftTokens?:number; draftFormat?:'BF16'|'Q4_0'|'Q8_0'|'Q4_K_M'; accepted?:number[]; proposed?:number[];
    draftHead?:'shortlist'|'full'; draftPrefillSkip?:boolean;
    tokenIds?:number[]; routing?:'same'|'half'|'disjoint'; placement?:'gpu'|'host';
    routes?:Record<number,number[][]>; selections?:Record<number,Record<number,number[]>>;
    lookups?:Record<number,Record<number,number[]>>; lookup?:'INT8'|'BF16';
    weights?:'native'|'FP16'|'XeBit4'|'Q4_0'|'Q8_0'; expertOffload?:number; hostKV?:boolean; staged?:boolean;
    tableWarm?:boolean; pageBytes?:number;
    baseline?:string; wideEnabled?:boolean; inOrder?:boolean; verifyScope?:boolean;
}
export interface ProfileInput { target:Metadata; draft?:Metadata; bf16?:Metadata; workload?:Workload; device?:RecordData; }
export function resolveLookup(target:Metadata,bf16?:Metadata,override?:'INT8'|'BF16'):Promise<RecordData>;
export function wideVerifyEligible(workload:Workload & {wide:boolean},rows:number):boolean;
export interface Interval { tokens:number; lowerUs:number; upperUs:number; width:number; scheduledTokS:number; ceilingTokS:number; }
export interface Report extends RecordData {
    id:string; status:'infeasible'|'conditional'|'partial'; input:ProfileInput; warnings:string[];
    prefill?:Interval; decode?:Interval|null; total?:Interval; ttftMs?:number; endToEndMs?:number;
}
export function readCheckpoint(model:Model,options?:{read?:Reader;source?:[string,string];single?:boolean}):Promise<Metadata>;
export function verifyMetadata(data:Metadata):Promise<Metadata>;
export function readGGUF(model:string,shards:string[],read:Reader):Promise<Metadata>;
export function hardware(engine:Engine,template?:string,overrides?:RecordData):RecordData;
export const b70LabEvidence:RecordData;
export function b70LabProfile(engine:Engine):RecordData;
export function sensitivityOffline(engine:Engine,input:ProfileInput,probes?:{field:string;value:number}[]):Promise<RecordData>;
export function profileOffline(engine:Engine,input:ProfileInput,options?:{onStep?:(step:RecordData)=>void}):Promise<Report>;
export function profileFromCatalog(engine:Engine,index:RecordData,id:string,read:(path:string)=>unknown,options?:{onStep?:(step:RecordData)=>void}):Promise<Report>;
export function schedule(graph:RecordData):RecordData;
export function verifySchedule(graph:RecordData,timeline:RecordData[],allocations?:RecordData,device?:RecordData):number;
export function labReplay(record:RecordData):RecordData|RecordData[];
export function prepareRuns(report:Report,build:string,deviceId:string):RecordData;
export function trafficBreakdown(sample:{weights:number;reads?:number;writes?:number;timeUs:number;dramBytes?:number;packedBytes?:number}):RecordData;
export function compareBatches(engine:Engine,input:ProfileInput,requests:(Workload & {arrivalUs?:number})[]):Promise<RecordData>;
export function sweepOffline(engine:Engine,input:ProfileInput,variants:{name:string;workload?:Workload;device?:RecordData}[]):Promise<RecordData[]>;
export function optimizeOffline(engine:Engine,input:ProfileInput,choices:Pick<Workload,'placement'|'expertOffload'|'hostKV'|'staged'|'strategy'|'chunk'>[]):Promise<RecordData>;
export function compareRun(report:Report,receipt:RecordData):RecordData;
export function rankExperiments(report:Report,receipts:RecordData[]):RecordData[];
export function servingMetrics(record:RecordData):RecordData;
export function replayDecode(record:RecordData):RecordData;
