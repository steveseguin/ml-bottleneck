import {createEngine} from './dist/mlbottleneck-engine.mjs';
import {profileOffline,profileFromCatalog,readCheckpoint,b70LabProfile,sensitivityOffline} from './sdk/profiler.mjs';

async function catalogFile(path){
    const response=await fetch('./data/ideal-profiles/'+path);
    if(!response.ok)throw Error('Could not load the reference profile.');
    return response.json();
}

self.onmessage=async({data})=>{
    try{
        const engine=createEngine();
        if(data.catalogId){
            const index=await catalogFile('index.json');
            self.postMessage({report:await profileFromCatalog(engine,index,data.catalogId,catalogFile)});
            return;
        }
        if(data.sensitivity){
            self.postMessage({sensitivity:await sensitivityOffline(engine,data.sensitivity)});
            return;
        }
        let input;
        if(data.file){
            if(data.file.size>128*1024*1024||!data.file.name.endsWith('.json'))throw new Error('Choose a metadata JSON or report up to 128 MiB.');
            const saved=JSON.parse(await data.file.text());
            input=saved.input??(saved.target?saved:{target:saved});
        }else{
            const target=await readCheckpoint(data.model);
            const draft=data.spec?await readCheckpoint('dflash2'):null;
            input={target,draft,workload:data.workload,device:data.lab?b70LabProfile(engine):data.device};
        }
        const report=await profileOffline(engine,input);
        self.postMessage({report});
    }catch(e){self.postMessage({error:e.message});}
};
