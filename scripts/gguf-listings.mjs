// File lengths from Hub listings. Never use them as a tensor mix or memory forecast.
export function listGGUF(siblings) {
    const groups=new Map(), singles=[];
    for (const {rfilename:name,size} of siblings) {
        if (!/\.gguf$/i.test(name) || /mmproj|adapter|lora|draft|dflash|mtp|vision|projector|imatrix|tokenizer|vocab|embedding|diffusion|controlnet|vae-|clip-/i.test(name) ||
            !Number.isSafeInteger(size) || size<=0) continue;
        const split=name.match(/^(.*)-(\d+)-of-(\d+)\.gguf$/i);
        if (!split) {
            singles.push([name,size,1]);
            continue;
        }
        const [,key,i,n]=split;
        if (!groups.has(key)) groups.set(key,[]);
        groups.get(key).push({i:Number(i),n:Number(n),name,size});
    }
    for (const files of groups.values()) {
        files.sort((a,b)=>a.i-b.i);
        if (files.every((f,i)=>f.i===i+1 && f.n===files.length)) {
            const sum=files.reduce((n,f)=>n+f.size,0);
            if (Number.isSafeInteger(sum)) singles.push([files[0].name,sum,files.length]);
        }
    }
    return singles.sort(([a],[b])=>a<b?-1:a>b?1:0);
}
