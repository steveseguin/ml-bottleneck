import {test,expect} from '@playwright/test';
import fs from 'node:fs/promises';
import http from 'node:http';
import {fileURLToPath} from 'node:url';
import {createEngine} from '../dist/mlbottleneck-engine.mjs';
import {buildKernelProfile} from '../kernel-profile.mjs';

test('kernel report loads locally, sorts, escapes operation names and rejects invalid reports',async({page})=>{
  const root=new URL('../',import.meta.url);
  const allowed=new Map([['/kernel-profiler.html','text/html'],['/kernel-profile.mjs','text/javascript'],['/kernel-critical-path.mjs','text/javascript']]);
  const server=http.createServer(async(req,res)=>{
    if(!allowed.has(req.url)){res.writeHead(404).end();return;}
    try{res.writeHead(200,{'Content-Type':allowed.get(req.url)}).end(await fs.readFile(fileURLToPath(new URL(req.url.slice(1),root))));}
    catch{res.end();}
  });
  await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
  try{
    await page.setViewportSize({width:375,height:812});
    const errors=[];page.on('pageerror',error=>errors.push(error.message));
    await page.goto('http://127.0.0.1:'+server.address().port+'/kernel-profiler.html');
    const engine=createEngine();
    const report=buildKernelProfile({traces:[[{ph:'X',name:'<img src=x onerror=alert(1)>',cat:'gpu_op',ts:0,dur:100,pid:1},{ph:'X',name:'Copy',cat:'gpu_op',ts:100,dur:10,pid:1}]],manifest:{request:{model:'qwen4_35b_a3b',hardware:'Intel Arc Pro B70',quantization:'XeBit4',runtime:'arcane'},phase:'decode'},engine});
    await page.locator('#report').setInputFiles({name:'kernel-profile.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(report))});
    await expect(page.locator('#results')).toBeVisible();
    await expect(page.locator('#rows tr')).toHaveCount(2);
    await expect(page.locator('#rows tr').first()).toContainText('<img src=x');
    await expect(page.locator('#rows img')).toHaveCount(0);
    await page.locator('#sort').selectOption('totalDeviceUs');
    await expect(page.locator('#rows tr')).toHaveCount(2);
    expect(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth)).toBeTruthy();
    await page.locator('#report').setInputFiles({name:'bad.json',mimeType:'application/json',buffer:Buffer.from('{}')});
    await expect(page.locator('#status')).toContainText('Not an MLBottleneck kernel profile report');
    await expect(page.locator('#results')).toBeHidden();
    expect(errors).toEqual([]);
  }finally{await new Promise(resolve=>server.close(resolve));}
});
