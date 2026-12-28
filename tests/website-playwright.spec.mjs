import { test, expect } from '@playwright/test';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const appUrl = `file:///${path.join(repoRoot, 'index.html').replace(/\\/g, '/')}`;

test('checkpoint explorer separates inventories from forecasts and transfers the selected format', async ({page})=>{
  await page.route('https://planner.test/**', async route=>{
    const pathname=new URL(route.request().url()).pathname;
    if (pathname.includes('..')) return route.abort();
    const filename=path.join(repoRoot, pathname==='/'?'index.html':pathname);
    return route.fulfill({path:filename,...(pathname.endsWith('.mjs')?{contentType:'text/javascript'}:{})});
  });
  await page.addInitScript(()=>{ window.Chart=class {destroy(){} update(){}}; });
  const errors=[];
  page.on('pageerror',error=>errors.push(error.message));
  await page.goto('https://planner.test/checkpoints.html');
  await expect(page.locator('#runs tbody tr')).toHaveCount(7);
  await expect(page.locator('#xeRuns tbody tr')).toHaveCount(4);
  const xe='Intel Core Ultra 7 265K (Xe-LPG)';
  await page.selectOption('#compareDevice',xe);
  const measurement={schema:'arcane.desktop.measurement.v1',model:'Qwen/Qwen4-35B-A3B',quantization:'UD-Q4_K_XL',
    firstFileBytes:24719106144,gpu:'xe_lpg',baseline:true,images:false,context:32768,promptTokens:50,reusedTokens:0,
    promptMs:1590.38,outputTokens:64,decodeTokS:9.534,firstVisibleMs:1603.19,elapsedMs:8221};
  const upload=obj=>page.setInputFiles('#measurement',{name:'local.json',mimeType:'application/json',
    buffer:Buffer.from(JSON.stringify(obj))});
  await upload(measurement);
  await expect(page.locator('#comparison')).toContainText('Desktop decode 9.53');
  await expect(page.locator('#comparison')).toContainText('llama.cpp projected decode');
  await upload({...measurement,privateText:'should never be displayed'});
  await expect(page.locator('#comparison')).toContainText('Could not read');
  await expect(page.locator('#comparison')).not.toContainText('should never');
  await page.click('#clearMeasurement');
  await expect(page.locator('#comparison')).toBeEmpty();
  await page.selectOption('#device',xe);
  const rows=page.locator('#models tbody tr');
  await expect(rows).toHaveCount(20);
  await page.click('#next');
  await expect(page.locator('#count')).toContainText('21–');
  await page.selectOption('#filter','files');
  await expect(page.locator('#device')).toBeDisabled();
  await expect(page.locator('#models thead')).toContainText('Disk');
  await page.fill('#q','Qwen4-35B-A3B-UD-Q4_K_XL');
  await expect(page.locator('#models')).toContainText('2 shards combined');
  await page.selectOption('#filter','trend');
  await page.fill('#q','LoRA');
  await expect(page.locator('#models')).toContainText('Inventory only');
  await page.setViewportSize({width:375,height:812});
  await page.selectOption('#filter','gguf');
  await page.fill('#q','Glimmer');
  await page.selectOption('#device','RTX 5090');
  await page.selectOption('#context','65536');
  expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBeTruthy();
  await page.locator('#models').getByText('UD-Q5_K_XL',{exact:true}).click();
  await expect(page.locator('#modelPreset')).toHaveValue('meta-models/Muse-Glimmer-1.5-30B');
  await expect(page.locator('#quantFormat')).toHaveValue('UD-Q5_K_XL');
  await expect(page.locator('#quantizationType')).toHaveValue('q5');
  await expect(page.locator('#promptTokens')).toHaveValue('65408');
  await expect(page.locator('#quantFormatHelp')).toContainText('GGUF header');
  await expect(page.locator('#devices')).toContainText('RTX 5090');
  await page.goto('https://planner.test/checkpoints.html');
  await page.selectOption('#device',xe);
  await page.fill('#q','Qwen4-35B-A3B');
  await page.locator('#models').getByText('UD-Q4_K_XL',{exact:true}).first().click();
  await expect(page.locator('#devices')).toContainText('265K');
  await expect(page.locator('#quantFormat')).toHaveValue('UD-Q4_K_XL');
  await expect(page.locator('#promptTokens')).toHaveValue('32640');
  expect(errors).toEqual([]);
});

async function loadApp(page) {
  await page.addInitScript(() => {
    window.Chart = class {
      constructor() {}
      destroy() {}
      update() {}
    };
  });
  // The landing is its own Home workspace now; workbench tests start in Plan.
  await page.goto(`${appUrl}#plan`);
  await page.waitForSelector('#systemAnalysis .result-hero', { state: 'attached' });
}

for (const saved of ['{}', 'null', '[null, {}, 42]', '{broken']) {
  test(`malformed saved library ${saved} does not prevent the planner from loading`, async ({ page }) => {
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.addInitScript(value => localStorage.setItem('deviceLibrary', value), saved);
    await loadApp(page);
    await expect(page.locator('#devices')).toContainText('RTX');
    expect(errors).toEqual([]);
  });
}

test('mobile journal keeps matching runs together, gates sharing and survives reload', async ({page}) => {
  await page.setViewportSize({width:375,height:812});
  await loadApp(page);
  for (const rate of [120,130,140]) {
    await page.click('[data-workspace="explain"]');
    await page.fill('#measuredTokS',String(rate));
    await page.click('#recordRun');
    await expect(page.locator('#workspace-runs')).toBeVisible();
  }
  await page.reload();
  await expect(page.locator('#runCards article')).toHaveCount(3);
  await expect(page.locator('#personalChart svg')).toBeVisible();
  await expect(page.locator('#personalChart')).toContainText('median speed was 130 tok/s');
  const snapshot = await page.evaluate(()=>JSON.parse(localStorage.getItem('mlBottleneck:runs:1'))[0]);
  const importFile = data=>page.setInputFiles('#runFile',{name:'run.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(data))});
  await importFile(snapshot);
  await expect(page.locator('#runNotice')).toContainText('already in your journal');
  await importFile({...snapshot,id:'10000000-0000-4000-8000-000000000000',time:'2026-01-03T00:00:00Z'});
  await expect(page.locator('#runCards article')).toHaveCount(4);
  page.once('dialog', d=>d.accept());
  await page.locator('[data-id="10000000-0000-4000-8000-000000000000"] [data-remove]').click();
  await expect(page.locator('#runCards article')).toHaveCount(3);
  await page.locator('[data-share]').first().click();
  await expect(page.locator('#runNotice')).toContainText('Sign in');
  await expect(page.locator('#shareDialog')).toBeHidden();
  await page.click('.bench-head [data-workspace-link="explain"]');
  await page.click('.run-details summary');
  await page.fill('#runTask','Long document');
  await page.fill('#measuredTokS','100');
  await page.click('#recordRun');
  await expect(page.locator('#runSetup option')).toHaveCount(2);
  await expect(page.locator('#runCards article')).toHaveCount(1);
  await page.selectOption('#runSetup','1');
  await expect(page.locator('#runCards article')).toHaveCount(3);
  expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(375);
});

test('journal backup restores complete history atomically and updates the plan forecast', async ({page})=>{
  await loadApp(page);
  for (const value of [100,110,120]) {
    await page.click('[data-workspace="explain"]');
    await page.fill('#measuredTokS',String(value));
    await page.click('#recordRun');
  }
  const download = page.waitForEvent('download');
  await page.click('#backupRuns');
  const data=JSON.parse(await fs.readFile(await (await download).path(),'utf8'));
  expect(data.runs).toHaveLength(3);
  await page.evaluate(()=>localStorage.removeItem('mlBottleneck:runs:1'));
  await page.reload();
  await expect(page.locator('#runCards article')).toHaveCount(0);
  const restore=backup=>page.setInputFiles('#runFile',{name:'backup.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(backup))});
  await restore({...data,runs:[data.runs[0],null]});
  await expect(page.locator('#runNotice')).toContainText('valid journal');
  await expect(page.locator('#runCards article')).toHaveCount(0);
  await restore(data);
  await expect(page.locator('#runCards article')).toHaveCount(3);
  await restore(data);
  await expect(page.locator('#runNotice')).toContainText('already');
  await page.click('[data-workspace="plan"]');
  await expect(page.locator('#systemAnalysis')).toContainText('General forecast · 110 tok/s');
});

test('measured output imports preserve fractional rates and B70 reference identity', async ({page})=>{
  await page.setViewportSize({width:390,height:844});
  await loadApp(page);
  await page.click('[data-workspace="explain"]');
  await page.fill('#resultJson',JSON.stringify({eval_count:100,eval_duration:3000000000,prompt_eval_count:64,prompt_eval_duration:80000000}));
  await expect(page.locator('#resultImportStatus')).toContainText('800 tok/s prefill');
  await page.click('#recordRun');
  await expect(page.locator('#runCards')).toContainText('33.33 tok/s');
  await page.click('[data-workspace="explain"]');
  await page.click('#chooseLab');
  const option=page.locator('#labImport option').filter({hasText:'arcane'}).first();
  await page.selectOption('#labImport',await option.getAttribute('value'));
  await expect(page.locator('#resultImportStatus')).toContainText('llama.cpp estimate');
  await page.click('#recordRun');
  await expect(page.locator('#runCards')).toContainText('B70 lab');
  await expect(page.locator('#personalChart')).toContainText('arcane');
  expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

test('dated US prices and budget ranking preserve affordable card counts on mobile', async ({page})=>{
  await page.setViewportSize({width:390,height:844});
  await page.route('**/data/gpu-prices.json',route=>route.fulfill({headers:{'Access-Control-Allow-Origin':'*'},json:{
    source:'retailer-pages',checkedAt:new Date().toISOString(),rows:[
      {template:'Intel Arc B580',currency:'USD',memoryGB:12,offers:[{store:'CDW',amount:300,title:'B580 12GB',url:'https://www.cdw.com/product/b580/123'}]},
      {template:'RX 7900 XT',currency:'USD',memoryGB:20,offers:[{store:'MemoryC',amount:850,title:'RX 7900 XT 20GB',url:'https://www.memoryc.com/123-rx7900xt.html'}]}
    ]}}));
  await loadApp(page);
  await page.click('#extraNav summary');
  await page.click('#extraNav [data-workspace-link="value"]');
  await page.selectOption('#priceSource','market');
  const first=page.locator('#valueRanking .price-row').first();
  const metric=page.locator('.value-legend span').first();
  await expect(page.locator('#valueSort')).toHaveValue('value');
  await expect(first).toContainText('Intel Arc B580');
  await page.selectOption('#valueSort','speed');
  await expect(metric).toHaveText('Theoretical tok/s');
  await expect(first).toContainText('RX 7900 XT');
  await page.selectOption('#valueSort','value');
  await page.selectOption('#valueCards','4');
  await page.fill('#gpuBudget','650');
  await page.click('#budgetForm [type=submit]');
  await expect(page.locator('.price-row')).toHaveCount(2);
  await expect(page.locator('#valueRanking')).not.toContainText('RX 7900');
  await expect(page.locator('#valueRanking')).toContainText('2 cards / $600');
  await expect(metric).toHaveText('Theoretical tok/s per $1,000');
  await page.selectOption('#budgetSpeed','expected');
  await expect(metric).toHaveText('Expected tok/s per $1,000');
  await expect(first.locator('.card-total')).toHaveText('$300');
  await page.selectOption('#valueSort','speed');
  await expect(metric).toHaveText('Expected tok/s');
  await expect(first.locator('.card-total')).toHaveText('2 cards / $600 total');
  await expect(page.locator('#valueStatus')).toContainText('expected speed');
  const shared=page.url();
  expect(new URL(shared).searchParams.get('budget')).toBe('650');
  expect(new URL(shared).searchParams.get('sort')).toBe('speed');
  await page.goto(appUrl+'?model=qwen3_8b&source=market&cards=auto#value');
  await expect(page.locator('#workspace-value')).toBeVisible();
  await expect(page.locator('#valueTask')).toHaveValue('qwen3_8b');
  await expect(page.locator('#valueSort')).toHaveValue('value');
  await expect(page.locator('#gpuBudget')).toHaveValue('');
  await page.goto(appUrl+'#value');
  await expect(page).toHaveURL(shared);
  await expect(metric).toHaveText('Expected tok/s');
  await expect(first.locator('.card-total')).toHaveText('2 cards / $600 total');
  expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await page.click('#clearBudget');
  await expect(metric).toHaveText('Expected tok/s');
  await expect(first).toContainText('RX 7900 XT');
  await page.goto(shared.replace('&sort=speed','').replace('&kv=none',''));
  await expect(page.locator('#valueSort')).toHaveValue('speed');
  await expect(first.locator('.card-total')).toHaveText('2 cards / $600 total');
});

test('GPU value links start a fresh standard plan with the chosen workload and card count', async ({page}) => {
  await loadApp(page);
  await page.goto(appUrl+'?model=llama3_8b&hardware=RTX+5090&spec=mtp:3#plan');
  await expect(page.locator('#optimizationMode')).toHaveValue('speculative');
  let reads=0;
  const offers=[
    {store:'Central Computers',amount:2125,title:'RTX 5090 TUF OC',url:'https://www.centralcomputer.com/rtx-5090-tuf.html'},
    {store:'CDW',amount:2100,title:'RTX 5090 Ventus',url:'https://www.cdw.com/product/rtx-5090-ventus/123'},
    {store:'Central Computers',amount:2450,title:'RTX 5090 Strix',url:'https://www.centralcomputer.com/rtx-5090-strix.html'},
    {store:'B&H',amount:2300,title:'RTX 5090 Gaming',url:'https://www.bhphotovideo.com/c/product/1234/test.html'},
    {store:'MemoryC',amount:2800,title:'RTX 5090 Trio',url:'https://www.memoryc.com/123-rtx-5090-trio.html'},
    {store:'Missing link',amount:100,title:'No link'},
    {store:'Unknown',amount:90,title:'Unverified',url:'https://example.org/'}
  ];
  await page.route('**/data/gpu-prices.json',route=>{
    reads++;
    const checkedAt=new Date(Date.now()-(reads>2?37:0)*3600000).toISOString();
    return route.fulfill({headers:{'Access-Control-Allow-Origin':'*'},json:{source:'retailer-pages',checkedAt,rows:[
      {template:'RTX 5090',currency:'USD',memoryGB:32,offers},
      {template:'RTX 4090',currency:'USD',memoryGB:24,offers:offers.slice(0,3)},
      {template:'RTX 5070',currency:'USD',memoryGB:16,offers},
      {template:'RTX 5080',currency:'CAD',memoryGB:16,offers:[
        {store:'CDW',amount:3000,title:'RTX 5080',url:'https://www.cdw.ca/product/rtx-5080/123'},
        {store:'Memory Express',amount:2800,title:'RTX 5080',url:'https://www.memoryexpress.com/Products/MX00132482',stock:'1'},
        {store:'shopRBC',amount:1500,title:'RTX 5080',url:'https://www.shoprbc.com/ca/shop/product_details.php?pid=60196077',stock:'0'}
      ]},
      {template:'Intel Arc Pro B60',currency:'CAD',memoryGB:24,offers:[
        {store:'Newegg',amount:1500,title:'Arc Pro B60 24GB',url:'https://www.newegg.ca/arc-pro-b60/p/N82E16814930148',limit:1},
        {store:'MemoryC',amount:1700,title:'Arc Pro B60 24GB',url:'https://www.memoryc.com/123-b60.html',checkedAt:new Date(Date.now()-3600000).toISOString()},
        {store:'CDW',amount:500,title:'Arc Pro B60 24GB',url:'https://www.cdw.ca/product/b60/456',checkedAt:new Date(Date.now()-37*3600000).toISOString()}
      ]},
      {template:'RTX 4080',currency:'USD',memoryGB:16,offers:offers.map(o=>({...o,validUntil:'2020-01-01'}))}
    ]}});
  });
  await page.click('[data-workspace="value"]');
  await expect(page.locator('#quoteForm')).toBeHidden();
  await expect(page.locator('#valueCards')).toHaveValue('auto');
  for (let i=0;i<2;i++) {
    await expect(page.locator('#priceSource')).toHaveValue('retail');
    await expect(page.locator('#valueRanking .price-row')).toHaveCount(1);
    await expect(page.locator('#valueRanking')).toContainText('$2,125');
    await expect(page.getByText('Buy at Central Computers')).toHaveAttribute('href','https://www.centralcomputer.com/rtx-5090-tuf.html');
    await page.getByText('4 stores').click();
    await expect(page.locator('.store-prices a')).toHaveCount(4);
    await expect(page.locator('.store-prices')).toContainText('$2,100.00');
    if (!i) await page.reload();
  }
  await page.selectOption('#priceSource','canada');
  await expect(page.locator('.price-row')).toHaveCount(2);
  await expect(page.locator('#valueRanking')).toContainText('RTX 5080');
  const arc=page.locator('.price-row').filter({hasText:'Intel Arc Pro B60'});
  await page.selectOption('#valueCurrency','CAD');
  const rtx=page.locator('.price-row').filter({hasText:'RTX 5080'});
  await expect(rtx).toContainText('Buy at Memory Express');
  await expect(rtx).not.toContainText('shopRBC');
  await expect(arc).toContainText('Buy at Newegg');
  await expect(arc).toContainText('2 stores');
  await expect(arc.locator('.card-total')).toContainText('1,500');
  await page.selectOption('#valueCards','2');
  await expect(rtx).toContainText('Buy at CDW');
  await expect(rtx.locator('.card-total')).toContainText('6,000');
  await expect(arc).toContainText('Buy at MemoryC');
  await expect(arc.locator('.card-total')).toContainText('3,400');
  await page.selectOption('#valueCards','auto');
  await page.selectOption('#valuePrompt','1000000');
  await expect(page.locator('#valueRanking .price-row')).toHaveCount(0);
  await page.getByRole('button',{name:'Use 128K'}).click();
  await expect(page.locator('#valuePrompt')).toHaveValue('128000');
  await expect(arc.locator('.card-total')).toContainText('3,400');
  await page.selectOption('#valueKV','q8_kv');
  await expect(arc.locator('.card-total')).toContainText('1,500');
  await page.selectOption('#valuePrompt','4096');
  await page.selectOption('#valueKV','none');
  await page.selectOption('#valueCurrency','USD');
  await page.selectOption('#priceSource','retail');
  await expect(page.locator('#valueRanking')).toContainText('RTX 5090');
  expect(reads).toEqual(2);
  await page.reload();
  await expect(page.locator('#valueStatus')).toContainText('No current store prices');
  await expect(page.locator('#valueRanking .price-row')).toHaveCount(0);
  await page.selectOption('#priceSource','custom');
  await page.selectOption('#quoteDevice','Intel Arc Pro B70');
  await page.fill('#quotePrice','899');
  await page.click('#quoteForm button');
  await page.selectOption('#valueTask','large');
  await expect(page.locator('#valueRanking')).toContainText('2 cards / $1,798');
  expect(page.url()).not.toContain('899');
  await page.selectOption('#valueCards','1');
  await expect(page.locator('#valueRanking')).toContainText('Does not fit');
  await page.selectOption('#valueCards','2');
  await expect(page.locator('#valueRanking')).toContainText('$1,798');
  const largeLink=page.url();
  await page.selectOption('#valuePrompt','1000000');
  await expect(page.locator('#valueRanking .price-row')).toHaveCount(0);
  await page.selectOption('#valueTask','qwen4_35b_a3b');
  await page.selectOption('#valueKV','q8_kv');
  await expect(page.locator('#valueRanking')).toContainText('$1,798');
  expect(new URL(page.url()).searchParams.get('kv')).toBe('q8_kv');
  await page.reload();
  await expect(page.locator('#valuePrompt')).toHaveValue('1000000');
  await expect(page.locator('#valueKV')).toHaveValue('q8_kv');
  await page.click('#valueRanking a');
  await expect(page.locator('#modelPreset')).toHaveValue('qwen4_35b_a3b');
  await expect(page.locator('#promptTokens')).toHaveValue('1000000');
  await expect(page.locator('#kvCacheCompression')).toHaveValue('q8_kv');
  await expect(page.locator('#parallelismStrategy')).toHaveValue('tensor');
  await expect(page.locator('#optimizationMode')).toHaveValue('none');
  await expect(page.locator('#outputTokens')).toHaveValue('128');
  expect(await page.evaluate(()=>window.__mlBottleneckTestHooks.getDevices().length)).toBe(2);
  await page.goto(largeLink);
  await page.click('#valueRanking a');
  await expect(page.locator('#modelPreset')).toHaveValue('llama3.3_70b');
  await expect(page.locator('#kvCacheCompression')).toHaveValue('none');
  await expect(page.locator('#promptTokens')).toHaveValue('4096');
  await expect(page.locator('#parallelismStrategy')).toHaveValue('tensor');
});

test('valid saved devices survive invalid library entries and remain selectable', async ({ page }) => {
  await loadApp(page);
  await page.evaluate(() => {
    const device = window.__mlBottleneckTestHooks.getDevices()[0];
    localStorage.setItem('deviceLibrary', JSON.stringify([null, {}, { ...device, id: 123, name: 'Saved test GPU', template: 'Custom' }]));
  });
  await page.reload();
  const option = page.locator('#devices option[value="lib_123"]');
  await expect(option).toHaveText('Saved test GPU');
  await option.evaluate(element => {
    const select = element.closest('select');
    select.value = 'lib_123';
    select.dispatchEvent(new Event('change', { bubbles: true }));
  });
  expect(await page.evaluate(() => window.__mlBottleneckTestHooks.getDevices()[0].name)).toBe('Saved test GPU');
});

async function selectAndChange(page, selector, value) {
  await page.locator(selector).evaluate((element, nextValue) => {
    element.value = nextValue;
    element.dispatchEvent(new Event('change', { bubbles: true }));
  }, value);
}

test('planner shows the recorded cache and output-matched speedup for a B70 reference', async ({ page }) => {
  await loadApp(page);
  await page.goto(`${appUrl}?model=lfm2.5_24b_a2b&hardware=Intel%20Arc%20Pro%20B70&format=Q8_0&runtime=llama_cpp&prompt=60&output=100&kv=none#plan`);
  const rung = page.locator('#systemAnalysis [data-tier="is-tuned"]');
  await expect(rung).toContainText('matching settings');
  await expect(rung).toContainText('3.29× vs 42.0 tok/s plain');
  await expect(rung).toContainText('12 prompts');
  await selectAndChange(page, '#kvCacheCompression', 'fp8_kv');
  await expect(rung).toContainText('related settings');
  await expect(rung).toContainText('f16 KV');
  const exported = await page.evaluate(() => window.__mlBottleneckTestHooks.buildPlanExport());
  expect(exported.workload.kvCacheCompression).toBe('fp8_kv');
});

test('verified legacy architectures and Blackwell specs reach the live planner', async ({ page }) => {
  await loadApp(page);
  for (const [preset, heads, kvHeads, headDim] of [
    ['phi3_14b', 40, 10, 128], ['phi3_mini_3.8b', 32, 32, 96], ['gemma_7b', 16, 16, 256],
    ['gemma2_2b', 8, 4, 256], ['gemma2_9b', 16, 8, 256], ['gemma2_27b', 32, 16, 128]
  ]) {
    await selectAndChange(page, '#modelPreset', preset);
    const config = await page.evaluate(() => window.__mlBottleneckTestHooks.buildEffectiveModelConfig());
    expect([config.numHeads, config.numKVHeads, config.headDim]).toEqual([heads, kvHeads, headDim]);
    await expect(page.locator('#executionMap')).toContainText(`${heads} Q / ${kvHeads} KV heads`);
  }
  await page.goto(`${appUrl}?model=phi3_mini_3.8b&hardware=RTX%205070&runtime=llama_cpp#plan`);
  await page.waitForSelector('#systemAnalysis .result-hero', { state: 'attached' });
  const device = await page.evaluate(() => window.__mlBottleneckTestHooks.getDevices()[0]);
  expect(device.computeTFlops.float16).toBe(61.7);
  await expect(page.locator('#devices')).toContainText('672 GB/s');
});

async function setInputAndChange(page, selector, value) {
  await page.locator(selector).evaluate((element, nextValue) => {
    element.value = String(nextValue);
    element.dispatchEvent(new Event('change', { bubbles: true }));
  }, value);
}

async function applyConfig(page, { scenario, model, quant, framework, strategy = 'auto', batchSize = 1, seqLength = 2048, promptTokens, outputTokens, kvCacheCompression = 'none' }) {
  const resolvedOutputTokens = outputTokens ?? 1;
  const resolvedPromptTokens = promptTokens ?? Math.max(1, seqLength - resolvedOutputTokens);
  await selectAndChange(page, '#scenarioPreset', scenario);
  await selectAndChange(page, '#modelPreset', model);
  await selectAndChange(page, '#quantizationType', quant);
  await selectAndChange(page, '#runtimeFramework', framework);
  await selectAndChange(page, '#parallelismStrategy', strategy);
  await selectAndChange(page, '#kvCacheCompression', kvCacheCompression);
  await setInputAndChange(page, '#batchSize', batchSize);
  await setInputAndChange(page, '#promptTokens', resolvedPromptTokens);
  await setInputAndChange(page, '#outputTokens', resolvedOutputTokens);
  await setInputAndChange(page, '#seqLength', seqLength);
  await page.waitForSelector('#systemAnalysis .result-hero', { state: 'attached' });
}

async function advancePlanTo(page, step) {
  for (let next = 2; next <= step; next += 1) {
    const button = page.locator(`[data-plan-next="${next}"]:visible`);
    if (await button.isVisible()) await button.click();
  }
}

async function displayedRate(page) {
  const text = await page.locator('#systemAnalysis .rate-value').first().innerText();
  const numeric = Number.parseFloat(text.replace(/,/g, ''));
  if (/m\s*tok\/s/i.test(text)) return numeric * 1_000_000;
  if (/k\s*tok\/s/i.test(text)) return numeric * 1_000;
  return numeric;
}

async function calculatedRate(page) {
  return page.evaluate(() => {
    const hooks = window.__mlBottleneckTestHooks;
    const modelConfig = hooks.buildEffectiveModelConfig();
    const strategy = modelConfig.parallelismStrategy === 'auto'
      ? hooks.findOptimalStrategy().strategy
      : modelConfig.parallelismStrategy;
    const metrics = hooks.calculateMetrics();
    const rate = hooks.calculateSystemRateFromDeviceRates(
      metrics.map(metric => metric.decodeTokensPerSecond),
      strategy,
      modelConfig.batchSize,
      hooks.getDevices()
    );
    const calibration = hooks.calculateCurrentCalibration(modelConfig, metrics, rate, strategy);
    return Number((calibration?.expectedTokS || rate).toFixed(1));
  });
}

test('home landing shows the popular-setup chart and clicks through to the planner', async ({ page }) => {
  await page.addInitScript(() => {
    window.Chart = class { constructor() {} destroy() {} update() {} };
  });
  await page.goto(appUrl);
  await expect(page.locator('#workspace-home')).toBeVisible();
  await expect(page.locator('#workspace-plan')).toBeHidden();
  await expect(page.locator('.home-hero h1')).toContainText('How fast will a model run');
  await expect(page.locator('.qs-row').first()).toBeVisible();

  await page.locator('.qs-row').first().click();
  await expect(page.locator('#workspace-plan')).toBeVisible();
  await expect(page.locator('#workspace-home')).toBeHidden();
  await page.waitForSelector('#systemAnalysis .result-hero');
});

test('new workspaces connect catalog, evidence, and result interpretation', async ({ page }) => {
  await loadApp(page);
  await expect(page.locator('.plan-step-button')).toHaveCount(4);
  await expect(page.locator('[data-plan-step="4"]')).toBeDisabled();
  await expect(page.locator('#modelInputCard')).toBeVisible();
  await expect(page.locator('.planner-stage')).toBeHidden();
  await expect(page.locator('#headerResult')).toBeHidden();

  const gemma4PresetOptions = await page.evaluate(() => [...document.querySelectorAll('#modelPreset optgroup[label="Gemma 4"] option')]
    .map(option => ({ label: option.textContent.trim(), value: option.value })));
  expect(gemma4PresetOptions).toEqual([
    { label: 'Gemma 4 31B', value: 'gemma4_31b' },
    { label: 'Gemma 4 26B A4B', value: 'gemma4_26b_a4b' },
    { label: 'Gemma 4 12B', value: 'gemma4_12b' },
    { label: 'Gemma 4 E4B (8B resident)', value: 'gemma4_e4b' },
    { label: 'Gemma 4 E2B (5.1B resident)', value: 'gemma4_e2b' }
  ]);
  const organizedPresetGroups = await page.evaluate(() => Object.fromEntries(
    [...document.querySelectorAll('#modelPreset optgroup')].map(group => [
      group.label,
      [...group.querySelectorAll('option')].map(option => option.value)
    ])
  ));
  expect(organizedPresetGroups['New & popular']).toEqual(expect.arrayContaining([
    'qwen3.8_27b', 'muse_glimmer_30b', 'deepseek_v4_pro', 'deepseek_v4_flash', 'kimi_k3'
  ]));
  expect(organizedPresetGroups.Qwen).toEqual(expect.arrayContaining(['qwen3.8_27b', 'qwen3.8_2.4t_a95b', 'qwen3.6_27b']));
  expect(organizedPresetGroups['Meta Muse']).toEqual(['muse_glimmer_30b', 'muse_glimmer_assistant_2.6b']);
  expect(organizedPresetGroups.DeepSeek).toEqual(expect.arrayContaining([
    'deepseek_v4_pro', 'deepseek_v4_flash', 'deepseek_v4_flash_reap_180b', 'deepseek_v3.2'
  ]));
  expect(organizedPresetGroups.MiniMax).toEqual(expect.arrayContaining(['minimax_m3', 'minimax_m2.7']));
  expect(organizedPresetGroups['NVIDIA Nemotron']).toEqual([
    'nemotron3.5_lightning_30b_a3b', 'nemotron3_ultra_550b_a55b', 'nemotron3_super_120b_a12b',
    'nemotron3_nano_30b_a3b', 'nemotron3_nano_4b', 'nemotron_nano_12b_v2', 'nemotron_nano_9b_v2'
  ]);

  await page.getByRole('button', { name: 'Models', exact: true }).click();
  await page.locator('#catalogSearch').fill('Qwen Flash Next');
  await expect(page.locator('#modelCatalog [data-preset-key="qwen3.8_flash_next"]').first()).toBeVisible();
  await page.locator('#catalogSearch').fill('Gemma 4');
  await expect(page.locator('#catalogSummary')).toContainText('matching models');
  await expect(page.locator('#modelCatalog')).toContainText('gemma-4');
  await page.locator('#modelCatalog [data-preset-key="gemma4_26b_a4b"]').first().click();
  await expect(page.locator('#modelPreset')).toHaveValue('gemma4_26b_a4b');

  await page.getByRole('button', { name: 'Evidence', exact: true }).click();
  // The snapshot refreshes weekly in CI, so assert a meaningful corpus rather
  // than pinning an exact count that rots on every refresh.
  await expect(page.locator('#evidenceStats')).toContainText('reproducible community gold runs');
  const goldStat = await page.locator('#evidenceStats').innerText();
  const goldCount = parseInt(goldStat.match(/(\d+)\s*reproducible/)?.[1] || '0', 10);
  expect(goldCount).toBeGreaterThanOrEqual(50);
  const goldRows = await page.locator('#goldTableBody tr').count();
  expect(goldRows).toBe(12);
  await page.locator('#goldMore').click();
  await expect(page.locator('#goldTableBody tr')).toHaveCount(24);

  await page.getByRole('button', { name: 'Explain', exact: true }).click();
  await page.locator('#measuredTokS').fill('45');
  await page.getByRole('button', { name: 'Explain this run', exact: true }).click();
  await expect(page.locator('#interpreterOutput')).toContainText('optimized target');
  await expect(page.locator('.measured-comparison .comparison-row')).toHaveCount(3);
  await expect(page.locator('.measured-comparison')).toContainText('45.0');
  await expect(page.locator('#apiContractPreview')).toContainText('expectedTokS');

  const activePreset = await page.locator('#modelPreset').inputValue();
  await page.locator('#resultJson').fill(JSON.stringify({
    id: 'browser-import',
    tokSOut: 18.4,
    model: 'kimi-k3',
    hardware: '2x NVIDIA RTX 5090',
    engine: 'llama.cpp',
    quantization: 'Q4_K_M',
    contextLength: 32768
  }));
  await expect(page.locator('#resultImportStatus')).toContainText('Kimi K3');
  await expect(page.locator('#resultImportOption')).toBeVisible();
  await page.getByRole('button', { name: 'Explain this run', exact: true }).click();
  await expect(page.locator('#interpreterOutput')).toContainText('Imported setup');
  await expect(page.locator('#interpreterOutput')).toContainText('Kimi K3');
  await expect(page.locator('#apiContractPreview')).toContainText('recognized-result-json');
  await expect(page.locator('#apiContractPreview')).toContainText('"contextLength": 32768');
  await expect(page.locator('#modelPreset')).toHaveValue(activePreset);
});

async function setDevices(page, specs) {
  await page.evaluate(nextSpecs => {
    const hooks = window.__mlBottleneckTestHooks;
    const devices = nextSpecs.map((spec, index) => {
      if (spec.template) {
        return {
          id: index + 1,
          name: spec.name || `${spec.template} #${index + 1}`,
          template: spec.template,
          ...JSON.parse(JSON.stringify(hooks.DEVICE_TEMPLATES[spec.template])),
          ...(spec.overrides || {})
        };
      }
      return {
        id: index + 1,
        template: 'Custom',
        ...spec
      };
    });
    hooks.setDevices(devices);
    hooks.updateDeviceDisplay();
    hooks.updateSystemAnalysis();
  }, specs);
}

test('hardware editor keeps one selected device and adds new devices to topology selection', async ({ page }) => {
  await page.setViewportSize({ width: 1920, height: 1080 });
  await loadApp(page);
  await advancePlanTo(page, 2);

  await expect(page.locator('#devices > .device')).toHaveCount(1);
  await expect(page.locator('#deviceRoster .device-roster-card')).toHaveCount(1);
  await expect(page.locator('#deviceRosterCount')).toContainText('1 device in this plan');
  await expect(page.locator('#devices .hardware-advanced')).toHaveCount(1);
  await expect(page.locator('#devices .hardware-advanced')).not.toHaveAttribute('open', '');
  await expect(page.locator('#hardwareHeadMeta')).toBeEmpty();
  await expect(page.locator('#devices .hardware-spec-meta')).toBeVisible();
  await expect(page.locator('#devices optgroup[label="NVIDIA · GeForce"]')).toHaveCount(1);

  await expect(page.locator('#devices .device-name-input')).toBeHidden();
  const presetBox = await page.locator('#devices .hardware-preset-row').boundingBox();
  const actionsBox = await page.locator('#devices .device-actions').boundingBox();
  const deviceBox = await page.locator('#devices > .device').boundingBox();
  expect(actionsBox?.y).toBeGreaterThan((presetBox?.y || 0) + (presetBox?.height || 0) - 1);
  expect((actionsBox?.x || 0) + (actionsBox?.width || 0)).toBeLessThanOrEqual((deviceBox?.x || 0) + (deviceBox?.width || 0) + 1);

  await page.locator('#devices .add-device-inline').click();
  await expect(page.locator('#devices > .device')).toHaveCount(1);
  await expect(page.locator('#devices .device-name-input')).toHaveValue('Device 2');
  await expect(page.locator('#hardwareHeadMeta')).toContainText('Editing device 2 of 2');
  await expect(page.locator('#deviceRoster .device-roster-card')).toHaveCount(2);
  await expect(page.locator('#deviceRosterCount')).toContainText('2 devices in this plan');
  await expect(page.locator('#deviceRoster .device-roster-card').nth(1)).toHaveAttribute('aria-pressed', 'true');

  await page.locator('#deviceRoster .device-roster-card').first().click();
  await expect(page.locator('#hardwareHeadMeta')).toContainText('Editing device 1 of 2');
  await page.locator('#deviceRoster .device-roster-card').nth(1).click();
  await expect(page.locator('#hardwareHeadMeta')).toContainText('Editing device 2 of 2');
  await page.locator('#devices .hardware-advanced > summary').click();
  await page.locator('#devices .device-name-input').fill('Render GPU');
  await page.locator('#devices .device-name-input').dispatchEvent('change');
  await expect(page.locator('#deviceRoster .device-roster-card').nth(1)).toContainText('Render GPU');

  const state = await page.evaluate(() => ({
    count: window.__mlBottleneckTestHooks.getDevices().length,
    selected: window.__mlBottleneckTestHooks.getSelectedDeviceId()
  }));
  expect(state).toEqual({ count: 2, selected: 2 });

  await advancePlanTo(page, 4);
  await page.locator('.execution-card > summary').click();
  await page.locator('.topology-card > summary').click();
  const topologyBox = await page.locator('#topologyCanvas').boundingBox();
  expect(topologyBox?.width).toBeGreaterThan(200);
  expect(topologyBox?.height).toBeGreaterThan(100);

  await selectAndChange(page, '#devices .hardware-preset-row select', 'Custom');
  await expect(page.locator('#devices .hardware-advanced')).toHaveAttribute('open', '');
});

test('planner resumes the last choices, hardware search applies its match, and reset restores defaults', async ({ page }) => {
  await loadApp(page);
  await advancePlanTo(page, 2);

  await page.locator('#devices .hardware-search').fill('RTX 5070 Ti');
  await page.waitForTimeout(400);
  await expect(page.locator('#devices .hardware-preset-line select')).toHaveValue('RTX 5070 Ti');
  await expect(page.locator('#deviceRoster .device-roster-card.is-selected')).toContainText('NVIDIA RTX 5070 Ti');
  await expect(page.locator('#devices .hardware-spec-meta')).toContainText('16 GB');

  await selectAndChange(page, '#modelPreset', 'qwen3_8b');
  await selectAndChange(page, '#quantizationType', 'int8');
  await selectAndChange(page, '#runtimeFramework', 'llama_cpp');
  await selectAndChange(page, '#parallelismStrategy', 'tensor');
  await page.reload();
  await page.waitForSelector('#systemAnalysis .result-hero', { state: 'attached' });

  await expect(page.locator('#modelPreset')).toHaveValue('qwen3_8b');
  await expect(page.locator('#quantizationType')).toHaveValue('int8');
  await expect(page.locator('#runtimeFramework')).toHaveValue('llama_cpp');
  await expect(page.locator('#parallelismStrategy')).toHaveValue('tensor');
  await expect(page.locator('#deviceRoster .device-roster-card.is-selected')).toContainText('NVIDIA RTX 5070 Ti');

  await page.locator('#resetPlanButton').click();
  await expect(page.locator('#modelPreset')).toHaveValue('llama3_8b');
  await expect(page.locator('#quantizationType')).toHaveValue('q4');
  await expect(page.locator('#runtimeFramework')).toHaveValue('auto');
  await expect(page.locator('#parallelismStrategy')).toHaveValue('auto');
  await expect(page.locator('#deviceRoster .device-roster-card')).toHaveCount(1);
  await expect(page.locator('#deviceRoster .device-roster-card')).toContainText('NVIDIA RTX 5090');
  await expect(page.locator('[data-plan-step="1"]')).toHaveClass(/is-active/);
});

test('displayed result rates match core calculations across different configs', async ({ page }) => {
  await loadApp(page);

  const configs = [
    { scenario: 'h100_single', model: 'qwen3.6_35b_a3b', quant: 'fp8', framework: 'sglang', strategy: 'pipeline', min: 1, max: 5000 },
    { scenario: 'm3_ultra_x4_tb5_rdma', model: 'kimi_k2.5', quant: 'int8', framework: 'exo', strategy: 'tensor', min: 1, max: 5000 }
  ];

  for (const config of configs) {
    await applyConfig(page, config);
    const shown = await displayedRate(page);
    const expected = await calculatedRate(page);
    const pageText = await page.locator('#systemAnalysis').innerText();

    expect(Number.isFinite(shown)).toBe(true);
    expect(shown).toBeGreaterThan(config.min);
    expect(shown).toBeLessThan(config.max);
    expect(Math.abs(shown - expected)).toBeLessThan(Math.max(0.5, expected * 0.051));
    expect(pageText).not.toContain('NaN');
  }
});

test('published benchmark filters include official task-score rows', async ({ page }) => {
  await loadApp(page);
  await advancePlanTo(page, 4);
  await page.locator('[data-workspace="evidence"]').click();
  await page.evaluate(() => {
    document.querySelector('#llmTable')?.closest('details')?.setAttribute('open', '');
  });

  await page.locator('#modelFilter').fill('GLM 5.1');
  await page.locator('#hardwareFilter').fill('SWE');
  await page.locator('#quantizationFilter').fill('');
  await expect(page.locator('#llmTable tbody')).toContainText('SWE-Bench Pro');
  await expect(page.locator('#llmTable tbody')).toContainText('58.4%');

  await page.locator('#modelFilter').fill('MiniMax M2.7');
  await page.locator('#hardwareFilter').fill('Terminal');
  await expect(page.locator('#llmTable tbody')).toContainText('Terminal Bench 2');
  await expect(page.locator('#llmTable tbody')).toContainText('57.0%');
});

test('published benchmark filters include community Qwen throughput rows', async ({ page }) => {
  await loadApp(page);
  await advancePlanTo(page, 4);
  await page.locator('[data-workspace="evidence"]').click();
  await page.evaluate(() => {
    document.querySelector('#llmTable')?.closest('details')?.setAttribute('open', '');
  });

  await page.locator('#modelFilter').fill('Qwen 3.6 35B');
  await page.locator('#hardwareFilter').fill('Community');
  await page.locator('#quantizationFilter').fill('FP8');

  await expect(page.locator('#llmTable tbody')).toContainText('216.45 tok/s');
  await expect(page.locator('#llmTable tbody')).toContainText('SGLang');
  await expect(page.locator('#llmTable tbody')).toContainText('Community X report');
});

test('browser validation matrix keeps displayed rates in broad expected ranges', async ({ page }) => {
  await loadApp(page);

  const cases = [
    {
      devices: [{ name: 'M4 Pro 48GB', memoryGB: 48, localBandwidthGBps: 273, networkBandwidthGBps: 32, computeTFlops: { float16: 50, bfloat16: 50, int8: 100, fp8: 110, q4: 145 } }],
      config: { scenario: '', model: 'qwen2.5_7b', quant: 'int8', framework: 'mlx', strategy: 'pipeline', seqLength: 2048 },
      min: 20,
      max: 45
    },
    {
      // 36 GB of Q8 weights plus a 240K window spill to system RAM; the CPU
      // executes the spilled layers at roughly half the DDR5 peak.
      devices: [{ template: 'RTX 3090' }],
      config: { scenario: '', model: 'qwen3.5_35b_a3b', quant: 'int8', framework: 'llama_cpp', strategy: 'pipeline', seqLength: 240000 },
      min: 10,
      max: 55,
      expectOverflow: true
    },
    {
      devices: [1, 2, 3, 4].map(id => ({ template: 'H200', name: `H200 #${id}` })),
      config: { scenario: '', model: 'minimax_m2.5', quant: 'fp8', framework: 'vllm', strategy: 'tensor', batchSize: 8, seqLength: 4096 },
      min: 400,
      max: 3000
    }
  ];

  for (const testCase of cases) {
    await setDevices(page, testCase.devices);
    await applyConfig(page, testCase.config);
    const shown = await displayedRate(page);
    const expected = await calculatedRate(page);
    const pageText = await page.locator('#systemAnalysis').innerText();
    const overflow = await page.evaluate(() => window.__mlBottleneckTestHooks.calculateMetrics().some(metric => metric.hasOverflow));

    // The hero shows the per-request rate; batched cases are judged on the
    // combined throughput of the batch.
    const throughput = shown * (testCase.config.batchSize || 1);
    expect(throughput).toBeGreaterThan(testCase.min);
    expect(throughput).toBeLessThan(testCase.max);
    expect(Math.abs(shown - expected)).toBeLessThan(Math.max(0.5, expected * 0.051));
    expect(pageText).not.toContain('NaN');
    if (testCase.expectOverflow !== undefined) {
      expect(overflow).toBe(testCase.expectOverflow);
    }
  }
});

test('browser long-context Qwen config slows down from KV-cache pressure', async ({ page }) => {
  await loadApp(page);
  await setDevices(page, [{ template: 'RTX 3090' }]);

  await applyConfig(page, {
    scenario: '',
    model: 'qwen3.5_27b',
    quant: 'q4',
    framework: 'llama_cpp',
    strategy: 'pipeline',
    seqLength: 2048
  });
  const shortRate = await displayedRate(page);
  const shortKv = await page.evaluate(() => window.__mlBottleneckTestHooks.calculateMetrics()[0].decodeKvCacheGB);

  await setInputAndChange(page, '#promptTokens', 262143);
  await setInputAndChange(page, '#outputTokens', 1);
  await setInputAndChange(page, '#seqLength', 262144);
  await page.waitForSelector('#systemAnalysis .result-hero', { state: 'attached' });
  const longRate = await displayedRate(page);
  const longKv = await page.evaluate(() => window.__mlBottleneckTestHooks.calculateMetrics()[0].decodeKvCacheGB);

  expect(longKv).toBeGreaterThan(shortKv * 100);
  expect(longRate).toBeLessThan(shortRate);
  await expect(page.locator('#systemAnalysis')).not.toContainText('NaN');
});

test('browser result summary separates prompt, decode, and total timing', async ({ page }) => {
  await loadApp(page);
  await setDevices(page, [{ template: 'RTX 4090' }]);

  await applyConfig(page, {
    scenario: '',
    model: 'llama3_8b',
    quant: 'q4',
    framework: 'llama_cpp',
    strategy: 'pipeline',
    promptTokens: 16384,
    outputTokens: 4096,
    seqLength: 20480
  });

  await expect(page.locator('#systemAnalysis .phase-summary-card')).toHaveCount(3);
  await expect(page.locator('#systemAnalysis .phase-summary-card').nth(0)).toContainText('Prompt');
  await expect(page.locator('#systemAnalysis .phase-summary-card').nth(1)).toContainText('Decode');
  await expect(page.locator('#systemAnalysis .phase-summary-card').nth(2)).toContainText('Total');

  const workflow = await page.evaluate(() => {
    const hooks = window.__mlBottleneckTestHooks;
    const modelConfig = hooks.buildEffectiveModelConfig();
    const metrics = hooks.calculateMetrics();
    const strategy = modelConfig.parallelismStrategy === 'auto'
      ? hooks.findOptimalStrategy().strategy
      : modelConfig.parallelismStrategy;
    const decodeRate = hooks.calculateSystemRateFromDeviceRates(
      metrics.map(metric => metric.decodeTokensPerSecond),
      strategy,
      modelConfig.batchSize,
      hooks.getDevices()
    );
    return hooks.calculateWorkflowSummary(modelConfig, metrics, decodeRate, strategy, hooks.getDevices());
  });

  expect(workflow.promptTokens).toBe(16384);
  expect(workflow.outputTokens).toBe(4096);
  expect(workflow.totalTokens).toBe(20480);
  expect(workflow.promptSeconds).toBeGreaterThan(0);
  expect(workflow.decodeSeconds).toBeGreaterThan(0);
  expect(workflow.averageTokensPerSecond).toBeGreaterThan(0);
  await expect(page.locator('#systemAnalysis')).not.toContainText('NaN');
});

test('browser TurboQuant option reduces long-context KV pressure', async ({ page }) => {
  await loadApp(page);
  await setDevices(page, [{ template: 'RTX 3090' }]);

  await applyConfig(page, {
    scenario: '',
    model: 'qwen3.5_27b',
    quant: 'float16',
    framework: 'llama_cpp',
    strategy: 'pipeline',
    seqLength: 262144,
    kvCacheCompression: 'none'
  });
  const baselineRate = await displayedRate(page);
  const baselineKv = await page.evaluate(() => window.__mlBottleneckTestHooks.calculateMetrics()[0].decodeKvCacheGB);

  await selectAndChange(page, '#kvCacheCompression', 'turboquant_3_5');
  await page.waitForSelector('#systemAnalysis .result-hero', { state: 'attached' });
  const turboRate = await displayedRate(page);
  const turboKv = await page.evaluate(() => window.__mlBottleneckTestHooks.calculateMetrics()[0].decodeKvCacheGB);

  expect(turboKv).toBeLessThan(baselineKv * 0.25);
  expect(turboRate).toBeGreaterThan(baselineRate);
  await expect(page.locator('#systemAnalysis')).not.toContainText('NaN');
});

test('execution map visualizes MiniMax across four Arc Pro B70 GPUs and compares layouts', async ({ page }) => {
  await loadApp(page);

  await selectAndChange(page, '#scenarioPreset', 'b70_x4_minimax_m27');
  await advancePlanTo(page, 4);
  await page.locator('.execution-card > summary').click();

  await expect(page.locator('#executionMap .shard-card')).toHaveCount(4);
  await expect(page.locator('#executionMap')).toContainText('Attention → router → selected experts');
  await expect(page.locator('#executionMap')).toContainText('top 8 of 256 experts active');
  await expect(page.locator('#executionMap')).toContainText('Each device stores a unique 1/4 slice');
  await expect(page.locator('#executionMap')).toContainText('weight slices are not duplicates');
  await expect(page.locator('#executionMap')).toContainText('All-reduce / gather after each layer');
  await expect(page.locator('#executionMap')).toContainText('All 62 layers - tensor slice 1/4');
  // The 4x B70 MiniMax runs omit KV precision.
  await expect(page.locator('#executionMap')).toContainText('Related evidence');
  await expect(page.locator('#executionMap')).not.toContainText('Measured comparison available');
  await expect(page.locator('#executionMap')).toContainText(/Related evidence: .* on 4x/);

  const expertButton = page.locator('[data-execution-strategy="expert"]');
  await expect(expertButton).toHaveCount(1);
  await expertButton.click();

  await expect(page.locator('#executionMap')).toContainText('Experts 1-64');
  await expect(page.locator('#parallelismStrategy')).toHaveValue('expert');
  await expect(page.locator('#executionMap')).not.toContainText('bhk_');
});

test('B70 prediction leads with peer-calibrated reality and exports honest assumptions', async ({ page }) => {
  const fixture = JSON.parse(await fs.readFile(path.join(repoRoot, 'tests/fixtures/calibration-2026-08-24.json'), 'utf8'));
  await page.addInitScript(snapshot => {
    Object.defineProperty(window, 'LOCALMAXXING_SNAPSHOT', {
      configurable: true,
      get: () => snapshot,
      set() {}
    });
  }, fixture);
  await page.addInitScript(() => {
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText: async value => { window.__copiedPlanText = value; } }
    });
  });
  await loadApp(page);

  await selectAndChange(page, '#scenarioPreset', 'b70_x4_dsv4_reap_record');
  await advancePlanTo(page, 4);

  await expect(page.locator('#systemAnalysis .rate-label')).toHaveText('Projected real decode');
  // Pinned to the same projection as the index-logic test (40.51 tok/s); both
  // must move together when this plan's physics changes.
  await expect(page.locator('#systemAnalysis .rate-number')).toHaveText(/40\.5/);
  await expect(page.locator('#systemAnalysis')).toContainText('directional confidence');
  const optimizedRow = page.locator('#systemAnalysis .ladder-row').filter({ hasText: 'Optimized target' }).first();
  await expect(optimizedRow).toContainText('150 tok/s');
  const physicalRow = page.locator('#systemAnalysis .ladder-row').filter({ hasText: 'Physical roofline' }).first();
  await expect(physicalRow).toContainText('390 tok/s');
  await expect(page.locator('#systemAnalysis .scaling-section')).toContainText('How it scales');
  expect(await page.locator('#systemAnalysis .scaling-chart').count()).toBe(3);
  await expect(physicalRow).toContainText('sanity reference');

  await page.locator('.plan-export > summary').click();
  await page.locator('#copyAiHandoffButton').click();
  await expect(page.locator('#planExportStatus')).toHaveText('AI handoff copied.');
  const copied = await page.evaluate(() => window.__copiedPlanText);
  expect(copied).toMatch(/40\.5\d+ tok\/s projected real/);
  expect(copied).toMatch(/150\.3\d+ tok\/s optimized/);
  expect(copied).toContain('389.515 tok/s physical roofline');
  expect(copied).toContain('Profile provenance: planner-estimate');

  const downloadPromise = page.waitForEvent('download');
  await page.locator('#downloadPlanJsonButton').click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toBe('ml-bottleneck-plan.json');
  const downloadPath = await download.path();
  const payload = JSON.parse(await fs.readFile(downloadPath, 'utf8'));
  expect(payload.schemaVersion).toBe('mlbottleneck.plan.v2');
  expect(payload.hardware.devices[0].officialPeakMemoryBandwidthGBps).toBe(608);
  expect(payload.hardware.devices[0].sustainedMemoryBandwidthGBps).toBeNull();
  expect(payload.execution.profile.provenance).toBe('planner-estimate');
  expect(payload.prediction.primary.decodeTokensPerSecond).toBeGreaterThanOrEqual(40.3);
  expect(payload.prediction.primary.decodeTokensPerSecond).toBeLessThanOrEqual(40.7);
  expect(payload.prediction.optimizedTarget.decodeTokensPerSecond).toBeGreaterThanOrEqual(150.2);
  expect(payload.prediction.optimizedTarget.decodeTokensPerSecond).toBeLessThanOrEqual(150.5);
  expect(payload.prediction.physicalRoofline.decodeTokensPerSecond).toBeGreaterThanOrEqual(389.3);
  expect(payload.prediction.physicalRoofline.decodeTokensPerSecond).toBeLessThanOrEqual(389.7);
});

test('speculative decoding exposes proposer verification flow and modeled inputs', async ({ page }) => {
  await loadApp(page);
  await advancePlanTo(page, 3);
  await page.locator('#distributionOptions > summary').click();
  await selectAndChange(page, '#optimizationMode', 'speculative');

  await expect(page.locator('#speculativeControls')).toBeVisible();
  // EAGLE-3 trains a head for any target; MTP (the default) only applies to
  // models that ship an MTP head, so acceptance would be a no-op there.
  await selectAndChange(page, '#specMethod', 'eagle3');
  await expect(page.locator('#executionMap')).toContainText('Target verifies');
  await expect(page.locator('#executionMap')).toContainText('tokens per step');
  await expect(page.locator('#executionMap')).toContainText('candidate block');

  await page.locator('#specAcceptance').fill('90');
  await page.locator('#specAcceptance').dispatchEvent('change');
  const highAcceptance = await displayedRate(page);
  await page.locator('#specAcceptance').fill('30');
  await page.locator('#specAcceptance').dispatchEvent('change');
  const lowAcceptance = await displayedRate(page);
  expect(highAcceptance).toBeGreaterThan(lowAcceptance);
});

test('public Hugging Face model import populates a custom architecture', async ({ page }) => {
  const corsHeaders = { 'access-control-allow-origin': '*', 'content-type': 'application/json' };
  await page.route('https://huggingface.co/api/models/**', route => route.fulfill({
    headers: corsHeaders,
    body: JSON.stringify({ id: 'demo/Sparse-12B', safetensors: { total: 12_000_000_000 } })
  }));
  await page.route('https://huggingface.co/**/resolve/main/config.json', route => route.fulfill({
    headers: corsHeaders,
    body: JSON.stringify({
      hidden_size: 4096,
      num_hidden_layers: 40,
      num_attention_heads: 32,
      num_key_value_heads: 8,
      intermediate_size: 14336,
      num_local_experts: 64,
      num_experts_per_tok: 4,
      head_dim: 256,
      vocab_size: 248320,
      layer_types: Array.from({ length: 40 }, (_, i) => i % 4 === 3 ? 'full_attention' : 'linear_attention'),
      mtp_num_hidden_layers: 1,
      max_position_embeddings: 131072
    })
  }));
  await loadApp(page);

  await page.locator('#modelDiscovery > summary').click();
  await page.locator('#hfImportDisclosure > summary').click();
  await page.locator('#hfModelId').fill('demo/Sparse-12B');
  await page.locator('#hfImportButton').click();
  await expect(page.locator('#hfImportStatus')).toContainText('Loaded 12.0B parameters');
  await expect(page.locator('#modelPreset')).toHaveValue('');
  await expect(page.locator('#numExperts')).toHaveValue('64');
  await expect(page.locator('#activeExperts')).toHaveValue('4');
  await expect(page.locator('#executionMap')).toContainText('top 4 of 64 experts active');
  const assertImported = async () => {
    const config = await page.evaluate(() => window.__mlBottleneckTestHooks.buildEffectiveModelConfig());
    expect(config.headDim).toBe(256);
    expect(config.fullAttentionLayers).toBe(10);
    expect(config.vocabSize).toBe(248320);
    expect(config.useMTP).toBe(true);
    expect(config.contextLength).toBe(131072);
  };
  await assertImported();
  await page.getByRole('button', { name: 'Explain', exact: true }).click();
  await page.locator('#resultJson').fill(JSON.stringify({ tokSOut: 80, model: 'llama3_8b',
    hardware: 'RTX 4090', engine: 'llama.cpp', quantization: 'Q4_K_M', contextLength: 4096 }));
  await page.getByRole('button', { name: 'Explain this run', exact: true }).click();
  await expect(page.locator('#interpreterOutput')).toContainText('Imported setup');
  await assertImported();
  await page.reload();
  await page.waitForSelector('#systemAnalysis .result-hero', { state: 'attached' });
  await assertImported();
  await selectAndChange(page, '#modelPreset', 'llama3_8b');
  const switched = await page.evaluate(() => window.__mlBottleneckTestHooks.buildEffectiveModelConfig());
  expect(switched.headDim).toBe(128);
  expect(switched.fullAttentionLayers).not.toBe(10);
});

test('model search preserves the selection for empty, ambiguous, and unmatched queries', async ({ page }) => {
  await loadApp(page);
  await selectAndChange(page, '#modelPreset', 'llama3_8b');
  await page.locator('#modelDiscovery > summary').click();
  const search = page.locator('#modelSearch');
  for (const query of ['qwen', 'no-such-model-123', '']) {
    await search.fill(query);
    await search.press('Tab');
    await expect(page.locator('#modelPreset')).toHaveValue('llama3_8b');
    if (query === 'qwen') await expect(page.locator('#modelSearchStatus')).toContainText('models match');
    if (query === 'no-such-model-123') await expect(page.locator('#modelSearchStatus')).toContainText('No built-in model');
    if (!query) await expect(page.locator('#modelSearchStatus')).toHaveText('');
  }
  await search.fill('qwen3.8_flash_next');
  await search.press('Tab');
  await expect(page.locator('#modelPreset')).toHaveValue('qwen3.8_flash_next');
  await expect(page.locator('#modelSearchStatus')).toHaveText('');
});

test('hardware can lead straight to an editable estimate without changing runtime settings', async ({ page }) => {
  await loadApp(page);
  await selectAndChange(page, '#modelPreset', 'llama3_8b');
  const runtime = await page.locator('#runtimeFramework').inputValue();
  const strategy = await page.locator('#parallelismStrategy').inputValue();
  await advancePlanTo(page, 2);
  await page.getByRole('button', { name: 'Show estimate' }).click();
  await expect(page.locator('.planner-stage')).toBeVisible();
  await expect(page.locator('.planner-stage h2').first()).toBeFocused();
  await expect(page.locator('#runtimeFramework')).toHaveValue(runtime);
  await expect(page.locator('#parallelismStrategy')).toHaveValue(strategy);
  const setup = page.locator('.result-setup');
  await expect(setup).toContainText('Llama3 8B');
  await expect(setup).toContainText('RTX');
  await setup.locator('[data-plan-back="1"]').click();
  await expect(page.locator('#modelInputCard')).toBeVisible();
  await page.locator('[data-plan-step="4"]').click();
  await setup.locator('[data-plan-back="2"]').click();
  await expect(page.locator('#hardwareInputCard')).toBeVisible();
  await page.getByRole('button', { name: 'Runtime options' }).click();
  await expect(page.locator('#runtimeFramework')).toBeVisible();
  await expect(page.locator('#distributionOptions')).toHaveJSProperty('open', false);
  await page.locator('#distributionOptions > summary').click();
  await expect(page.locator('#parallelismStrategy')).toBeVisible();
});

test('mobile planner stays compact, readable, and within the viewport', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await loadApp(page);

  const initialDimensions = await page.evaluate(() => {
    const rect = selector => document.querySelector(selector)?.getBoundingClientRect();
    const tabs = document.querySelector('.workspace-tabs');
    return {
      viewport: window.innerWidth,
      document: document.documentElement.scrollWidth,
      body: document.body.scrollWidth,
      navHeight: rect('.product-nav')?.height,
      tabsClientWidth: tabs?.clientWidth,
      tabsScrollWidth: tabs?.scrollWidth
    };
  });
  expect(initialDimensions.document).toBeLessThanOrEqual(initialDimensions.viewport);
  expect(initialDimensions.body).toBeLessThanOrEqual(initialDimensions.viewport);
  expect(initialDimensions.navHeight).toBeLessThan(64);
  expect(initialDimensions.tabsScrollWidth).toBeLessThanOrEqual(initialDimensions.tabsClientWidth);
  await expect(page.locator('.plan-step-button')).toHaveCount(4);
  await expect(page.locator('#modelInputCard')).toBeVisible();
  await expect(page.locator('#modelInputCard')).toHaveJSProperty('open', true);
  await expect(page.locator('#hardwareInputCard')).toBeHidden();
  await expect(page.locator('[data-plan-step="4"]')).toBeDisabled();

  await advancePlanTo(page, 2);
  await expect(page.locator('#hardwareInputCard')).toBeVisible();
  await expect(page.locator('#modelInputCard')).toBeHidden();
  await advancePlanTo(page, 3);
  await expect(page.locator('#modeInputCard')).toBeVisible();
  await advancePlanTo(page, 4);
  await expect(page.locator('.planner-stage')).toBeVisible();
  await expect(page.locator('.result-reason')).toBeVisible();
  await expect(page.locator('.memory-visual')).toBeVisible();
  await expect(page.locator('.response-timeline')).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await expect(page.locator('.execution-card')).toHaveJSProperty('open', false);
  await expect(page.locator('.mobile-calibration-summary')).toBeVisible();
  await expect(page.locator('.mobile-calibration-summary')).toHaveJSProperty('open', false);
  await expect(page.locator('#scalingDetails')).toHaveJSProperty('open', false);
  await expect(page.locator('#systemAnalysis .scaling-chart').first()).toBeHidden();
  await expect(page.locator('.result-facts:visible')).toContainText('Device memory');
  await page.locator('#scalingDetails > summary').click();
  await expect(page.locator('#systemAnalysis .scaling-chart').first()).toBeVisible();
  await setInputAndChange(page, '#outputTokens', 512);
  await expect(page.locator('#scalingDetails')).toHaveJSProperty('open', true);

  await page.locator('[data-workspace="evidence"]').click();
  await page.locator('.reference-card > summary').click();
  const expandedWidth = await page.evaluate(() => document.documentElement.scrollWidth);
  expect(expandedWidth).toBeLessThanOrEqual(390);
  await page.locator('[data-workspace="plan"]').click();
  await expect(page.locator('.app-header h1')).toBeVisible();
});

test('workload exploration updates the visible memory and time diagrams and persists', async ({ page }) => {
  await loadApp(page);
  await advancePlanTo(page, 2);
  await page.getByRole('button', { name: 'Show estimate' }).click();
  await page.getByRole('button', { name: 'Quick chat', exact: true }).click();
  await expect(page.locator('#promptTokens')).toHaveValue('2048');
  await expect(page.locator('#outputTokens')).toHaveValue('512');
  await expect(page.locator('.response-timeline')).toBeVisible();
  await expect(page.locator('.memory-visual')).toContainText('headroom');
  const shortMemory = Number(await page.locator('.memory-budget-row').first().getAttribute('data-required-gb'));
  const shortRate = await displayedRate(page);
  await page.getByRole('button', { name: 'Long document', exact: true }).click();
  const longMemory = Number(await page.locator('.memory-budget-row').first().getAttribute('data-required-gb'));
  expect(longMemory).toBeGreaterThan(shortMemory);
  expect(await displayedRate(page)).toBeLessThan(shortRate);
  await page.locator('#batchSize').selectOption('4');
  const batchedMemory = Number(await page.locator('.memory-budget-row').first().getAttribute('data-required-gb'));
  expect(batchedMemory).toBeGreaterThan(longMemory);
  await page.reload();
  await expect(page.locator('#promptTokens')).toHaveValue('65536');
  await expect(page.locator('#outputTokens')).toHaveValue('1024');
  await expect(page.locator('#batchSize')).toHaveValue('4');
  await selectAndChange(page, '#modelPreset', 'qwen3.8_flash_next');
  await advancePlanTo(page, 4);
  await expect(page.locator('.memory-budget-row.is-overflow')).toHaveCount(1);
  await expect(page.locator('.capacity-marker')).toBeVisible();
  await expect(page.locator('.memory-visual')).toContainText('over capacity');
  const sizes = await page.evaluate(() => {
    const metric = window.__mlBottleneckTestHooks.calculateMetrics()[0];
    const device = window.__mlBottleneckTestHooks.getDevices()[0];
    return { required: metric.memoryUtilization / 100 * device.memoryGB };
  });
  expect(Number(await page.locator('.memory-budget-row').getAttribute('data-required-gb'))).toBeCloseTo(sizes.required, 5);
});

test('hardware filtering preserves the active GPU for ambiguous searches', async ({ page }) => {
  await loadApp(page);
  await advancePlanTo(page, 2);
  const initial = await page.locator('#devices .hardware-preset-line select').inputValue();
  for (const query of ['Intel', 'no-such-GPU', '']) {
    await page.locator('#devices .hardware-search').fill(query);
    await page.waitForTimeout(300);
    await expect(page.locator('#devices .hardware-preset-line select')).toHaveValue(initial);
    expect(await page.evaluate(() => window.__mlBottleneckTestHooks.getDevices()[0].template)).toBe(initial);
  }
  await page.locator('#devices .hardware-search').fill('RTX 5070 Ti');
  await expect(page.locator('#deviceRoster')).toContainText('RTX 5070 Ti');
});

test('browser fuzz smoke changes configs repeatedly without invalid output', async ({ page }) => {
  await loadApp(page);
  const presets = ['llama3_8b', 'qwen3.5_27b', 'qwen3.6_35b_a3b', 'minimax_m2.7', 'glm5_1'];
  const quantizations = ['q4', 'int8', 'fp8'];
  const frameworks = ['auto', 'llama_cpp', 'mlx', 'vllm', 'sglang'];
  const strategies = ['auto', 'pipeline', 'tensor'];
  const seqLengths = [512, 2048, 8192, 32768];
  const deviceSets = [
    [{ template: 'RTX 4090' }],
    [{ template: 'H100' }],
    [{ template: 'Mac M4 Max (128)' }],
    [1, 2].map(id => ({ template: 'RTX 4090', name: `RTX 4090 #${id}` }))
  ];

  let seed = 99173;
  const next = () => {
    seed = (seed * 1103515245 + 12345) >>> 0;
    return seed;
  };
  const pick = values => values[next() % values.length];

  for (let i = 0; i < 24; i += 1) {
    await setDevices(page, pick(deviceSets));
    await applyConfig(page, {
      scenario: '',
      model: pick(presets),
      quant: pick(quantizations),
      framework: pick(frameworks),
      strategy: pick(strategies),
      batchSize: 1 + (next() % 4),
      seqLength: pick(seqLengths)
    });

    const rate = await displayedRate(page);
    const pageText = await page.locator('#systemAnalysis').innerText();
    expect(Number.isFinite(rate)).toBe(true);
    expect(rate).toBeGreaterThanOrEqual(0);
    expect(rate).toBeLessThan(1_000_000);
    expect(pageText).not.toContain('NaN');
    expect(pageText).not.toContain('undefined');
  }
});


test('a model page leads to hardware recommendations, profile preview and optimization trials', async ({page}) => {
  await page.setViewportSize({width:390,height:844});
  await page.route('https://**/*', route => route.abort());
  await page.route('https://huggingface.co/api/users/demo/overview', route => route.fulfill({
    headers:{'access-control-allow-origin':'*','content-type':'application/json'},
    body:JSON.stringify({hardwareItems:[{sku:['GPU','NVIDIA','RTX 4090'],num:2,mem:24,isPrimary:true},
      {sku:['GPU','NVIDIA','RTX 4090 Laptop GPU'],mem:16,num:1}]})
  }));
  await page.goto(appUrl);
  await page.locator('#hubQuickId').fill('https://huggingface.co/Qwen/Qwen3-14B/tree/main');
  await page.locator('#hubQuick button').click();
  await expect(page.locator('#goalOutput')).toContainText('Meets goal');
  await expect(page.locator('#modelPreset')).toHaveValue('Qwen/Qwen3-14B');
  await page.locator('#goalLatency').fill('0.001');
  await page.locator('#goalRate').press('Enter');
  await expect(page.locator('#goalOutput')).toContainText('No tested layout');
  await page.locator('[data-plan-step="2"]').click();
  await page.locator('#hfHardware summary').click();
  await page.locator('#hfUser').fill('demo');
  await page.locator('#hfHardwareForm button').click();
  await expect(page.locator('#hfHardwareList')).toContainText('2× RTX 4090');
  await expect(page.locator('#hfHardwareStatus')).toContainText('Laptop GPU');
  await expect(page.locator('#deviceRoster')).not.toContainText('RTX 4090');
  await page.locator('#hfHardwareList button').click();
  await expect(page.locator('#deviceRoster')).toContainText('RTX 4090');
  await page.locator('[data-plan-step="4"]').click();
  await expect(page.locator('#goalOutput')).toContainText('2× RTX 4090');
  await page.locator('#optimizationPlanner > summary').click();
  await page.locator('#stageSpeedup').fill('1');
  await page.locator('#stageSpeedup').press('Enter');
  await expect(page.locator('#optimizationPlanner')).toContainText('Stage at 1×');
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.goto(appUrl + '?hf=Qwen%2FQwen3-14B');
  await expect(page.locator('#goalOutput')).toContainText('2× RTX 4090');
  await page.locator('#goalOutput [data-layout]').first().click();
  await expect(page.locator('[data-restore]')).toBeVisible();
  await page.locator('[data-restore]').click();
  await expect(page.locator('#goalOutput')).toContainText('2× RTX 4090');
});

test('PLE, memory paths, image benchmarks and repeated layers stay usable on mobile', async ({page}) => {
  await page.setViewportSize({width:390,height:844});
  await page.route('https://**/*', route => route.abort());
  const errors = [];
  page.on('pageerror',error=>errors.push(error.message));
  await page.goto(appUrl+'?model=Qwen4-35B-A3B&hardware=Intel%20Arc%20Pro%20B70&count=2&format=XeBit4&prompt=16384&output=192&spec=DFlash-2:7&batch=1#plan');
  await expect(page.locator('#contextLimit')).toContainText('1,048,576');
  await page.locator('#memoryPaths > summary').click();
  await expect(page.locator('#memoryPaths')).toContainText('Direct P2P');
  await page.locator('#memoryPaths button[value="host"]').click();
  await expect(page.locator('#transferMode')).toHaveValue('host');
  await page.locator('#memoryPaths button[value="fp8_kv"]').click();
  await expect(page.locator('#kvCacheCompression')).toHaveValue('fp8_kv');
  await page.locator('#storagePaths > summary').click();
  await expect(page.locator('#storagePaths')).toContainText('USB SSD');
  await page.locator('#storagePaths input[name="hitPercent"]').fill('50');
  await page.locator('#storagePaths input[name="hitPercent"]').press('Enter');
  await expect(page.locator('#storagePaths')).toContainText('8.00 misses');
  await page.locator('#visionPaths > summary').click();
  await expect(page.locator('#visionPaths')).toContainText('529');
  await expect(page.locator('#visionPaths')).toContainText('1,024 tokens/image');
  expect(await page.locator('.path-trial .table-scroll').evaluateAll(tables=>tables.every(t=>t.scrollWidth<=t.clientWidth+1))).toBe(true);
  expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBe(true);
  await page.locator('#pleFile').setInputFiles({name:'fake.gguf',mimeType:'application/octet-stream',buffer:Buffer.alloc(200)});
  await expect(page.locator('#pleStatus')).toContainText('Selection unchanged');
  await page.evaluate(()=>{
    for(const [key,value] of Object.entries({pleFormat:'Q8_0',loopStart:5,loopLayers:8,loopPasses:3})) document.getElementById(key).value=value;
    document.getElementById('loopPasses').dispatchEvent(new Event('change'));
  });
  const exported=await page.evaluate(()=>window.__mlBottleneckTestHooks.buildPlanExport());
  expect(exported.synthetic.layerPasses).toBe(56);
  expect(exported.execution.profile.pleFormat).toBe('Q8_0');
  expect(exported.execution.profile.transferMode).toBe('host');
  expect(exported.execution.profile.layerLoop).toEqual({start:5,count:8,passes:3});
  expect(exported.arcane).toBeNull();
  expect(exported.execution.profile.weightLayout.lookupGB).toBeCloseTo(21.76);
  const imported=await page.evaluate(payload=>window.__mlBottleneckTestHooks.parseMeasuredResultPayload(payload),exported);
  expect(imported.pleFormat).toBe('Q8_0');
  expect(imported.transferMode).toBe('host');
  expect(imported.layerLoop).toEqual(exported.execution.profile.layerLoop);
  await expect(page.locator('#weightLayout')).toContainText('21.8 GB');
  await page.evaluate(()=>{
    const menu=document.getElementById('modelPreset');
    menu.value='llama3_8b';
    menu.dispatchEvent(new Event('change'));
  });
  await expect(page.locator('#pleFormat')).toHaveValue('');
  await expect(page.locator('#loopPasses')).toHaveValue('');
  expect(errors).toEqual([]);
});

test('B70 goals keep short measured runs apart from predictions and show draft transfer costs',async ({page}) => {
  await page.setViewportSize({width:390,height:844});
  await page.route('https://**/*', route => route.abort());
  await page.goto(appUrl+'?hf=SergiioB%2FQwen4-35B-A3B-XeBit4');
  await expect(page.locator('#modelPreset')).toHaveValue('qwen4_35b_a3b');
  await expect(page.locator('#quantFormat')).toHaveValue('XeBit4');
  await expect(page.locator('#goalOutput')).toContainText('41.0 GB host');
  await page.goto(appUrl+'?model=Qwen4-35B-A3B&hardware=Intel%20Arc%20Pro%20B70&count=2&format=XeBit4&prompt=16384&output=192&spec=DFlash-2:7&batch=1#plan');
  await page.locator('#goalPlanner > summary').click();
  await page.locator('#goalRate').fill('300');
  await page.locator('#goalRate').press('Enter');
  await expect(page.locator('#goalLab')).toContainText('2× B70 met the target');
  await page.locator('#labWorkload').selectOption('code');
  await expect(page.locator('#goalLab')).toContainText('1× B70 met the target');
  await page.locator('#optimizationPlanner > summary').click();
  await expect(page.locator('#optimizationPlanner')).toContainText('Link ms/step');
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
});

test('an offline blueprint can compare a hypothetical quant without changing the plan', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.route('https://**/*', route => route.abort());
  await page.goto(`${appUrl}?model=Qwen%2FQwen3-14B&hardware=RTX%204090&format=Q4_K_M&prompt=4096&output=192#plan`);
  await expect(page.locator('#modelPreset')).toHaveValue('Qwen/Qwen3-14B');
  await expect(page.locator('#modelBlueprint')).toContainText('tok/TB');
  await page.locator('#quantComparison > summary').click();
  await page.locator('#trialBpw').fill('3.75');
  await expect(page.locator('.quant-trial output')).toContainText('ms of extra work');
  await expect(page.locator('#quantFormat')).toHaveValue('Q4_K_M');
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await page.locator('.trial-result button').click();
  await expect(page.locator('#quantFormat')).toHaveValue('3.75 bpw');
  const plan = await page.evaluate(() => window.__mlBottleneckTestHooks.buildPlanExport());
  expect(plan.synthetic.tokensPerTB).toBeGreaterThan(0);
  await page.getByRole('button', { name: 'Models', exact: true }).click();
  await page.locator('#catalogSort').selectOption('traffic');
  await expect(page.locator('#catalogSummary')).toContainText('3.75 bpw');
  await expect(page.locator('#modelCatalog .catalog-row').first()).toContainText('tok/TB');
  await page.locator('#catalogSearch').fill('Qwen3-14B');
  const item = page.locator('.catalog-row').filter({ has: page.locator('[data-preset-key="Qwen/Qwen3-14B"]') });
  await expect(item).toContainText('6.92 GB');
  await expect(item.locator('.catalog-cell').last()).toBeVisible();
  await expect(item.locator('.catalog-cell').nth(1)).toBeVisible();
  await expect(item).toContainText('Derived');
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
});

test('six-card DeepSeek links show the lossless DSpark suite separately from projections', async ({ page }) => {
  await page.route('**/chart.min.js', route => route.abort());
  await page.goto(`${appUrl}?model=deepseek_v4.1_flash&hardware=Intel%20Arc%20Pro%20B70&count=6&format=UD-IQ2_XXS&lookup=ram&strategy=expert&spec=dspark:3&batch=1#plan`);
  await expect(page.locator('#checkpointQuant')).toHaveValue('UD-IQ2_XXS');
  await expect(page.locator('#draftSweep')).toBeVisible();
  await expect(page.locator('#draftSweep')).toContainText('20.24');
  await expect(page.locator('#draftSweep')).toContainText('23.54');
});

test('Qwen4 links preserve the checkpoint and show separate B70 measurements on mobile', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.route('**/chart.min.js', route => route.abort());
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(`${appUrl}?model=Qwen4-35B-A3B&hardware=Intel%20Arc%20Pro%20B70&format=XeBit4&prompt=16384&output=192&spec=DFlash-2:7&batch=1#plan`);
  await expect(page.locator('#checkpointQuant')).toHaveValue('XeBit4');
  await expect(page.locator('.utilization-card')).toBeHidden();
  await expect(page.locator('#lookupPlacement')).toHaveValue('ram');
  await expect(page.locator('#specMethod')).toHaveValue('dflash');
  const comparison = page.locator('#arcaneResults');
  await expect(comparison).toBeVisible();
  for (const value of ['Interpolated', '1,003.9', '306.1', '333.2', '387.1', 'Lossy']) await expect(comparison).toContainText(value);
  await comparison.locator('summary').click();
  await expect(comparison).toContainText('202.7');
  expect(await comparison.locator('.table-scroll').evaluateAll(tables =>
    tables.length === 3 && tables.every(table => table.scrollWidth <= table.clientWidth))).toBe(true);
  await expect(page.locator('.result-reason')).toContainText('Drafting takes about');
  await expect(page.locator('.result-reason')).not.toContainText('about 0%');
  await page.locator('#modelBlueprint > summary').click();
  await expect(page.locator('#modelBlueprint')).toContainText('10 sparse');
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  const plan = await page.evaluate(() => window.__mlBottleneckTestHooks.buildPlanExport());
  expect(plan.blueprint.sparseBudget).toBe(2048);
  expect(plan.arcane.modes[0].short.decodeTokS).toBeCloseTo(306.10333);
  await page.locator('#quantComparison > summary').click();
  const formats = page.locator('#quantComparison');
  await expect(formats).toContainText('21.56');
  await expect(formats).toContainText('40.96');
  for (const rate of ['306.1', '252.8', '197.9']) await expect(formats).toContainText(rate);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await selectAndChange(page, '#specTokens', '3');
  await expect(comparison).toHaveCount(0);
  await formats.getByRole('button', { name: 'UD-Q4_K_XL', exact: true }).click();
  await expect(page.locator('#quantFormat')).toHaveValue('UD-Q4_K_XL');
  await expect(comparison).toHaveCount(0);
  await formats.getByRole('button', { name: 'XeBit4', exact: true }).click();
  await expect(page.locator('#quantFormat')).toHaveValue('XeBit4');
  await selectAndChange(page, '#modelPreset', 'llama3_8b');
  await expect(page.locator('#quantFormat')).toHaveValue('');
  await selectAndChange(page, '#scenarioPreset', 'b70_qwen4_xebit4');
  await expect(page.locator('#promptTokens')).toHaveValue('32768');
  await expect(comparison).toBeVisible();
  await expect(comparison).toContainText('Measured');
  await expect(comparison).not.toContainText('Interpolated');
  await expect(page.locator('#specTokens')).toHaveValue('7');
  expect(errors).toEqual([]);
});

test('Flash Next checkpoint, lookup placement and exact quant survive plan export and reload', async ({ page }) => {
  await loadApp(page);
  await page.locator('#modelDiscovery > summary').click();
  await page.getByRole('button', { name: 'Qwen Flash Next', exact: true }).click();
  await page.locator('#checkpointDetails > summary').click();
  await page.selectOption('#checkpointQuant', 'GSQ-RCO IQ3_S');
  await page.selectOption('#lookupPlacement', 'ram');
  await expect(page.locator('#weightLayout')).toContainText('83.6 GB');
  await expect(page.locator('#weightLayout')).toContainText('54.8 GB');
  await expect(page.locator('#systemAnalysis')).toContainText('Host lookup RAM: 28.8 GB');
  const exported = await page.evaluate(() => {
    const h = window.__mlBottleneckTestHooks;
    const payload = h.buildPlanExport();
    return { payload, parsed: h.parseMeasuredResultPayload(payload) };
  });
  expect(exported.payload.model.quantFormat).toBe('GSQ-RCO IQ3_S');
  expect(exported.parsed.quantFormat).toBe('GSQ-RCO IQ3_S');
  expect(exported.parsed.lookupPlacement).toBe('ram');
  await page.reload();
  await expect(page.locator('#quantFormat')).toHaveValue('GSQ-RCO IQ3_S');
  await expect(page.locator('#lookupPlacement')).toHaveValue('ram');
  await page.locator('#modelDiscovery > summary').click();
  await page.getByRole('button', { name: 'GLM 5.3 Flash', exact: true }).click();
  await expect(page.locator('#quantFormat')).toHaveValue('');
  await expect(page.locator('#lookupOptions')).toBeHidden();
});

test('Flash controls stay within a narrow mobile viewport and exact format selects its family', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await loadApp(page);
  await page.locator('#modelDiscovery > summary').click();
  await page.getByRole('button', { name: 'Qwen Flash Next', exact: true }).click();
  await page.locator('#checkpointDetails > summary').click();
  await page.locator('#quantFormat').fill('MXFP4');
  await page.locator('#quantFormat').dispatchEvent('change');
  await expect(page.locator('#quantizationType')).toHaveValue('q4');
  await page.selectOption('#checkpointQuant', 'GSQ-RCO IQ2_XS');
  await expect(page.locator('#quantizationType')).toHaveValue('q2');
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
});

test('keyboard navigation retains focus through hardware edits and benchmark sorting', async ({ page }) => {
  await loadApp(page);
  await page.keyboard.press('Tab');
  await expect(page.locator('.skip-link')).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(page.locator('#main-content')).toBeFocused();
  await page.locator('[data-workspace="plan"]').focus();
  await page.keyboard.press('Enter');
  await expect(page.locator('#workspace-plan h1')).toBeFocused();
  await expect(page.locator('#modelPreset option:checked')).toHaveAttribute('translate', 'no');
  await advancePlanTo(page, 2);
  const preset = page.locator('#devices select[id$="-template"]');
  await preset.focus();
  await preset.selectOption('RTX 4090');
  await expect(preset).toBeFocused();
  const advanced = page.locator('.hardware-advanced');
  await page.keyboard.press('Tab');
  await advanced.locator('summary').focus();
  await expect(advanced.locator('summary')).toHaveCSS('outline-style', 'solid');
  await page.keyboard.press('Enter');
  await page.locator('#devices input[id$="-memory"]').fill('23');
  await page.keyboard.press('Tab');
  await expect(page.locator('#devices input[id$="-bw"]')).toBeFocused();
  await expect(advanced).toHaveAttribute('open', '');
  await expect(page.locator('#devices .custom-badge')).toHaveText('Modified');
  await page.getByRole('button', { name: 'Clone', exact: true }).focus();
  await page.keyboard.press('Enter');
  await expect(page.locator('#dev2-template')).toBeFocused();
  await page.getByRole('button', { name: 'Remove', exact: true }).focus();
  await page.keyboard.press('Enter');
  await expect(page.locator('#dev1-template')).toBeFocused();
  await page.locator('[data-workspace="evidence"]').click();
  await page.locator('.reference-card > summary').click();
  const sort = page.locator('th[data-sort="model"]');
  await sort.locator('button').focus();
  await page.keyboard.press('Enter');
  await expect(sort).toHaveAttribute('aria-sort', 'ascending');
  await page.keyboard.press('Enter');
  await expect(sort).toHaveAttribute('aria-sort', 'descending');
  await page.locator('#modelFilter').fill('Qwen');
  const rows = page.locator('#llmTable tbody tr');
  expect(await rows.count()).toBeGreaterThan(0);
  for (const cell of await rows.locator('td:first-child').allTextContents()) expect(cell).toMatch(/Qwen/i);
  await sort.locator('button').press('Enter');
  await expect(sort).toHaveAttribute('aria-sort', 'ascending');
  for (const cell of await rows.locator('td:first-child').allTextContents()) expect(cell).toMatch(/Qwen/i);
});

test('narrow layouts reflow with enlarged, spaced text and longer navigation labels', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 740 });
  await loadApp(page);
  await advancePlanTo(page, 4);
  await page.addStyleTag({ content: 'html { font-size: 200%; } body { line-height: 1.5; } p { margin-bottom: 2em; } * { letter-spacing: .12em !important; word-spacing: .16em !important; }' });
  await page.evaluate(() => {
    const labels = ['Startseite', 'Konfiguration planen', 'Modellbibliothek', 'Messergebnisse', 'Ergebnisse verstehen'];
    document.querySelectorAll('[data-workspace]').forEach((button, index) => button.textContent = labels[index]);
  });
  for (const workspace of ['home', 'plan', 'models', 'evidence', 'explain']) {
    await page.locator(`[data-workspace="${workspace}"]`).click();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(321);
  }
  await expect(page.locator('#measuredTokS')).toBeVisible();
  await page.locator('#measuredTokS').fill('100');
  await page.getByRole('button', { name: 'Explain this run', exact: true }).click();
  await expect(page.locator('#interpreterOutput')).toContainText('100');
});
