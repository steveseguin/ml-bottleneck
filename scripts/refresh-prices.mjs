// GPU Trend exposes daily US lows for new cards. Keep those observations
// separate from launch prices, multi-seller medians and user quotes.
import fs from 'node:fs/promises';
import { createEngine } from '../dist/mlbottleneck-engine.mjs';

const hardware = new Map(createEngine().listHardware().map(d=>[d.key,d.memoryGB]));
const cards = {
  'Intel Arc B580':'arc-b580', 'Intel Arc A770':'arc-a770-16gb', 'Intel Arc A750':'arc-a750', 'Arc A380':'arc-a380',
  'RX 9070 XT':'rx-9070-xt', 'RX 9060 XT':'rx-9060-xt-16gb', 'RX 7900 XTX':'rx-7900-xtx',
  'RX 7900 XT':'rx-7900-xt', 'RX 7600':'rx-7600', 'RX 6700 XT':'rx-6700-xt', 'RX 6600':'rx-6600',
  'RTX 5090':'rtx-5090', 'RTX 5080':'rtx-5080', 'RTX 5070 Ti':'rtx-5070-ti', 'RTX 5070':'rtx-5070',
  'RTX 5060 Ti 16GB':'rtx-5060-ti-16gb', 'RTX 5060 Ti 8GB':'rtx-5060-ti-8gb', 'RTX 4090':'rtx-4090',
  'RTX 4080 Super':'rtx-4080-super', 'RTX 4070':'rtx-4070', 'RTX 4060':'rtx-4060', 'RTX 3090':'rtx-3090',
  'RTX 4080':'rtx-4080', 'RTX 4070 Ti Super':'rtx-4070-ti-super', 'RTX 3090 Ti':'rtx-3090-ti',
  'RTX 3080 Ti':'rtx-3080-ti', 'RTX 3080':'rtx-3080-10gb', 'RTX 3070':'rtx-3070',
  'RTX 3060 Ti':'rtx-3060-ti', 'RTX 3060':'rtx-3060-12gb', 'RTX 3050':'rtx-3050-8gb', 'RTX 2060':'rtx-2060-6gb'
};
const file=new URL('../data/gpu-prices.json',import.meta.url);
const snapshot=JSON.parse(await fs.readFile(file,'utf8'));
const previous=snapshot.rows;
const rows = [];
let limited=false;
for (const [template,slug] of Object.entries(cards)) {
  if (!hardware.has(template)) throw Error('Missing GPU template '+template);
  const capacity = slug.match(/-(\d+)gb$/);
  if (capacity && +capacity[1]!==hardware.get(template)) throw Error('Memory mismatch for '+template);
  try {
    const response = await fetch('https://gputrend.com/api/history/'+slug+'?market=us&range=30',
      {signal:AbortSignal.timeout(10000)});
    if (response.status===429) { limited=true; break; }
    if (!response.ok) throw Error('HTTP '+response.status);
    const data=await response.json();
    if (data.currency!=='USD' || data.market!=='us' || data.slug!==slug) throw Error('Unexpected market or card');
    const last=data.points.at(-1);
    const age=Date.now()-Date.parse(last?.d);
    if (!(age>=-86400000 && age<7*86400000 && /^\d{4}-\d{2}-\d{2}$/.test(last.d) &&
          Number.isFinite(last.p) && last.p>0 && last.p<100000)) throw Error('Missing or stale quote');
    rows.push({template,slug,date:last.d,usd:last.p});
  } catch (error) { console.warn(template,error.message); }
}
if (limited || rows.length<10 || !['Intel','RX','RTX'].every(prefix=>rows.some(r=>r.template.startsWith(prefix)))) {
  console.warn('Incomplete GPU Trend response. Keeping previous GPU Trend prices.');
} else {
  // A missing or lagging card should not displace a more recent observation.
  for (const old of previous) {
    if (cards[old.template]!==old.slug || Date.now()-Date.parse(old.date)>=7*86400000) continue;
    const i=rows.findIndex(row=>row.template===old.template);
    if (i<0) rows.push(old);
    else if (old.date>rows[i].date) rows[i]=old;
  }
  const order=Object.keys(cards);
  rows.sort((a,b)=>order.indexOf(a.template)-order.indexOf(b.template));
  snapshot.rows=rows;
  console.log(rows.length+' daily low prices from GPU Trend');
}

// Read public Product offers once per day. Use exact product IDs, including VRAM and power variants.
const products={
  'Intel Arc Pro B70':'intel-arc-pro-b70', 'Intel Arc Pro B60':'intel-arc-pro-b60',
  'Intel Arc Pro B50':'intel-arc-pro-b50', 'Intel Arc Pro B65':'intel-arc-pro-b65',
  'AMD Radeon AI PRO R9700':'radeon-ai-pro-r9700',
  'RTX PRO 4000 Blackwell':'rtx-pro-4000-blackwell', 'RTX PRO 4500 Blackwell':'rtx-pro-4500-blackwell',
  'RTX PRO 5000 Blackwell':'rtx-pro-5000-blackwell-48gb', 'RTX PRO 5000 Blackwell 72GB':'rtx-pro-5000-blackwell-72gb',
  'RTX PRO 6000 Blackwell':'rtx-pro-6000-blackwell', 'RTX PRO 6000 Blackwell Max-Q':'rtx-pro-6000-blackwell-max-q',
  'Intel Arc B580':'intel-arc-b580', 'Intel Arc A770':'intel-arc-a770-16gb', 'Intel Arc A750':'intel-arc-a750',
  'Arc A380':'intel-arc-a380', 'RX 9070 XT':'radeon-rx-9070-xt', 'RX 9060 XT':'radeon-rx-9060-xt-16-gb',
  'RX 7900 XTX':'radeon-rx-7900-xtx', 'RX 7600':'radeon-rx-7600',
  'RTX 5090':'geforce-rtx-5090', 'RTX 5080':'geforce-rtx-5080', 'RTX 5070 Ti':'geforce-rtx-5070-ti',
  'RTX 5070':'geforce-rtx-5070', 'RTX 5060 Ti 16GB':'geforce-rtx-5060-ti-16gb',
  'RTX 5060 Ti 8GB':'geforce-rtx-5060-ti-8-gb', 'RTX 3060':'geforce-rtx-3060-12-gb', 'RTX 3050':'geforce-rtx-3050-8gb'
};
function productPrice(html,url,currency,template) {
  // MaxMyBuild omits Product markup entirely when the region has no stock.
  if (/>Currently out of stock<\/p>/i.test(html)) return null;
  const product=[...html.matchAll(/<script\b[^>]*type="application\/ld\+json"[^>]*>([\s\S]*?)<\/script>/gi)]
    .flatMap(m=>JSON.parse(m[1])).find(item=>item?.['@type']==='Product' && item.mainEntityOfPage?.['@id']===url);
  const memory=Number(product?.description?.match(/\b(\d+)\s*GB VRAM/i)?.[1]);
  if (product?.category!=='Graphics Card' || memory!==hardware.get(template)) throw Error('Product or memory mismatch');
  const offer=product.offers;
  if (!offer || offer.availability==='https://schema.org/OutOfStock') return null;
  if (offer['@type']!=='AggregateOffer' || offer.priceCurrency!==currency ||
      offer.availability!=='https://schema.org/InStock' || !(offer.offerCount>=1) ||
      !Number.isFinite(offer.lowPrice) || offer.lowPrice<1 || offer.lowPrice>100000)
    throw Error('Unexpected offer');
  return offer.lowPrice;
}

const regions={USD:'',CAD:'/ca'};
const checked=new Date().toISOString().slice(0,10);
const regional=(snapshot.maxMyBuild || []).filter(r=>products[r.template]===r.slug &&
  Object.hasOwn(regions,r.currency) && Date.now()-Date.parse(r.date)<7*86400000);
const deadline=Date.now()+150000;
readOffers: for (const [template,slug] of Object.entries(products)) {
  if (!hardware.has(template)) throw Error('Missing GPU template '+template);
  for (const [currency,path] of Object.entries(regions)) {
    if (Date.now()>=deadline) break readOffers;
    const url='https://www.maxmybuild.com'+path+'/graphics-cards/'+slug;
    await new Promise(resolve=>setTimeout(resolve,700));
    try {
      const response=await fetch(url,{signal:AbortSignal.timeout(9000)});
      if (response.status===429 || response.status===403) {
        console.warn('Stopped MaxMyBuild refresh: HTTP '+response.status);
        break readOffers;
      }
      if (!response.ok || response.url!==url) throw Error('HTTP '+response.status+' or unexpected redirect');
      const amount=productPrice(await response.text(),url,currency,template);
      const i=regional.findIndex(r=>r.template===template && r.currency===currency);
      if (i>=0) regional.splice(i,1);
      if (amount) regional.push({template,slug,date:checked,currency,amount});
    } catch (error) { console.warn(template,currency,error.message); }
  }
}
snapshot.maxMyBuild=regional.sort((a,b)=>a.currency.localeCompare(b.currency)||a.template.localeCompare(b.template));
console.log(regional.length+' regional prices from MaxMyBuild');
await fs.writeFile(file,JSON.stringify(snapshot,null,2)+'\n');

// Keep the ECB's EUR base so conversions in either direction use the published precision.
try {
  const response=await fetch('https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml',
    {signal:AbortSignal.timeout(10000)});
  if (!response.ok) throw Error('HTTP '+response.status);
  const xml=await response.text();
  const date=xml.match(/<Cube\s+time=['"](\d{4}-\d{2}-\d{2})['"]/)?.[1];
  const rates={EUR:1};
  for (const [,code,value] of xml.matchAll(/<Cube\s+currency=['"]([A-Z]{3})['"]\s+rate=['"]([\d.]+)['"]/g)) {
    if (!(Number(value)>0 && Number.isFinite(Number(value))) || Object.hasOwn(rates,code))
      throw Error('Invalid rate for '+code);
    rates[code]=Number(value);
  }
  const age=Date.now()-Date.parse(date);
  const output=new URL('../data/exchange-rates.js',import.meta.url);
  const last=await fs.readFile(output,'utf8').catch(()=> '');
  const lastDate=last.match(/"date":\s*"(\d{4}-\d{2}-\d{2})"/)?.[1];
  if (!(age>=-86400000 && age<7*86400000) || date<lastDate || !rates.USD || !rates.CAD ||
      Object.keys(rates).length<25) throw Error('Incomplete or outdated reference rates');
  await fs.writeFile(output,'// ECB reference rates per euro. Generated by scripts/refresh-prices.mjs.\n'+
    'window.GPU_EXCHANGE_RATES = '+JSON.stringify({date,rates},null,2)+';\n');
  console.log(Object.keys(rates).length+' currencies from the ECB, '+date);
} catch (error) {
  console.warn('Keeping previous ECB rates:',error.message);
}
