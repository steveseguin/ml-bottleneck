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
  'RTX 4080 Super':'rtx-4080-super', 'RTX 4070':'rtx-4070', 'RTX 4060':'rtx-4060', 'RTX 3090':'rtx-3090'
};
const file=new URL('../data/gpu-prices.json',import.meta.url);
const previous=JSON.parse(await fs.readFile(file,'utf8')).rows;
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
  throw Error('Incomplete GPU Trend response. Keeping the last snapshot.');
}
// A missing or lagging card should not displace a more recent observation.
for (const old of previous) {
  if (cards[old.template]!==old.slug || Date.now()-Date.parse(old.date)>=7*86400000) continue;
  const i=rows.findIndex(row=>row.template===old.template);
  if (i<0) rows.push(old);
  else if (old.date>rows[i].date) rows[i]=old;
}
const order=Object.keys(cards);
rows.sort((a,b)=>order.indexOf(a.template)-order.indexOf(b.template));
await fs.writeFile(file,JSON.stringify({source:'https://gputrend.com/',currency:'USD',rows},null,2)+'\n');
console.log(rows.length+' daily low prices from GPU Trend');
