// Prices come exclusively from each store's own product page. Category pages
// only identify candidates. A quote must pass both stock and purchase checks.
import fs from 'node:fs/promises';
import { createEngine } from '../dist/mlbottleneck-engine.mjs';
import { sampleCanadianStores } from './canadian-prices.mjs';

const hardware=new Map(createEngine().listHardware().map(d=>[d.key,d.memoryGB]));
const cent='https://www.centralcomputer.com/all-products/hardware/video-cards.html';
const mem='https://www.memoryc.com/computer-components/gpu-graphics-cards/c-158';
const checkedAt=new Date().toISOString();
const deadline=Date.now()+360000;
const blocked=new Set();
const unavailable=new Set();
const rowsByGPU=new Map();
const file=new URL('../data/gpu-prices.json',import.meta.url);
const previous=await fs.readFile(file,'utf8').then(JSON.parse).catch(()=>null);

// A store outage is different from a product being removed or sold out.
// Keep only previously checked quotes, with their original expiry.
function unavailableStore(store,currency) {
  unavailable.add(store+':'+currency);
  console.warn(store,currency,'unavailable. No quotes from this store were renewed.');
}

function keepUnexpired() {
  if (previous?.source!=='retailer-pages' || !Array.isArray(previous.rows)) return;
  for (const row of previous.rows) {
    if (hardware.get(row.template)!==row.memoryGB) continue;
    for (const offer of row.offers) {
      if (!unavailable.has(offer.store+':'+row.currency)) continue;
      const sampled=offer.checkedAt ?? previous.checkedAt;
      const age=Date.now()-Date.parse(sampled);
      if (!(age>=0 && age<36*3600000)) continue;
      if (offer.validUntil && !(Date.parse(offer.validUntil+'T23:59:59.999Z')>Date.now())) continue;
      const id=row.currency+':'+row.template;
      if (!rowsByGPU.has(id)) rowsByGPU.set(id,{...row,offers:[]});
      const offers=rowsByGPU.get(id).offers;
      if (!offers.some(o=>o.store===offer.store)) offers.push({...offer,checkedAt:sampled});
    }
  }
}

async function readPage(url,headers) {
  const host=new URL(url).hostname;
  if (blocked.has(host) || Date.now()>=deadline) return;
  await new Promise(resolve=>setTimeout(resolve,700));
  try {
    const response=await fetch(url,{headers,redirect:'manual',signal:AbortSignal.timeout(8000)});
    if (response.status===429 || response.status===403) {
      blocked.add(host);
      console.warn(host,'unavailable. Skipping its remaining offers.');
    }
    const date=Date.parse(response.headers.get('date'));
    if (!response.ok || response.url!==url || !(Math.abs(Date.now()-date)<86400000) ||
        Number(response.headers.get('age'))>=86400) return;
    return (await response.text()).replace(/<!--[\s\S]*?-->/g,'');
  } catch (error) { console.warn(host,error.message); }
}

function availableCards(offer) {
  return Math.min(offer.limit??Infinity, offer.stock ? parseInt(offer.stock,10) : Infinity);
}

function add(store,currency,url,title,amount,template=identify(title),validUntil,limit,stock) {
  if (!template || !Number.isFinite(amount) || amount<1 || amount>100000) return;
  const id=currency+':'+template;
  if (!rowsByGPU.has(id)) rowsByGPU.set(id,{template,currency,memoryGB:hardware.get(template),offers:[]});
  const {offers}=rowsByGPU.get(id);
  const offer={store,url,title:title.trim().replace(/\s+/g,' '),amount,validUntil,limit,stock};
  const index=offers.findIndex(o=>o.store===store);
  if (index<0) offers.push(offer);
  else if (offers[index].amount>amount ||
      (offers[index].amount===amount && availableCards(offers[index])<availableCards(offer))) offers[index]=offer;
}

// Match the product title and capacity, including suffixes which change the chip.
function identify(title) {
  if (!title || /notebook|laptop|water block|waterblock|external gpu|bundle|renewed|open.box|refurb|pre.?owned|\bused\b|backplate only|server edition|RTX PRO \d+ SFF/i.test(title)) return;
  const name=title.toUpperCase().replace(/[™®]/g,'').replace(/[\s-]/g,'');
  const sizes=[...new Set([...title.matchAll(/\b(\d{1,2})\s*GB\b/gi)].map(m=>Number(m[1])))];
  if (sizes.length!==1) return;
  const gb=sizes[0];
  let key;
  const pro=name.match(/RTXPRO(4000|4500|5000|6000)/);
  const rtx=name.match(/RTX(\d{4})(TI)?(SUPER)?/);
  const rx=name.match(/RX(\d{4})(XTX|XT|GRE)?/);
  const arc=title.toUpperCase().match(/ARC[\s-]*(PRO)?[\s-]*([AB]\d{2,3})\b/);
  if (pro && name.includes('BLACKWELL') && !name.includes('SFF')) {
    key='RTX PRO '+pro[1]+' Blackwell'+(name.includes('MAXQ')?' Max-Q':gb===72?' 72GB':'');
  } else if (rtx) {
    key='RTX '+rtx[1]+(rtx[2]?' Ti':'')+(rtx[3]?' Super':'');
    if (key==='RTX 5060 Ti') key+=' '+gb+'GB';
  } else if (rx) key='RX '+rx[1]+(rx[2]?' '+rx[2]:'');
  else if (arc) key=(arc[2]==='A380'?'':'Intel ')+'Arc '+(arc[1]?'Pro ':'')+arc[2];
  else if (name.includes('R9700')) key='AMD Radeon AI PRO R9700';
  if (key && hardware.get(key)===gb) return key;
}

function centralRows(html) {
  const cards=[];
  for(const item of html.split('<li class="item product product-item">').slice(1)){
    if (!item.includes('title="Add to Cart"') || /Compliance Approval Required|Unavailable Online|<label>Special Order|Out of Stock/i.test(item)) continue;
    const url=item.match(/href="(https:\/\/www\.centralcomputer\.com\/[a-z0-9-]+\.html)"/)?.[1];
    const title=item.match(/class="product-item-link"[^>]*>([\s\S]*?)<\/a>/)?.[1].trim();
    const amount=Number(item.match(/id="product-price-\d+"\s+data-price-amount="([0-9.]+)"/)?.[1]);
    if (url && amount && title) cards.push({url,title,amount});
  }
  return cards;
}
function memoryRows(html) {
  const data=html.split('"productList":')[1]?.split(',"categoryName":')[0];
  return (data?JSON.parse(data):[]).filter(r=>r.sellable && !r.buyButtonDisabled && r.stock?.available && r.stock.stockMessage==='IN STOCK' &&
     /^https:\/\/www\.memoryc\.com\/\d+-[a-z0-9-]+\.html$/.test(r.href))
    .map(r=>({url:r.href,title:r.title,amount:Number(r.sellingPriceBig+'.'+r.sellingPriceSmall)}));
}

function productData(html) {
  for (const [,json] of html.matchAll(/<script[^>]*type="application\/ld\+json"[^>]*>([\s\S]*?)<\/script>/gi)) {
    let data;
    try { data=JSON.parse(json); } catch { continue; }
    if (data?.['@type']==='Product') return data;
  }
}

function checkProduct(html,card,country) {
  const product=productData(html);
  const offer=product?.offers;
  const currency=country==='CA'?'CAD':'USD';
  const template=identify(product?.name);
  if (!template || template!==identify(card.title) || !/\/InStock$/.test(offer?.availability) ||
      offer.priceCurrency!==currency || (offer.priceValidUntil && offer.priceValidUntil<checkedAt.slice(0,10))) return;
  const amount=Math.round(Number(offer.price)*100)/100;
  if (card.url.startsWith('https://www.centralcomputer.com/')) {
    const button=html.match(/<button\b[^>]*id="product-addtocart-button"[^>]*>/i)?.[0];
    const price=html.match(/id="product-price-\d+"\s+data-price-amount="([\d.]+)"\s+data-price-type="finalPrice"/)?.[1];
    if (!button || !button.includes('title="Add to Cart"') || /disabled|hidden/i.test(button) ||
        !html.includes('property="product:availability" content="in stock"') || offer.url!==card.url ||
        /Unavailable Online|In.Store Only|In.Store Pickup Only|Compliance Approval Required/i.test(html) ||
        Number(price)!==amount || card.amount!==amount) return;
    add('Central Computers',currency,card.url,product.name,amount);
  } else {
    const destination=offer.shippingDetails?.shippingDestination?.addressCountry;
    if (!html.includes('rel="canonical" href="'+card.url+'"') || !/\/NewCondition$/.test(offer.itemCondition) ||
        !html.includes('<span class="flag '+country.toLowerCase()+'">') || (destination && destination!==country)) return;
    const panel=html.match(/id="stockContainer"[\s\S]{1,2500}?<\/form>/)?.[0];
    if (!panel || !/id="stockText">\s*[1-9]\d* IN STOCK\s*</.test(panel) ||
        !panel.includes('id="productBuyButton"') || !/<input [^>]*type="submit"[^>]*value="Add to cart"/i.test(panel) ||
        /disabled|display:\s*none|back.?order|pre.?order/i.test(panel)) return;
    const price=panel.match(/id="productPrice">\s*(CA)?\$([\d,]+\.\d{2})\s*</);
    if (!price || (price[1]?'CA':'US')!==country) return;
    // Some regional prices round up a cent in JSON-LD. Use the visible price by the Buy button.
    const displayed=Number(price[2].replaceAll(',',''));
    if (Math.abs(Math.round(displayed*100)-Math.round(amount*100))>1) return;
    add('MemoryC',currency,card.url,product.name,displayed,template,offer.priceValidUntil);
  }
}

// Follow the storefront's country selector in an isolated, anonymous visit.
// Check currency and shipping destination again on each individual listing.
async function selectCountry(country,first) {
  const jar=new Map();
  function update(response) {
    for (const header of response.headers.getSetCookie()) {
      const pair=header.split(';')[0];
      jar.set(pair.split('=')[0],pair);
    }
  }
  const headers=()=>({cookie:[...jar.values()].join('; ')});
  update(first);
  const form=new URLSearchParams({form_action:'https://www.memoryc.com/currency.php',country_currency:country,currency_redirect:mem});
  const post=await fetch('https://www.memoryc.com/f_post.php',{headers:headers(),method:'POST',body:form,redirect:'manual',signal:AbortSignal.timeout(7500)});
  const target=new URL(post.headers.get('location')||'',mem);
  if (![302,303].includes(post.status) || target.href!=='https://www.memoryc.com/currency.php')
    throw Error('MemoryC '+country+' selection failed (HTTP '+post.status+')');
  update(post);
  const change=await fetch('https://www.memoryc.com/currency.php',{headers:headers(),redirect:'manual',signal:AbortSignal.timeout(7500)});
  update(change);
  return headers();
}

async function sampleMemory(country) {
  const currency=country==='CA'?'CAD':'USD';
  try {
    const first=await fetch(mem,{redirect:'manual',signal:AbortSignal.timeout(8000)});
    if (!first.ok) throw Error('MemoryC catalog HTTP '+first.status);
    const home=await first.text();
    const flag='<span class="flag '+country.toLowerCase()+'">';
    const headers=home.includes(flag)?undefined:await selectCountry(country,first);
    const start=headers?await readPage(mem,headers):home;
    if (!start?.includes(flag)) throw Error('MemoryC did not return the '+country+' storefront');
    await sampleCatalog(mem,memoryRows,17,country,headers,start);
  } catch (error) {
    console.warn(error.message);
    unavailableStore('MemoryC',currency);
  }
}

async function sampleCatalog(base,parse,pages,country,headers,start) {
  const cards=new Map();
  for (let i=1;i<=pages;i++) {
    const url=base+(i===1?'':base===cent?'?p='+i:'/p-'+i);
    const html=i===1 && start?start:await readPage(url,headers);
    if (!html && i===1) return unavailableStore('Central Computers','USD');
    if (!html) break;
    for(const card of parse(html)) {
      if (identify(card.title) && card.amount>0) cards.set(card.url,card);
    }
  }
  const counts=new Map();
  for (const card of [...cards.values()].sort((a,b)=>a.amount-b.amount)) {
    const key=identify(card.title);
    const count=counts.get(key)||0;
    if (count>=2) continue;
    counts.set(key,count+1);
    const html=await readPage(card.url,headers);
    if (html) checkProduct(html,card,country);
  }
}

async function sampleCDW(domain,currency) {
  const base='https://www.cdw.'+domain;
  const catalog=base+'/category/computer-accessories/computer-components/graphic-cards/?akr=0&w=AA4&SortBy=BestMatch&ln=0';
  const seen=new Set();
  for (let page=1;page<=3;page++) {
    const html=await readPage(catalog+(page>1?'&pcurrent='+page:''));
    if (!html && page===1) return unavailableStore('CDW',currency);
    if (!html) break;
    const paths=[...html.matchAll(/href="(\/product\/[a-z0-9-]+\/\d+)"/gi)].map(m=>m[1]);
    for (const path of new Set(paths)) {
      if (seen.has(path) || !/rtx-?(?:50|30)|arc-pro|rtx-pro|rx-?90|b60|b70|r9700/.test(path)) continue;
      seen.add(path);
      const url=base+path;
      const item=await readPage(url);
      if (!item || !item.includes('data-stockstatus="In Stock"') ||
          !/ProductInventory\.InventoryAvailability" type="hidden" value="In Stock"/.test(item)) continue;
      const buy=item.match(/<input [^>]*value="Add to Cart"[^>]*id="add-to-cart-new"[^>]*>/i)?.[0];
      if (!buy || /disabled|hidden/.test(buy) || !buy.includes('data-edc="'+path.split('/').pop()+'"')) continue;
      const title=item.match(/<h1[^>]*>([^<]+)<\/h1>/i)?.[1];
      const price=item.match(/content="([\d.]+)" data-priceValue="\1">\$([\d,]+\.\d\d)</);
      if (!price || Number(price[1])!==Number(price[2].replaceAll(',',''))) continue;
      add('CDW',currency,url,title,Number(price[1]));
    }
  }
}

// Reference board pages. Prices, model, memory and stock are read at refresh.
const bhProducts=[
  '1771674-REG/msi_g3050v2xxs8c_rtx_3050_ventus_2x.html',
  '1952297-REG/asus_dual_rtx5060ti_o16g_dual_geforce_rtx_5060.html',
  '1896299-REG/pny_vcg5060t16tfxxpb1_o_geforce_rtx_5060_ti.html',
  '1875968-REG/asus_prime_rtx5070ti_o16ging_geforce_rtx_5070_ti.html',
  '1906260-REG/asus_tuf_rtx5070ti_o16g_white_gaming_tuf_gaming_geforce_rtx.html',
  '1874643-REG/pny_vcg5070t16tfxpb1_o_geforce_rtx_5070_ti.html',
  '1875458-REG/msi_g5080_16gtcw_geforce_rtx_5080_gaming.html',
  '1875465-REG/msi_g5090_32gtc_geforce_rtx_5090_gaming.html',
  '1915620-REG/intel_33p6peb0bb_arc_pro_b50_graphics.html',
  '1959142-REG/intel_33p01ib0bb_arc_pro_b70_32gb.html',
  '1900328-REG/asus_prime_rx9060xt_o16g_radeon_rx_9060_xt.html',
  '1872844-REG/asus_prime_rx9070xt_o16g_radeon_rx_9070_xt.html',
  '1938761-REG/nvidia_900_5g147_2270_000_01_rtx_pro_4000_blackwell.html',
  '1898511-REG/pny_vcnrtxpro4000b_pb_nvidia_rtx_pro_4000.html',
  '1898512-REG/pny_vcnrtxpro4500b_pb_nvidia_rtx_pro_4500.html',
  '1943539-REG/nvidia_900_5g153_2250_000_01_rtx_pro_5000_blackwell.html',
  '1898513-REG/pny_vcnrtxpro5000b_pb_nvidia_rtx_pro_5000.html',
  '1980031-REG/pny_vcnrtxpro5000b72_pb_nvidia_rtx_pro_5000.html',
  '1895189-REG/nvidia_900_5g153_2200_000_rtx_pro_6000_blackwell.html',
  '1898469-REG/pny_vcnrtxpro6000bq_pb_nvidia_rtx_pro_6000.html',
  '1895402-REG/nvidia_900_5g144_2200_000_rtx_pro_6000_blackwell.html',
  '1872330-REG/asus_tuf_rtx5080_o16g_gaming_geforce_rtx_5080_tuf.html',
  '1874646-REG/pny_vcg508016tfxxpb1_o_nvidia_geforce_rtx_5080.html'
];
// Accept a current price only from the main purchase panel for this GPU.
function checkBH(url,title,details) {
  const capacity=details.match(/(\d+)\s*GB of (?:ECC )?GDDR\d/i)?.[1];
  const panel=details.match(/\b(In Stock|Out of Stock|Back-Ordered|Preorder|Discontinued)\b.{0,600}/i)?.[0];
  if (!capacity || !panel || !/^In Stock\b/i.test(panel) || !/\bAdd to Cart\b/i.test(panel) ||
      /store.only|pickup.only|unavailable|back.?order|pre.?order/i.test(panel)) return;
  const price=panel.match(/\$\s*([\d,]+\.\d\d)\b/);
  if (price) add('B&H','USD',url,title,Number(price[1].replaceAll(',','')),identify(title+' '+capacity+'GB'));
}

async function sampleBH() {
  for (const path of bhProducts) {
    const url='https://www.bhphotovideo.com/c/product/'+path;
    const html=await readPage(url);
    if (!html && path===bhProducts[0] && blocked.has('www.bhphotovideo.com')) return unavailableStore('B&H','USD');
    if (!html) continue;
    const title=html.match(/<h1\b[^>]*>([\s\S]*?)<\/h1>/i)?.[1]?.replace(/<[^>]*>/g,'').trim();
    if (!title) continue;
    const text=html.replace(/<(script|style)\b[^>]*>[\s\S]*?<\/\1>/gi,' ')
      .replace(/<[^>]*>|&nbsp;/g,' ').replace(/\s+/g,' ');
    const details=text.slice(text.indexOf(title),text.indexOf(title)+3200);
    if (/<button\b(?![^>]*(?:disabled|hidden))[^>]*>(?:(?!<\/button>)[\s\S]){0,500}?Add to Cart/i.test(html))
      checkBH(url,title,details);
  }
}

// First-party Canadian listings. Marketplace sellers and unconfirmed stock are excluded.
const neweggCanada=[
  'msi-rtx-5090-32g-ventus-3x-oc-geforce-rtx-5090-32gb-graphics-card/p/N82E16814137920',
  'asus-tuf-gaming-tuf-rtx5090-o32g-gaming-geforce-rtx-5090-32gb-graphics-card-triple-fans/p/N82E16814126753',
  'asrock-challenger-b580-cl-12go-arc-b580-12gb-graphics-card-double-fans/p/N82E16814930131',
  'yeston-rx9060xt-radeon-rx-9060-xt-16gb-graphics-card-triple-fans/p/N82E16814980004',
  'gigabyte-gv-r9070gaming-oc-16gd-radeon-rx-9070-16gb-graphics-card-triple-fans/p/N82E16814932752',
  'gigabyte-gv-n506tgaming-oc-8gd-geforce-rtx-5060-ti-8gb-graphics-card-triple-fans/p/N82E16814932793',
  'asrock-b70-ct-intel-arc-pro-b70-32gb-graphics-card/p/N82E16814930149',
  'asrock-intel-arc-pro-b60-24gb-graphics/p/N82E16814930148',
  'intel-arc-pro-b50-16gb-workstation-sff-graphics-card/p/N82E16814883007',
  'asrock-creator-r9700-ct-radeon-ai-pro-r9700-32gb-graphics-card/p/N82E16814930143',
  'asrock-challenger-rx9070xt-cl-16g-radeon-rx-9070-xt-16gb-graphics-card-triple-fans/p/N82E16814930145',
  'asrock-challenger-rx9060xt-cl-16go-radeon-rx-9060-xt-16gb-graphics-card-double-fans/p/N82E16814930140',
  'asrock-challenger-rx7600-cl-8go-radeon-rx-7600-8gb-graphics-card-double-fans/p/N82E16814930093',
  'msi-rtx-5080-16g-ventus-3x-oc-geforce-rtx-5080-16gb-graphics-card/p/N82E16814137930',
  'gigabyte-windforce-gv-n507twf3oc-16gd-geforce-rtx-5070-ti-16gb-graphics-card-triple-fans/p/N82E16814932771',
  'asus-geforce-rtx-5070-graphics-card/p/N82E16814126825',
  'gigabyte-windforce-gv-n506twf2oc-16gd-geforce-rtx-5060-ti-16gb-graphics-card-double-fans/p/N82E16814932790',
  'msi-rtx-3060-ventus-2x-12g-oc-geforce-rtx-3060-12gb-graphics-card-double-fans/p/N82E16814982013',
  'msi-rtx-3050-ventus-2x-xs-8g-oc-geforce-rtx-3050-8gb-graphics-card-double-fans/p/N82E16814137810'
];
async function sampleNeweggCanada() {
  for (const path of neweggCanada) {
    const url='https://www.newegg.ca/'+path;
    const html=await readPage(url);
    if (!html && path===neweggCanada[0] && blocked.has('www.newegg.ca')) return unavailableStore('Newegg','CAD');
    if (!html) continue;
    const product=productData(html);
    const offer=product?.offers;
    if (offer?.priceCurrency!=='CAD' || !/\/InStock$/.test(offer.availability) ||
        !/\/NewCondition$/.test(offer.itemCondition) || !identify(product.name)) continue;
    const text=html.replace(/<(script|style)\b[^>]*>[\s\S]*?<\/\1>/gi,' ')
      .replace(/<[^>]*>|&nbsp;/g,' ').replace(/\s+/g,' ');
    const panel=text.match(/\$([\d,]+)\s*\.\s*(\d\d)[^$]{0,350}?Limit (\d+) per customer.{0,90}?Add to cart\s+(?:Add to PC build list\s+)?(?:Ships from United States\.\s+)?Sold by Newegg\s+Shipped by Newegg\b/i);
    if (!panel || !/<button\b(?![^>]*(?:disabled|hidden))[^>]*>\s*Add to cart/i.test(html)) continue;
    const amount=Number(panel[1].replaceAll(',','')+'.'+panel[2]);
    const limit=Number(panel[3]);
    if (amount===Number(offer.price) && limit>0)
      add('Newegg','CAD',url,product.name,amount,identify(product.name),offer.priceValidUntil,limit);
  }
}

async function sample(...sources) {
  for (const source of sources) {
    try { await source(); } catch (error) { console.warn(error.message); }
  }
}

// Each retailer is sampled sequentially. Only one browser tab at a time.
await Promise.all([
  sample(()=>sampleCatalog(cent,centralRows,3,'US'),sampleBH,()=>sampleCDW('com','USD'),()=>sampleCDW('ca','CAD')),
  sample(()=>sampleMemory('US'),()=>sampleMemory('CA'),sampleNeweggCanada),
  sample(()=>sampleCanadianStores({add,identify,readPage,unavailableStore,deadline}))
]);
if (!rowsByGPU.size || Date.now()>=deadline) throw Error('No complete retail sample. Previous prices will expire.');
keepUnexpired();
const rows=[...rowsByGPU.values()].sort((a,b)=>a.currency.localeCompare(b.currency) || a.template.localeCompare(b.template));
for (const row of rows) row.offers.sort((a,b)=>a.amount-b.amount || a.store.localeCompare(b.store));
await fs.writeFile(file,JSON.stringify({source:'retailer-pages',checkedAt,rows},null,2)+'\n');
console.log(rows.length+' regional GPU prices, '+rows.reduce((n,r)=>n+r.offers.length,0)+' store offers');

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
