// Product IDs are candidates only. Read all prices and quantities from the store at refresh.
const products={
  'Memory Express': [
    'MX00133159','MX00132477','MX00132478','MX00132482','MX00133594','MX00134376',
    'MX00133160','MX00132450','MX00132896','MX00135708','MX00135012','MX00134133',
    'MX00134048','MX00132128','MX00135876','MX00133650','MX00137155','MX00134105',
    'MX00132601','MX00132383','MX00125008'
  ].map(id=>'https://www.memoryexpress.com/Products/'+id),
  'Canada Computers': [
    'powered-by-amd/279679/asus-dual-radeon-rx-9060-xt-16gb-gddr6-graphics-card-black-dual-rx9060xt-16g.html',
    'powered-by-amd/273994/sapphire-pulse-amd-radeon-rx-9060-xt-gaming-oc-16gb-gddr6-11350-03-20g.html',
    'powered-by-amd/241115/gigabyte-radeon-rx-7600-gaming-oc-8gb-gddr6-graphics-card-gv-r76gaming-oc-8gd.html',
    'powered-by-nvidia/268256/asus-rog-astral-geforce-rtx-5090-32gb-gddr7-oc-edition-quad-fan-rog-astral-rtx5090-o32g-gaming.html',
    'powered-by-nvidia/268151/asus-prime-geforce-rtx-5080-16gb-gddr7-prime-rtx5080-16g.html',
    'powered-by-nvidia/267146/asus-tuf-gaming-geforce-rtx-5080-16gb-gddr7-oc-edition-tuf-rtx5080-o16g-gaming.html',
    'powered-by-nvidia/268300/asus-prime-geforce-rtx-5070-12gb-gddr7-graphics-card-prime-rtx5070-12g.html',
    'powered-by-nvidia/268301/prime-geforce-rtx-5070-oc-edition-12gb-gddr7-prime-rtx5070-o12g.html',
    'powered-by-nvidia/269555/msi-geforce-rtx-5070-12g-ventus-2x-oc-12gb-gddr7-rtx-5070-12g-ventus-2x-oc.html',
    'powered-by-nvidia/271323/msi-geforce-rtx-5060-ti-8g-gaming-oc-gddr7-double-fans-rtx-5060-ti-8g-gaming-oc.html',
    'powered-by-nvidia/273070/asus-dual-geforce-rtx-5060-ti-8gb-gddr7-oc-edition-dual-rtx5060ti-o8g.html'
  ].map(path=>'https://www.canadacomputers.com/en/'+path),
  'Best Buy': [
    'nvidia-geforce-rtx-5090-32gb-gddr7-video-card/18931348',
    'asus-tuf-gaming-geforce-rtx-5090-32gb-gddr7-video-card/18969272',
    'nvidia-geforce-rtx-5080-16gb-gddr7-video-card/18931347',
    'asus-prime-nvidia-geforce-rtx-5080-16gb-video-card/18971064',
    'nvidia-geforce-rtx-5070-12gb-gddr7-video-card/19193219',
    'pny-geforce-rtx-5070-oc-12gb-gddr7-video-card/18934175',
    'asus-prime-geforce-rtx-5070-12gb-gddr7-video-card/19190987',
    'sapphire-pulse-amd-radeon-rx-9070-xt-16gb-gddr6-video-card/19206253',
    'sapphire-nitro-amd-radeon-rx-9070-16gb-gddr6-video-card/19206252',
    'asus-dual-geforce-rtx-5060-ti-oc-16gb-gddr7-video-card/19328243',
    'asus-prime-geforce-rtx-5060-ti-16gb-gddr7-video-card/19272286',
    'pny-geforce-rtx5060-ti-oc-dual-fan-8gb-gddr7-video-card/19291457',
    'asus-prime-rtx-5070-ti-oc-16gb-gddr7-video-card/19198422',
    'msi-geforce-rtx-5070-ti-gaming-trio-oc-16gb-gddr7-video-card/19322728'
  ].map(path=>'https://www.bestbuy.ca/en-ca/product/'+path)
};

const dollars=s=>Number(s?.replaceAll(',',''));
const compact=s=>s.replace(/\s+/g,' ').trim();

// Vuugo's in-stock category contains several pages. Compare the lowest board
// per chip to the corresponding product ID, price and active buy button.
async function sampleVuugo({readPage,identify,add,unavailableStore}) {
  const base='https://www.vuugo.com';
  const cards=new Map();
  for (let page=1;page<=6;page++) {
    const html=await readPage(base+'/category/video-cards-563/?instock=true'+(page===1?'':'&page='+page));
    if (!html?.includes('id="category-product-grid"')) {
      if (page===1) return unavailableStore('Vuugo','CAD');
      break;
    }
    for (const row of html.split('<div class="product-wrap mb-2">').slice(1)) {
      if (!row.includes('<div class="in-stock">In Stock</div>')) continue;
      const path=row.match(/href="(\/product\/[a-z0-9-]+\/)"/)?.[1];
      const id=row.match(/data-product-id="(\d+)"/)?.[1];
      const title=row.match(/<h3 class="product-name">\s*<a [^>]*>([^<]+)<\/a>/)?.[1];
      const amount=dollars(row.match(/<ins class="new-price">\$([\d,]+\.\d\d)</)?.[1]);
      const key=identify(title);
      if (key && path && id && amount && (!cards.has(key) || cards.get(key).amount>amount))
        cards.set(key,{url:base+path,amount,id});
    }
    if (!html.includes('instock=true&amp;page='+(page+1)+'"')) break;
  }
  for (const [key,card] of cards) {
    const html=await readPage(card.url);
    if (!html) continue;
    const title=html.match(/<h1 class="product-name">([^<]+)<\/h1>/)?.[1];
    const panel=html.match(/id="product-availability"[\s\S]*?<button [^>]*id="cart-button"[^>]*>[\s\S]*?<\/button>/)?.[0];
    const buy=panel?.match(/<button [^>]*id="cart-button"[^>]*>[\s\S]*?<\/button>/)?.[0];
    if (identify(title)!==key || !panel?.includes('<span class="in-stock">In Stock</span>') ||
        !buy?.includes('data-product-id="'+card.id+'"') || !buy.includes('data-should-disable="False"') ||
        !buy.includes('Add to Cart') || /disabled|hidden|back.?order|pre.?order/i.test(buy)) continue;
    const price=panel.match(/class="product-price(?: promo)?">\s*(?:<div>)?\$([\d,]+\.\d\d)</);
    if (dollars(price?.[1])===card.amount) add('Vuugo','CAD',card.url,title,card.amount,key);
  }
}

// Require one unambiguous current price. Never choose from variants or
// financing payments when the product panel doesn't give a single price.
function onePrice(panel) {
  if (/\/\s*(?:mo|month)|per month|(?:save|from)\s*\$/i.test(panel)) return;
  const amounts=new Set([...panel.matchAll(/\$\s*([\d,]+\.\d\d)\b/g)].map(m=>dollars(m[1])));
  return amounts.size===1 ? [...amounts][0] : undefined;
}

export function canadianOffer(store,url,text) {
  const panel=compact(text);
  const cap=panel.match(/\bLimit\s+(\d+)\s+per (?:customer|household|order)/i);
  const limit=cap ? Number(cap[1]) : Infinity;
  if (!limit) return;
  let amount,stock;
  if (store==='Memory Express') {
    if (panel.match(/\bSKU\s+(MX\d+)\b/i)?.[1]!==url.split('/').pop()) return;
    const purchase=panel.match(/\bOnly\s*\$\s*([\d,]+\.\d\d)\s*Qty:\s*(?:\d+\s*)?Add to Cart\b/i);
    // Store pickup, "Usually ships", backorders and zero online units do not qualify.
    const online=panel.match(/\bOnline Store:\s*([1-9]\d*\+?)\s*(?:\(|Store Info|Phone:|$)/i);
    if (!purchase || !online) return;
    amount=dollars(purchase[1]);
    stock=online[1];
  } else if (store==='shopRBC') {
    const pid=url.split('=').pop();
    const warehouse=panel.match(/National Warehouse \(Shipping Availability\):\s*Quantity:\s*([1-9]\d*)\s+Product # Manufacturer # UPC # Status (\d+) .{1,110}? Active\b/i);
    if (!warehouse || warehouse[2]!==pid || !panel.includes('All Prices are in Canadian Funds')) return;
    const price=panel.match(/Price: \$([\d,]+\.\d\d) Manufacturer:.{1,650}?Qty: Add To Cart Availability/i);
    if (!price) return;
    stock=warehouse[1];
    amount=dollars(price[1]);
  } else if (store==='Canada Computers') {
    const order=panel.split('Check Other Stores')[0];
    const online=panel.match(/\bOnline\s+([1-9]\d*\+?)(?=\s|$)/i);
    if (!online || !/Delivery\s+Available to Ship\b/i.test(order) || !/Add to cart|Buy Now/i.test(order) ||
        /back.?order|pre.?order|in.store only|pickup only|sold out online/i.test(order)) return;
    const main=order.split(/OPEN BOX|Free Shipping|Add to cart|Buy Now|Availability/i)[0];
    amount=onePrice(main);
    stock=online[1];
  } else if (store==='Best Buy') {
    const order=panel.split(/What you need to know|Product Details|Not available for pickup/i)[0];
    if (order.match(/Web Code:\s*(\d+)/i)?.[1]!==url.split('/').pop() || !/Sold and shipped by Best Buy(?:\s|$)/i.test(order) ||
        !/Available to ship\b.{0,160}?Add to Cart/i.test(order) ||
        /not available to ship|unavailable to ship|sold out online|pre.?order|back.?order|marketplace/i.test(order)) return;
    amount=onePrice(order.split(/Available to ship/i)[0]);
  }
  if (!amount) return;
  return {amount,limit:Number.isFinite(limit)?limit:undefined,stock};
}

// shopRBC replaces its shipping estimate with warehouse counts after loading.
// Use those counts to find candidates, then check the product page separately.
async function shopRBCProducts(page,visit,identify) {
  const cards=new Map();
  for (const query of ['arc pro','rtx 5070','rtx 5060','rtx 5080','rtx 5090','rtx 3060','rx 9070','rx 9060','r9700','rtx pro 5000','rtx pro 6000']) {
    if (!await visit('https://www.shoprbc.com/ca/shop/searchResults.php?keywords='+query.replaceAll(' ','+'))) continue;
    await page.locator('[id^="availability_"]').filter({hasText:/Quantity:/}).first().waitFor({timeout:3500}).catch(()=>{});
    const rows=await page.locator('td.listingData a[href^="/ca/shop/product_details.php?pid="]').evaluateAll(links=>
      links.map(a=>({url:a.href,title:a.innerText,row:a.closest('tr').innerText})));
    for (const {url,title,row} of rows) {
      if (!/^https:\/\/www\.shoprbc\.com\/ca\/shop\/product_details\.php\?pid=\d+$/.test(url)) continue;
      const key=identify(title);
      const price=row.match(/Quantity:\s*[1-9]\d*\s+\$([\d,]+\.\d\d)/);
      const amount=dollars(price?.[1]);
      if (key && amount && (!cards.has(key) || cards.get(key).amount>amount)) cards.set(key,{url,amount});
    }
  }
  return [...cards.values()].map(c=>c.url);
}

async function sampleStore(browser,store,{add,identify,deadline,unavailableStore}) {
  const page=await browser.newPage();
  const rbc=store==='shopRBC';
  let read=0;
  async function visit(url) {
    if (Date.now()>deadline-30000) throw Error('Sampling window ended');
    await new Promise(resolve=>setTimeout(resolve,800));
    const response=await page.goto(url,{waitUntil:'domcontentloaded',timeout:11000});
    if ([403,429].includes(response.status())) throw Error('HTTP '+response.status());
    if ([404,410].includes(response.status())) read++;
    if (!response.ok() || page.url()!==url) return false;
    const headers=response.headers();
    if (!(Math.abs(Date.now()-Date.parse(headers.date))<86400000) || Number(headers.age)>=86400) return false;
    return true;
  }
  try {
    await page.route('**/*',route=>{
      const type=route.request().resourceType();
      if (['image','font','media'].includes(type)) return route.abort();
      return route.continue();
    });
    const urls=rbc ? await shopRBCProducts(page,visit,identify) : products[store];
    // A catalog with no shippable items must not restore old warehouse stock.
    if (rbc && !urls.length) read++;
    for (const url of urls) {
      if (!await visit(url)) continue;
      if (rbc) await page.locator('#availability_0').filter({hasText:/Quantity:/}).waitFor({timeout:3500}).catch(()=>{});
      const title=rbc ? (await page.title()).replace(/^shopRBC\.com :: /,'') :
        await page.locator('h1').first().innerText({timeout:3000}).catch(()=>'');
      if (!title) continue;
      read++;
      const key=identify(title);
      if (!key || /gaming pc|gaming desktop|\bPSU\b/i.test(title)) continue;
      const buy=page.locator('button:visible,a:visible,[role="button"]:visible').filter({hasText:/^\s*(?:Add to Cart|Buy Now)\s*$/i})
        .or(page.locator('input[type=submit][value="Add to Cart" i]:visible')).first();
      if (!await buy.isEnabled({timeout:1500}).catch(()=>false)) continue;
      const body=compact(await page.locator('body').innerText());
      const start=rbc ? 0 : body.indexOf(compact(title));
      if (start<0) continue;
      const offer=canadianOffer(store,url,body.slice(start));
      if (offer) add(store,'CAD',url,title,offer.amount,key,undefined,offer.limit,offer.stock);
    }
  } catch (error) {
    console.warn(store,error.message.split('\n')[0]);
  } finally {
    await page.close();
    if (!read) unavailableStore(store,'CAD');
  }
}

export async function sampleCanadianStores(options) {
  try { await sampleVuugo(options); }
  catch (error) { console.warn('Vuugo',error.message); }
  const stores=[...Object.keys(products),'shopRBC'];
  let browser;
  try {
    const {chromium}=await import('@playwright/test');
    browser=await chromium.launch({channel:'chrome',args:['--renderer-process-limit=2','--num-raster-threads=2']});
    for (const store of stores) await sampleStore(browser,store,options);
  } catch (error) {
    console.warn('Canadian store browser:',error.message.split('\n')[0]);
    if (!browser) for (const store of stores) options.unavailableStore(store,'CAD');
  } finally {
    await browser?.close();
  }
}
