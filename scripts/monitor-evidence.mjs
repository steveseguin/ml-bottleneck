// Compare new runs with the released SDK before rebuilding any evidence.
import { readFile, writeFile, appendFile } from 'node:fs/promises';
import { loadApp } from '../tests/load-index-app.mjs';
import { createEngine, version } from '../dist/mlbottleneck-engine.mjs';

const [changes, output] = process.argv.slice(2);
if (!changes || !output) throw Error('Pass a snapshot change report and output path.');
const frozen = JSON.parse(await readFile(new URL('../dist/localmaxxing-snapshot.json', import.meta.url)));
const diff = JSON.parse(await readFile(changes));
const { hooks } = loadApp({ snapshot: frozen });
const peers = hooks.getGoldValidationRows();
const known = new Set(frozen.goldCases.map(r => r.id));
const sdk = createEngine({ snapshot: frozen });
const lab = sdk.evaluateLab({ xeProfiles: true });
const review = [], flags = [];
const score = (observed, expected) => Math.abs(100 * (expected / observed - 1));
function median(values) {
  const sorted = values.slice().sort((a,b) => a-b), n = sorted.length;
  return n ? (sorted[Math.floor(n/2)] + sorted[Math.ceil(n/2)-1])/2 : null;
}
const heldOut = [];
for (const row of diff.added) {
  if (known.has(row.id)) throw Error('The SDK has already seen an incoming run. Rebuild from the published snapshot.');
  known.add(row.id);
  const p = hooks.calculateGoldCaseProjection(row);
  if (!p) { review.push({ id: row.id, reason: 'Unmapped architecture or hardware' }); continue; }
  const { factor } = hooks.getPeerCorrection(p, peers);
  const expected = Math.min(p.latencyBoundTokS * .985, p.genericTokS * factor);
  heldOut.push({ id: row.id, model: row.presetKey, hardware: row.hardwareTemplate, runtime: row.runtimeKey,
    observed: p.observedTokS, expected, physical: p.physicalTokS, error: score(p.observedTokS, expected) });
}
const byRuntime = [...new Set(heldOut.map(row=>row.runtime))].map(runtime=>{
  const rows = heldOut.filter(r=>r.runtime===runtime);
  return {runtime, count:rows.length, medianError:median(rows.map(r=>r.error)),
    medianBias:median(rows.map(r=>100*(r.expected/r.observed-1)))};
});
heldOut.sort((a,b)=>b.error-a.error);
const baseline = median(peers.map(r => r.absoluteErrorPct));
const incoming = median(heldOut.map(r => r.error));
const violations = heldOut.filter(r => r.observed > r.physical * 1.05);
if (violations.length) flags.push(violations.length + ' new community runs exceed the physical estimate by over 5%.');
if (heldOut.length >= 10 && incoming > baseline + 5) flags.push('New sample median error rose by over 5 points. Check the mix of models and hardware.');
if (!diff.after.stats.benchmarkRunsScanned || !diff.after.stats.goldCases) throw Error('Empty community feed.');

// Only fetch public machine-readable files from the lab repository. The HTML
// is a source of configuration fields, never a script to run.
const root = 'https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/main/';
async function download(path) {
  const result = await fetch(root + path, { signal: AbortSignal.timeout(30000) });
  if (!result.ok) throw Error('Lab data unavailable (' + result.status + ')');
  return result.text();
}
const page = await download('index.html');
const links = [...new Set(page.match(/docs\/release-notes\/[\w.-]+-receipts\.json/g) || [])];
const sweeps = links.filter(s => /-sweep-receipts\.json$/.test(s));
const receipts = [], charts = [];
if (!sweeps.length) throw Error('No lab sweep files found. Check the feed format.');
for (const link of sweeps) {
  const packet = JSON.parse(await download(link));
  if (!packet.receipts?.length) throw Error('Empty lab sweep.');
  for (const run of packet.receipts) {
    for (const p of run.prompts || []) {
      const id = run.run_id + '/' + p.class;
      const rows = lab.rows.filter(r => r.id.endsWith('-' + run.lane + '@' + run.mode + '/' + p.class) &&
        r.runtime === 'arcane' && r.cards === run.expected?.tp && r.kvCacheDtype === run.expected.kv &&
        r.promptTokens === p.prefill_tokens && r.outputTokens === p.decode_tokens);
      const ref = rows[0];
      // Inkling's adaptive DFlash head was logged as mtp=7 in this sweep.
      const method = ref?.speculation?.method === 'dflash' && !(ref.model === 'inkling2_mini' &&
        link.endsWith('arcane-v1.6-sweep-receipts.json')) ? 'dflash2' : 'mtp';
      if (rows.length !== 1 || run.expected.spec !== method + '=' + ref.speculation?.tokens ||
          run.status !== 'ok' || p.status !== 'ok' || p.metadata_problems?.length || p.new_gpu_faults?.length ||
          !Number.isFinite(p.decode_tps) || p.decode_tps <= 0) {
        review.push({ id, reason: 'Check lab settings or run status', link });
        continue;
      }
      receipts.push({ id, reference: ref.id, observed: p.decode_tps, previous: ref.decodeTokS,
        expected: ref.expectedTokS, error: score(p.decode_tps, ref.expectedTokS),
        change: 100 * (p.decode_tps / ref.decodeTokS - 1) });
    }
  }
}
if (!receipts.length) throw Error('No comparable prompts in the lab feed.');
const slower = receipts.filter(r => r.change < -10);
if (slower.length) flags.push(slower.length + ' matching lab prompts dropped by over 10%.');
// Charts omit some run settings. Track them separately and never use them
// as peers or as precision-matched regressions.
for (const [, attrs, body] of page.matchAll(/<tr\s+([^>]*data-ml-model="[^"]+"[^>]*)>([\s\S]*?)<\/tr>/g)) {
  const d = Object.fromEntries([...attrs.matchAll(/data-ml-([\w-]+)="([^"]+)"/g)].map(m => [m[1],m[2]]));
  const observed = Number([...body.matchAll(/<td class="num r"[^>]*>\s*([\d.]+)\s*</g)].at(-1)?.[1]);
  const [method,tokens] = (d.spec || '').split(':');
  const id = [d.model,d.quant,d.runtime,d.cards,d.spec].join('/');
  try {
    if (![observed,+d.prompt,+d.output,+d.cards].every(n => Number.isFinite(n) && n>0) ||
        !Number.isInteger(+d.cards) || +d.cards>8 || !d.runtime || !d.hardware || !d.quant ||
        !method || (method !== 'none' && !(+tokens>0))) throw Error('Incomplete lab settings.');
    const request = { model:d.model, quantization:d.quant, runtime:d.runtime, hardware:{template:d.hardware,count:+d.cards},
      promptTokens:+d.prompt, outputTokens:+d.output, speculation:method==='none'?undefined:{method,tokens:+tokens} };
    const result = sdk.predict(request);
    const expected = result.ceiling.expectedTokensPerSecond;
    if (!(expected>0)) throw Error('Unavailable estimate.');
    charts.push({ id, request, observed, expected, error:score(observed,expected), warnings:result.warnings });
  } catch (error) { review.push({ id, reason:error.message }); }
}
if (!charts.length) throw Error('No projectable lab chart rows.');
const format = n => n == null ? 'n/a' : n.toFixed(1) + '%';
const summary = [
  '### Forecast review for SDK ' + version,
  'Community median absolute error was ' + format(baseline) + ' across ' + peers.length +
    ' published leave-one-out forecasts and ' + format(incoming) + ' across ' + heldOut.length + ' new runs.',
  diff.counts.changed + ' existing rows changed and ' + diff.counts.removed + ' left the sample.',
  'The B70 study covers ' + lab.rows.length + ' saved workloads. ' + receipts.length +
    ' linked prompts were comparable. ' + charts.length + ' chart rows were estimated separately with default KV and automatic placement.',
  review.length + ' unmatched records need review. See the attached report for per-run errors and other lab packets.',
  ...flags
].join('\n\n') + '\n';
await writeFile(output, JSON.stringify({version, generatedAt:new Date().toISOString(), flags, review,
  baseline, incoming, byRuntime, heldOut, violations, lab:lab.groups, receipts, charts, otherPackets:links.filter(l=>!sweeps.includes(l))},null,2));
console.log(summary);
if (process.env.GITHUB_STEP_SUMMARY) await appendFile(process.env.GITHUB_STEP_SUMMARY, summary);
for (const flag of flags) console.warn('::warning::' + flag);
