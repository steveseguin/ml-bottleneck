"""Collect public model descriptors only. Requires requests. Never fetch a weight URL here."""
import argparse
from datetime import datetime, timezone
import json
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[1]
HUB = 'https://huggingface.co'
gate = threading.Lock()
resume = 0.


def valid_id(repo):
    return bool(re.fullmatch(r'[\w.-]+/[\w.-]+', repo, re.ASCII)) and '..' not in repo


def cached(path, url, refresh=False):
    """Bound actual bytes as well as Content-Length. Never cache a partial response."""
    if path.is_file() and not refresh:
        return json.loads(path.read_bytes())
    global resume
    for attempt in range(4):
        while True:
            with gate:
                left = resume - time.monotonic()
            if left <= 0:
                break
            time.sleep(left)
        try:
            with requests.get(url, stream=True, timeout=(10, 35),
                              headers={'User-Agent': 'mlbottleneck/catalog (public metadata)'}) as response:
                if response.status_code == 429:
                    delay = re.search(r't=(\d+)', response.headers.get('RateLimit', ''))
                    with gate:
                        resume = time.monotonic() + (int(delay[1]) if delay else 60) + 2
                    continue
                response.raise_for_status()
                body = bytearray()
                for chunk in response.iter_content(65536):
                    body.extend(chunk)
                    if len(body) > 8 * 1024 * 1024:
                        raise ValueError('Metadata exceeds 8 MiB')
                obj = json.loads(body)
                temp = path.with_suffix('.part')
                temp.write_bytes(body)
                temp.replace(path)
                return obj
        except requests.RequestException as exc:
            if attempt == 3 or (exc.response is not None and exc.response.status_code < 500):
                raise
            time.sleep(2 ** attempt)
    raise ValueError('Hub rate limit')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cache', type=Path)
    cli.add_argument('--refresh', action='store_true', help='Rediscover trends and resolve latest revisions')
    cli.add_argument('--limit', type=int, default=80, choices=range(1, 201), metavar='1-200')
    args = cli.parse_args()
    folder = args.cache.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    presets = json.loads(subprocess.check_output(['node', '--input-type=module', '-e',
        "import {createEngine} from './dist/mlbottleneck-engine.mjs';"
        "console.log(JSON.stringify(createEngine().catalogs.MODEL_PRESETS))"], cwd=ROOT))
    aliases = json.loads((ROOT/'scripts/catalog-sources.json').read_text())
    keys = {k: row.get('hfId') or aliases.get(k) for k, row in presets.items()}
    candidates = {}
    for name, query in [('code', 'filter=code'), ('coding', 'filter=coding'), ('coder', 'search=coder')]:
        url = f'{HUB}/api/models?pipeline_tag=text-generation&{query}&sort=trendingScore&direction=-1&limit={args.limit}'
        for rank, obj in enumerate(cached(folder/f'{name}-{args.limit}.json', url, args.refresh), 1):
            repo = obj['id']
            if not valid_id(repo):
                continue
            parents = [t[11:] for t in obj.get('tags', []) if t.startswith('base_model:') and valid_id(t[11:])]
            item = candidates.setdefault(repo, dict(ranks={}, parents=parents))
            item['ranks'][name] = rank
    repos = {r for r in keys.values() if r} | set(candidates)
    repos.update(p for row in candidates.values() for p in row['parents'][:1])
    from gguf_ranges import SOURCES
    repos.update(SOURCES)
    repos.update(SOURCES.values())
    primary = {r.lower() for r in repos}
    community = json.loads(subprocess.check_output(['node', '-e',
        "global.window={}; require('./data/localmaxxing-snapshot.js');"
        "console.log(JSON.stringify(window.LOCALMAXXING_SNAPSHOT.models.map(m=>m.hfId)))"], cwd=ROOT))
    repos.update(r for r in community if valid_id(r) and r.lower() not in primary)
    # Group case variants before parallel writes on case-insensitive filesystems.
    repos = sorted({r.lower(): r for r in sorted(repos) if valid_id(r)}.values())
    print(len(keys), 'presets,', len(candidates), 'trending,', len(repos), 'unique sources', flush=True)

    prior = {} if args.refresh or not (folder/'manifest.json').exists() else json.loads(
        (folder/'manifest.json').read_bytes())['sources']

    def collect(repo):
        if prior.get(repo, {}).get('error') in ('401', '403', '404'):
            return prior[repo]
        name = repo.lower().replace('/', '--')
        row = {}
        try:
            meta = cached(folder/(name+'.meta.json'), f'{HUB}/api/models/{quote(repo)}?blobs=true', args.refresh)
            sha = meta['sha']
            if not re.fullmatch('[0-9a-f]{40}', sha) or meta.get('private'):
                raise ValueError('Missing public revision')
            row.update(meta=name+'.meta.json', sha=sha)
            if repo.lower() in primary and any(f.get('rfilename') == 'config.json' for f in meta.get('siblings', [])):
                config = f'{name}-{sha}.json'
                cached(folder/config, f'{HUB}/{quote(repo)}/resolve/{sha}/config.json')
                row['config'] = config
        except (requests.RequestException, ValueError, KeyError) as exc:
            row['error'] = str(exc.response.status_code) if getattr(exc, 'response', None) is not None else type(exc).__name__
        return row

    sampled = datetime.fromtimestamp((folder/f'code-{args.limit}.json').stat().st_mtime,timezone.utc)
    manifest = dict(keys=keys, trending=candidates, community=community, sources={},
                    sampledAt=sampled.isoformat(timespec='seconds'), limit=args.limit)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (repo, row) in enumerate(zip(repos, pool.map(collect, repos)), 1):
            if repo.lower() not in primary:
                row['communityOnly'] = True
            manifest['sources'][repo] = row
            if i % 50 == 0 or i == len(repos):
                print(i, 'checked,', sum('config' in r for r in manifest['sources'].values()), 'configs', flush=True)
                (folder/'manifest.part').write_text(json.dumps(manifest, indent=2), encoding='utf8')
                (folder/'manifest.part').replace(folder/'manifest.json')


if __name__ == '__main__':
    main()
