"""Read only bounded, exact ranges from pinned public checkpoints. Requires requests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import re
import threading
import time
from urllib.parse import quote

import requests

local = threading.local()
gate = threading.Lock()
resume = 0.


def read_range(repo, sha, file, start, size):
    if not (re.fullmatch(r'[\w.-]+/[\w.-]+', repo, re.ASCII) and re.fullmatch('[0-9a-f]{40}', sha)
            and re.fullmatch(r'[\w./+-]+\.(safetensors|gguf)', file['rfilename'], re.ASCII)
            and '..' not in repo + file['rfilename'] and 0 <= start < start+size <= file['size']
            and size <= 32*1024*1024):
        raise ValueError('Invalid range or source')
    url = f'https://huggingface.co/{repo}/resolve/{sha}/' + quote(file['rfilename'])
    end = start + size - 1
    if not hasattr(local, 'client'):
        local.client = requests.Session()
    global resume
    for attempt in range(3):
        while resume > time.monotonic():
            time.sleep(max(0, resume-time.monotonic()))
        try:
            with local.client.get(url, stream=True, timeout=(10, 35), headers={
                    'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity',
                    'User-Agent': 'mlbottleneck/header-inventory'}) as r:
                if r.status_code == 429:
                    retry = re.search(r't=(\d+)', r.headers.get('RateLimit', ''))
                    with gate:
                        resume = time.monotonic() + (int(retry[1]) if retry else 60) + 2
                    continue
                r.raise_for_status()
                if (r.status_code != 206 or r.headers.get('Content-Range') != f"bytes {start}-{end}/{file['size']}"
                        or r.headers.get('Content-Encoding', 'identity') != 'identity'):
                    raise ValueError('Server did not honor the requested range')
                data = r.raw.read(size)
                if len(data) != size:
                    raise ValueError('Truncated range')
                return data
        except requests.RequestException as exc:
            if attempt == 2 or (exc.response is not None and exc.response.status_code < 500):
                raise
            time.sleep(2**attempt)
    raise ValueError('Rate limited')


def unique_pairs(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError('Duplicate JSON key')
    return result


def safe_header(buf, total):
    entries = json.loads(buf, object_pairs_hook=unique_pairs)
    entries.pop('__metadata__', None)
    offset = 0
    rows = []
    for name, row in sorted(entries.items(), key=lambda kv: kv[1]['data_offsets']):
        begin, end = row['data_offsets']
        shape = row['shape']
        if (not name or type(begin) is not int or type(end) is not int or begin != offset or end < begin
                or len(shape) > 16 or not all(type(v) is int and 0 <= v <= 2**40 for v in shape)):
            raise ValueError('Invalid tensor')
        dtype = row['dtype']
        bits = re.fullmatch(r'(?:F|I|U)(8|16|32|64)', dtype)
        width = int(bits[1]) if bits else {
            'BF16': 16, 'BOOL': 8, 'F8_E4M3': 8, 'F8_E5M2': 8, 'F8_E8M0': 8, 'F4': 4
        }.get(dtype)
        if not width or math.prod(shape)*width != (end-begin)*8:
            raise ValueError('Invalid tensor size')
        rows.append([name, dtype, shape, end-begin])
        offset = end
    if not rows or offset + len(buf) + 8 != total:
        raise ValueError('Incomplete tensor data')
    return rows


def safetensors(repo, sha, file):
    n = int.from_bytes(read_range(repo, sha, file, 0, 8), 'little')
    return safe_header(read_range(repo, sha, file, 8, n), file['size']), n + 8


def inventory(folder, repo, sha, files):
    key = hashlib.sha256(json.dumps([repo, sha, files], sort_keys=True).encode()).hexdigest()
    final = folder/(key+'.json')
    if final.is_file():
        return
    rows, header = {}, 0
    for file in files:
        # Reuse completed shard metadata on restart. Never store weight bytes.
        cache = folder/(hashlib.sha256((sha + '/' + file['rfilename']).encode()).hexdigest()+'.shard')
        if cache.exists():
            tensors, n = json.loads(cache.read_bytes())
        else:
            tensors, n = safetensors(repo, sha, file)
            cache.with_suffix('.part').write_text(json.dumps([tensors, n]), encoding='utf8')
            cache.with_suffix('.part').replace(cache)
        header += n
        for name, dtype, dims, size in tensors:
            if name in rows:
                raise ValueError('Duplicate tensor')
            rows[name] = [dtype, dims, size]
    info = dict(repo=repo, revision=sha, files=[f['rfilename'] for f in files],
                header=header, tensors=rows)
    final.with_suffix('.part').write_text(json.dumps(info, separators=(',', ':')), encoding='utf8')
    final.with_suffix('.part').replace(final)


def targets(folder, limit):
    work = {}
    for repo, source in json.loads((folder/'manifest.json').read_bytes())['sources'].items():
        if 'meta' not in source:
            continue
        meta = json.loads((folder/source['meta']).read_bytes())
        if meta['sha'] != source['sha']:
            continue
        if meta.get('gated') or meta.get('private') or not meta.get('safetensors'):
            continue
        files = [f for f in meta['siblings'] if re.fullmatch(r'model(?:-\d+-of-\d+)?\.safetensors', f['rfilename'])]
        # Bound the extra discovery pass over community conversions and mirrors.
        if not files or len(files) > (min(8, limit) if source.get('communityOnly') else limit):
            continue
        if len(files) == 1 and files[0]['rfilename'] not in (
                'model.safetensors', 'model-00001-of-00001.safetensors', 'model-00000-of-00001.safetensors'):
            continue
        if len(files) > 1 and sorted(f['rfilename'] for f in files) != [
                f'model-{i+1:05}-of-{len(files):05}.safetensors' for i in range(len(files))]:
            continue
        work[(meta['id'].lower(),meta['sha'])]=(meta['id'],meta['sha'],files)
    return sorted(work.values(), key=lambda x: (not re.search(r'Coder|Glimmer|Qwen4-|Gemma-4-', x[0], re.I), len(x[2])))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cache', type=Path)
    cli.add_argument('--max-shards', type=int, default=2048)
    args = cli.parse_args()
    folder = args.cache/'headers'
    folder.mkdir(exist_ok=True)
    jobs = targets(args.cache, args.max_shards)
    print(len(jobs), 'candidates,', sum(len(j[2]) for j in jobs), 'shards', flush=True)

    def run(job):
        try:
            inventory(folder, *job)
            return 1
        except (ValueError, KeyError, TypeError, requests.RequestException, OSError) as exc:
            print('Unavailable', job[0], type(exc).__name__, str(exc)[:70] if isinstance(exc, ValueError) else '', flush=True)
            return 0
    with ThreadPoolExecutor(max_workers=5) as pool:
        print(sum(pool.map(run, jobs)), 'complete inventories')


if __name__ == '__main__':
    main()
