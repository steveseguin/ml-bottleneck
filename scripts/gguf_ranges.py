"""Stage GGUF directories for the SDK reader. No speculative reads into the payload."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
from header_inventory import read_range

# Only vetted publisher/format combinations. Keep sidecars and drafts separate.
SOURCES = {
    'meta-models/Muse-Glimmer-1.5-30B-GGUF': 'meta-models/Muse-Glimmer-1.5-30B',
    'Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF': 'Qwen/Qwen2.5-Coder-1.5B-Instruct',
    'Qwen/Qwen2.5-Coder-3B-Instruct-GGUF': 'Qwen/Qwen2.5-Coder-3B-Instruct',
    'Qwen/Qwen2.5-Coder-7B-Instruct-GGUF': 'Qwen/Qwen2.5-Coder-7B-Instruct',
    'Qwen/Qwen2.5-Coder-14B-Instruct-GGUF': 'Qwen/Qwen2.5-Coder-14B-Instruct',
    'unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF': 'Qwen/Qwen3-Coder-30B-A3B-Instruct',
    'unsloth/Qwen3-Coder-Next-GGUF': 'Qwen/Qwen3-Coder-Next',
    'unsloth/Muse-Glimmer-1.5-30B-GGUF': 'meta-models/Muse-Glimmer-1.5-30B',
    'unsloth/Qwen4-35B-A3B-GGUF': 'Qwen/Qwen4-35B-A3B',
    'unsloth/gemma-4-12B-it-GGUF': 'google/gemma-4-12B-it',
    'unsloth/gemma-4-E4B-it-GGUF': 'google/gemma-4-E4B-it',
    'bartowski/Qwen2.5-Coder-32B-Instruct-GGUF': 'Qwen/Qwen2.5-Coder-32B-Instruct',
    'unsloth/Qwen3-8B-GGUF': 'Qwen/Qwen3-8B',
    'unsloth/Qwen3-14B-GGUF': 'Qwen/Qwen3-14B',
    'unsloth/Qwen3-30B-A3B-GGUF': 'Qwen/Qwen3-30B-A3B',
    'unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF': 'Qwen/Qwen3-30B-A3B-Instruct-2507',
    'unsloth/Qwen3.5-0.8B-GGUF': 'Qwen/Qwen3.5-0.8B',
    'unsloth/Qwen3.5-4B-GGUF': 'Qwen/Qwen3.5-4B',
    'unsloth/Qwen3.5-9B-GGUF': 'Qwen/Qwen3.5-9B',
    'unsloth/Qwen3.5-27B-GGUF': 'Qwen/Qwen3.5-27B',
    'unsloth/Qwen3.5-35B-A3B-GGUF': 'Qwen/Qwen3.5-35B-A3B',
    'unsloth/Qwen3.6-27B-GGUF': 'Qwen/Qwen3.6-27B',
    'unsloth/Qwen3.6-35B-A3B-GGUF': 'Qwen/Qwen3.6-35B-A3B',
    'unsloth/Qwen3.8-27B-GGUF': 'Qwen/Qwen3.8-27B',
    'unsloth/Qwen3.8-Flash-Next-GGUF': 'Qwen/Qwen3.8-Flash-Next',
    'unsloth/gemma-4-31B-it-GGUF': 'google/gemma-4-31B-it',
}
WIDTH = (1, 1, 2, 2, 4, 4, 4, 1, 8, 0, 8, 8, 8)


def directory(read):
    # Coalesce only bytes guaranteed to belong to metadata. Every remaining
    # tensor needs at least a string length, rank, one dimension, type and offset.
    data = bytearray()
    pos = 0

    def take(n, reserve=0):
        nonlocal pos
        end = pos+n
        if end+reserve > 64*1024*1024:
            raise ValueError('Header budget exceeded')
        if end > len(data):
            data.extend(read(len(data), min(32*1024*1024, end+reserve-len(data))))
            if len(data) < end:
                raise ValueError('Truncated metadata')
        pos = end

    def number(n, reserve=0):
        take(n, reserve)
        return int.from_bytes(data[pos-n:pos], 'little')

    take(24)
    if data[:4] != b'GGUF' or int.from_bytes(data[4:8], 'little') not in (2, 3):
        raise ValueError('Invalid GGUF')
    tensors = int.from_bytes(data[8:16], 'little')
    keys = int.from_bytes(data[16:24], 'little')
    if tensors > 1000000 or keys > 100000 or not (tensors or keys):
        raise ValueError('Invalid GGUF counts')
    for i in range(keys):
        tail = tensors*32 + (keys-i-1)*13
        take(number(8, tail+5), tail+5)
        kind = number(4, tail+1)
        count = 1
        if kind == 9:
            kind = number(4, tail+8)
            count = number(8, tail)
        if kind >= len(WIDTH) or not WIDTH[kind] or count > 2000000:
            raise ValueError('Invalid metadata field')
        if kind == 8:
            for j in range(count):
                reserve = tail+(count-j-1)*8
                take(number(8, reserve), reserve)
        else:
            take(count*WIDTH[kind], tail)
    for i in range(tensors):
        tail = (tensors-i-1)*32
        take(number(8, tail+24), tail+24)
        rank = number(4, tail+20)
        if not 1 <= rank <= 4:
            raise ValueError('Invalid rank')
        take(rank*8+12, tail)
    if pos != len(data):
        raise ValueError('Unexpected trailing data')
    return data


def variants(folder):
    sources = json.loads((folder/'manifest.json').read_bytes())['sources']
    for repo, target in SOURCES.items():
        path = folder/(repo.lower().replace('/', '--')+'.meta.json')
        if not path.exists():
            continue
        meta = json.loads(path.read_bytes())
        if meta['sha'] != sources.get(repo, {}).get('sha') or meta.get('gated') or meta.get('private'):
            continue
        for label in ['Q4_K_M', 'Q8_0', 'Q5_K_M', 'UD-Q4_K_XL', 'INT4-Q4_K', 'UD-Q5_K_XL']:
            # UD-Q4/5 for the pinned Flash Next revision fail the final tensor
            # extent check. Keep the strict reader and qualify only Q8_0 here.
            if repo == 'unsloth/Qwen3.8-Flash-Next-GGUF' and label != 'Q8_0':
                continue
            if repo.startswith('unsloth/Qwen4-') and label != 'UD-Q4_K_XL':
                continue
            pattern = r'(?<!UD)-'+label+r'(?:-\d+-of-\d+)?\.gguf$'
            files = [f for f in meta['siblings'] if re.search(pattern, f['rfilename'], re.I)
                     and not re.search('mmproj|dflash|draft|imatrix|vision|mtp', f['rfilename'], re.I)]
            singles = [f for f in files if not re.search(r'-\d+-of-\d+\.gguf$', f['rfilename'])]
            if singles:
                files = singles
            if files:
                yield dict(repo=repo, target=target, revision=meta['sha'], label=label, files=files)


def stage(folder, job):
    for f in job['files']:
        ident = hashlib.sha256((job['revision']+'/'+f['rfilename']).encode()).hexdigest()
        f['header'] = ident+'.gguf-header'
        path = folder/f['header']
        if not path.exists():
            try:
                data = directory(lambda start, n: read_range(job['repo'], job['revision'], f, start, n))
            except (ValueError, OSError) as exc:
                print('Unavailable', f['rfilename'], type(exc).__name__, flush=True)
                return None
            path.write_bytes(data)
        f['sha256'] = f['lfs']['sha256']
    print(job['target'], job['label'], flush=True)
    return job


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    folder = parser.parse_args().cache
    jobs = list(variants(folder))
    print(len(jobs), 'variants', flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        done = [row for row in pool.map(lambda job: stage(folder, job), jobs) if row]
    (folder/'gguf.json').write_text(json.dumps(done, indent=2), encoding='utf8')
