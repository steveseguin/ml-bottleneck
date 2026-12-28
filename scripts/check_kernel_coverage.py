"""Compare the public lab projection tables with the SDK catalog, without fetching weights."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

CATALOG = Path(__file__).resolve().parents[1] / 'data/checkpoints/catalog.json'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(text):
    value = int(text)
    require(value > 0, 'Expected a positive count or dimension')
    return value


def groups(path, columns):
    with path.open(encoding='utf8', newline='') as f:
        table = csv.DictReader(f, strict=True)
        require(table.fieldnames == columns.split(), f'Unexpected {path.name} columns')
        for row in table:
            require(None not in row and all(row.values()), f'Incomplete {path.name} row')
            shape = (row['path'], row['role'], positive(row['outer']), positive(row['inner']))
            yield row, shape, positive(row['tensor_entries'])


def check(folder, catalog=CATALOG):
    raw = catalog.read_bytes().replace(b'\r\n', b'\n')
    snapshot = json.loads(raw)
    summary = json.loads((folder/'summary.json').read_bytes())
    require(summary['catalog_sha256'] == hashlib.sha256(raw).hexdigest(),
            'Projection table and catalog revisions differ. Regenerate the lab census against this catalog.')
    profiles = {(p['target'], p['label']): p for p in snapshot['profiles']}
    require(profiles and len(profiles) == len(snapshot['profiles']), 'Missing or duplicate GGUF labels')
    headers = {(r.get('canonical', r['repo']).lower(), r['revision'])
               for r in snapshot['rows'] if r['source'] == 'headers'}
    require(summary['inventories'] == {'gguf': len(profiles), 'safetensors': len(headers)},
            'Catalog inventory totals differ')
    matched = summary['matched']
    require(matched['gguf'] == len(profiles) and 0 <= matched['safetensors'] <= len(headers),
            'Invalid matched inventory counts')

    # Reconstruct the GGUF side of the aggregate from the per-variant assignments.
    counts, models, totals = Counter(), defaultdict(set), Counter()
    seen = set()
    for row, shape, count in groups(folder/'gguf.csv',
            'model format tensor_type path role outer inner tensor_entries blocks'):
        key = row['model'], row['format']
        dtype = row['tensor_type']
        require(key in profiles and dtype in profiles[key]['types'], 'Unknown GGUF variant or tensor type')
        ids = [int(i) for i in row['blocks'].split()]
        require(ids and ids[0] >= 0 and ids == sorted(set(ids)) and len(ids) <= count,
                'Invalid projection block list')
        group = (dtype, *shape)
        require((key, group) not in seen, 'Duplicate GGUF projection group')
        seen.add((key, group))
        counts[group] += count
        models[group].add(key[0].lower())
        totals[key] += count
    require(totals.keys() == profiles.keys(), 'GGUF table is missing a catalog variant')
    require(all(n <= profiles[key]['tensorCount'] for key, n in totals.items()), 'Too many GGUF tensors')

    aggregate, entries = set(), 0
    for row, shape, count in groups(folder/'projections.csv',
            'format type path role outer inner distinct_models tensor_entries'):
        family = row['format']
        group = (row['type'], *shape)
        distinct = positive(row['distinct_models'])
        require(family in ('gguf', 'safetensors') and distinct <= min(matched[family], count),
                'Invalid source or model count')
        require((family, group) not in aggregate, 'Duplicate projection group')
        aggregate.add((family, group))
        entries += count
        if family == 'gguf':
            require(counts.pop(group, None) == count and len(models[group]) == distinct,
                    'GGUF aggregate differs from variant rows')
    require(not counts and len(aggregate) == summary['groups'] and entries == summary['entries'],
            'Projection totals differ from summary')
    return f"Verified {len(profiles)} GGUF variants and {entries:,} projection entries across {len(headers)} Safetensors inventories and the GGUF tables."


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    print(check(parser.parse_args().folder))
