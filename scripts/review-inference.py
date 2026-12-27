"""Review local and incoming inference records without changing the SDK or the calibration."""
import argparse
from collections import defaultdict
from pathlib import Path
import shutil
from statistics import median
import sys
import tempfile

DATA = Path(__file__).resolve().parents[1]/'data'
sys.dont_write_bytecode = True
sys.path.insert(0, str(DATA/'ideal-profiles'))
from benchmark import digest, read, require
from feedback import review, save


def merge(sources, dst):
    # Import data only. The evaluator, timer map and HTML template always come from this checkout.
    for folder in sources:
        require(any(folder.glob('*.json')), 'Missing records in '+str(folder))
        for pattern in ('*.json', 'ep6/*/source.json', 'forecasts/*.json',
                        'hardware/*/b70_hw_calib.json', 'hardware/*/capture.json'):
            for path in sorted(folder.glob(pattern)):
                require(path.resolve().is_relative_to(folder.resolve()), 'Outside feed')
                target = dst/path.relative_to(folder)
                obj = read(path)
                if target.exists():
                    require(digest(read(target)) == digest(obj), 'Conflicting record '+path.name)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)


def residuals(feed, summary):
    rows = []
    for replay, pairs in summary['replays'].items():
        for pair in pairs:
            key = pair['record']
            rec = read(feed/(key+'.json'))
            rows.append(dict(record=key, replay=replay, mode=rec['workload']['mode'],
                             methodSha256=pair['calculator'], kind='observed schedule',
                             firstGapMs=pair['first']-pair['modelFirst'],
                             decodeGapMs=pair['decode']-pair['modelDecode']))
    return rows


def transfer(feed, predictions):
    # A replay conditioned on observed acceptance must never train or test this comparison.
    observations = []
    for forecast in predictions:
        key = forecast['record']
        rec = read(feed/(key+'.json'))
        w = rec['workload']
        devices = rec['system']['devices']
        family = tuple((dev['vendor'], dev['model']) for dev in devices)
        cohort = [forecast['methodSha256'], rec['system']['placement'], len(devices)]
        cohort.extend(w[k] for k in ('engine', 'quantization', 'kv', 'mode', 'draft', 'slots',
                                      'cache', 'inputTokens', 'outputTokens', 'sampling', 'context'))
        for metric in ('firstMs', 'decodeMs'):
            actual = median(sample[metric] for sample in rec['runs'])
            observations.append(dict(record=key, cohort=digest([cohort, metric]), metric=metric,
                                     machine=rec['systemId'], hardware=family, model=w['model'],
                                     actual=actual, estimate=forecast[metric], ratio=actual/forecast[metric]))
    results = []
    for obs in observations:
        for axis in ('hardware', 'model'):
            train = defaultdict(list)
            for other in observations:
                if (other['cohort'] == obs['cohort'] and other['machine'] != obs['machine']
                        and other[axis] != obs[axis]):
                    train[other['machine']].append(other['ratio'])
            row = dict(record=obs['record'], metric=obs['metric'], heldOut=axis,
                       trainingMachines=len(train), observedOverForecast=obs['ratio'],
                       baselineErrorPct=100*abs(obs['estimate']/obs['actual']-1))
            if len(train) >= 2:
                factor = median(median(values) for values in train.values())
                row.update(candidateFactor=factor,
                           candidateErrorPct=100*abs(factor*obs['estimate']/obs['actual']-1))
            results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--lab', type=Path)
    args = parser.parse_args()
    local = DATA/'inference-results'
    with tempfile.TemporaryDirectory() as tmp:
        feed = Path(tmp)
        merge([local, args.lab] if args.lab else [local], feed)
        summary = review(feed, args.output)
        incoming = [k for k in summary['records'] if not (local/(k+'.json')).exists()]
        gaps = residuals(feed, summary)
        trials = transfer(feed, summary['forecasts'])
        for key in incoming:
            save(args.output/'incoming'/(key+'.json'), read(feed/(key+'.json')))
        save(args.output/'learning.json', dict(newRecords=incoming, replays=gaps, transferTests=trials))
    print(len(incoming), 'new records,', len(summary['hardwareSweeps']), 'standalone hardware sweeps')
    for row in gaps:
        print('%s %s observed minus budget, first %+.2f ms, decode %+.2f ms' %
              (row['replay'], row['mode'], row['firstGapMs'], row['decodeGapMs']))
    eligible = [row for row in trials if 'candidateFactor' in row]
    print(len(eligible), 'eligible held-out comparisons from', len(summary['forecasts']), 'frozen forecasts')
    print('Review only. No calibration changes.')


if __name__ == '__main__':
    main()
