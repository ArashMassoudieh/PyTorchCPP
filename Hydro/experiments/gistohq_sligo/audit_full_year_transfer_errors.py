#!/usr/bin/env python3
"""No-fit descriptive audit of frozen full-year checkpoints; no model selection."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def identity(token):
    value = float(token)
    if not math.isfinite(value) or value != int(value) or not 0 < value <= 17544:
        raise ValueError('Invalid development identity')
    return int(value)


def score(rows):
    ys = [y for y, _ in rows]
    mean = statistics.mean(ys)
    sse = sum((y - p) ** 2 for y, p in rows)
    denom = sum((y - mean) ** 2 for y in ys)
    return dict(n=len(rows), nse=1-sse/denom, rmse=math.sqrt(sse/len(rows)),
                observed_max=max(ys), predicted_max=max(p for _, p in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    parser.add_argument('train_replays', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    pins = {}

    def read(path):
        pins[str(path)] = sha(path)
        return list(csv.DictReader(path.open()))

    plan_path = args.campaign/'screen_plan.json'
    pins[str(plan_path)] = sha(plan_path)
    plan = json.loads(plan_path.read_text())
    truth = {s: {} for s in ('train', 'validation')}
    for row in read(args.campaign/'support.csv'):
        split = row['split']
        x = identity(row['target_x'])
        assert (x <= 8760) == (split == 'train')
        y, persistence = float(row['observed']), float(row['persistence'])
        assert all(math.isfinite(v) and v >= 0 for v in (y, persistence))
        assert x not in truth[split]
        truth[split][x] = (y, persistence)
    assert [len(truth[s]) for s in truth] == [6112, 6944]
    train_values = sorted(y for y, _ in truth['train'].values())
    pos = .9*(len(train_values)-1)
    index = int(pos)
    q90 = train_values[index]+(pos-index)*(train_values[index+1]-train_values[index])
    reports = []
    for split, observed in truth.items():
        for family in sorted({j['family'] for j in plan['jobs']}):
            predictions = []
            for job in plan['jobs']:
                if job['family'] != family:
                    continue
                path = (args.train_replays/(job['name']+'.csv') if split == 'train'
                        else args.campaign/'fits'/job['name']/'validation_predictions.csv')
                rows = {}
                for row in read(path):
                    x = identity(row['target_x'] if split == 'train' else row['x'])
                    y, p = float(row['observed']), float(row['predicted'])
                    assert x not in rows and y == observed[x][0]
                    assert math.isfinite(p) and p >= 0
                    rows[x] = p
                assert rows.keys() == observed.keys()
                predictions.append(rows)
            expected = 1 if family == 'pinn_causal_forecast' else 3
            assert len(predictions) == expected
            ensemble = {x: statistics.mean(p[x] for p in predictions) for x in observed}
            errors = sorted(((y-ensemble[x])**2, x) for x, (y, _) in observed.items())
            total = sum(e for e, _ in errors)
            high = sum((y-ensemble[x])**2 for x, (y, _) in observed.items() if y > q90)
            rising = sum((y-ensemble[x])**2 for x, (y, origin) in observed.items() if y > origin)
            exceeding = sum((y-ensemble[x])**2 for x, (y, _) in observed.items()
                            if y > train_values[-1])
            worst = [dict(target_x=x, observed=observed[x][0],
                          persistence=observed[x][1], predicted=ensemble[x], sse=e)
                     for e, x in reversed(errors[-10:])]
            # Event groups use TRAIN-derived Q90 and a fixed 24h separation.
            events = []
            for x in sorted(x for x, (y, _) in observed.items() if y > q90):
                if not events or x-events[-1][-1] > 24:
                    events.append([])
                events[-1].append(x)
            event_errors = sorted((sum((observed[x][0]-ensemble[x])**2 for x in event),
                                   event[0], event[-1]) for event in events)
            reports.append(dict(split=split, family=family,
                metrics=score([(y, ensemble[x]) for x, (y, _) in observed.items()]),
                persistence=score(list(observed.values())),
                above_train_q90_sse_fraction=high/total,
                rising_limb_sse_fraction=rising/total,
                above_train_max_sse_fraction=exceeding/total,
                above_train_max_count=sum(y > train_values[-1] for y, _ in observed.values()),
                worst_ten_sse_fraction=sum(e for e, _ in errors[-10:])/total,
                high_flow_groups=len(events), worst_high_flow_groups=event_errors[-5:],
                worst_event_start_utc=(datetime(2015, 1, 1, tzinfo=timezone.utc)+
                    timedelta(hours=event_errors[-1][1])).isoformat(),
                worst_rows=worst))
    report = dict(schema='FrozenFullYearTransferErrorAudit-v1', new_fits=0,
        scope='Descriptive reused evaluation; no tuning, rescaling or future inputs',
        q90_train_only=q90, source_sha=sha(Path(__file__)), inputs=pins, results=reports)
    (args.output/'review.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for r in reports:
        print(r['split'], r['family'], r['metrics'],
              'highflowSSE', r['above_train_q90_sse_fraction'],
              'top10SSE', r['worst_ten_sse_fraction'])


if __name__ == '__main__':
    main()
