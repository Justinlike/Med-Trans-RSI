"""Reproduce the course demo from the code directory. Python 3.9+, standard library."""
import argparse
import csv
import io
import json
import platform
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean
from harness.agent import nfe, demo
from run_rsi import run, save


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def trial(folder, cfg, policy, change=False):
    folder.mkdir()
    save(folder / 'manifest.json', dict(mode='demo', policy=policy, experiment=cfg,
                                       override_round_one=change))
    def score(p, path):
        if change and path.name == 'round_001':
            return dict(psnr=30, ssim=.9)
        return demo(p)
    with redirect_stdout(io.StringIO()):
        run(cfg, folder, policy, score)
    h = [json.loads(s) for s in (folder / 'history.jsonl').read_text().splitlines()]
    assert len(h) == cfg['rounds'] + 1
    assert len({(r['params']['method'], r['params']['steps']) for r in h}) == len(h)
    best = 10**9
    for r in h:
        assert 'scores' in r
        if r['feasible']:
            best = min(best, r['nfe'])
        assert h[r['best_round']]['nfe'] == best
    return h


def main(out):
    cfg = json.loads(Path('harness/experiment.json').read_text())
    out.mkdir(parents=True, exist_ok=False)
    policies = ['adaptive', 'random']
    runs = {p: trial(out / p, cfg, p) for p in policies}
    changed = trial(out / 'intervention', cfg, 'adaptive', True)
    original = runs['adaptive']
    assert changed[0] == original[0] and changed[1]['params'] == original[1]['params']
    assert changed[2]['params'] != original[2]['params']
    for label, h in [*runs.items(), ('intervention', changed)]:
        print(label, 'seed', cfg['seed'])
        print('round method steps  PSNR*   SSIM*  NFE  pass keep best')
        for r in h[:3] if label == 'intervention' else h:
            print('%3d   %5s   %2d   %7.4f %.5f %3d   %d    %d   %d' %
                  (r['round'], r['params']['method'], r['params']['steps'],
                   r['scores']['psnr'], r['scores']['ssim'], r['nfe'],
                   r['feasible'], r['accepted'], r['best_round']))
        if label != 'intervention':
            print('Total theoretical NFE', sum(r['nfe'] for r in h))
    # Independent exhaustive check. No information here enters the search.
    base = demo(cfg['baseline'])
    grid = []
    for m in cfg['methods']:
        for steps in cfg['steps']:
            p = dict(method=m, steps=steps)
            s = demo(p)
            ok = all(s[k] >= base[k] - cfg['max_'+k+'_drop'] for k in s)
            grid.append(dict(**p, **s, feasible=ok, nfe=nfe(p)))
    write_csv(out / 'grid.csv', grid)
    feasible = [r for r in grid if r['feasible']]
    oracle = min(feasible, key=lambda r:r['nfe'])
    print('Feasible', len(feasible), 'of', len(grid), 'Best', oracle)
    records, traces = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for seed in range(100):
            for policy in policies:
                h = trial(Path(tmp)/f'{seed}_{policy}', dict(cfg,seed=seed), policy)
                curve = [h[r['best_round']]['nfe'] for r in h]
                assert min(curve) >= oracle['nfe']
                records.append(dict(seed=seed, policy=policy,
                    hit=curve.index(oracle['nfe']) if oracle['nfe'] in curve else None,
                    final=curve[-1], total=sum(r['nfe'] for r in h)))
                for r, best in zip(h,curve):
                    traces.append(dict(seed=seed, policy=policy, round=r['round'],
                       **r['params'], **r['scores'], nfe=r['nfe'], feasible=r['feasible'],
                       accepted=r['accepted'], best_nfe=best, reason=r['reason']))
    write_csv(out / 'seeds.csv', records)
    write_csv(out / 'traces.csv', traces)
    summary = dict(python=platform.python_version(), oracle=oracle, seeds=[0,99])
    for policy in policies:
        data = [r for r in records if r['policy']==policy]
        summary[policy] = dict(hits=[sum(r['hit'] is not None and r['hit']<=i
                                      for r in data) for i in range(cfg['rounds']+1)],
                               mean_final=mean(r['final'] for r in data),
                               mean_total=mean(r['total'] for r in data))
        print(policy,summary[policy])
    save(out / 'summary.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('results'))
    main(parser.parse_args().out)
