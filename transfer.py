"""Paired, sequential transfer of one sampling configuration across synthetic tasks."""
import argparse
import io
import json
import math
import random
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean

from harness.agent import nfe
from reproduce import write_csv
from run_rsi import run, save


def score(task, p):
    # The proposer never sees the coefficients or a future task.
    d = task[p['method']] * (10 / p['steps']) ** 2
    return {'psnr': 30 - d, 'ssim': .9 - .02 * d}


def oracle(task, cfg):
    base = score(task, cfg['baseline'])
    def passes(p):
        s = score(task, p)
        return all(s[k] >= base[k] - cfg['max_' + k + '_drop'] for k in base)
    grid = [dict(method=m, steps=s) for m in cfg['methods'] for s in cfg['steps']]
    return min(nfe(p) for p in grid if passes(p))


def label(p):
    return p['method'][0].upper() + str(p['steps'])


def trial(folder, task, cfg, initial):
    folder.mkdir()
    with redirect_stdout(io.StringIO()):
        winner = run(cfg, folder, 'adaptive', lambda p, _: score(task, p), initial=initial)
    rows = [json.loads(line) for line in (folder/'history.jsonl').read_text().splitlines()]
    return winner['params'], rows


def sequence(out, tasks, cfg, previous=None):
    """Persist the transfer arm's winner after every task. Never transfer scores."""
    out.mkdir(parents=True, exist_ok=False)
    save(out/'manifest.json', dict(tasks=tasks, config=cfg, previous=previous))
    path = out/'memory.json'
    records = []
    for i, task in enumerate(tasks):
        parent = json.loads(path.read_text()) if i else previous
        first = parent['params'] if parent else None
        if first == cfg['baseline']:
            first = None  # already evaluated at round 0
        folder = out/f'task_{i+1:02d}'
        folder.mkdir()
        save(folder/'incoming.json', parent)
        cold, ch = trial(folder/'cold', task, cfg, None)
        warm, wh = trial(folder/'warm', task, cfg, first)
        memory = dict(source=task['id'], params=warm)
        save(folder/'outgoing.json', memory)
        save(out/'memory.tmp', memory)
        (out/'memory.tmp').replace(path)
        # Post hoc only. No oracle or cold-start outcomes enter memory.
        target = oracle(task, cfg)
        for arm, best, h in [('cold',cold,ch), ('warm',warm,wh)]:
            curve = [h[r['best_round']]['nfe'] for r in h]
            records.append(dict(task=task['id'], arm=arm,
                source=parent['source'] if parent and arm=='warm' else '',
                first=label(h[1]['params']), first_pass=h[1]['feasible'],
                winner=label(best), optimum=target, final=nfe(best),
                hit_round=curve.index(target) if target in curve else None,
                total=sum(r['nfe'] for r in h),
                **{f'best_{t}':v for t,v in enumerate(curve)}))
    write_csv(out/'pairs.csv', records)
    return records


def summarize(records):
    """Compare paired transfer opportunities at equal budgets."""
    paired = list(zip(records[::2], records[1::2]))
    result = {}
    for arm, data in zip(('cold','warm'),zip(*paired)):
        result[arm] = dict(tasks=len(data), first_pass=sum(r['first_pass'] for r in data),
            mean_first=mean(r['best_1'] for r in data),
            mean_curve=mean(v for r in data for k,v in r.items()
                            if k.startswith('best_') and k != 'best_0'),
            mean_final=mean(r['final'] for r in data),
            mean_hit_round=(mean(r['hit_round'] for r in data)
                            if all(r['hit_round'] is not None for r in data) else None),
            hits=sum(r['hit_round'] is not None for r in data),
            first_hits=sum(r['best_1']==r['optimum'] for r in data),
            mean_total=mean(r['total'] for r in data))
    for key in ('best_1','final'):
        diff = [w[key]-c[key] for c,w in paired]
        result[key] = dict(better=sum(d<0 for d in diff), tied=diff.count(0),
                           worse=sum(d>0 for d in diff))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tasks',type=Path,default=Path('harness/tasks.json'))
    parser.add_argument('--memory-in',type=Path,help='Start a disjoint sequence with saved memory')
    parser.add_argument('--shuffles',type=int,default=0,help='Reorder tasks after the shared first task')
    args = parser.parse_args()
    tasks = json.loads(args.tasks.read_text())
    cfg = json.loads(Path('harness/experiment.json').read_text())
    prev = json.loads(args.memory_in.read_text()) if args.memory_in else None
    ids = [t['id'] for t in tasks]
    if (not tasks or not all(isinstance(i,str) and i for i in ids)
            or len(set(ids))!=len(ids) or (prev and prev['source'] in ids)
            or args.shuffles<0 or (len(tasks)<2 and args.shuffles)
            or not all(math.isfinite(t[k]) and t[k]>0 for t in tasks for k in cfg['methods'])):
        parser.error('Use distinct synthetic task IDs and positive finite penalties')
    records = sequence(args.out, tasks, cfg, prev)
    # A resumed sequence has a real predecessor even on its first task.
    eligible = records if prev else records[2:]
    print('task  first(cold/warm)  winner(cold/warm)  optimum NFE')
    for c,w in zip(records[::2],records[1::2]):
        print(c['task'], c['first'],w['first'],c['winner'],w['winner'],c['optimum'])
    summary = {'ordered':summarize(eligible)} if eligible else {}
    if args.shuffles:
        pooled=[]
        with tempfile.TemporaryDirectory() as tmp:
            for seed in range(args.shuffles):
                order = tasks[:1]+random.Random(seed).sample(tasks[1:],len(tasks)-1)
                batch = sequence(Path(tmp)/str(seed),order,cfg,prev)
                for r in batch if prev else batch[2:]:
                    pooled.append(dict(order_seed=seed,**r))
        write_csv(args.out/'shuffled.csv',pooled)
        summary['shuffled'] = summarize(pooled)
    save(args.out/'summary.json', summary)
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
