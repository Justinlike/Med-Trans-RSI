"""Bounded recursive editing of the sampler improver. No generated Python is run."""
import argparse
import itertools
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

from run_rsi import run, save
from transfer import score, label
from reproduce import write_csv

BASIS = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def add(a, b, bound):
    return tuple(max(-bound, min(bound, x+y)) for x, y in zip(a, b))


@dataclass(frozen=True)
class Improver:
    # Rule coordinates: Euler quantile, Heun quantile, Heun trial-count offset.
    rule: tuple = (0, 0, 0)
    # Each instruction defines two signed edits of the current rule.
    program: tuple = BASIS

    def propose(self):
        for axis in self.program:
            for sign in (1, -1):
                delta = tuple(x*sign for x in axis)
                yield delta, add(self.rule, delta, 4)

    def rewrite(self, losses):
        """Use signed feedback from this program to rewrite its own instructions."""
        probes = list(self.propose())
        if len(losses) != len(probes):
            raise ValueError('one loss required for each probe')
        # Orient each instruction toward its better sign, order by observed loss.
        ranked = []
        for i in range(0, len(probes), 2):
            j = i if losses[i] <= losses[i+1] else i+1
            ranked.append((losses[j], probes[j][0]))
        lead, second, third = [v for _,v in sorted(ranked,key=lambda x:x[0])]
        # Double the leading edit or combine it with either other edit.
        return tuple(add(lead, v, 3) for v in (lead, second, third))


def assess(rule, tasks, cfg, details=None):
    """Replay all tasks from an empty memory for every version, including controls."""
    previous = None
    records = []
    for task in tasks:
        history = []
        initial = previous if previous != cfg['baseline'] else None
        best = run(cfg, None, 'adaptive', lambda p, _: score(task,p),
                   initial=initial, rule=rule, trace=history)
        previous = best['params']
        curve = [history[r['best_round']]['nfe'] for r in history[1:]]
        records.append(dict(task=task['id'], initial=label(initial) if initial else '',
                            winner=label(previous), loss=mean(curve), final=curve[-1],
                            total=sum(r['nfe'] for r in history)))
        if details is not None:
            details.append(dict(task=task['id'], rounds=history))
    return dict(loss=mean(r['loss'] for r in records),
                final=mean(r['final'] for r in records),
                total=mean(r['total'] for r in records), records=records)


def step(parent, objective, mode, cache, reserve):
    """Each generation evaluates 12 distinct new rules. Reuse collisions for free."""
    trials = []
    def evaluate(delta, rule, phase):
        new = rule not in cache
        if new:
            cache[rule] = objective(rule)
        trials.append(dict(phase=phase, delta=delta, rule=rule, loss=cache[rule], new=new))

    for delta, rule in parent.propose():
        evaluate(delta, rule, 'direct')
    if mode == 'fixed_editor':
        alternative = tuple(add(d,d,3) for d in BASIS)
    else:
        alternative = parent.rewrite([t['loss'] for t in trials])
    for delta, rule in Improver(parent.rule,alternative).propose():
        evaluate(delta, rule, 'lookahead')
    # Shared, pre-shuffled list is independent of measured outcomes.
    missing = 12 - sum(t['new'] for t in trials)
    for _ in range(missing):
        while reserve[-1] in cache:
            reserve.pop()
        evaluate(None, reserve.pop(), 'explore')
    i = min(range(len(trials)), key=lambda j: trials[j]['loss'])
    return trials[i], dict(probes=trials, alternative=alternative, best_index=i)


def train(tasks, cfg, mode, generations=6, *, program=BASIS):
    if mode not in ('fixed_editor','reset_editor','recursive') or not 1 <= generations <= 60:
        raise ValueError('Expected a known editor and 1..60 generations')
    def objective(rule):
        return assess(rule, tasks, cfg)['loss']
    parent = Improver(program=program)
    loss = objective(parent.rule)
    cache = {parent.rule:loss}
    reserve = list(itertools.product(range(-4,5),repeat=3))
    random.Random(1337).shuffle(reserve)
    log = []
    for g in range(1,generations+1):
        winner, audit = step(parent, objective, mode, cache, reserve)
        accepted = winner['loss'] < loss
        child = parent
        if accepted:
            program = (audit['alternative'] if mode=='recursive' and winner['phase']=='lookahead'
                       else parent.program)
            child = Improver(winner['rule'],program)
        log.append(dict(generation=g,parent=asdict(parent),loss_before=loss,
                        accepted=accepted,child=asdict(child),**audit))
        if accepted:
            loss = winner['loss']
        parent = child
    return parent, loss, log


def make_tasks(prefix, seed, count):
    rng = random.Random(seed)
    return [dict(id=f'{prefix}{i:02d}',euler=round(rng.uniform(1.2,5.2),5),
                 heun=round(rng.uniform(.5,1.5),5)) for i in range(count)]


def replay_editors(out, program, cfg):
    """Transfer only the editor, resetting the sampling rule and all task memory."""
    rows = []
    for i in range(10):
        dev = make_tasks(f'R{i}D', 1200+i, 12)
        versions = {}
        for name, instructions in [('original',BASIS),('inherited',program)]:
            model, _, audit = train(dev,cfg,'recursive',2,program=instructions)
            versions[name] = model
            save(out / f'batch_{i}_{name}.json',audit)
        test = make_tasks(f'R{i}T', 2200+i, 24)
        for name, version in versions.items():
            result = assess(version.rule,test,cfg)
            rows.append(dict(batch=i,editor=name,rule=str(version.rule),
                             loss=result['loss'],final=result['final'],total=result['total']))
    write_csv(out/'replay.csv',rows)
    differences = [b['loss']-a['loss'] for a,b in zip(rows[::2],rows[1::2])]
    return dict(original=mean(r['loss'] for r in rows[::2]),
                inherited=mean(r['loss'] for r in rows[1::2]),
                better=sum(x<0 for x in differences),tied=differences.count(0),
                worse=sum(x>0 for x in differences))


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    cfg = json.loads(Path('harness/experiment.json').read_text())
    dev = make_tasks('D',311,24)
    save(out/'development.json',dict(tasks=dev,config=cfg))
    frozen = {'baseline':asdict(Improver())}
    for name in ('fixed_editor','reset_editor','recursive'):
        version,loss,log = train(dev,cfg,name)
        frozen[name] = asdict(version)
        save(out/(name+'.json'),log)
        print(name,'dev:',loss,'version:',version)
        for entry in log:
            t = entry['probes'][entry['best_index']]
            print(entry['generation'],entry['accepted'],t['phase'],t['rule'],t['loss'],
                  entry['child']['program'])
    save(out/'frozen.json',frozen)
    # Freeze both arms before constructing the held-out task stream.
    test = make_tasks('T',907,60)
    save(out/'test.json',test)
    records, metrics = [], {}
    for arm, spec in json.loads((out/'frozen.json').read_text()).items():
        trace = []
        result = assess(spec['rule'],test,cfg,trace)
        for row in result.pop('records'):
            records.append(dict(arm=arm,**row))
        save(out/(arm+'_trace.json'),trace)
        metrics[arm]=result
    write_csv(out/'paired.csv',records)
    replay = out/'replay'
    replay.mkdir()
    metrics['editor_replay'] = replay_editors(replay,frozen['recursive']['program'],cfg)
    print('Test',metrics)
    save(out/'summary.json',metrics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',required=True,type=Path)
    main(parser.parse_args().out)
