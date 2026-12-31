import json
import unittest
from dataclasses import asdict
from pathlib import Path

from evolve import BASIS, Improver, assess, make_tasks, train
from transfer import score
from run_rsi import run


class EditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads(Path('harness/experiment.json').read_text())
        cls.tasks = make_tasks('D',311,24)
        cls.trained = {m: train(cls.tasks,cls.cfg,m)
                       for m in ('fixed_editor','reset_editor','recursive')}

    def test_legacy_default_behavior(self):
        for task in self.tasks:
            traces = []
            for rule in (None,(0,0,0)):
                rows = []
                run(self.cfg,None,'adaptive',lambda p,_:score(task,p),rule=rule,trace=rows)
                traces.append([(r['params'],r['best_round']) for r in rows])
            self.assertEqual(traces[0],traces[1])

    def test_feedback_changes_editor(self):
        a = Improver()
        forward = a.rewrite([1,2,3,4,5,6])
        reverse = a.rewrite([2,1,3,4,5,6])
        self.assertNotEqual(forward,reverse)
        self.assertNotEqual(set(rule for _,rule in Improver(program=forward).propose()),
                            set(rule for _,rule in Improver(program=reverse).propose()))

    def test_generation_budget(self):
        for version,loss,log in self.trained.values():
            seen = {(0,0,0)}
            self.assertEqual(len(log),6)
            for g in log:
                new = [t['rule'] for t in g['probes'] if t['new']]
                self.assertEqual(len(set(new)),12)
                self.assertTrue(seen.isdisjoint(new))
                seen.update(new)
                self.assertTrue(all(abs(v)<=4 for r in new for v in r))
                winner = g['probes'][g['best_index']]
                self.assertEqual(g['accepted'],winner['loss']<g['loss_before'])
                if not g['accepted']:
                    self.assertEqual(g['parent'],g['child'])
            self.assertEqual(asdict(version),log[-1]['child'])
            self.assertAlmostEqual(assess(version.rule,self.tasks,self.cfg)['loss'],loss)

    def test_parent_generates_next_generation(self):
        log = self.trained['recursive'][2]
        changed = 0
        for earlier,later in zip(log,log[1:]):
            self.assertEqual(earlier['child'],later['parent'])
            parent = Improver(**later['parent'])
            observed = [(t['delta'],t['rule']) for t in later['probes'][:6]]
            self.assertEqual(list(parent.propose()),observed)
            if earlier['child']['program']!=earlier['parent']['program']:
                changed += 1
                self.assertEqual(parent.program,earlier['alternative'])
                self.assertNotEqual(list(Improver(parent.rule).propose()),observed)
        self.assertGreaterEqual(changed,2)
        self.assertTrue(any(not g['accepted'] for g in log))
        for mode in ('fixed_editor','reset_editor'):
            for g in self.trained[mode][2]:
                self.assertEqual(g['child']['program'],BASIS)

    def test_editor_only_replay(self):
        program = self.trained['recursive'][0].program
        versions = [train(self.tasks[:4],self.cfg,'recursive',2,program=p)[2]
                    for p in (BASIS,program)]
        a,b = [v[0] for v in versions]
        self.assertEqual(a['parent']['rule'],b['parent']['rule'])
        self.assertEqual(a['loss_before'],b['loss_before'])
        self.assertNotEqual(a['probes'][0]['rule'],b['probes'][0]['rule'])

    def test_task_memory_and_split(self):
        test = make_tasks('T',907,60)
        coefficients = lambda tasks: {(t['euler'],t['heun']) for t in tasks}
        self.assertTrue(coefficients(test).isdisjoint(coefficients(self.tasks)))
        for version,_,_ in self.trained.values():
            rows = assess(version.rule,test,self.cfg)['records']
            self.assertEqual(rows[0]['initial'],'')
            for prev,cur in zip(rows,rows[1:]):
                self.assertEqual(cur['initial'],prev['winner'] if prev['winner']!='H50' else '')
