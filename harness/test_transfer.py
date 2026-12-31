import json
import tempfile
import unittest
from pathlib import Path

from harness.agent import demo
from run_rsi import run
from transfer import score, sequence, summarize


class TransferTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = json.loads(Path('harness/experiment.json').read_text())
        self.tasks = json.loads(Path('harness/tasks.json').read_text())

    def test_first_task_matches_original(self):
        for m in self.cfg['methods']:
            for s in self.cfg['steps']:
                p = dict(method=m, steps=s)
                self.assertEqual(score(self.tasks[0],p),demo(p))
        sequence(self.root/'run',self.tasks[:1],self.cfg)
        t = self.root/'run/task_01'
        self.assertEqual((t/'cold/history.jsonl').read_bytes(),
                         (t/'warm/history.jsonl').read_bytes())

    def test_changing_only_predecessor_changes_warm_proposal(self):
        target = self.tasks[1]
        a = sequence(self.root/'a',[self.tasks[0],target],self.cfg)
        b = sequence(self.root/'b',[self.tasks[4],target],self.cfg)
        self.assertEqual(a[2],b[2])  # identical cold control
        self.assertEqual((a[3]['first'],b[3]['first']),('E40','H20'))
        self.assertEqual(a[3]['first'],a[1]['winner'])
        self.assertEqual(b[3]['first'],b[1]['winner'])

    def test_reevaluate_and_recover(self):
        rows = sequence(self.root/'run',self.tasks[:3],self.cfg)
        self.assertEqual(rows[-1]['first'],'E40')
        self.assertFalse(rows[-1]['first_pass'])
        self.assertEqual(rows[-1]['best_1'],99)
        self.assertEqual(rows[-1]['winner'],'E45')
        h = [json.loads(x) for x in (self.root/'run/task_03/warm/history.jsonl').read_text().splitlines()]
        self.assertEqual(h[0]['scores'],score(self.tasks[2],self.cfg['baseline']))
        self.assertEqual(h[1]['scores'],score(self.tasks[2],h[1]['params']))
        self.assertEqual(h[1]['best_round'],0)

    def test_restart_equivalence_and_no_future_data(self):
        all_rows = sequence(self.root/'all',self.tasks[:4],self.cfg)
        prefix = sequence(self.root/'part',self.tasks[:2],self.cfg)
        mem = json.loads((self.root/'part/memory.json').read_text())
        self.assertEqual(set(mem),{'source','params'})
        suffix = sequence(self.root/'rest',self.tasks[2:4],self.cfg,mem)
        self.assertEqual(prefix+suffix,all_rows)

    def test_budget_and_memory_chain(self):
        rows = sequence(self.root/'run',self.tasks,self.cfg)
        for i in range(len(self.tasks)):
            pair = rows[2*i:2*i+2]
            if i:
                self.assertEqual(pair[1]['first'],rows[2*i-1]['winner'])
                self.assertEqual(pair[1]['source'],self.tasks[i-1]['id'])
            for r in pair:
                path = self.root/'run'/f'task_{i+1:02d}'/r['arm']/'history.jsonl'
                h = [json.loads(x) for x in path.read_text().splitlines()]
                self.assertEqual(len(h),self.cfg['rounds']+1)
                self.assertEqual(len({tuple(t['params'].values()) for t in h}),len(h))
                self.assertEqual(r['total'],sum(t['nfe'] for t in h))
                self.assertGreaterEqual(r['final'],r['optimum'])
        stats = summarize(rows[2:])
        self.assertEqual(stats['warm']['tasks'],11)
        self.assertGreater(stats['best_1']['worse'],0)

    def test_baseline_fallback_and_invalid_memory(self):
        prior = dict(source='old',params=self.cfg['baseline'])
        rows = sequence(self.root/'run',self.tasks[:1],self.cfg,prior)
        self.assertEqual(rows[0]['first'],rows[1]['first'])
        with self.assertRaises(ValueError):
            run(self.cfg,self.root,'adaptive',None,initial=dict(method='euler',steps=99))
