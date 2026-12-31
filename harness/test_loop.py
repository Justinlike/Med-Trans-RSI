import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from run_rsi import run
from harness.agent import aggregate, demo, nfe


class LoopTest(unittest.TestCase):
    def test_cost(self):
        self.assertEqual(nfe(dict(method="heun", steps=50)), 99)
        self.assertEqual(nfe(dict(method="euler", steps=50)), 50)

    def test_patient_weighting_and_split(self):
        rows = [dict(subject_id=s, patch_index=i, split="val", psnr=v, ssim=.8)
                for i, (s, v) in enumerate([("a", 20), ("a", 30), ("b", 35)])]
        summary = {"groups": {"validation": {"patches": rows}}}
        self.assertEqual(aggregate(summary)["psnr"], 30)
        rows[0]["split"] = "test"
        with self.assertRaises(ValueError):
            aggregate(summary)

    def simulate(self, policy="adaptive", evaluator=lambda p, d: demo(p)):
        cfg = json.loads(Path("harness/experiment.json").read_text())
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp)
            best = run(cfg, out, policy, evaluator)
            rows = [json.loads(r) for r in (out / "history.jsonl").read_text().splitlines()]
            self.assertEqual(best, rows[best["round"]])
            self.assertEqual(len(rows), 11)
            self.assertEqual(len({tuple(h["params"].values()) for h in rows}), 11)
            return rows

    def test_feedback_changes_next_proposal(self):
        normal = self.simulate()
        passed = self.simulate(evaluator=lambda p, d: dict(psnr=30, ssim=.9))
        self.assertEqual(normal[1]["best_round"], 0)
        self.assertNotEqual(normal[2]["params"], passed[2]["params"])
        self.assertEqual(normal[2]["best_round"], 2)

    def test_failed_trial(self):
        def evaluate(p, folder):
            if folder.name == "round_001":
                return dict(psnr=float("nan"), ssim=.9)
            return demo(p)
        rows = self.simulate(evaluator=evaluate)
        self.assertIn("error", rows[1])
        self.assertEqual(rows[1]["best_round"], 0)

    def test_random_replay(self):
        self.assertEqual(self.simulate("random"), self.simulate("random"))
