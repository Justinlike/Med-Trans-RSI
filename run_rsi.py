"""Run from RSI. See README.md."""
import argparse
import json
import math
from pathlib import Path
import random
import subprocess
import sys

from harness.agent import aggregate, demo, nfe, propose


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def run(cfg, output, policy, evaluate, *, initial=None, rule=None, trace=None):
    rng = random.Random(cfg["seed"])
    space = [dict(method=m, steps=s) for m in cfg["methods"] for s in cfg["steps"]]
    if (cfg["baseline"] not in space or any(p["method"] not in ("heun", "euler")
            or type(p["steps"]) is not int or p["steps"] < 1 for p in space)
            or cfg["rounds"] < 1 or any(not math.isfinite(cfg[k]) or cfg[k] < 0
            for k in ("max_psnr_drop", "max_ssim_drop"))):
        raise ValueError("Invalid search space, baseline, budget or tolerance")
    if initial is not None and (policy != "adaptive" or initial not in space
                                or initial == cfg["baseline"]):
        raise ValueError("Expected a non-baseline, in-grid adaptive warm start")
    history = []
    best = None
    for i in range(cfg["rounds"] + 1):
        if i == 0:
            p, reason = cfg["baseline"], "baseline"
        elif i == 1 and initial is not None:
            p, reason = initial, "re-evaluate previous task winner"
        else:
            p, reason = propose(space, history, rng, policy, rule=rule)
        if p is None:
            break
        folder = None
        if output is not None:
            folder = output / f"round_{i:03d}"
            folder.mkdir()
        row = dict(round=i, params=p, reason=reason, nfe=nfe(p), accepted=False)
        if folder is not None:
            save(folder / "proposal.json", row)
        try:
            scores = evaluate(p, folder)
            if not all(math.isfinite(scores[k]) for k in ("psnr", "ssim")):
                raise ValueError("Non-finite metric")
            if not i:
                baseline = scores
            feasible = all(scores[k] >= baseline[k] - cfg[f"max_{k}_drop"]
                           for k in ("psnr", "ssim"))
            row.update(scores=scores, feasible=feasible)
            if feasible and (best is None or nfe(p) < best["nfe"]):
                row["accepted"] = True
                best = row
        except (subprocess.CalledProcessError, ValueError) as exc:
            row["error"] = str(exc)
        row["best_round"] = best["round"] if best else None
        history.append(row)
        if output is not None:
            with (output / "history.jsonl").open("a") as f:
                print(json.dumps(row, allow_nan=False), file=f)
            print(row, flush=True)
        if trace is not None:
            trace.append(row)
        if best is None:
            raise RuntimeError("Baseline failed. Inspect round_000 and history.jsonl")
        if output is not None:
            save(output / "best.json", best)
    if not any("scores" in h for h in history[1:]):
        raise RuntimeError("No successful candidate evaluation")
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulated sampling feedback only")
    parser.add_argument("--policy", choices=["adaptive", "random"], default="adaptive")
    parser.add_argument("--experiment", type=Path, default=Path("harness/experiment.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.experiment.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "manifest.json", dict(mode="demo", policy=args.policy, experiment=cfg))
    print("demo best:", run(cfg, args.output, args.policy, lambda p, folder: demo(p)))
