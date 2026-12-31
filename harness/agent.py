"""Feedback-driven search over the existing JCT integrators."""
from statistics import mean


def nfe(p):
    # JCT always takes its last step with Euler.
    return p["steps"] if p["method"] == "euler" else 2 * p["steps"] - 1


def propose(space, history, rng, policy, *, rule=None):
    remaining = [p for p in space if all(p != h["params"] for h in history)]
    if not remaining:
        return None, "exhausted"
    if policy == "random":
        return rng.choice(remaining), "uniform without replacement"

    # Explore both methods. Refine the boundary between failed and passing steps.
    # Monotonicity is only a heuristic. Fall back to sampling unexplored points.
    options = []
    for method in sorted({p["method"] for p in remaining}):
        trials = [h for h in history if h["params"]["method"] == method]
        low = max([h["params"]["steps"] for h in trials if h.get("feasible") is False] + [0])
        high = min([h["params"]["steps"] for h in trials if h.get("feasible")] +
                   [max(p["steps"] for p in space) + 1])
        choices = [p for p in remaining if p["method"] == method and low < p["steps"] < high]
        if choices:
            # Zero offsets reproduce the original midpoint and method priority.
            e, h, bias = rule or (0, 0, 0)
            q = (5 + (e if method == "euler" else h)) / 10
            mid = low + (high - low) * q
            p = min(choices, key=lambda x: abs(x["steps"] - mid))
            priority = len(trials) + (bias / 2 if method == "heun" else 0)
            reason = f"{method}: probe ({low}, {high})"
            if rule:
                reason += f" q={q}, priority={priority}"
            options.append((priority, nfe(p), method, p, reason))
    if options:
        return min(options)[-2:]
    return rng.choice(remaining), "check unexplored points outside estimated boundaries"


def aggregate(summary):
    patients = {}
    seen = set()
    for row in summary["groups"]["validation"]["patches"]:
        key = (row["subject_id"], row["patch_index"])
        if row["split"] != "val" or key in seen:
            raise ValueError("Expected unique validation patches")
        seen.add(key)
        patients.setdefault(key[0], []).append(row)
    return {k: mean(mean(float(r[k]) for r in rows) for rows in patients.values())
            for k in ("psnr", "ssim")}


def demo(p):
    # Artificial response surface for testing control flow only.
    penalty = (1 if p["method"] == "heun" else 3) * (10 / p["steps"]) ** 2
    return {"psnr": 30 - penalty, "ssim": .9 - .02 * penalty}
