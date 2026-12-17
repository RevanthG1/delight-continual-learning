"""
phase1_gate.py -- the pre-registered Phase 1 checks, in one place.

  .venv/bin/python scripts/phase1_gate.py [--runs "runs/phase1/grpo/seed*"] [--step 150]

What it reports (docs/PREREGISTRATION.md, Phase 1 + Amendments 1-2):
  1. Harness check: each seed's step-0 exam answers equal the base model's (results/phase0_mac_exam.jsonl).
  2. GATE: step-150 exam accuracy vs the base model, paired (Amendment 1 rule: 95% question-bootstrap CI
     excludes 0 AND all seeds agree in sign). Passing = "better".
  3. Seed SD of step-150 exam accuracy (sample SD, n-1) and the Amendment 2 switch:
     SD <= 1.5 points -> keep the question bootstrap as primary; > 1.5 -> two-level bootstrap becomes primary.
     If the switch fires, the gate is re-judged with the two-level CI too (and all seeds same sign).
  4. Accuracy at every evaluated step, per seed.
Writes results/phase1_gate.json and prints a plain-English summary.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT, "src"))

from common import read_jsonl  # noqa: E402
from stats import clear_difference  # noqa: E402

SD_SWITCH_POINTS = 1.5


def by_index(path):
    rows = {r["index"]: r for r in read_jsonl(path)}   # later row wins (resume), as in load_runs
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/phase1/grpo/seed*")
    ap.add_argument("--step", type=int, default=150)
    ap.add_argument("--base", default="results/phase0_mac_exam.jsonl")
    ap.add_argument("--out", default="results/phase1_gate.json")
    ap.add_argument("--n_boot", type=int, default=10000)
    args = ap.parse_args()
    os.chdir(PROJECT)

    base = by_index(args.base)
    idx = sorted(base)
    assert len(idx) == 300, f"base has {len(idx)} questions, expected 300"
    base_vec = np.array([[float(base[i]["strict_correct"]) for i in idx]])

    folders = sorted(f for f in glob.glob(args.runs) if os.path.isdir(f))
    report = {"runs": folders, "step": args.step, "per_seed": {}, "harness_step0": {}}
    finals, seeds = [], []
    for f in folders:
        seed = json.load(open(os.path.join(f, "config.json")))["args"]["seed"]
        curve = {}
        for p in sorted(glob.glob(os.path.join(f, "eval_step*_summary.json"))):
            s = json.load(open(p))
            curve[int(s["step"])] = s["strict_accuracy"]
        report["per_seed"][seed] = curve
        # 1. harness check: step 0 == base model
        s0 = os.path.join(f, "eval_step0.jsonl")
        if os.path.exists(s0):
            r0 = by_index(s0)
            same_text = sum(r0[i]["output"] == base[i]["output"] for i in idx if i in r0)
            same_grade = sum(r0[i]["strict_correct"] == base[i]["strict_correct"] for i in idx if i in r0)
            report["harness_step0"][seed] = {"n": len(r0), "same_grade": same_grade, "same_text": same_text}
        fin = os.path.join(f, f"eval_step{args.step}.jsonl")
        if os.path.exists(fin):
            r = by_index(fin)
            assert sorted(r) == idx, f"{fin}: different exam questions than the base model"
            finals.append([float(r[i]["strict_correct"]) for i in idx])
            seeds.append(seed)

    report["seeds_with_final"] = seeds
    if len(finals) < 3:
        print(f"Only {len(finals)} seed(s) have step {args.step}; the gate needs 3.")
    if finals:
        b = np.array(finals)
        accs = b.mean(axis=1)
        sd_points = float(100 * accs.std(ddof=1)) if len(accs) > 1 else float("nan")
        res = clear_difference(base_vec, b, n_boot=args.n_boot, seed=0, ci=0.95)
        switch = bool(len(accs) > 1 and sd_points > SD_SWITCH_POINTS)
        sec = res["secondary"]
        if switch:   # Amendment 2: two-level CI becomes primary
            per_seed = np.array(sec["per_seed"])
            passed = bool(sec["ci_low"] > 0 and (per_seed > 0).all())
        else:
            passed = res["direction"] == "better"
        report.update({
            "base_exam_acc": float(base_vec.mean()),
            "final_acc_per_seed": dict(zip(seeds, map(float, accs))),
            "final_acc_mean": float(accs.mean()),
            "seed_sd_points": sd_points,
            "amendment2_switch_to_two_level": switch,
            "gate_primary": res["primary"], "gate_two_level": sec,
            "gate_direction_question_bootstrap": res["direction"], "gate_reason": res["reason"],
            "gate_passed": passed if len(finals) >= 3 else None,
        })
        p = res["primary"]
        print(f"Base exam {100*base_vec.mean():.1f}%. Step {args.step}: "
              + ", ".join(f"seed {s} {100*a:.1f}%" for s, a in zip(seeds, accs))
              + f" (mean {100*accs.mean():.1f}%, seed SD {sd_points:.2f} pts).")
        print(f"Difference vs base: {100*p['diff']:+.1f} pts; question-bootstrap 95% CI "
              f"{100*p['ci_low']:+.1f} to {100*p['ci_high']:+.1f}; two-level CI "
              f"{100*sec['ci_low']:+.1f} to {100*sec['ci_high']:+.1f}; per seed "
              + ", ".join(f"{100*v:+.1f}" for v in p["per_seed"]))
        print(f"Amendment 2: SD {'>' if switch else '<='} {SD_SWITCH_POINTS} -> primary CI = "
              f"{'two-level' if switch else 'question bootstrap'}.")
        print(f"GATE: {'PASSED' if passed else 'NOT passed'}"
              + ("" if len(finals) >= 3 else " (provisional: fewer than 3 seeds)"))
    print("Step-0 harness check (should be 300/300 same grade):", report["harness_step0"])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=1, default=str)
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
