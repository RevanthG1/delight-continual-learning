"""
stats.py -- the pre-registered statistics (docs/PREREGISTRATION.md, "Statistics").

WHAT THIS FILE DOES
-------------------
1. clear_difference      : "Is condition B clearly better than condition A on the exam?"
                           Uses question_bootstrap_diff (primary CI) plus the rule that
                           all seeds must agree in sign; also reports the cautious
                           two-level paired_bootstrap_diff (secondary). (Amendment 1.)
2. mean_ci_over_seeds    : average of a number over seeds, with a 95% interval
                           (used for the shaded bands on curve plots).
3. difficulty_slice      : labels a GSM8K question easy / medium / hard.
4. ship_verdict          : applies Revanth's "poker rule" (ship only if better
                           overall AND not clearly worse on any difficulty slice).
5. load_runs             : reads finished run folders into one tidy table.

Only numpy / pandas / scipy are needed. No GPU.

HOW TO READ A CONFIDENCE INTERVAL (CI) HERE
-------------------------------------------
A 95% CI of [+1.0, +4.0] points means: "given how much the result jumps
around between seeds and between questions, the true improvement is very
probably somewhere between 1 and 4 points." If the CI includes 0 (for example
[-1.0, +3.0]), or the seeds disagree in sign, we say "no clear difference",
as the pre-registration (Amendment 1) requires.
"""

import glob
import json
import math
import os
import random
import re

import numpy as np

from common import read_jsonl, wilson_interval  # noqa: F401  (wilson_interval re-exported for convenience)


# ---------------------------------------------------------------------------
# 1. Paired comparisons of two conditions
# ---------------------------------------------------------------------------
# Pre-registration, Amendment 1 (2026-12-16, before any training result):
#   PRIMARY   = question_bootstrap_diff + "all seeds agree in sign" (see clear_difference)
#   SECONDARY = paired_bootstrap_diff (the original two-level bootstrap; reported, more cautious)
# Phase 3's two primary comparisons use a 97.5% CI (ci=0.975), because two
# comparisons are made (Bonferroni correction). Everything else uses 95%.

def _as_seed_by_question(x, name):
    """Turn the input into a 2-D float array: one row per seed, one column per question."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:          # a single run (e.g. the base model) -> one row
        x = x[None, :]
    if x.ndim != 2:
        raise ValueError(f"{name} must have shape (n_seeds, n_questions), got {x.shape}")
    return x


def _paired_difference(a, b):
    """b - a as a (n_seeds, n_questions) array, after checking the shapes match.

    If `a` has only one row (e.g. the base model, which is deterministic and
    has no seeds), that row is compared against every seed of `b`.
    """
    a = _as_seed_by_question(a, "a")
    b = _as_seed_by_question(b, "b")
    if a.shape[0] == 1 and b.shape[0] > 1:
        a = np.repeat(a, b.shape[0], axis=0)
    if a.shape != b.shape:
        raise ValueError(f"a and b must have the same shape, got {a.shape} and {b.shape}")
    return b - a


def _same_sign(per_seed):
    """True if every per-seed difference is above 0, or every one is below 0 (a 0 breaks it)."""
    per_seed = np.asarray(per_seed)
    return bool((per_seed > 0).all() or (per_seed < 0).all())


def question_bootstrap_diff(a, b, n_boot=10000, seed=0, ci=0.95):
    """PRIMARY method: average difference (b minus a), with a bootstrap CI over questions.

    INPUTS
      a, b : arrays of shape (n_seeds, n_questions) holding 1 (right) or 0 (wrong).
             Row i of `a` and of `b` come from the SAME seed; column j is the SAME
             exam question in both (paired design).
      n_boot : number of bootstrap resamples (pre-registered: 10,000).
      seed   : random seed of the bootstrap itself, so results are repeatable.
      ci     : confidence level: 0.95, or 0.975 for Phase 3's two primary comparisons.

    HOW IT WORKS
      1. For each exam question, average the difference (b - a) over the seeds.
         That gives one number per question, e.g. +1/3 if B fixed it in one seed.
      2. Resample those per-question numbers with replacement many times; the
         spread of their averages gives the CI.
    This measures "question luck" (a different set of exam questions could
    favour one side). With only 3 seeds it does NOT fully measure "seed luck"
    (another training run could have come out better or worse). That is why the
    amended rule also requires all seeds to agree in sign (see clear_difference).

    RETURNS a dict:
      diff, ci_low, ci_high  -- mean difference and its CI (fractions: 0.03 = 3 points)
      per_seed               -- the difference for each seed separately
      all_seeds_same_sign    -- True if every seed's difference is > 0, or every one is < 0
      ci_level, n_seeds, n_questions, n_boot, method
    """
    diff = _paired_difference(a, b)
    n_seeds, n_questions = diff.shape
    per_question = diff.mean(axis=0)          # one number per question
    rng = np.random.default_rng(seed)

    boot_means = np.empty(n_boot)
    for k in range(n_boot):
        pick = rng.integers(0, n_questions, size=n_questions)   # questions, with replacement
        boot_means[k] = per_question[pick].mean()

    tail = 100 * (1 - ci) / 2                                   # 2.5 for a 95% CI
    ci_low, ci_high = np.percentile(boot_means, [tail, 100 - tail])
    per_seed = diff.mean(axis=1)
    return {
        "method": "question bootstrap (primary)",
        "diff": float(diff.mean()),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "per_seed": [float(v) for v in per_seed],
        "all_seeds_same_sign": _same_sign(per_seed) if n_seeds > 1 else None,
        "ci_level": ci,
        "n_seeds": int(n_seeds),
        "n_questions": int(n_questions),
        "n_boot": int(n_boot),
    }


def paired_bootstrap_diff(a, b, n_boot=10000, seed=0, ci=0.95):
    """SECONDARY method (the original pre-registered one): two-level bootstrap.

    Same inputs and outputs as question_bootstrap_diff, but every resample
    picks seeds with replacement AND questions with replacement (the same
    question picks for every chosen seed and both conditions).

    WHY IT IS NOW ONLY SECONDARY
      Resampling both ways counts part of the noise twice (each seed's
      answer-to-answer randomness is picked up by BOTH the seed draw and the
      question draw), so the CI is too wide. In simulations with 3 seeds x 300
      questions (2026-12-16) it was about 1.5x wider than ideal and contained
      the true difference 99-100% of the time instead of 95%. It is still
      reported, as a cautious second opinion. Also note: with only 3 seeds
      there are just 10 distinct ways to draw seeds, so the seed part is coarse.
    """
    diff = _paired_difference(a, b)
    n_seeds, n_questions = diff.shape
    rng = np.random.default_rng(seed)

    boot_means = np.empty(n_boot)
    for k in range(n_boot):
        seed_pick = rng.integers(0, n_seeds, size=n_seeds)              # seeds, with replacement
        question_pick = rng.integers(0, n_questions, size=n_questions)  # questions, with replacement
        boot_means[k] = diff[np.ix_(seed_pick, question_pick)].mean()

    tail = 100 * (1 - ci) / 2
    ci_low, ci_high = np.percentile(boot_means, [tail, 100 - tail])
    per_seed = diff.mean(axis=1)
    return {
        "method": "two-level bootstrap (secondary)",
        "diff": float(diff.mean()),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "per_seed": [float(v) for v in per_seed],
        "all_seeds_same_sign": _same_sign(per_seed) if n_seeds > 1 else None,
        "ci_level": ci,
        "n_seeds": int(n_seeds),
        "n_questions": int(n_questions),
        "n_boot": int(n_boot),
    }


def clear_difference(a, b, n_boot=10000, seed=0, ci=0.95, two_level_primary=False):
    """The amended pre-registered decision: is there a CLEAR difference between a and b?

    A difference counts only if BOTH:
      (a) the primary (question bootstrap) CI excludes 0, and
      (b) every seed's difference has the same sign as that CI.
    (With a single seed, e.g. two deterministic runs, only (a) applies.)

    Returns a dict with:
      direction  -- "better" (b > a), "worse" (b < a), or "none" (no clear difference)
      reason     -- plain-English explanation
      primary    -- the question_bootstrap_diff result
      secondary  -- the paired_bootstrap_diff result (reported only, never decides)
    """
    primary = question_bootstrap_diff(a, b, n_boot=n_boot, seed=seed, ci=ci)
    secondary = paired_bootstrap_diff(a, b, n_boot=n_boot, seed=seed, ci=ci)
    if two_level_primary:   # Amendment 2: seed SD > 1.5 points -> the two-level CI decides
        primary, secondary = secondary, primary
    per_seed = np.asarray(primary["per_seed"])
    one_seed = primary["n_seeds"] == 1
    level = f"{100 * ci:g}%"

    if primary["ci_low"] > 0 and (one_seed or (per_seed > 0).all()):
        direction, reason = "better", f"{level} CI above 0 and every seed positive"
    elif primary["ci_high"] < 0 and (one_seed or (per_seed < 0).all()):
        direction, reason = "worse", f"{level} CI below 0 and every seed negative"
    elif primary["ci_low"] > 0 or primary["ci_high"] < 0:
        direction, reason = "none", f"{level} CI excludes 0 but the seeds disagree in sign"
    else:
        direction, reason = "none", f"{level} CI includes 0"
    return {"direction": direction, "reason": reason, "primary": primary, "secondary": secondary}


def describe_difference(result, name_a="A", name_b="B"):
    """One plain-English sentence for a clear_difference result."""
    p, s = result["primary"], result["secondary"]
    verdict = {"better": f"{name_b} is better than {name_a}",
               "worse": f"{name_b} is worse than {name_a}",
               "none": f"no clear difference between {name_b} and {name_a}"}[result["direction"]]
    level = f"{100 * p['ci_level']:g}%"
    seeds = ", ".join(f"{100 * v:+.1f}" for v in p["per_seed"])
    return (f"{verdict} ({result['reason']}): {100 * p['diff']:+.1f} points, "
            f"{level} CI {100 * p['ci_low']:+.1f} to {100 * p['ci_high']:+.1f} "
            f"({'question-bootstrap' if 'two-level' in p['method'] else 'cautious two-level'} CI "
            f"{100 * s['ci_low']:+.1f} to {100 * s['ci_high']:+.1f}); "
            f"per seed: {seeds}")

# ---------------------------------------------------------------------------
# 2. Mean and CI over seeds (for curves)
# ---------------------------------------------------------------------------
def mean_ci_over_seeds(values, confidence=0.95):
    """Mean of a few per-seed numbers, with a t-based confidence interval.

    Example: exam accuracy at step 100 for seeds 1, 2, 3 -> [0.52, 0.55, 0.50].
    Returns (mean, low, high). With 3 seeds the interval is wide on purpose:
    the t-distribution accounts for how little 3 numbers tell us
    (the multiplier is 4.30 instead of the familiar 1.96).
    With a single value there is no spread to measure, so low = high = mean.
    """
    from scipy import stats as scipy_stats

    values = np.asarray([v for v in values if v is not None and not np.isnan(v)], dtype=float)
    n = len(values)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    mean = float(values.mean())
    if n == 1:
        return (mean, mean, mean)
    standard_error = values.std(ddof=1) / math.sqrt(n)
    t_multiplier = scipy_stats.t.ppf(0.5 + confidence / 2, df=n - 1)
    return (mean, mean - t_multiplier * standard_error, mean + t_multiplier * standard_error)


# ---------------------------------------------------------------------------
# 3. Difficulty slices
# ---------------------------------------------------------------------------
SLICE_ORDER = ["easy", "medium", "hard"]


def solution_steps(gold_answer_text):
    """Number of non-empty lines in the GSM8K reference solution before '####'."""
    reasoning = gold_answer_text.split("####")[0]
    return sum(1 for line in reasoning.splitlines() if line.strip())


def difficulty_slice(gold_answer_text):
    """Pre-registered difficulty label: easy (<=3 lines), medium (4-5), hard (>=6).

    The line count of the reference solution is a rough proxy for how many
    reasoning steps the question needs.
    """
    steps = solution_steps(gold_answer_text)
    if steps <= 3:
        return "easy"
    if steps <= 5:
        return "medium"
    return "hard"


def exam_and_dev_ids(data_dir):
    """Load data/exam_ids.json and data/dev_ids.json; create them if missing.

    Re-creation uses exactly the same recipe as the Phase 0 notebook, so the
    lists come out identical: shuffle the 1319 GSM8K test question numbers
    with random.Random(0); the first 300 are the exam, the next 200 are dev.
    An existing file is never overwritten.
    """
    exam_path = os.path.join(data_dir, "exam_ids.json")
    dev_path = os.path.join(data_dir, "dev_ids.json")
    order = list(range(1319))
    random.Random(0).shuffle(order)
    os.makedirs(data_dir, exist_ok=True)
    if not os.path.exists(exam_path):
        with open(exam_path, "w") as f:
            json.dump(sorted(order[:300]), f)
    if not os.path.exists(dev_path):
        with open(dev_path, "w") as f:
            json.dump(sorted(order[300:500]), f)
    with open(exam_path) as f:
        exam_ids = json.load(f)
    with open(dev_path) as f:
        dev_ids = json.load(f)
    assert len(exam_ids) == 300 and len(dev_ids) == 200
    assert not set(exam_ids) & set(dev_ids), "Exam and dev sets overlap!"
    return exam_ids, dev_ids


def exam_slices(data_dir):
    """Return {exam question index: 'easy'/'medium'/'hard'} (needs the GSM8K dataset)."""
    from datasets import load_dataset

    exam_ids, _ = exam_and_dev_ids(data_dir)
    test = load_dataset("openai/gsm8k", "main", split="test")
    return {i: difficulty_slice(test[i]["answer"]) for i in exam_ids}


# ---------------------------------------------------------------------------
# 4. The ship rule
# ---------------------------------------------------------------------------
def ship_verdict(a, b, slices, n_boot=10000, seed=0, ci=0.95,
                 name_a="reference", name_b="delight", two_level_primary=False):
    """Apply the pre-registered ship rule (as amended) to condition b (delight) vs a (reference).

    a, b   : (n_seeds, n_questions) arrays of 0/1, paired as in question_bootstrap_diff.
    slices : list of length n_questions with 'easy' / 'medium' / 'hard'
             (the label of each question column, in the same order).
    ci     : CI level. Use 0.975 for Phase 3's two primary comparisons
             (delight vs highest_grade, delight vs random), 0.95 otherwise.

    Rule: b "ships" only if
      (1) overall, b is clearly better (clear_difference says "better": the
          primary CI is entirely above 0 AND every seed's difference is above 0), AND
      (2) no difficulty slice is clearly worse (clear_difference says "worse"
          on that slice's questions alone, at the same CI level).
    Note: (2) uses the same "clear" definition as everything else, so a slice
    must also be negative in every seed to block shipping. The hard slice has
    only 40 exam questions, so (2) is a weak check there.

    Returns a dict with every number and a plain-English 'verdict' string.
    """
    a = _as_seed_by_question(a, "a")
    b = _as_seed_by_question(b, "b")
    slices = np.asarray(slices)
    if len(slices) != b.shape[1]:
        raise ValueError("slices must have one label per question column")

    overall = clear_difference(a, b, n_boot=n_boot, seed=seed, ci=ci, two_level_primary=two_level_primary)
    by_slice = {}
    for label in SLICE_ORDER + sorted(set(slices) - set(SLICE_ORDER)):
        columns = np.where(slices == label)[0]
        if len(columns) == 0:
            continue
        result = clear_difference(a[:, columns], b[:, columns], n_boot=n_boot, seed=seed, ci=ci,
                                  two_level_primary=two_level_primary)
        result["clearly_worse"] = result["direction"] == "worse"
        by_slice[label] = result

    better_overall = overall["direction"] == "better"
    worse_slices = [label for label, r in by_slice.items() if r["clearly_worse"]]
    ships = better_overall and not worse_slices

    p = overall["primary"]
    numbers = (f"{100 * p['diff']:+.1f} points, {100 * ci:g}% CI {100 * p['ci_low']:+.1f} "
               f"to {100 * p['ci_high']:+.1f}, per seed "
               + ", ".join(f"{100 * v:+.1f}" for v in p["per_seed"]))
    if ships:
        verdict = (f"SHIPS: {name_b} is clearly better than {name_a} overall ({numbers}) "
                   f"and not clearly worse on any slice.")
    elif not better_overall:
        verdict = (f"DOES NOT SHIP: {name_b} is not clearly better than {name_a} overall "
                   f"({numbers}; {overall['reason']}).")
        if worse_slices:
            verdict += f" It is also clearly worse on: {', '.join(worse_slices)}."
    else:
        verdict = (f"DOES NOT SHIP: {name_b} is better than {name_a} overall ({numbers}) but clearly "
                   f"worse on: {', '.join(worse_slices)}.")

    return {
        "comparison": f"{name_b} minus {name_a}",
        "ci_level": ci,
        "overall": overall,
        "by_slice": by_slice,
        "better_overall": better_overall,
        "worse_slices": worse_slices,
        "ships": ships,
        "verdict": verdict,
    }

# ---------------------------------------------------------------------------
# 5. Loading run folders
# ---------------------------------------------------------------------------
# Long text columns are dropped from the table to keep it small.
_TEXT_COLUMNS = ["question", "gold_answer_text", "output", "pred_text", "prompt"]
_EVAL_FILE = re.compile(r"^eval_(step|round)(\d+)\.jsonl$")


def _condition_of(config, folder):
    # train_grpo.py stores its settings under "args"; look there too.
    config = {**config.get("args", {}), **config}
    for key in ("condition", "loss", "rule"):
        if config.get(key) is not None:
            return str(config[key])
    raise ValueError(f"{folder}/config.json has no 'condition', 'loss' or 'rule' key")


def _examples_used_lookup(folder):
    """From metrics.jsonl: {('round' or 'step', N): train_examples_used} (last row per N wins)."""
    lookup = {}
    for row in read_jsonl(os.path.join(folder, "metrics.jsonl")):
        if "train_examples_used" not in row:
            continue
        for kind in ("round", "step"):
            if kind in row and row[kind] is not None:
                lookup[(kind, int(row[kind]))] = row["train_examples_used"]
    return lookup


def load_runs(pattern):
    """Read every run folder matching a glob pattern into one tidy pandas table.

    A run folder holds:
      config.json            -- must say the condition ('condition', else 'loss',
                                else 'rule') and the 'seed'
      eval_step{N}.jsonl     -- Phase 1/2 exam answers after N training steps, or
      eval_round{N}.jsonl    -- Phase 3/4 exam answers after N rounds
      metrics.jsonl          -- (optional) rows with 'round' (or 'step') and
                                'train_examples_used'

    One output row per (run, evaluation point, exam question), with columns:
      condition, seed, run_dir, kind ('step'/'round'), step_or_round,
      examples_used (NaN if unknown), index, strict_correct, format_ok,
      lenient_correct, slice (if the eval rows include gold_answer_text),
      plus any other short fields present in the eval rows.

    If a question appears twice in one eval file (e.g. after a resume), the
    later row wins, as in the Phase 0 notebook. Two folders with the same
    condition and seed are an error (we would silently double-count them).
    """
    import pandas as pd

    folders = sorted(f for f in glob.glob(pattern) if os.path.isdir(f))
    if not folders:
        raise FileNotFoundError(f"No run folders match {pattern!r}")

    tables, seen = [], {}
    for folder in folders:
        config_path = os.path.join(folder, "config.json")
        if not os.path.exists(config_path):
            print("Skipping (no config.json):", folder)
            continue
        with open(config_path) as f:
            config = json.load(f)
        condition = _condition_of(config, folder)
        seed = config.get("seed", config.get("args", {}).get("seed"))
        key = (condition, seed)
        if key in seen:
            raise ValueError(f"Two run folders for condition={condition!r}, seed={seed!r}: "
                             f"{seen[key]} and {folder}")
        seen[key] = folder
        examples_used = _examples_used_lookup(folder)

        for name in sorted(os.listdir(folder)):
            match = _EVAL_FILE.match(name)
            if not match:
                continue
            kind, number = match.group(1), int(match.group(2))
            rows = {row["index"]: row for row in read_jsonl(os.path.join(folder, name))}
            if not rows:
                continue
            table = pd.DataFrame(list(rows.values()))
            if "gold_answer_text" in table.columns:
                table["slice"] = table["gold_answer_text"].map(difficulty_slice)
            table = table.drop(columns=[c for c in _TEXT_COLUMNS if c in table.columns])
            table.insert(0, "condition", condition)
            table.insert(1, "seed", seed)
            table.insert(2, "run_dir", folder)
            table.insert(3, "kind", kind)
            table.insert(4, "step_or_round", number)
            table.insert(5, "examples_used", examples_used.get((kind, number), np.nan))
            tables.append(table)

    if not tables:
        raise FileNotFoundError(f"No eval_step*/eval_round* files found under {pattern!r}")
    df = pd.concat(tables, ignore_index=True)
    for column in ("strict_correct", "format_ok", "lenient_correct"):
        if column in df.columns:
            df[column] = df[column].astype(float)
    return df


def paired_arrays(df, condition_a, condition_b, step_or_round, metric="strict_correct"):
    """Pull two aligned (n_seeds, n_questions) arrays out of a load_runs table.

    Checks the pairing before returning: both conditions must have the same
    seeds and exactly the same exam questions, otherwise it stops with an
    error. (A condition with a single seed-less run, like the base model, is
    allowed as condition_a; it is compared against every seed of b.)
    Returns (a, b, seeds, question_indices).
    """
    def matrix(condition):
        part = df[(df["condition"] == condition) & (df["step_or_round"] == step_or_round)]
        if part.empty:
            raise ValueError(f"No rows for condition={condition!r} at step/round {step_or_round}")
        # A run without a seed (the base model) gets the placeholder seed -1.
        part = part.assign(seed=part["seed"].fillna(-1))
        # One row per seed, one column per exam question.
        wide = part.pivot(index="seed", columns="index", values=metric)
        if wide.isna().any().any():
            raise ValueError(f"{condition!r} at {step_or_round}: some seeds are missing some questions")
        return wide.sort_index().sort_index(axis=1)

    wide_a, wide_b = matrix(condition_a), matrix(condition_b)
    if list(wide_a.columns) != list(wide_b.columns):
        raise ValueError(f"{condition_a!r} and {condition_b!r} were graded on different questions")
    if len(wide_a) > 1 and list(wide_a.index) != list(wide_b.index):
        raise ValueError(f"{condition_a!r} and {condition_b!r} have different seeds: "
                         f"{list(wide_a.index)} vs {list(wide_b.index)}")
    return wide_a.to_numpy(), wide_b.to_numpy(), list(wide_b.index), list(wide_b.columns)
