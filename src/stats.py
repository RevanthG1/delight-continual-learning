"""
stats.py -- the pre-registered statistics (docs/PREREGISTRATION.md, "Statistics").

WHAT THIS FILE DOES
-------------------
1. paired_bootstrap_diff : "Is condition B better than condition A on the exam?"
                           Gives the average difference and a 95% confidence interval.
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
[-1.0, +3.0]) we say "no clear difference", as the pre-registration requires.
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
# 1. Paired bootstrap
# ---------------------------------------------------------------------------
def _as_seed_by_question(x, name):
    """Turn the input into a 2-D float array: one row per seed, one column per question."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:          # a single run (e.g. the base model) -> one row
        x = x[None, :]
    if x.ndim != 2:
        raise ValueError(f"{name} must have shape (n_seeds, n_questions), got {x.shape}")
    return x


def paired_bootstrap_diff(a, b, n_boot=10000, seed=0):
    """Average difference (b minus a) in accuracy, with a 95% bootstrap CI.

    INPUTS
      a, b : arrays of shape (n_seeds, n_questions) holding 1 (right) or 0 (wrong).
             Row i of `a` and row i of `b` must come from the SAME seed, and
             column j must be the SAME exam question in both (paired design).
             If `a` has only one row (e.g. the base model, which is deterministic
             and has no seeds), that row is compared against every seed of `b`.
      n_boot : number of bootstrap resamples (pre-registered: 10,000).
      seed : random seed for the bootstrap itself, so results are repeatable.

    RETURNS a dict:
      diff            -- mean of (b - a) over all seeds and questions (a fraction;
                         0.03 means b is 3 percentage points better)
      ci_low, ci_high -- the 95% CI for diff (2.5th and 97.5th percentiles)
      per_seed        -- list: the difference for each seed separately
      n_seeds, n_questions, n_boot

    WHY WE RESAMPLE BOTH SEEDS AND QUESTIONS
      Our measured difference could be "lucky" for two separate reasons:
        (1) Seed luck: training is random. Another seed could have trained a
            slightly better or worse model. We capture this by resampling seeds.
        (2) Question luck: the 300 exam questions are a sample of all possible
            GSM8K-style questions. A different 300 could favour one condition
            more. We capture this by resampling questions.
      In each resample we pick seeds with replacement AND questions with
      replacement, and apply the SAME question picks to every seed and to both
      conditions. That keeps the pairing intact: question j for A is always
      compared with question j for B. (Statisticians call this a two-way or
      "pigeonhole" bootstrap for a seeds x questions table.)

    HONEST CAVEATS
      * With only 3 seeds, the seed resampling is coarse: there are only 10
        distinct ways to draw 3 seeds from 3 with replacement, and 1 time in 9
        all three draws are the same seed. The bootstrap also tends to
        UNDER-state seed-to-seed spread when there are this few seeds. So the
        CI mostly reflects question-to-question variation, plus a rough
        allowance for seed variation. Always look at the per-seed differences
        too: if the seeds disagree in sign, be cautious even if the CI excludes 0.
      * Resampling both ways at once counts part of the noise twice (the
        answer-to-answer randomness of each seed is picked up by BOTH the
        seed draw and the question draw), which makes the CI WIDER (more
        cautious) than needed. In simulations with 3 seeds x 300 questions
        (2026-12-16) the CI was about 1.5x wider than ideal and contained the
        true difference 99-100% of the time instead of 95%. So this test can
        miss a real but small effect; it is unlikely to invent a fake one.
        We keep it because it is what the pre-registration specifies.
    """
    a = _as_seed_by_question(a, "a")
    b = _as_seed_by_question(b, "b")
    if a.shape[0] == 1 and b.shape[0] > 1:
        a = np.repeat(a, b.shape[0], axis=0)   # base model: same answers for every seed
    if a.shape != b.shape:
        raise ValueError(f"a and b must have the same shape, got {a.shape} and {b.shape}")

    diff = b - a                               # shape (n_seeds, n_questions)
    n_seeds, n_questions = diff.shape
    rng = np.random.default_rng(seed)

    boot_means = np.empty(n_boot)
    for k in range(n_boot):
        seed_pick = rng.integers(0, n_seeds, size=n_seeds)              # seeds, with replacement
        question_pick = rng.integers(0, n_questions, size=n_questions)  # questions, with replacement
        # Same question_pick for every chosen seed (and, because we work on
        # the difference, automatically the same for both conditions).
        boot_means[k] = diff[np.ix_(seed_pick, question_pick)].mean()

    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "diff": float(diff.mean()),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "per_seed": [float(v) for v in diff.mean(axis=1)],
        "n_seeds": int(n_seeds),
        "n_questions": int(n_questions),
        "n_boot": int(n_boot),
    }


def describe_difference(result, name_a="A", name_b="B"):
    """One plain-English sentence for a paired_bootstrap_diff result."""
    d, lo, hi = 100 * result["diff"], 100 * result["ci_low"], 100 * result["ci_high"]
    if lo > 0:
        verdict = f"{name_b} is better than {name_a}"
    elif hi < 0:
        verdict = f"{name_b} is worse than {name_a}"
    else:
        verdict = f"no clear difference between {name_b} and {name_a}"
    seeds = ", ".join(f"{100 * s:+.1f}" for s in result["per_seed"])
    return (f"{verdict}: {d:+.1f} points (95% CI {lo:+.1f} to {hi:+.1f}); "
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
def ship_verdict(a, b, slices, n_boot=10000, seed=0, name_a="reference", name_b="delight"):
    """Apply the pre-registered ship rule to condition b (delight) vs a (reference).

    a, b   : (n_seeds, n_questions) arrays of 0/1, paired as in paired_bootstrap_diff.
    slices : list of length n_questions with 'easy' / 'medium' / 'hard'
             (the label of each question column, in the same order).

    Rule: b "ships" only if
      (1) overall, the 95% CI of (b - a) is entirely above 0, AND
      (2) no slice has a 95% CI entirely below 0.
    Each slice is bootstrapped on its own questions only.

    Returns a dict with every number and a plain-English 'verdict' string.
    """
    a = _as_seed_by_question(a, "a")
    b = _as_seed_by_question(b, "b")
    slices = np.asarray(slices)
    if len(slices) != b.shape[1]:
        raise ValueError("slices must have one label per question column")

    overall = paired_bootstrap_diff(a, b, n_boot=n_boot, seed=seed)
    by_slice = {}
    for label in SLICE_ORDER + sorted(set(slices) - set(SLICE_ORDER)):
        columns = np.where(slices == label)[0]
        if len(columns) == 0:
            continue
        result = paired_bootstrap_diff(a[:, columns], b[:, columns], n_boot=n_boot, seed=seed)
        result["significantly_worse"] = result["ci_high"] < 0
        by_slice[label] = result

    better_overall = overall["ci_low"] > 0
    worse_slices = [label for label, r in by_slice.items() if r["significantly_worse"]]
    ships = better_overall and not worse_slices

    if ships:
        verdict = (f"SHIPS: {name_b} beats {name_a} overall "
                   f"({100 * overall['diff']:+.1f} points, CI {100 * overall['ci_low']:+.1f} "
                   f"to {100 * overall['ci_high']:+.1f}) and is not clearly worse on any slice.")
    elif not better_overall:
        verdict = (f"DOES NOT SHIP: {name_b} is not clearly better than {name_a} overall "
                   f"({100 * overall['diff']:+.1f} points, CI {100 * overall['ci_low']:+.1f} "
                   f"to {100 * overall['ci_high']:+.1f}; the CI must be entirely above 0).")
        if worse_slices:
            verdict += f" It is also clearly worse on: {', '.join(worse_slices)}."
    else:
        verdict = (f"DOES NOT SHIP: {name_b} is better than {name_a} overall but clearly worse "
                   f"on: {', '.join(worse_slices)}.")

    return {
        "comparison": f"{name_b} minus {name_a}",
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
        seed = config.get("seed")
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
