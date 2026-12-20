# Statistics for comparing conditions: bootstrap CIs, the clear-difference rule, run loading.
import glob
import json
import math
import os
import random
import re

import numpy as np

from common import read_jsonl, wilson_interval


# Converts input to a (seeds, questions) float array; 1D input becomes one seed.
def _as_seed_by_question(x, name):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2:
        raise ValueError(f"{name} must have shape (n_seeds, n_questions), got {x.shape}")
    return x


# Returns b minus a for each seed and question, repeating a single seed of a to match b.
def _paired_difference(a, b):
    a = _as_seed_by_question(a, "a")
    b = _as_seed_by_question(b, "b")
    if a.shape[0] == 1 and b.shape[0] > 1:
        a = np.repeat(a, b.shape[0], axis=0)
    if a.shape != b.shape:
        raise ValueError(f"a and b must have the same shape, got {a.shape} and {b.shape}")
    return b - a


# Returns True if every per-seed value is positive or every one is negative.
def _same_sign(per_seed):
    per_seed = np.asarray(per_seed)
    return bool((per_seed > 0).all() or (per_seed < 0).all())


# Returns a CI for the mean difference by resampling questions only.
def question_bootstrap_diff(a, b, n_boot=10000, seed=0, ci=0.95):
    diff = _paired_difference(a, b)
    n_seeds, n_questions = diff.shape
    per_question = diff.mean(axis=0)
    rng = np.random.default_rng(seed)

    # Resample questions with replacement and record the mean difference each time.
    boot_means = np.empty(n_boot)
    for k in range(n_boot):
        pick = rng.integers(0, n_questions, size=n_questions)
        boot_means[k] = per_question[pick].mean()

    tail = 100 * (1 - ci) / 2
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


# Returns a CI for the mean difference by resampling both seeds and questions.
def paired_bootstrap_diff(a, b, n_boot=10000, seed=0, ci=0.95):
    diff = _paired_difference(a, b)
    n_seeds, n_questions = diff.shape
    rng = np.random.default_rng(seed)

    # Resample seeds and questions together and record the mean difference each time.
    boot_means = np.empty(n_boot)
    for k in range(n_boot):
        seed_pick = rng.integers(0, n_seeds, size=n_seeds)
        question_pick = rng.integers(0, n_questions, size=n_questions)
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


# Applies the pre-registered rule to label the difference better, worse or none.
def clear_difference(a, b, n_boot=10000, seed=0, ci=0.95, two_level_primary=False):
    primary = question_bootstrap_diff(a, b, n_boot=n_boot, seed=seed, ci=ci)
    secondary = paired_bootstrap_diff(a, b, n_boot=n_boot, seed=seed, ci=ci)
    if two_level_primary:
        primary, secondary = secondary, primary
    per_seed = np.asarray(primary["per_seed"])
    one_seed = primary["n_seeds"] == 1
    level = f"{100 * ci:g}%"

    # A difference counts only if the CI excludes 0 and every seed has the same sign.
    if primary["ci_low"] > 0 and (one_seed or (per_seed > 0).all()):
        direction, reason = "better", f"{level} CI above 0 and every seed positive"
    elif primary["ci_high"] < 0 and (one_seed or (per_seed < 0).all()):
        direction, reason = "worse", f"{level} CI below 0 and every seed negative"
    elif primary["ci_low"] > 0 or primary["ci_high"] < 0:
        direction, reason = "none", f"{level} CI excludes 0 but the seeds disagree in sign"
    else:
        direction, reason = "none", f"{level} CI includes 0"
    return {"direction": direction, "reason": reason, "primary": primary, "secondary": secondary}


# Returns a one-line plain-English summary of a clear_difference result.
def describe_difference(result, name_a="A", name_b="B"):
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

# Returns the mean over seeds with a t-based confidence interval, skipping missing values.
def mean_ci_over_seeds(values, confidence=0.95):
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


# Difficulty slices, from easiest to hardest.
SLICE_ORDER = ["easy", "medium", "hard"]


# Counts the non-empty reasoning lines in a GSM8K answer, before the #### final answer.
def solution_steps(gold_answer_text):
    reasoning = gold_answer_text.split("####")[0]
    return sum(1 for line in reasoning.splitlines() if line.strip())


# Labels a question easy, medium or hard by its number of solution steps.
def difficulty_slice(gold_answer_text):
    steps = solution_steps(gold_answer_text)
    if steps <= 3:
        return "easy"
    if steps <= 5:
        return "medium"
    return "hard"


# Returns the fixed exam (300) and dev (200) question ids, made from a seeded shuffle.
def exam_and_dev_ids(data_dir):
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


# Maps each exam question id to its difficulty slice using the GSM8K test set.
def exam_slices(data_dir):
    from datasets import load_dataset

    exam_ids, _ = exam_and_dev_ids(data_dir)
    test = load_dataset("openai/gsm8k", "main", split="test")
    return {i: difficulty_slice(test[i]["answer"]) for i in exam_ids}


# Decides if a candidate ships: clearly better overall, not clearly worse on any slice.
def ship_verdict(a, b, slices, n_boot=10000, seed=0, ci=0.95,
                 name_a="reference", name_b="delight", two_level_primary=False):
    a = _as_seed_by_question(a, "a")
    b = _as_seed_by_question(b, "b")
    slices = np.asarray(slices)
    if len(slices) != b.shape[1]:
        raise ValueError("slices must have one label per question column")

    overall = clear_difference(a, b, n_boot=n_boot, seed=seed, ci=ci, two_level_primary=two_level_primary)
    # Run the same difference rule separately inside each difficulty slice.
    by_slice = {}
    for label in SLICE_ORDER + sorted(set(slices) - set(SLICE_ORDER)):
        columns = np.where(slices == label)[0]
        if len(columns) == 0:
            continue
        result = clear_difference(a[:, columns], b[:, columns], n_boot=n_boot, seed=seed, ci=ci,
                                  two_level_primary=two_level_primary)
        result["clearly_worse"] = result["direction"] == "worse"
        by_slice[label] = result

    # Ships only if clearly better overall and no slice is clearly worse.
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

# Text columns dropped from the loaded results.
_TEXT_COLUMNS = ["question", "gold_answer_text", "output", "pred_text", "prompt"]
_EVAL_FILE = re.compile(r"^eval_(step|round)(\d+)\.jsonl$")


# Returns a run's condition name from its config ('condition', 'loss' or 'rule').
def _condition_of(config, folder):
    config = {**config.get("args", {}), **config}
    for key in ("condition", "loss", "rule"):
        if config.get(key) is not None:
            return str(config[key])
    raise ValueError(f"{folder}/config.json has no 'condition', 'loss' or 'rule' key")


# Maps (round or step) to the number of training examples used so far, from metrics.jsonl.
def _examples_used_lookup(folder):
    lookup = {}
    for row in read_jsonl(os.path.join(folder, "metrics.jsonl")):
        if "train_examples_used" not in row:
            continue
        for kind in ("round", "step"):
            if kind in row and row[kind] is not None:
                lookup[(kind, int(row[kind]))] = row["train_examples_used"]
    return lookup


# Loads every run folder matching the pattern into one table of graded answers.
def load_runs(pattern):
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

        # Read each eval file and tag its rows with condition, seed and step or round.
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


# Returns seeds-by-questions score matrices for two conditions at one step or round.
def paired_arrays(df, condition_a, condition_b, step_or_round, metric="strict_correct"):
    # Builds a seeds-by-questions matrix of the metric for one condition.
    def matrix(condition):
        part = df[(df["condition"] == condition) & (df["step_or_round"] == step_or_round)]
        if part.empty:
            raise ValueError(f"No rows for condition={condition!r} at step/round {step_or_round}")
        part = part.assign(seed=part["seed"].fillna(-1))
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
