# Turns run results into accuracy charts and markdown summary tables.
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT, "src"))

from common import read_jsonl
from stats import (
    SLICE_ORDER,
    clear_difference,
    describe_difference,
    difficulty_slice,
    exam_slices,
    load_runs,
    mean_ci_over_seeds,
    paired_arrays,
    ship_verdict,
)

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
Y_LABEL = "Exam accuracy (strict, 300 questions)"

# Shared chart style.
plt.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 15,
    "axes.labelsize": 14,
    "legend.fontsize": 12,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
})


# Assigns each condition a palette colour; the preferred condition gets the first.
def condition_colours(conditions, preferred_first=None):
    ordered = sorted(conditions)
    if preferred_first in ordered:
        ordered.remove(preferred_first)
        ordered.insert(0, preferred_first)
    if len(ordered) > len(PALETTE):
        raise ValueError("More than 8 conditions: split them over several charts.")
    return {c: PALETTE[i] for i, c in enumerate(ordered)}


# Returns accuracy, format rate and lenient accuracy for each condition, seed and step.
def per_seed_accuracy(df):
    columns = {"strict_correct": "accuracy"}
    if "format_ok" in df.columns:
        columns["format_ok"] = "format_rate"
    if "lenient_correct" in df.columns:
        columns["lenient_correct"] = "lenient_accuracy"
    grouped = (df.groupby(["condition", "seed", "step_or_round"], dropna=False)
                 .agg(examples_used=("examples_used", "first"),
                      n_questions=("index", "nunique"),
                      **{new: (old, "mean") for old, new in columns.items()})
                 .reset_index())
    return grouped


# Returns the mean and t-interval over seeds for each condition and x value.
def summarise_over_seeds(per_seed, value="accuracy", x="step_or_round"):
    rows = []
    for (condition, x_value), part in per_seed.groupby(["condition", x]):
        mean, low, high = mean_ci_over_seeds(part[value].to_numpy())
        rows.append({"condition": condition, "x": x_value, "mean": mean, "low": low,
                     "high": high, "n_seeds": len(part)})
    import pandas as pd
    return pd.DataFrame(rows).sort_values(["condition", "x"])


# Draws each seed as a thin line, plus the mean line and CI band for each condition.
def draw_curves(ax, per_seed, summary, colours, x_column):
    for condition in colours:
        colour = colours[condition]
        for _, seed_rows in per_seed[per_seed.condition == condition].groupby("seed", dropna=False):
            seed_rows = seed_rows.sort_values(x_column)
            ax.plot(seed_rows[x_column], seed_rows["accuracy"], color=colour,
                    linewidth=0.8, alpha=0.35, zorder=1)
        s = summary[summary.condition == condition]
        ax.fill_between(s["x"], s["low"], s["high"], color=colour, alpha=0.10, linewidth=0, zorder=2)
        ax.plot(s["x"], s["mean"], color=colour, linewidth=2.2, marker="o", markersize=6,
                label=condition, zorder=3)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=8, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


# Labels the end of each line with its condition name (only for a few conditions).
def label_line_ends(ax, summary, colours):
    if len(colours) > 4:
        return
    for condition, colour in colours.items():
        s = summary[summary.condition == condition].dropna(subset=["mean"])
        if s.empty:
            continue
        last = s.iloc[-1]
        ax.annotate(condition, (last["x"], last["mean"]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=TEXT, fontsize=12)


# Places the legend outside the plot area.
def legend_outside(ax):
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))


# Saves the figure as a PNG and closes it.
def save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Wrote", path)


# Formats a fraction as a percentage.
def pct(x):
    return f"{100 * x:.1f}%"


# Formats a fraction as signed percentage points.
def pts(x):
    return f"{100 * x:+.1f}"


# Column headers and divider row for the difference tables.
DIFF_HEADER = ("| Difference | Primary CI | Other CI (reported only) | Per seed | Seeds agree? | Verdict |")
DIFF_RULE = "|---:|---|---|---|---|---|"


# Returns the table cells describing one clear_difference result.
def diff_cells(result):
    p, s = result["primary"], result["secondary"]
    agree = {True: "yes", False: "no", None: "n/a"}[p["all_seeds_same_sign"]]
    verdict = {"better": "**better**", "worse": "**worse**", "none": "no clear difference"}[result["direction"]]
    return (f"{pts(p['diff'])} | {pts(p['ci_low'])} to {pts(p['ci_high'])} | "
            f"{pts(s['ci_low'])} to {pts(s['ci_high'])} | {', '.join(pts(v) for v in p['per_seed'])} | "
            f"{agree} | {verdict} |")


# Returns the lines of text explaining how the differences and CIs were computed.
def rule_explanation(ci, n_boot, two_level_primary=False):
    level = f"{100 * ci:g}%"
    qb = (f"bootstrap over the exam questions of the per-question difference averaged over seeds "
          f"({n_boot} resamples)")
    tl = "resamples seeds and questions (cautious: tends to be too wide)"
    if two_level_primary:
        first = (f"**Primary CI ({level}): two-level bootstrap**, {tl}. Primary because the seed SD was above "
                 f"1.5 points (Amendment 2). **Other CI ({level}, reported only):** question bootstrap, {qb}.")
    else:
        first = (f"**Primary CI ({level}):** question bootstrap, {qb}. "
                 f"**Other CI ({level}, reported only):** two-level bootstrap, {tl}.")
    return [f"Difference = condition minus reference, in percentage points of strict exam accuracy.",
            first,
            "Pre-registered rule (Amendment 1): a difference counts only if the primary CI excludes 0 "
            "**and** every seed's difference has the same sign."]


# Returns the chart footnote explaining the thin lines and the CI band.
def seed_note(per_seed):
    seeds = sorted(per_seed["seed"].dropna().unique())
    return f"Thin lines: individual seeds ({', '.join(str(s) for s in seeds)}). Band: 95% CI over seeds."


# Makes the accuracy-vs-step chart and the paired-differences table for phases 1 and 2.
def phase_1_2(df, reference, out_dir, n_boot):
    per_seed = per_seed_accuracy(df)
    summary = summarise_over_seeds(per_seed)
    colours = condition_colours(per_seed["condition"].unique(), preferred_first=reference)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    draw_curves(ax, per_seed, summary, colours, "step_or_round")
    if len(colours) <= 4:
        label_line_ends(ax, summary, colours)
    else:
        legend_outside(ax)
    ax.set_xlabel("Training step")
    ax.set_ylabel(Y_LABEL)
    ax.set_title("Exam accuracy during training, by condition (mean of seeds)")
    fig.text(0.01, -0.02, seed_note(per_seed), color=MUTED, fontsize=10)
    save(fig, os.path.join(out_dir, "accuracy_vs_step.png"))

    # Table comparing each condition with the reference at every step.
    lines = [f"# Paired differences vs `{reference}`", ""] + rule_explanation(0.95, n_boot) + [
             "", "| Step | Condition | Accuracy (mean) | Format OK | Lenient acc. " + DIFF_HEADER,
             "|---:|---|---:|---:|---:" + DIFF_RULE]
    for step in sorted(per_seed["step_or_round"].unique()):
        for condition in sorted(per_seed["condition"].unique()):
            here = per_seed[(per_seed.condition == condition) & (per_seed.step_or_round == step)]
            if here.empty:
                continue
            fmt = pct(here["format_rate"].mean()) if "format_rate" in here else "n/a"
            len_acc = pct(here["lenient_accuracy"].mean()) if "lenient_accuracy" in here else "n/a"
            if condition == reference:
                lines.append(f"| {step} | {condition} (reference) | {pct(here['accuracy'].mean())} | "
                             f"{fmt} | {len_acc} | | | | | | |")
                continue
            try:
                a, b, _, _ = paired_arrays(df, reference, condition, step)
            except ValueError as problem:
                lines.append(f"| {step} | {condition} | {pct(here['accuracy'].mean())} | {fmt} | "
                             f"{len_acc} | | | | | | not paired: {problem} |")
                continue
            r = clear_difference(a, b, n_boot=n_boot, ci=0.95)
            lines.append(f"| {step} | {condition} | {pct(here['accuracy'].mean())} | {fmt} | {len_acc} | "
                         + diff_cells(r))
    write_markdown(os.path.join(out_dir, "paired_differences.md"), lines)


# Makes the accuracy-vs-examples charts and the phase 3 summary with ship verdicts.
def phase_3(df, candidate, ship_against, out_dir, n_boot, data_dir, two_level_primary=False):
    per_seed = per_seed_accuracy(df)
    if per_seed["examples_used"].isna().any():
        missing = per_seed[per_seed["examples_used"].isna()][["condition", "seed", "step_or_round"]]
        raise ValueError("metrics.jsonl is missing train_examples_used for:\n" + missing.to_string())

    # Separate rules that never train (flat lines) from rules that do.
    trains = per_seed.groupby("condition")["examples_used"].max() > 0
    flat_rules = sorted(trains[~trains].index)
    curve_rules = per_seed[per_seed.condition.isin(trains[trains].index)]
    curve_rules = curve_rules.assign(
        x=curve_rules.groupby(["condition", "step_or_round"])["examples_used"].transform("mean"))
    summary = summarise_over_seeds(curve_rules, x="x")
    colours = condition_colours(per_seed["condition"].unique(), preferred_first=candidate)

    # Draw the chart twice: once with a linear x axis and once with a log x axis.
    for log_x in (False, True):
        fig, ax = plt.subplots(figsize=(9, 5.5))
        data, summ = curve_rules, summary
        if log_x:
            data, summ = curve_rules[curve_rules.x > 0], summary[summary.x > 0]
        draw_curves(ax, data.rename(columns={"x": "x_plot"}), summ,
                    {c: colours[c] for c in colours if c not in flat_rules}, "x_plot")
        for rule in flat_rules:
            values = per_seed[per_seed.condition == rule].groupby("seed")["accuracy"].mean()
            mean, low, high = mean_ci_over_seeds(values.to_numpy())
            ax.axhspan(low, high, color=colours[rule], alpha=0.12, linewidth=0)
            ax.axhline(mean, color=colours[rule], linewidth=2, linestyle="--",
                       label=f"{rule} (no training)")
        if log_x:
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("Training examples used (attempts trained on)" + (", log scale" if log_x else ""))
        ax.set_ylabel(Y_LABEL)
        ax.set_title("Exam accuracy vs training examples used, by picking rule")
        legend_outside(ax)
        note = seed_note(per_seed)
        if log_x:
            note += " Round 0 (no examples yet) is not shown on a log scale."
        fig.text(0.01, -0.02, note, color=MUTED, fontsize=10)
        save(fig, os.path.join(out_dir, "accuracy_vs_examples_logx.png" if log_x
                               else "accuracy_vs_examples.png"))

    # Summary table for the final round.
    final_round = int(per_seed["step_or_round"].max())
    lines = ["# Phase 3 summary", "",
             f"Final round: {final_round}. Accuracy is strict exam accuracy, mean over seeds "
             "(95% t-interval over seeds in brackets).", "",
             "| Rule | Examples used | Accuracy | Format OK | Lenient acc. | Per seed |",
             "|---|---:|---|---:|---:|---|"]
    final = per_seed[per_seed.step_or_round == final_round]
    for rule in sorted(final["condition"].unique()):
        part = final[final.condition == rule].sort_values("seed")
        mean, low, high = mean_ci_over_seeds(part["accuracy"].to_numpy())
        fmt = pct(part["format_rate"].mean()) if "format_rate" in part else "n/a"
        len_acc = pct(part["lenient_accuracy"].mean()) if "lenient_accuracy" in part else "n/a"
        lines.append(f"| {rule} | {part['examples_used'].mean():.0f} | {pct(mean)} [{pct(low)}, {pct(high)}] | "
                     f"{fmt} | {len_acc} | {', '.join(pct(v) for v in part['accuracy'])} |")

    # Get each exam question's difficulty slice.
    if "slice" in df.columns and df["slice"].notna().all():
        slice_of = df.drop_duplicates("index").set_index("index")["slice"].to_dict()
    else:
        slice_of = exam_slices(data_dir)
    counts = {s: sum(1 for v in slice_of.values() if v == s) for s in SLICE_ORDER}
    lines += ["", "## Difficulty slices", "",
              "Slice = number of lines in the reference solution before `####`: "
              "easy <= 3, medium 4-5, hard >= 6.", "",
              "Exam questions per slice: " + ", ".join(f"{s} {n}" for s, n in counts.items()), ""]

    # Split the 5% error across the comparisons so each CI is wider.
    ci = 1 - 0.05 / len(ship_against)
    lines += [f"## Primary comparisons ({len(ship_against)} of them, so each uses a {100 * ci:g}% CI)", ""]
    lines += rule_explanation(ci, n_boot, two_level_primary) + [""]
    # For each reference rule, compute the ship verdict and write its table.
    for reference in ship_against:
        a, b, seeds, indices = paired_arrays(df, reference, candidate, final_round)
        slices = [slice_of[i] for i in indices]
        v = ship_verdict(a, b, slices, n_boot=n_boot, ci=ci, name_a=reference, name_b=candidate,
                         two_level_primary=two_level_primary)
        lines += [f"### {candidate} vs {reference} (round {final_round})", "",
                  "| Slice | Questions " + DIFF_HEADER,
                  "|---|---:" + DIFF_RULE]
        rows = [("overall", v["overall"])] + list(v["by_slice"].items())
        for name, r in rows:
            lines.append(f"| {name} | {r['primary']['n_questions']} | " + diff_cells(r))
        lines += ["", f"**Ship rule:** {v['verdict']}", "",
                  "(A slice blocks shipping only if its verdict is **worse**.)", "",
                  "Plain reading: " + describe_difference(v["overall"], reference, candidate), ""]
    write_markdown(os.path.join(out_dir, "phase3_summary.md"), lines)


# Writes a list of lines to a markdown file.
def write_markdown(path, lines):
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote", path)


# Adds the base model's exam grades as round 0 for runs that lack an eval_round0 file.
def add_round0_from_base(df, base_path):
    import pandas as pd
    base = pd.DataFrame(read_jsonl(base_path)).drop_duplicates("index", keep="last")
    keep = [c for c in ("index", "strict_correct", "format_ok", "lenient_correct") if c in base.columns]
    if "slice" in df.columns and "gold_answer_text" in base.columns:
        base["slice"] = base["gold_answer_text"].map(difficulty_slice)
        keep.append("slice")
    base = base[keep]
    for c in ("strict_correct", "format_ok", "lenient_correct"):
        if c in base.columns:
            base[c] = base[c].astype(float)
    new = []
    runs = df[df["kind"] == "round"][["condition", "seed", "run_dir"]].drop_duplicates()
    for _, run in runs.iterrows():
        have = df[(df.run_dir == run.run_dir) & (df.step_or_round == 0)]
        if not have.empty:
            continue
        exam_ids = set(df[df.run_dir == run.run_dir]["index"])
        part = base[base["index"].isin(exam_ids)].copy()
        if len(part) != len(exam_ids):
            raise ValueError(f"base file does not cover the exam questions of {run.run_dir}")
        part.insert(0, "condition", run.condition)
        part.insert(1, "seed", run.seed)
        part.insert(2, "run_dir", run.run_dir)
        part.insert(3, "kind", "round")
        part.insert(4, "step_or_round", 0)
        part.insert(5, "examples_used", 0)
        new.append(part)
    if new:
        print(f"Round 0 = base model ({base_path}) for {len(new)} runs (Amendment 8)")
        df = pd.concat([df] + new, ignore_index=True)
    return df


# Parses the command line, loads the runs and builds the charts and tables.
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", required=True, help='glob of run folders, in quotes, e.g. "runs/phase3/*"')
    parser.add_argument("--phase", required=True, choices=["1", "2", "3", "4"],
                        help="1 or 2: x = training step; 3 or 4: x = training examples used")
    parser.add_argument("--out", required=True, help="folder for the PNGs and markdown tables")
    parser.add_argument("--reference", default="grpo", help="Phase 1/2: condition to compare against")
    parser.add_argument("--candidate", default="delight", help="Phase 3/4: the rule being tested")
    parser.add_argument("--ship-against", nargs="+", default=["highest_grade", "random"],
                        help="Phase 3/4: rules to compare the candidate with")
    parser.add_argument("--n-boot", type=int, default=10000, help="bootstrap resamples (pre-registered: 10000)")
    parser.add_argument("--data-dir", default=os.path.join(PROJECT, "data"))
    parser.add_argument("--two-level-primary", action="store_true",
                        help="Amendment 2: make the two-level bootstrap the deciding CI (seed SD > 1.5 points)")
    parser.add_argument("--round0-base", default=None,
                        help="Amendment 8: base-model exam file used as round 0 for every run that has no "
                             "eval_round0.jsonl (e.g. results/phase0_mac_exam.jsonl)")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    df = load_runs(args.runs)
    if args.round0_base:
        df = add_round0_from_base(df, args.round0_base)
    print(f"Loaded {len(df)} graded answers from {df['run_dir'].nunique()} runs; "
          f"conditions: {sorted(df['condition'].unique())}")
    if args.phase in ("1", "2"):
        phase_1_2(df, args.reference, args.out, args.n_boot)
    else:
        phase_3(df, args.candidate, args.ship_against, args.out, args.n_boot, args.data_dir,
                args.two_level_primary)


if __name__ == "__main__":
    main()
