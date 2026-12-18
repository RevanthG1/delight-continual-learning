"""
phase5_audit.py -- the pre-registered Phase 5 audit: the 20 highest-delight attempts that delight picked in
Phase 3, seed 1, with question, model answer and reference answer, ready to be labelled.

Labels (pre-registered): breakthrough / lucky (right answer, wrong reasoning) / grader_error.
Claude fills `claude_label` + `claude_note` as a first reading; Revanth makes the final call in `revanth_label`.

    .venv/bin/python scripts/phase5_audit.py            # writes results/phase5_audit.csv (+ .md for reading)

It never overwrites existing labels: if the CSV exists, label columns are kept for matching ids.
"""

import csv
import json
import os
import sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
from src import rl  # noqa: E402

RUN = os.path.join(PROJECT_DIR, "runs", "phase3", "delight", "seed1")
OUT_CSV = os.path.join(PROJECT_DIR, "results", "phase5_audit.csv")
OUT_MD = os.path.join(PROJECT_DIR, "results", "phase5_audit.md")
LABELS = ["claude_label", "claude_note", "revanth_label", "revanth_note"]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    picks = read_jsonl(os.path.join(RUN, "picks.jsonl"))
    attempts = {a["id"]: a for a in read_jsonl(os.path.join(RUN, "attempts.jsonl"))}
    top = sorted(picks, key=lambda p: p["chi"], reverse=True)[:20]
    train = rl.load_gsm8k("train")

    old = {}
    if os.path.exists(OUT_CSV):
        with open(OUT_CSV) as f:
            old = {r["id"]: r for r in csv.DictReader(f)}

    rows = []
    for rank, p in enumerate(top, 1):
        a = attempts[p["id"]]
        q = train[p["question_idx"]]
        row = {
            "delight_rank": rank, "id": p["id"], "round": p["round"], "delight": round(p["chi"], 4),
            "advantage": round(p["U"], 4), "surprisal_per_token": round(p["surprisal_stored"], 4),
            "graded_correct": p["true_reward"], "num_tokens": p["num_tokens"],
            "question": q["question"], "reference_answer": q["answer"], "model_answer": a["text"],
        }
        for k in LABELS:
            row[k] = old.get(p["id"], {}).get(k, "")
        rows.append(row)

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(OUT_MD, "w") as f:
        f.write("# Phase 5 audit: the 20 highest-delight picks (Phase 3, delight, seed 1)\n\n")
        f.write("Labels: breakthrough / lucky (right answer, wrong reasoning) / grader_error. "
                "Claude's reading is a first pass; Revanth's label (in the CSV) is final.\n\n")
        for r in rows:
            f.write(f"## #{r['delight_rank']} — {r['id']} (round {r['round']}, delight {r['delight']}, "
                    f"surprisal {r['surprisal_per_token']}, graded correct {r['graded_correct']})\n\n")
            f.write(f"**Question.** {r['question']}\n\n")
            f.write(f"**Reference.** {r['reference_answer']}\n\n")
            f.write(f"**Model.**\n\n```\n{r['model_answer']}\n```\n\n")
            f.write(f"**Claude:** {r['claude_label'] or '—'} {r['claude_note']}\n\n")
            f.write(f"**Revanth:** {r['revanth_label'] or '(to do)'} {r['revanth_note']}\n\n")
    print(f"Wrote {OUT_CSV} and {OUT_MD} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
