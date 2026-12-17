"""
eval_base_mac.py -- re-run the Phase 0 exam on this Mac through rl.evaluate.

The model is Qwen + a FRESH LoRA adapter. A fresh adapter's B matrices are zero, so the
model is exactly the base model; this checks that the training code's evaluation path gives
the same score as Phase 0 (Colab: strict 46.7% = 140/300, format 94.0%).

USAGE (from the project folder)
  .venv/bin/python scripts/eval_base_mac.py                       # -> results/phase0_mac_exam.jsonl + _summary.json
  .venv/bin/python scripts/eval_base_mac.py --batch_size 8 --tag phase0_mac_exam_bs8   # batch-size noise check
"""

import argparse
import json
import os
import sys
import time

_PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT, "src"))

import torch  # noqa: E402

import rl  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch_size", type=int, default=rl.EVAL_BATCH_SIZE)
    p.add_argument("--tag", default="phase0_mac_exam")
    p.add_argument("--dtype", choices=["auto", "fp32", "bf16"], default="auto")
    p.add_argument("--eval_set", choices=["exam", "dev"], default="exam")
    args = p.parse_args()

    device = rl.get_device()
    dtype = {"auto": None, "fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype] or rl.default_dtype(device)
    model, tok = rl.load_policy(seed=1, device=device, dtype=dtype)
    rows = rl.load_eval_rows(args.eval_set)
    t0 = time.time()
    graded, summary = rl.evaluate(model, tok, rows, batch_size=args.batch_size, max_new_tokens=512, progress=True)
    summary.update({"device": str(device), "dtype": str(dtype), "eval_set": args.eval_set,
                    "environment": rl.environment_info(model), "wall_seconds": time.time() - t0})

    out_dir = os.path.join(_PROJECT, "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{args.tag}.jsonl"), "w", encoding="utf-8") as f:
        for r in graded:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, f"{args.tag}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "environment"}, indent=2))


if __name__ == "__main__":
    main()
