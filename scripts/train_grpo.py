"""
train_grpo.py -- Phases 1 and 2: GRPO training (plain, or with the delight gate) on GSM8K.

WHAT ONE TRAINING STEP DOES
---------------------------
  1. Take the next 8 training questions (in an order fixed by the seed).
  2. The model answers each one 8 times at random (temperature 1.0) = 64 attempts.
  3. Grade each attempt with the strict grader: reward 1 (right) or 0 (wrong).
  4. Advantage = how much better each attempt is than the others for the same question.
  5. One update of the LoRA weights with the chosen loss:
       grpo         plain policy gradient
       delight_tok  each token weighted by sigmoid(advantage x surprisal)
       delight_seq  each answer weighted by sigmoid(advantage x mean surprisal)
At the chosen steps the model takes the greedy exam (or dev set) exactly as in Phase 0.

USAGE (from the project folder)
-------------------------------
  .venv/bin/python scripts/train_grpo.py --loss grpo --seed 1 --lr 3e-5 --steps 150 \
      --eval_steps 0,50,100,150 --eval_set exam --out runs/phase1/grpo_lr3e-5_s1

RESUMING: if the run is killed (laptop sleep, session limit), run the SAME command again.
It continues from the last checkpoint (saved every 10 steps and before every evaluation).

FILES WRITTEN in --out
----------------------
  config.json               every setting, library versions, device, precision, git commit
  metrics.jsonl             one line per training step (reward, loss, gradient size, timings, ...)
  samples.jsonl             every attempt of every step (question id, text, reward, length)
  eval_step{N}.jsonl        the graded exam answers at step N
  eval_step{N}_summary.json the headline exam numbers at step N
  ckpt/state.pt             the latest checkpoint (LoRA weights, optimizer, random state, step)
  final_adapter/            the trained LoRA adapter (Hugging Face PEFT format), at the end
  DONE                      exists once the run has finished
"""

import argparse
import json
import os
import random
import sys
import time

_PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT, "src"))

import torch  # noqa: E402

import common  # noqa: E402
import grader  # noqa: E402
import rl  # noqa: E402

# Settings that may differ when a run is resumed (they don't change what the run computes,
# or they extend it). Everything else must match the original config.json exactly.
RESUME_MAY_DIFFER = {"steps", "eval_steps", "sample_batch_size", "micro_batch_size", "grad_ckpt"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--loss", required=True, choices=["grpo", "delight_tok", "delight_seq"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--eval_steps", type=str, default="0,50,100,150",
                   help="comma-separated steps at which to evaluate (0 = before training)")
    p.add_argument("--eval_set", choices=["exam", "dev"], default="exam")
    p.add_argument("--out", required=True, help="output folder (relative paths are inside the project folder)")
    # Pre-registered settings (change only with a logged reason).
    p.add_argument("--questions_per_step", type=int, default=8)
    p.add_argument("--group_size", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max_new_tokens", type=int, default=400)
    p.add_argument("--warmup_steps", type=int, default=5)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--eta", type=float, default=1.0, help="delight temperature")
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--model", default=rl.MODEL_NAME)
    p.add_argument("--dtype", choices=["auto", "fp32", "bf16"], default="auto")
    p.add_argument("--eval_batch_size", type=int, default=rl.EVAL_BATCH_SIZE)
    p.add_argument("--eval_max_new_tokens", type=int, default=512)
    # Speed / memory settings (do not change the maths).
    p.add_argument("--sample_batch_size", type=int, default=rl.DEFAULT_SAMPLE_BATCH_SIZE)
    p.add_argument("--micro_batch_size", type=int, default=rl.DEFAULT_TRAIN_MICRO_BATCH)
    p.add_argument("--grad_ckpt", type=int, default=int(rl.DEFAULT_GRAD_CKPT), help="1 = gradient checkpointing on")
    p.add_argument("--ckpt_every", type=int, default=10)
    args = p.parse_args(argv)
    args.eval_steps_list = sorted({int(s) for s in args.eval_steps.split(",") if s.strip() != ""})
    if not os.path.isabs(args.out):
        args.out = os.path.join(_PROJECT, args.out)
    return args


def rewrite_jsonl_before(path: str, step: int) -> None:
    """Drop lines with "step" >= step (they belong to work that is about to be redone after a resume)."""
    if not os.path.exists(path):
        return
    rows = [r for r in common.read_jsonl(path) if r.get("step", -1) < step]
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def lora_norm(model) -> float:
    """Size of the LoRA weights (sum of squares, square-rooted). Grows as training changes the model."""
    return float(torch.sqrt(sum((p.detach().float() ** 2).sum() for p in rl.trainable_parameters(model))).item())


def run_eval(model, tok, args, step: int, eval_rows: list) -> dict:
    """Greedy exam at this step; saves answers + summary. Also counts answers that changed since step 0."""
    t0 = time.time()
    rows, summary = rl.evaluate(model, tok, eval_rows, batch_size=args.eval_batch_size,
                                max_new_tokens=args.eval_max_new_tokens)
    for r in rows:
        r["step"] = step
    summary.update({"step": step, "eval_set": args.eval_set, "lora_norm": lora_norm(model)})
    step0 = os.path.join(args.out, "eval_step0.jsonl")
    if step != 0 and os.path.exists(step0):
        before = {r["index"]: r["output"] for r in common.read_jsonl(step0)}
        summary["n_answers_changed_vs_step0"] = sum(before.get(r["index"]) != r["output"] for r in rows)
    path = os.path.join(args.out, f"eval_step{step}.jsonl")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    write_json(os.path.join(args.out, f"eval_step{step}_summary.json"), summary)
    print(f"[eval step {step}] {args.eval_set} strict {summary['strict_accuracy']:.1%} "
          f"({summary['n_strict']}/{summary['n']}), format {summary['format_compliance']:.1%}, "
          f"lenient {summary['lenient_accuracy']:.1%}, truncated {summary['truncation_rate']:.1%} "
          f"[{time.time() - t0:.0f}s]", flush=True)
    return summary


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    device = rl.get_device()
    dtype = {"auto": None, "fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype] or rl.default_dtype(device)

    # ---- config: write it once; on a resume, refuse if the science settings changed ----
    config_path = os.path.join(args.out, "config.json")
    arg_dict = {k: v for k, v in vars(args).items() if k != "eval_steps_list"}
    if os.path.exists(config_path):
        with open(config_path) as f:
            old = json.load(f)["args"]
        changed = {k: (old.get(k), v) for k, v in arg_dict.items()
                   if k not in RESUME_MAY_DIFFER and old.get(k) != v}
        if changed:
            raise SystemExit(f"--out {args.out} already holds a run with different settings: {changed}. "
                             "Use a new --out folder.")

    # ---- model, data, optimizer ----
    model, tok = rl.load_policy(args.model, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
                                seed=args.seed, device=device, dtype=dtype)
    rl.set_gradient_checkpointing(model, bool(args.grad_ckpt))
    optimizer = rl.make_optimizer(model, args.lr)
    train = rl.load_gsm8k("train")
    eval_rows = rl.load_eval_rows(args.eval_set)

    # Question order depends ONLY on the seed (its own generator), so every loss with the same
    # seed sees the same questions in the same order (the paired design).
    order = list(range(len(train)))
    random.Random(args.seed).shuffle(order)
    needed = args.steps * args.questions_per_step
    assert needed <= len(order), f"{args.steps} steps need {needed} questions; GSM8K train has {len(order)}"

    if not os.path.exists(config_path):
        write_json(config_path, {
            "args": arg_dict,
            "device": str(device),
            "dtype": str(dtype),
            "environment": rl.environment_info(model),
            "first_question_ids": [order[s * args.questions_per_step:(s + 1) * args.questions_per_step]
                                   for s in range(3)],
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "notes": "loss = -(sum_i sum_t w_it * A_i * log pi_it) / (all answer tokens in the step); "
                     "A = (r - group mean)/(group sample std + 1e-4); answers with A = 0 skipped (zero gradient); "
                     "no optimizer step if every A = 0.",
        })

    # ---- resume ----
    ckpt_path = os.path.join(args.out, "ckpt", "state.pt")
    metrics_path = os.path.join(args.out, "metrics.jsonl")
    samples_path = os.path.join(args.out, "samples.jsonl")
    if os.path.exists(ckpt_path):
        payload = rl.load_checkpoint(ckpt_path, model, optimizer)
        step = payload["step"]
        print(f"Resuming from checkpoint at step {step} (saved {payload['saved_at']})", flush=True)
    else:
        step = 0
        rl.set_seed(args.seed)  # the sampling random stream starts from the seed
    rewrite_jsonl_before(metrics_path, step)
    rewrite_jsonl_before(samples_path, step)

    loss_type = "pg" if args.loss == "grpo" else args.loss
    Q, G = args.questions_per_step, args.group_size

    while True:
        # ---- evaluation (before training at this step index) ----
        if step in args.eval_steps_list and not os.path.exists(
                os.path.join(args.out, f"eval_step{step}_summary.json")):
            run_eval(model, tok, args, step, eval_rows)
            if device.type == "mps":
                torch.mps.empty_cache()
        if step >= args.steps:
            break

        # ---- one training step ----
        t_start = time.time()
        qids = order[step * Q:(step + 1) * Q]
        prompts, golds, qid_per_attempt = [], [], []
        for q in qids:
            prompt = common.build_prompt(tok, train[q]["question"])
            for _ in range(G):
                prompts.append(prompt)
                golds.append(train[q]["answer"])
                qid_per_attempt.append(q)

        attempts = rl.sample(model, tok, prompts, temperature=args.temperature, max_new_tokens=args.max_new_tokens,
                             batch_size=args.sample_batch_size, return_logprobs=False)
        t_sampled = time.time()
        grades = [grader.grade(a["text"], g) for a, g in zip(attempts, golds)]
        rewards = [1.0 if g["strict_correct"] else 0.0 for g in grades]
        advantages, frac_zero = rl.grpo_advantages(rewards, G)

        lr_now = rl.warmup_lr(step, args.lr, args.warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr_now
        stats = rl.train_step(model, optimizer, tok, prompts, [a["completion_ids"] for a in attempts],
                              advantages.tolist(), loss_type=loss_type, eta=args.eta,
                              micro_batch_size=args.micro_batch_size, max_grad_norm=args.max_grad_norm)
        if device.type == "mps":
            torch.mps.empty_cache()
        t_end = time.time()

        lengths = [a["num_tokens"] for a in attempts]
        row = {
            "step": step,
            "lr": lr_now,
            "question_ids": qids,
            "mean_reward": sum(rewards) / len(rewards),
            "format_rate": sum(g["format_ok"] for g in grades) / len(grades),
            "frac_zero_adv_groups": frac_zero,
            "loss": stats["loss"],
            "grad_norm": stats["grad_norm"],
            "clipped": (stats["grad_norm"] is not None and stats["grad_norm"] > args.max_grad_norm),
            "skipped_update": stats["skipped"],
            "n_trained_seqs": stats["n_trained_seqs"],
            "n_trained_tokens": stats["n_trained_tokens"],
            "num_tokens_total": stats["num_tokens"],
            "mean_completion_len": sum(lengths) / len(lengths),
            "truncation_rate": sum(a["truncated"] for a in attempts) / len(attempts),
            "mean_surprisal": stats["mean_surprisal"],
            "mean_gate": stats["mean_gate"],
            "dead_gate_share": stats["dead_gate_share"],
            "sample_seconds": t_sampled - t_start,
            "train_seconds": t_end - t_sampled,
            "seconds": t_end - t_start,
        }
        common.append_jsonl(metrics_path, [row])
        common.append_jsonl(samples_path, [
            {"step": step, "question_id": q, "attempt": k % G, "reward": r, "advantage": float(advantages[k]),
             "num_tokens": a["num_tokens"], "truncated": a["truncated"], "text": a["text"]}
            for k, (q, r, a) in enumerate(zip(qid_per_attempt, rewards, attempts))])
        gate_txt = (f" gate {row['mean_gate']:.3f} dead {row['dead_gate_share']:.2f}"
                    if row["mean_gate"] is not None else "")
        gn = f"{row['grad_norm']:.3f}" if row["grad_norm"] is not None else "-"
        print(f"step {step:4d}  reward {row['mean_reward']:.3f}  zero-adv {frac_zero:.2f}  loss {row['loss']:+.4f}  "
              f"gnorm {gn}  len {row['mean_completion_len']:.0f}  trunc {row['truncation_rate']:.2f}{gate_txt}  "
              f"[{row['sample_seconds']:.0f}s + {row['train_seconds']:.0f}s]", flush=True)

        step += 1
        if step % args.ckpt_every == 0 or step in args.eval_steps_list or step == args.steps:
            rl.save_checkpoint(ckpt_path, model, optimizer, step)

    # ---- finish ----
    model.save_pretrained(os.path.join(args.out, "final_adapter"))
    with open(os.path.join(args.out, "DONE"), "w") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    print("Finished. Results in", args.out, flush=True)


if __name__ == "__main__":
    main()
