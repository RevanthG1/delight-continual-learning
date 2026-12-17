"""
stream.py -- Phases 3 and 4: the budgeted stream (the core experiment).

THE IDEA IN ONE PARAGRAPH
-------------------------
Questions arrive in a stream, 256 per round. The model answers each new question ONCE.
Every answer goes into a "pool" of answers we haven't learned from yet. But we may only
learn from a few of them per round (the budget, 26 = 10%). A "picking rule" decides
which 26. The rules differ ONLY in what they pick; the training afterwards is identical.
The question is whether picking by "delight" (good AND surprising) beats simpler rules.

WHAT ONE ROUND DOES
-------------------
  1. SAMPLE   The current model answers the round's 256 new questions once each (T = 1.0).
              For each answer we store the per-token log-probabilities at sampling time
              ("stored log-probs"), its true reward (grader), and its training reward
              (= true reward, unless --reward_noise flips it on purpose).
  2. SCORE    Baseline b = what reward we "expect" (running mean of all rewards so far, or
              the mean reward of the 16 most similar other questions with --baseline knn).
              Advantage U = training reward - b, for every attempt in the pool.
  3. PICK     The rule picks attempts from the pool (see RULES below). Picked attempts
              leave the pool for good.
  4. TRAIN    Plain policy gradient on the picked attempts: loss = -U * log pi, averaged over
              the tokens of each minibatch; minibatches of about 8; one optimizer step each.
  5. EVAL     At the chosen rounds, the greedy exam (exactly Phase 0's code).
Round 0 = the exam before any training.

RULES (--rule)
--------------
  delight      top `budget` attempts by chi = U x mean surprisal, ONLY among chi > 0
               (Amendment 5); if fewer qualify, it trains on fewer.
  random       `budget` attempts uniformly at random from the pool.
  highest_grade `budget` at random among attempts with training reward 1 (fill with random others).
  newest       the most recent attempts first (ties at random).
  top_u        top `budget` by U.
  top_abs_u    top `budget` by |U| (Amendment 5; meant for --baseline knn).
  upper        all of the current round's attempts (no budget).
  lower        no sampling, no training; evaluation only.

USAGE (from the project folder)
-------------------------------
  .venv/bin/python scripts/stream.py --rule delight --seed 1 --lr 3e-5 --out runs/phase3/delight_s1

RESUMING: run the SAME command again; it continues after the last finished round, and the
result is identical to an uninterrupted run (every random generator is re-seeded from
(seed, round, purpose) at the moment it is used, and the model/optimizer/pool are restored).

FILES WRITTEN in --out
----------------------
  config.json                 every setting, "condition" and "seed" (read by src/stats.py), versions, ...
  attempts.jsonl              every attempt ever sampled (id, question, text, ids, rewards, stored log-probs)
  picks.jsonl                 every picked attempt, with every score used to pick it
  metrics.jsonl               one line per round (round 0 included): pool, picks, rewards, timing, ...
  eval_round{N}.jsonl         graded exam answers after round N
  eval_round{N}_summary.json  headline exam numbers after round N
  question_embeddings.pt      (--baseline knn only) cached question embeddings from the frozen base model
  ckpt/state.pt               the latest checkpoint (LoRA, optimizer, pool, counters, RNG states)
  final_adapter/              the trained LoRA adapter at the end
  DONE                        exists once the run has finished

CHOICES MADE WHERE THE PRE-REGISTRATION IS SILENT (also listed in config.json "notes")
------------------------------------------------------------------------------------
  * Minibatches: Amendment 1 says "near-equal minibatches of at most 8 (26 -> 9/9/8)", which
    contradicts itself (9 > 8). We follow the worked example: number of minibatches =
    round(n / 8) (halves round up, at least 1), sizes as equal as possible. 26 -> 9/9/8,
    256 -> 32 x 8, 4 -> 4.
  * Minibatch membership: the picked attempts are shuffled before splitting, with a generator
    seeded from (seed, round, "order", epoch), so e.g. delight's top-ranked attempts are not
    all in the first minibatch. Reshuffled every epoch.
  * Warm-up counts optimizer steps actually taken (a minibatch whose U are all 0 takes no step).
  * Attempts picked with U = 0 still count as used (they consumed budget) but give no gradient.
  * The rules see the TRAINING reward (what the grader said, possibly flipped by noise);
    "fraction picked correct" is logged with the TRUE reward.
  * Reward = grader strict_correct, the same as Phase 1, even for truncated answers (a truncated
    answer almost never contains a correct \\boxed{} answer; the count is logged).
  * kNN baseline: neighbours are attempts on OTHER questions observed so far (current round
    included, the attempt itself excluded); if fewer than k exist, all of them are used.
    Embedding = mean of the frozen base model's last hidden state over the question's tokens
    (the raw question text, no chat template), cosine similarity.
  * TIS weight: computed right before each minibatch's update (the "current" policy is the one
    being updated), from a no-gradient forward pass, against the STORED sampling log-probs.
  * lower: evaluated once at round 0; the files for the other eval rounds are exact copies
    (the model never changes), marked "copied_from_round": 0.
"""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import sys
import time

_PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT, "src"))

import torch  # noqa: E402

import common  # noqa: E402
import grader  # noqa: E402
import rl  # noqa: E402

RULES = ("delight", "random", "highest_grade", "newest", "upper", "lower", "top_u", "top_abs_u")
SORTED_RULES = ("delight", "newest", "top_u", "top_abs_u")  # rules that rank the pool by a score

# Settings that may differ when a run is resumed: they extend the run or only change speed/memory
# (at the ~1e-6 rounding level). Everything else must match config.json exactly.
# sample_batch_size is deliberately NOT here: it changes which random answers are drawn.
RESUME_MAY_DIFFER = {"rounds", "eval_rounds", "micro_batch_size", "logprob_batch_size", "grad_ckpt",
                     "embed_batch_size"}

TIS_CAP = 2.0
KNN_K = 16


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rule", required=True, choices=RULES)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--lr", type=float, required=True, help="the Phase 1 learning rate (Amendment 1)")
    p.add_argument("--out", required=True, help="output folder (relative paths are inside the project folder)")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--round_size", type=int, default=256)
    p.add_argument("--budget", type=int, default=26)
    p.add_argument("--epochs", type=int, default=1, help="E: passes over the picked set (Amendment 1 pilot)")
    p.add_argument("--baseline", choices=["running_mean", "knn"], default="running_mean")
    p.add_argument("--surprisal_source", choices=["stored", "recomputed"], default="stored")
    p.add_argument("--is_weight", choices=["none", "tis"], default="none")
    p.add_argument("--reward_noise", type=float, default=0.0, help="probability of flipping each TRAINING reward")
    p.add_argument("--eval_rounds", type=str, default="0,2,4,6,8,10")
    p.add_argument("--eval_set", choices=["exam", "dev"], default="exam")
    p.add_argument("--eval_limit", type=int, default=None,
                   help="DEBUG ONLY: evaluate on the first N questions. Default: all (off).")
    # Pre-registered settings (change only with a logged reason).
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max_new_tokens", type=int, default=512, help="sampling length (Amendment 4)")
    p.add_argument("--minibatch_target", type=int, default=8)
    p.add_argument("--warmup_steps", type=int, default=5)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--model", default=rl.MODEL_NAME)
    p.add_argument("--dtype", choices=["auto", "fp32", "bf16"], default="auto")
    p.add_argument("--eval_batch_size", type=int, default=rl.EVAL_BATCH_SIZE)
    p.add_argument("--eval_max_new_tokens", type=int, default=512)
    # Speed / memory settings.
    p.add_argument("--sample_batch_size", type=int, default=rl.DEFAULT_SAMPLE_BATCH_SIZE)
    p.add_argument("--micro_batch_size", type=int, default=rl.DEFAULT_TRAIN_MICRO_BATCH)
    p.add_argument("--logprob_batch_size", type=int, default=rl.DEFAULT_LOGPROB_BATCH_SIZE)
    p.add_argument("--embed_batch_size", type=int, default=32)
    p.add_argument("--grad_ckpt", type=int, default=int(rl.DEFAULT_GRAD_CKPT), help="1 = gradient checkpointing on")
    args = p.parse_args(argv)
    finish_args(args)
    return args


def finish_args(args):
    """Derived values + sanity checks (shared by the command line and the tests)."""
    args.eval_rounds_list = sorted({int(s) for s in str(args.eval_rounds).split(",") if s.strip() != ""})
    if not os.path.isabs(args.out):
        args.out = os.path.join(_PROJECT, args.out)
    if args.surprisal_source == "recomputed" and args.rule != "delight":
        raise SystemExit("--surprisal_source recomputed only changes the delight rule")
    if not 0.0 <= args.reward_noise <= 1.0:
        raise SystemExit("--reward_noise must be between 0 and 1")
    if args.epochs < 1 or args.budget < 0 or args.round_size < 1:
        raise SystemExit("--epochs >= 1, --budget >= 0, --round_size >= 1 required")
    bad = [r for r in args.eval_rounds_list if r < 0 or r > args.rounds]
    if bad:
        raise SystemExit(f"--eval_rounds {bad} outside 0..{args.rounds}")
    args.condition = condition_name(args)
    return args


def condition_name(args) -> str:
    """A readable name for the condition: the rule plus every non-default variant flag.

    Examples: delight, delight_recomputed, delight_recomputed_tis, random_noise0.1, delight_knn, random_E2.
    The baseline-free rules (upper / lower) ignore the budget; lower ignores everything.
    """
    if args.rule == "lower":
        return "lower"
    parts = [args.rule]
    if args.surprisal_source == "recomputed":
        parts.append("recomputed")
    if args.is_weight == "tis":
        parts.append("tis")
    if args.baseline == "knn":
        parts.append("knn")
    if args.reward_noise > 0:
        parts.append(f"noise{args.reward_noise:g}")
    if args.epochs != 1:
        parts.append(f"E{args.epochs}")
    if args.budget != 26 and args.rule != "upper":
        parts.append(f"b{args.budget}")
    return "_".join(parts)


# ---------------------------------------------------------------------------
# Random generators: one per purpose, re-seeded from (seed, round, purpose)
# ---------------------------------------------------------------------------
def derived_seed(*parts) -> int:
    """A fixed 32-bit number from any list of parts, e.g. (1, 3, "pick").

    Uses SHA-256 (not Python's hash(), which changes between runs), so it is the same on
    every machine and every run. Different purposes get unrelated numbers, so e.g. the
    picking rule can never shift the sampling randomness.
    """
    text = "|".join(str(x) for x in parts)
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def stream_order(seed: int, n_train: int) -> list:
    """The order in which GSM8K train questions arrive: a shuffle that depends only on the seed."""
    order = list(range(n_train))
    random.Random(seed).shuffle(order)
    return order


def round_question_ids(order: list, rnd: int, round_size: int) -> list:
    """Round r (1, 2, ...) uses questions [(r-1)*round_size, r*round_size) of the stream."""
    assert rnd >= 1
    return order[(rnd - 1) * round_size: rnd * round_size]


def attempt_id(seed: int, rnd: int, question_idx: int) -> str:
    return f"s{seed}_r{rnd}_q{question_idx}"


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------
def mean_surprisal(logprobs) -> float:
    """Average of -log pi over an answer's tokens (0 for an empty answer)."""
    return -sum(logprobs) / len(logprobs) if len(logprobs) > 0 else 0.0


def mean_or_none(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def pearson(xs, ys):
    """Pearson correlation, or None if it isn't defined (fewer than 2 points, or no spread)."""
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def minibatch_sizes(n: int, target: int = 8) -> list:
    """Near-equal minibatch sizes, about `target` each: round(n/target) minibatches (at least 1).

    26 -> [9, 9, 8] (the pre-registration's worked example), 256 -> 32 x [8], 4 -> [4], 0 -> [].
    """
    if n == 0:
        return []
    k = max(1, int(math.floor(n / target + 0.5)))
    base, extra = divmod(n, k)
    return [base + 1 if i < extra else base for i in range(k)]


def tis_weight(current_logprobs, stored_logprobs, cap: float = TIS_CAP):
    """Truncated importance weight for one answer (Phase 4 IS variant).

        ratio = exp( mean over tokens of (log pi_current - log pi_stored) )   (geometric mean)
        weight = min(ratio, cap)
    The denominator MUST be the stored sampling-time log-probs (harness checklist A1: using
    recomputed ones would make every ratio 1). Returns (weight, raw ratio). Plain floats, so
    no gradient can flow through the weight.
    """
    cur = [float(x) for x in current_logprobs]
    old = [float(x) for x in stored_logprobs]
    assert len(cur) == len(old), "current and stored log-probs must cover the same tokens"
    if not cur:
        return 1.0, 1.0
    ratio = math.exp(sum(c - o for c, o in zip(cur, old)) / len(cur))
    return min(ratio, cap), ratio


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
def running_mean_baseline(attempts: dict, observed_ids: list) -> float:
    """Mean TRAINING reward over every attempt observed so far (all rounds, current included)."""
    assert observed_ids, "no attempts observed yet"
    return sum(attempts[i]["train_reward"] for i in observed_ids) / len(observed_ids)


def knn_baselines(attempts: dict, pool_ids: list, observed_ids: list, embeddings: dict, k: int = KNN_K):
    """Simplified GS1-style baseline: for each pool attempt, the mean training reward of the k
    observed attempts on OTHER questions whose question embeddings are most similar (cosine).

    The attempt itself (and anything on the same question) is excluded. If fewer than k others
    exist, all of them are used. Returns ({pool id: baseline}, {pool id: [neighbour ids]}).
    """
    obs_q = [attempts[i]["question_idx"] for i in observed_ids]
    e_obs = torch.stack([embeddings[q] for q in obs_q]).double()
    e_obs = e_obs / e_obs.norm(dim=1, keepdim=True)
    r_obs = torch.tensor([attempts[i]["train_reward"] for i in observed_ids], dtype=torch.float64)
    obs_q_t = torch.tensor(obs_q)
    baselines, neighbours = {}, {}
    for start in range(0, len(pool_ids), 512):
        chunk = pool_ids[start:start + 512]
        pool_q = torch.tensor([attempts[i]["question_idx"] for i in chunk])
        e_pool = torch.stack([embeddings[int(q)] for q in pool_q]).double()
        e_pool = e_pool / e_pool.norm(dim=1, keepdim=True)
        sims = e_pool @ e_obs.T
        sims[pool_q[:, None] == obs_q_t[None, :]] = -float("inf")  # never its own question
        for row, pid in enumerate(chunk):
            n_other = int(torch.isfinite(sims[row]).sum().item())
            kk = min(k, n_other)
            if kk == 0:  # nothing else observed yet: fall back to the running mean
                baselines[pid] = running_mean_baseline(attempts, observed_ids)
                neighbours[pid] = []
                continue
            idx = torch.topk(sims[row], kk).indices
            baselines[pid] = float(r_obs[idx].mean().item())
            neighbours[pid] = [observed_ids[int(j)] for j in idx]
    return baselines, neighbours


def question_embeddings(model, tok, questions: list, batch_size: int = 32) -> torch.Tensor:
    """Embedding of each question from the FROZEN BASE model (LoRA adapter switched off):
    the mean of the last hidden state over the question's tokens (raw text, no chat template).

    Left-padded batches with positions counted like model.generate does, so padding does not
    change the result. Returns a [n, hidden] float32 CPU tensor.
    """
    device = rl._model_device(model)
    lm = rl._causal_lm(model)
    was_training = model.training
    model.eval()
    out = []
    with torch.no_grad(), model.disable_adapter():
        for start in range(0, len(questions), batch_size):
            chunk = questions[start:start + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
            mask = enc["attention_mask"].to(device)
            pos = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
            hidden = lm.model(input_ids=enc["input_ids"].to(device), attention_mask=mask, position_ids=pos,
                              use_cache=False).last_hidden_state.float()
            m = mask.unsqueeze(-1).float()
            out.append(((hidden * m).sum(1) / m.sum(1)).cpu())
    model.train(was_training)
    return torch.cat(out)


# ---------------------------------------------------------------------------
# Picking
# ---------------------------------------------------------------------------
def pick(rule: str, pool: list, scores: dict, budget: int, current_round: int, rng: random.Random):
    """Choose which pool attempts to train on.

    pool     list of attempt dicts (in observation order), each with "id", "round", "train_reward"
    scores   {id: {"U": ..., "chi": ...}} computed at pick time
    rng      this round's picking generator (seeded from (seed, round, "pick"))
    Returns (picked ids in rank order, {id: random tie-break number}, info dict).

    Every pool item gets one random tie-break number first (drawn in pool order), so sorted
    rules break ties at random but reproducibly.
    """
    tiebreak = {a["id"]: rng.random() for a in pool}
    info = {"chi_floor_bound": None, "n_eligible": None}
    if rule == "lower" or not pool:
        return [], tiebreak, info
    if rule == "upper":
        return [a["id"] for a in pool if a["round"] == current_round], tiebreak, info
    n = min(budget, len(pool))
    if rule == "random":
        return [a["id"] for a in rng.sample(pool, n)], tiebreak, info
    if rule == "highest_grade":
        correct = [a for a in pool if a["train_reward"] == 1.0]
        others = [a for a in pool if a["train_reward"] != 1.0]
        if len(correct) >= n:
            chosen = rng.sample(correct, n)
        else:
            chosen = rng.sample(correct, len(correct)) + rng.sample(others, n - len(correct))
        info["n_eligible"] = len(correct)
        return [a["id"] for a in chosen], tiebreak, info
    if rule == "newest":
        key = lambda a: (-a["round"], tiebreak[a["id"]])  # noqa: E731
        candidates = pool
    elif rule == "top_u":
        key = lambda a: (-scores[a["id"]]["U"], tiebreak[a["id"]])  # noqa: E731
        candidates = pool
    elif rule == "top_abs_u":
        key = lambda a: (-abs(scores[a["id"]]["U"]), tiebreak[a["id"]])  # noqa: E731
        candidates = pool
    elif rule == "delight":
        # Amendment 5: only attempts with chi > 0 can be picked (the paper's lambda = 0 variant).
        key = lambda a: (-scores[a["id"]]["chi"], tiebreak[a["id"]])  # noqa: E731
        candidates = [a for a in pool if scores[a["id"]]["chi"] > 0]
        info["n_eligible"] = len(candidates)
        info["chi_floor_bound"] = len(candidates) < n
    else:
        raise ValueError(f"unknown rule {rule}")
    ranked = sorted(candidates, key=key)
    return [a["id"] for a in ranked[:n]], tiebreak, info


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
def write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def write_jsonl(path: str, rows: list) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def rewrite_jsonl_upto(path: str, last_round: int) -> None:
    """Keep only lines with "round" <= last_round (later lines belong to work that will be redone)."""
    if os.path.exists(path):
        write_jsonl(path, [r for r in common.read_jsonl(path) if r.get("round", -1) <= last_round])


def lora_norm(model) -> float:
    return float(torch.sqrt(sum((p.detach().float() ** 2).sum() for p in rl.trainable_parameters(model))).item())


def normalize_question(text: str) -> str:
    return " ".join(text.split())


def default_reward_fn(text: str, gold: str):
    """Reward = strict correctness from the grader (1 or 0), plus the full grade for the record."""
    g = grader.grade(text, gold)
    return (1.0 if g["strict_correct"] else 0.0), g


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def run_eval(model, tok, args, rnd: int, eval_rows: list) -> dict:
    """Greedy exam after round `rnd`; writes eval_round{N}.jsonl and _summary.json (src/stats.py format)."""
    t0 = time.time()
    rows, summary = rl.evaluate(model, tok, eval_rows, batch_size=args.eval_batch_size,
                                max_new_tokens=args.eval_max_new_tokens)
    for r in rows:
        r["round"] = rnd
    summary.update({"round": rnd, "eval_set": args.eval_set, "eval_limit": args.eval_limit,
                    "lora_norm": lora_norm(model), "condition": args.condition, "seed": args.seed})
    r0 = os.path.join(args.out, "eval_round0.jsonl")
    if rnd != 0 and os.path.exists(r0):
        before = {r["index"]: r["output"] for r in common.read_jsonl(r0)}
        summary["n_answers_changed_vs_round0"] = sum(before.get(r["index"]) != r["output"] for r in rows)
    write_jsonl(os.path.join(args.out, f"eval_round{rnd}.jsonl"), rows)
    write_json(os.path.join(args.out, f"eval_round{rnd}_summary.json"), summary)
    print(f"[eval round {rnd}] {args.eval_set} strict {summary['strict_accuracy']:.1%} "
          f"({summary['n_strict']}/{summary['n']}), format {summary['format_compliance']:.1%}, "
          f"lenient {summary['lenient_accuracy']:.1%} [{time.time() - t0:.0f}s]", flush=True)
    return summary


def copy_eval(args, src_round: int, dst_round: int) -> None:
    """For the lower bound: the model never changes, so later evals are copies of round 0."""
    rows = common.read_jsonl(os.path.join(args.out, f"eval_round{src_round}.jsonl"))
    for r in rows:
        r["round"] = dst_round
    write_jsonl(os.path.join(args.out, f"eval_round{dst_round}.jsonl"), rows)
    with open(os.path.join(args.out, f"eval_round{src_round}_summary.json")) as f:
        summary = json.load(f)
    summary.update({"round": dst_round, "copied_from_round": src_round, "seconds": 0.0})
    write_json(os.path.join(args.out, f"eval_round{dst_round}_summary.json"), summary)


# ---------------------------------------------------------------------------
# Training on the picked attempts
# ---------------------------------------------------------------------------
def train_on_picks(model, optimizer, tok, args, state: dict, picked: list, u_by_id: dict, rnd: int) -> dict:
    """E epochs over the picked attempts; near-equal minibatches; one optimizer step per minibatch.

    Loss per minibatch = -(sum over its answers and tokens of w_i * U_i * log pi) / (its token count),
    via rl.train_step with loss_type "pg" (w_i = TIS weight, or 1). AdamW persists across rounds;
    warm-up counts optimizer steps actually taken (state["opt_step"]).
    """
    attempts = state["attempts"]
    sizes = minibatch_sizes(len(picked), args.minibatch_target)
    out = {"minibatch_sizes": sizes, "n_optimizer_steps": 0, "n_skipped_minibatches": 0, "clip_count": 0,
           "grad_norms": [], "tokens_trained": 0, "tokens_scored_tis": 0, "tis_raw_ratios": [],
           "tis_by_id": {i: [] for i in picked}, "lr_last": None, "losses": []}
    for epoch in range(args.epochs):
        order = list(picked)
        random.Random(derived_seed(args.seed, rnd, "order", epoch)).shuffle(order)
        start = 0
        for size in sizes:
            mb = order[start:start + size]
            start += size
            prompts = [attempts[i]["prompt"] for i in mb]
            comps = [attempts[i]["completion_ids"] for i in mb]
            seq_w = None
            if args.is_weight == "tis":
                cur = rl.completion_logprobs(model, tok, prompts, comps, batch_size=args.logprob_batch_size)
                seq_w = []
                for i, lp in zip(mb, cur):
                    w, ratio = tis_weight(lp.tolist(), attempts[i]["sample_logprobs"])
                    seq_w.append(w)
                    out["tis_raw_ratios"].append(ratio)
                    out["tis_by_id"][i].append(ratio)
                out["tokens_scored_tis"] += sum(len(c) for c in comps)
            lr_now = rl.warmup_lr(state["opt_step"], args.lr, args.warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr_now
            stats = rl.train_step(model, optimizer, tok, prompts, comps, [u_by_id[i] for i in mb], loss_type="pg",
                                  micro_batch_size=args.micro_batch_size, max_grad_norm=args.max_grad_norm,
                                  seq_weights=seq_w)
            if stats["skipped"]:
                out["n_skipped_minibatches"] += 1
            else:
                state["opt_step"] += 1
                out["n_optimizer_steps"] += 1
                out["lr_last"] = lr_now
                out["losses"].append(stats["loss"])
            if stats["grad_norm"] is not None:
                out["grad_norms"].append(stats["grad_norm"])
                out["clip_count"] += int(stats["grad_norm"] > args.max_grad_norm)
            out["tokens_trained"] += stats["n_trained_tokens"]
            if rl._model_device(model).type == "mps":
                torch.mps.empty_cache()
    return out


# ---------------------------------------------------------------------------
# The experiment
# ---------------------------------------------------------------------------
def fresh_state() -> dict:
    return {
        "completed_round": -1,  # nothing done yet; 0 = round-0 eval done
        "opt_step": 0,          # optimizer steps taken so far (for the warm-up)
        "attempts": {},         # id -> attempt dict (every attempt ever sampled)
        "observed_ids": [],     # ids in the order they were sampled
        "pool_ids": [],         # observed, not yet trained (in observation order)
        "trained_ids": [],      # every id ever trained on (in order)
        "train_examples_used": 0,
    }


def run(args, model=None, tok=None, train_rows=None, test_questions=None, eval_rows=None, reward_fn=None,
        stop_after_round=None):
    """Run (or resume) one stream experiment.

    The keyword arguments exist for the tests (a tiny model, synthetic questions, a fake grader);
    the command line leaves them all None and the real model / GSM8K / grader are used.
    stop_after_round: tests only -- return right after saving the checkpoint of that round,
    as if the process had been killed there.
    """
    os.makedirs(args.out, exist_ok=True)
    reward_fn = reward_fn or default_reward_fn

    # ---- config guard: on a resume, refuse if the science settings changed ----
    config_path = os.path.join(args.out, "config.json")
    arg_dict = {k: v for k, v in vars(args).items() if k != "eval_rounds_list"}
    if os.path.exists(config_path):
        with open(config_path) as f:
            old = json.load(f)["args"]
        changed = {k: (old.get(k), v) for k, v in arg_dict.items()
                   if k not in RESUME_MAY_DIFFER and old.get(k) != v}
        if changed:
            raise SystemExit(f"--out {args.out} already holds a run with different settings: {changed}. "
                             "Use a new --out folder.")

    # ---- model, data ----
    if model is None:
        device = rl.get_device()
        dtype = {"auto": None, "fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype] or rl.default_dtype(device)
        model, tok = rl.load_policy(args.model, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
                                    seed=args.seed, device=device, dtype=dtype)
    device = rl._model_device(model)
    dtype = next(p for p in model.parameters() if not p.requires_grad).dtype
    rl.set_gradient_checkpointing(model, bool(args.grad_ckpt))
    optimizer = rl.make_optimizer(model, args.lr)
    if train_rows is None:
        train_rows = rl.load_gsm8k("train")  # the stream comes ONLY from the train split
    if test_questions is None:
        test_questions = {normalize_question(q) for q in rl.load_gsm8k("test")["question"]}
    if eval_rows is None:
        eval_rows = rl.load_eval_rows(args.eval_set)
    if args.eval_limit is not None:
        eval_rows = eval_rows[:args.eval_limit]

    order = stream_order(args.seed, len(train_rows))
    n_needed = args.rounds * args.round_size
    assert n_needed <= len(order), f"{args.rounds} rounds x {args.round_size} need {n_needed} questions"
    stream_ids = order[:n_needed]
    assert len(set(stream_ids)) == len(stream_ids), "a question appears twice in the stream"
    # Hard check: no stream question is a test-split question (harness checklist B5).
    leaked = [q for q in stream_ids if normalize_question(train_rows[q]["question"]) in test_questions]
    assert not leaked, f"stream questions found in the test split: {leaked[:5]}"

    if not os.path.exists(config_path):
        write_json(config_path, {
            "condition": args.condition,
            "seed": args.seed,
            "rule": args.rule,
            "args": arg_dict,
            "device": str(device),
            "dtype": str(dtype),
            "environment": rl.environment_info(model),
            "first_round_question_ids": round_question_ids(order, 1, args.round_size),
            "stream_hash": hashlib.sha256(json.dumps(stream_ids).encode()).hexdigest()[:16],
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "notes": __doc__.split("CHOICES MADE WHERE THE PRE-REGISTRATION IS SILENT")[1].split("\n", 2)[2].strip(),
        })

    # ---- resume ----
    ckpt_path = os.path.join(args.out, "ckpt", "state.pt")
    paths = {name: os.path.join(args.out, f"{name}.jsonl") for name in ("metrics", "attempts", "picks")}
    if os.path.exists(ckpt_path):
        payload = rl.load_checkpoint(ckpt_path, model, optimizer)
        state = payload["extra"]["state"]
        print(f"Resuming after round {state['completed_round']} (saved {payload['saved_at']})", flush=True)
    else:
        state = fresh_state()
    for path in paths.values():
        rewrite_jsonl_upto(path, state["completed_round"])
    done_path = os.path.join(args.out, "DONE")
    if state["completed_round"] < args.rounds and os.path.exists(done_path):
        os.remove(done_path)  # the run is being extended

    emb_path = os.path.join(args.out, "question_embeddings.pt")
    embeddings = {}
    if args.baseline == "knn" and os.path.exists(emb_path):
        embeddings = torch.load(emb_path)

    def save(rnd):
        state["completed_round"] = rnd
        rl.save_checkpoint(ckpt_path, model, optimizer, step=rnd, extra={"state": state})

    for rnd in range(state["completed_round"] + 1, args.rounds + 1):
        if rnd == 0:
            t0 = time.time()
            if 0 in args.eval_rounds_list:
                run_eval(model, tok, args, 0, eval_rows)
            common.append_jsonl(paths["metrics"], [{"round": 0, "condition": args.condition, "seed": args.seed,
                                                    "train_examples_used": 0, "pool_size": 0,
                                                    "eval_seconds": time.time() - t0}])
            save(0)
            if stop_after_round == 0:
                return state
            continue
        row = round_step(model, optimizer, tok, args, state, rnd, train_rows, order, embeddings, emb_path,
                         reward_fn, paths)
        # ---- evaluation after this round ----
        t_eval = time.time()
        if rnd in args.eval_rounds_list:
            if args.rule == "lower" and os.path.exists(os.path.join(args.out, "eval_round0.jsonl")):
                copy_eval(args, 0, rnd)
            else:
                run_eval(model, tok, args, rnd, eval_rows)
        row["eval_seconds"] = time.time() - t_eval
        common.append_jsonl(paths["metrics"], [row])
        if device.type == "mps":
            torch.mps.empty_cache()
        save(rnd)
        if stop_after_round == rnd:
            return state

    model.save_pretrained(os.path.join(args.out, "final_adapter"))
    with open(done_path, "w") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    print("Finished. Results in", args.out, flush=True)
    return state


def round_step(model, optimizer, tok, args, state, rnd, train_rows, order, embeddings, emb_path, reward_fn,
               paths) -> dict:
    """Rounds 1..R: sample, score, pick, train. Returns the metrics row (eval time added by the caller)."""
    attempts = state["attempts"]
    row = {"round": rnd, "condition": args.condition, "seed": args.seed, "rule": args.rule}
    t_start = time.time()
    qids = round_question_ids(order, rnd, args.round_size)
    row["question_ids_hash"] = hashlib.sha256(json.dumps(qids).encode()).hexdigest()[:16]

    # ---------------- 1. SAMPLE ----------------
    new_ids = []
    sample_s = stored_s = 0.0
    if args.rule != "lower":
        prompts = [common.build_prompt(tok, train_rows[q]["question"]) for q in qids]
        rl.set_seed(derived_seed(args.seed, rnd, "sample"))  # same seed + same model -> same attempts
        gens = rl.sample(model, tok, prompts, temperature=args.temperature, max_new_tokens=args.max_new_tokens,
                         batch_size=args.sample_batch_size, return_logprobs=False)
        t1 = time.time()
        sample_s = t1 - t_start
        # Stored sampling-time log-probs: a separate no-gradient pass under the SAME model that sampled.
        lps = rl.completion_logprobs(model, tok, prompts, [g["completion_ids"] for g in gens],
                                     batch_size=args.logprob_batch_size)
        stored_s = time.time() - t1
        noise_rng = random.Random(derived_seed(args.seed, rnd, "noise"))
        records = []
        for q, prompt, g, lp in zip(qids, prompts, gens, lps):
            true_r, grade = reward_fn(g["text"], train_rows[q]["answer"])
            flip = noise_rng.random() < args.reward_noise  # drawn for every attempt, flip or not
            train_r = (1.0 - true_r) if flip else true_r
            aid = attempt_id(args.seed, rnd, q)
            assert aid not in attempts, f"duplicate attempt id {aid}"
            a = {"id": aid, "round": rnd, "question_idx": q, "prompt": prompt,
                 "completion_ids": g["completion_ids"], "text": g["text"], "num_tokens": g["num_tokens"],
                 "truncated": g["truncated"], "true_reward": true_r, "train_reward": train_r, "noise_flip": flip,
                 "format_ok": bool(grade.get("format_ok")) if isinstance(grade, dict) else None,
                 "sample_logprobs": [float(x) for x in lp.tolist()]}
            assert len(a["sample_logprobs"]) == a["num_tokens"]
            attempts[aid] = a
            state["observed_ids"].append(aid)
            state["pool_ids"].append(aid)
            new_ids.append(aid)
            records.append(a)
        common.append_jsonl(paths["attempts"], records)
    t_sampled = time.time()

    new = [attempts[i] for i in new_ids]
    row.update({
        "n_attempts_round": len(new),
        "mean_true_reward_round": mean_or_none(a["true_reward"] for a in new),
        "mean_train_reward_round": mean_or_none(a["train_reward"] for a in new),
        "n_noise_flips_round": sum(a["noise_flip"] for a in new),
        "truncation_rate_round": mean_or_none(a["truncated"] for a in new),
        "n_truncated_but_correct_round": sum(bool(a["truncated"]) and a["true_reward"] == 1.0 for a in new),
        "mean_len_round": mean_or_none(a["num_tokens"] for a in new),
        "tokens_generated": sum(a["num_tokens"] for a in new),
        "tokens_scored_stored": sum(a["num_tokens"] for a in new),
    })

    # ---------------- 2. SCORE ----------------
    pool = [attempts[i] for i in state["pool_ids"]]
    row["pool_size"] = len(pool)
    scores = {}
    neighbours = {}
    recompute = {}
    if args.rule != "lower" and pool:
        if args.baseline == "knn":
            missing = sorted({a["question_idx"] for a in attempts.values()} - set(embeddings))
            if missing:
                vecs = question_embeddings(model, tok, [train_rows[q]["question"] for q in missing],
                                           batch_size=args.embed_batch_size)
                for q, v in zip(missing, vecs):
                    embeddings[q] = v
                tmp = emb_path + ".tmp"
                torch.save(embeddings, tmp)
                os.replace(tmp, emb_path)
            base_by_id, neighbours = knn_baselines(attempts, state["pool_ids"], state["observed_ids"], embeddings)
        else:
            b = running_mean_baseline(attempts, state["observed_ids"])
            base_by_id = {a["id"]: b for a in pool}
        for a in pool:
            u = a["train_reward"] - base_by_id[a["id"]]
            s = mean_surprisal(a["sample_logprobs"])
            scores[a["id"]] = {"baseline": base_by_id[a["id"]], "U": u, "surprisal_stored": s,
                               "surprisal_recomputed": None, "chi_stored": u * s}
        if args.surprisal_source == "recomputed":
            # Phase 4: re-score every pool attempt under the CURRENT model (one no-gradient pass).
            # Stored log-probs stay untouched in attempt["sample_logprobs"]; these live only here.
            t_rc = time.time()
            rc = rl.completion_logprobs(model, tok, [a["prompt"] for a in pool], [a["completion_ids"] for a in pool],
                                        batch_size=args.logprob_batch_size)
            diffs, n_tok = 0.0, 0
            for a, lp in zip(pool, rc):
                lp = lp.tolist()
                diffs += sum(abs(x - y) for x, y in zip(lp, a["sample_logprobs"]))
                n_tok += len(lp)
                sc = scores[a["id"]]
                sc["surprisal_recomputed"] = mean_surprisal(lp)
                sc["chi_recomputed"] = sc["U"] * sc["surprisal_recomputed"]
            recompute = {"recompute_seconds": time.time() - t_rc, "tokens_scored_recompute": n_tok,
                         "stored_vs_recomputed_mean_abs_logprob_diff": diffs / n_tok if n_tok else None,
                         "stored_vs_recomputed_surprisal_corr": pearson(
                             [scores[a["id"]]["surprisal_stored"] for a in pool],
                             [scores[a["id"]]["surprisal_recomputed"] for a in pool])}
        key = "chi_recomputed" if args.surprisal_source == "recomputed" else "chi_stored"
        for sc in scores.values():
            sc["chi"] = sc[key]
            sc["surprisal"] = sc["surprisal_recomputed"] if args.surprisal_source == "recomputed" \
                else sc["surprisal_stored"]

    # ---------------- 3. PICK ----------------
    rng = random.Random(derived_seed(args.seed, rnd, "pick"))
    picked, tiebreak, pick_info = pick(args.rule, pool, scores, args.budget, rnd, rng)
    if args.surprisal_source == "recomputed" and pool:
        # Overlap with what delight would have picked from the STORED surprisal (same tie-breaks).
        stored_scores = {i: {"U": s["U"], "chi": s["chi_stored"]} for i, s in scores.items()}
        alt, _, _ = pick("delight", pool, stored_scores, args.budget, rnd,
                         random.Random(derived_seed(args.seed, rnd, "pick")))
        recompute["pick_overlap_stored_vs_recomputed"] = len(set(alt) & set(picked))
        recompute["pick_overlap_fraction"] = (len(set(alt) & set(picked)) / max(len(picked), len(alt))
                                              if (picked or alt) else None)
    # Hard bookkeeping checks (harness checklist A3).
    pool_set, trained_set = set(state["pool_ids"]), set(state["trained_ids"])
    assert len(set(picked)) == len(picked), "an attempt was picked twice in one round"
    assert set(picked) <= pool_set, "picked an attempt that is not in the pool"
    assert not (set(picked) & trained_set), "an attempt would be trained a second time"
    if args.rule == "upper":
        assert len(picked) == len(new_ids)
    elif args.rule == "lower":
        assert not picked
    elif args.rule != "delight":
        assert len(picked) == min(args.budget, len(pool))
    picked_set = set(picked)
    state["pool_ids"] = [i for i in state["pool_ids"] if i not in picked_set]
    t_scored = time.time()

    # ---------------- 4. TRAIN ----------------
    u_by_id = {i: scores[i]["U"] for i in picked}
    n_zero_u = sum(u == 0.0 for u in u_by_id.values())
    if n_zero_u:
        print(f"  round {rnd}: {n_zero_u} picked attempt(s) have U = 0 and contribute no gradient", flush=True)
    tr = train_on_picks(model, optimizer, tok, args, state, picked, u_by_id, rnd)
    prev_used = state["train_examples_used"]
    state["trained_ids"].extend(picked)
    assert len(set(state["trained_ids"])) == len(state["trained_ids"]), "an attempt id was trained twice"
    state["train_examples_used"] = len(set(state["trained_ids"]))
    assert state["train_examples_used"] == prev_used + len(picked)
    t_trained = time.time()

    # ---------------- logs ----------------
    pick_rows = []
    for rank, i in enumerate(picked):
        a, sc = attempts[i], scores[i]
        pick_rows.append({
            "round": rnd, "id": i, "rank": rank, "rule": args.rule, "condition": args.condition,
            "question_idx": a["question_idx"], "attempt_round": a["round"], "age": rnd - a["round"],
            "true_reward": a["true_reward"], "train_reward": a["train_reward"], "num_tokens": a["num_tokens"],
            "baseline": sc["baseline"], "U": sc["U"], "surprisal_stored": sc["surprisal_stored"],
            "surprisal_recomputed": sc["surprisal_recomputed"], "chi": sc["chi"], "chi_stored": sc["chi_stored"],
            "tiebreak": tiebreak[i], "knn_neighbours": neighbours.get(i),
            "tis_raw_ratios": tr["tis_by_id"].get(i) or None,
        })
    common.append_jsonl(paths["picks"], pick_rows)

    picked_a = [attempts[i] for i in picked]
    ages = [rnd - a["round"] for a in picked_a]
    age_hist = {}
    for g in ages:
        age_hist[str(g)] = age_hist.get(str(g), 0) + 1
    # The score of the last attempt that made the cut (for the rules that rank by a score).
    score_of = {"delight": lambda i: scores[i]["chi"], "top_u": lambda i: scores[i]["U"],
                "top_abs_u": lambda i: abs(scores[i]["U"])}.get(args.rule)
    ranked_scores = [score_of(i) for i in picked] if score_of else None
    ratios = tr["tis_raw_ratios"]
    row.update({
        "n_picked": len(picked),
        "n_eligible": pick_info["n_eligible"],
        "chi_floor_bound": pick_info["chi_floor_bound"],
        "n_picked_zero_u": n_zero_u,
        "pool_size_after": len(state["pool_ids"]),
        "train_examples_used": state["train_examples_used"],
        "baseline": (scores[pool[0]["id"]]["baseline"] if args.baseline == "running_mean" and scores else
                     mean_or_none(s["baseline"] for s in scores.values())),
        "baseline_picked_mean": mean_or_none(scores[i]["baseline"] for i in picked),
        "mean_U_picked": mean_or_none(u_by_id.values()),
        "mean_U_pool": mean_or_none(s["U"] for s in scores.values()),
        "mean_surprisal_picked": mean_or_none(scores[i]["surprisal"] for i in picked),
        "mean_surprisal_pool": mean_or_none(s["surprisal"] for s in scores.values()),
        "mean_surprisal_stored_picked": mean_or_none(scores[i]["surprisal_stored"] for i in picked),
        "mean_surprisal_stored_pool": mean_or_none(s["surprisal_stored"] for s in scores.values()),
        "frac_picked_correct_true": mean_or_none(a["true_reward"] for a in picked_a),
        "frac_picked_correct_train": mean_or_none(a["train_reward"] for a in picked_a),
        "mean_len_picked": mean_or_none(a["num_tokens"] for a in picked_a),
        "frac_picked_truncated": mean_or_none(a["truncated"] for a in picked_a),
        "age_hist_picked": age_hist,
        "mean_age_picked": mean_or_none(ages),
        "min_score_picked": min(ranked_scores) if ranked_scores else None,
        "minibatch_sizes": tr["minibatch_sizes"],
        "n_optimizer_steps": tr["n_optimizer_steps"],
        "opt_step_total": state["opt_step"],
        "n_skipped_minibatches": tr["n_skipped_minibatches"],
        "clip_count": tr["clip_count"],
        "grad_norms": tr["grad_norms"],
        "losses": tr["losses"],
        "lr_last": tr["lr_last"],
        "tis_ratio_min": min(ratios) if ratios else None,
        "tis_ratio_median": statistics.median(ratios) if ratios else None,
        "tis_ratio_max": max(ratios) if ratios else None,
        "tis_ratio_mean": mean_or_none(ratios),
        "tis_frac_capped": mean_or_none(r > TIS_CAP for r in ratios),
        "lora_norm": lora_norm(model),
        "sample_seconds": sample_s + stored_s,
        "generate_seconds": sample_s,
        "stored_logprob_seconds": stored_s,
        "score_seconds": t_scored - t_sampled,
        "train_seconds": t_trained - t_scored,
        "tokens_trained": tr["tokens_trained"],
        "tokens_scored_tis": tr["tokens_scored_tis"],
    })
    row.update(recompute)
    row["tokens_scored"] = (row["tokens_scored_stored"] + row.get("tokens_scored_recompute", 0)
                            + row["tokens_scored_tis"])
    print(f"round {rnd:2d}  pool {row['pool_size']:4d}  picked {len(picked):3d}  used {row['train_examples_used']:5d}  "
          f"reward {row['mean_true_reward_round'] if new else float('nan'):.3f}  "
          f"b {row['baseline'] if row['baseline'] is not None else float('nan'):.3f}  "
          f"correct-picked {row['frac_picked_correct_true'] if picked else float('nan'):.2f}  "
          f"steps {tr['n_optimizer_steps']} clip {tr['clip_count']}  "
          f"[sample {row['sample_seconds']:.0f}s score {row['score_seconds']:.0f}s "
          f"train {row['train_seconds']:.0f}s]", flush=True)
    return row


def main(argv=None):
    args = parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
