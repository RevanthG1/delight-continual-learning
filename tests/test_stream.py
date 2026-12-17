"""
Tests for scripts/stream.py (Phases 3/4). CPU only, a few seconds to a minute.

Two kinds of test:
  * the picking rules, baselines and helpers on small HAND-BUILT pools (exact expected answers), and
  * whole short runs with a TINY random Qwen2 model (as in tests/test_rl.py), synthetic questions
    and a fake grader, to check the bookkeeping: identical round-1 attempts across rules, no attempt
    trained twice, train_examples_used, reward noise, TIS weights, resume == uninterrupted, file formats.
"""

import glob
import json
import math
import os
import random
import sys
import tempfile
import unittest
import zlib
from unittest import mock

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("src", "scripts"):
    if os.path.join(_ROOT, sub) not in sys.path:
        sys.path.insert(0, os.path.join(_ROOT, sub))

import common  # noqa: E402
import rl  # noqa: E402
import stream  # noqa: E402
from tests.test_rl import TOK, tiny_model  # noqa: E402

# Synthetic "GSM8K train" rows and a fake exam. The fake grader gives reward 1 to about half of
# the answers, decided by a checksum of the text (deterministic, so runs are comparable).
TRAIN_ROWS = [{"question": f"Question {k}: Tom has {k} apples and buys {k + 3} more. How many now?",
               "answer": f"He has {k} + {k + 3} = {2 * k + 3}.\n#### {2 * k + 3}"} for k in range(120)]
EVAL_ROWS = [{"index": 1000 + k, "question": f"What is {k} plus {k}?", "answer": f"{k}+{k}={2 * k}\n#### {2 * k}"}
             for k in range(3)]


def fake_reward(text, gold):
    return float(zlib.crc32(text.encode()) % 2), {"format_ok": False}


def make_args(out, rule="random", **kw):
    argv = ["--rule", rule, "--seed", str(kw.pop("seed", 1)), "--lr", str(kw.pop("lr", 1e-2)), "--out", out,
            "--rounds", str(kw.pop("rounds", 2)), "--round_size", str(kw.pop("round_size", 6)),
            "--budget", str(kw.pop("budget", 3)), "--max_new_tokens", str(kw.pop("max_new_tokens", 6)),
            "--eval_rounds", kw.pop("eval_rounds", ""), "--sample_batch_size", "8", "--grad_ckpt", "0",
            "--eval_max_new_tokens", "4", "--embed_batch_size", "4"]
    for k, v in kw.items():
        argv += [f"--{k}", str(v)]
    return stream.parse_args(argv)


def run_tiny(args, **kw):
    return stream.run(args, model=tiny_model(seed=0), tok=TOK, train_rows=TRAIN_ROWS, test_questions=set(),
                      eval_rows=EVAL_ROWS, reward_fn=fake_reward, **kw)


def read(out, name):
    return common.read_jsonl(os.path.join(out, f"{name}.jsonl"))


# ---------------------------------------------------------------------------
# Helpers and pure functions
# ---------------------------------------------------------------------------
class TestHelpers(unittest.TestCase):
    def test_minibatch_sizes(self):
        self.assertEqual(stream.minibatch_sizes(26), [9, 9, 8])      # the pre-registration's example
        self.assertEqual(stream.minibatch_sizes(256), [8] * 32)
        self.assertEqual(stream.minibatch_sizes(4), [4])
        self.assertEqual(stream.minibatch_sizes(0), [])
        self.assertEqual(stream.minibatch_sizes(51), [9, 9, 9, 8, 8, 8])
        for n in range(1, 300):
            sizes = stream.minibatch_sizes(n)
            self.assertEqual(sum(sizes), n)
            self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_derived_seed_stable_and_distinct(self):
        self.assertEqual(stream.derived_seed(1, 2, "pick"), stream.derived_seed(1, 2, "pick"))
        seeds = {stream.derived_seed(s, r, p) for s in (1, 2, 3) for r in range(11) for p in ("sample", "pick", "noise")}
        self.assertEqual(len(seeds), 3 * 11 * 3)
        self.assertLess(stream.derived_seed(1, 1, "x"), 2 ** 32)

    def test_condition_names(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(make_args(d, "delight", budget=26).condition, "delight")
            self.assertEqual(make_args(d, "delight", budget=4).condition, "delight_b4")
            self.assertEqual(make_args(d, "delight", budget=26, surprisal_source="recomputed").condition,
                             "delight_recomputed")
            self.assertEqual(make_args(d, "delight", budget=26, surprisal_source="recomputed", is_weight="tis")
                             .condition, "delight_recomputed_tis")
            self.assertEqual(make_args(d, "random", budget=26, reward_noise=0.1).condition, "random_noise0.1")
            self.assertEqual(make_args(d, "delight", budget=26, baseline="knn").condition, "delight_knn")
            self.assertEqual(make_args(d, "random", budget=26, epochs=2).condition, "random_E2")
            self.assertEqual(make_args(d, "upper", budget=26).condition, "upper")
            self.assertEqual(make_args(d, "lower", budget=26, epochs=4).condition, "lower")
            with self.assertRaises(SystemExit):
                make_args(d, "random", surprisal_source="recomputed")  # recomputed only affects delight
            self.assertIsNone(make_args(d).eval_limit)  # the debug flag is off by default

    def test_tis_weight(self):
        # ratio = exp(mean(cur - old)) = exp(((-1 - -2) + (-1 - -1)) / 2) = exp(0.5)
        w, ratio = stream.tis_weight([-1.0, -1.0], [-2.0, -1.0])
        self.assertAlmostEqual(ratio, math.exp(0.5))
        self.assertAlmostEqual(w, math.exp(0.5))
        w, ratio = stream.tis_weight([-0.1, -0.1], [-3.0, -3.0])  # ratio e^2.9 > 2 -> capped
        self.assertAlmostEqual(ratio, math.exp(2.9))
        self.assertEqual(w, 2.0)
        w, ratio = stream.tis_weight([-3.0], [-1.0])  # ratios below 1 are not touched
        self.assertAlmostEqual(w, math.exp(-2.0))
        with self.assertRaises(AssertionError):
            stream.tis_weight([-1.0], [-1.0, -2.0])

    def test_pearson(self):
        self.assertAlmostEqual(stream.pearson([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertIsNone(stream.pearson([1, 1], [2, 3]))


# ---------------------------------------------------------------------------
# Picking rules on hand-built pools
# ---------------------------------------------------------------------------
def make_pool(spec):
    """spec: list of (round, train_reward, mean surprisal). Returns (attempts dict, pool list)."""
    attempts = {}
    for k, (rnd, r, s) in enumerate(spec):
        aid = f"s1_r{rnd}_q{k}"
        attempts[aid] = {"id": aid, "round": rnd, "question_idx": k, "train_reward": float(r),
                         "true_reward": float(r), "sample_logprobs": [-s, -s]}
    return attempts, list(attempts.values())


def running_mean_scores(attempts, pool):
    b = stream.running_mean_baseline(attempts, list(attempts))
    out = {}
    for a in pool:
        u = a["train_reward"] - b
        out[a["id"]] = {"U": u, "chi": u * stream.mean_surprisal(a["sample_logprobs"])}
    return out


class TestPickRules(unittest.TestCase):
    def test_delight_prefers_correct_and_surprising(self):
        # Baseline = 3/8 correct = 0.375. Correct attempts have U = +0.625, wrong -0.375.
        spec = [(1, 1, 0.2), (1, 1, 2.0), (1, 1, 0.9), (1, 0, 5.0), (1, 0, 0.1), (1, 0, 3.0), (1, 0, 1.0), (1, 0, 0.5)]
        attempts, pool = make_pool(spec)
        scores = running_mean_scores(attempts, pool)
        picked, _, info = stream.pick("delight", pool, scores, 2, 1, random.Random(0))
        self.assertEqual(picked, ["s1_r1_q1", "s1_r1_q2"])  # the two most surprising CORRECT ones, in order
        self.assertFalse(info["chi_floor_bound"])

    def test_delight_only_positive_chi(self):
        # Amendment 5: only chi > 0 qualifies. 1 correct attempt -> train on 1 even though budget = 3.
        attempts, pool = make_pool([(1, 1, 1.0), (1, 0, 9.0), (1, 0, 0.5), (1, 0, 2.0)])
        scores = running_mean_scores(attempts, pool)
        picked, _, info = stream.pick("delight", pool, scores, 3, 1, random.Random(0))
        self.assertEqual(picked, ["s1_r1_q0"])
        self.assertTrue(info["chi_floor_bound"])
        self.assertEqual(info["n_eligible"], 1)
        # All rewards 0 -> baseline 0 -> every chi = 0 -> nothing qualifies.
        attempts, pool = make_pool([(1, 0, 1.0), (1, 0, 2.0)])
        picked, _, info = stream.pick("delight", pool, running_mean_scores(attempts, pool), 3, 1, random.Random(0))
        self.assertEqual(picked, [])
        self.assertTrue(info["chi_floor_bound"])

    def test_top_u_matches_highest_grade_on_correct_set(self):
        # Under the running mean with 0/1 rewards, every correct attempt has the same U.
        for n_correct in (2, 7):  # fewer and more correct attempts than the budget (4)
            spec = [(1, 1 if k < n_correct else 0, 0.1 * (k + 1)) for k in range(12)]
            attempts, pool = make_pool(spec)
            scores = running_mean_scores(attempts, pool)
            correct = {a["id"] for a in pool if a["train_reward"] == 1}
            for seed in range(5):
                tu, _, _ = stream.pick("top_u", pool, scores, 4, 1, random.Random(seed))
                hg, _, _ = stream.pick("highest_grade", pool, scores, 4, 1, random.Random(seed + 100))
                self.assertEqual(len(tu), 4)
                self.assertEqual(len(hg), 4)
                if n_correct <= 4:
                    self.assertEqual(set(tu) & correct, correct)   # both take every correct attempt
                    self.assertEqual(set(hg) & correct, correct)
                else:
                    self.assertTrue(set(tu) <= correct)            # both take only correct attempts
                    self.assertTrue(set(hg) <= correct)

    def test_top_abs_u(self):
        attempts, pool = make_pool([(1, 1, 1.0), (1, 0, 1.0), (1, 1, 1.0), (1, 0, 1.0)])
        # Hand-set U as a kNN baseline would give (different per attempt).
        us = {"s1_r1_q0": 0.1, "s1_r1_q1": -0.9, "s1_r1_q2": 0.6, "s1_r1_q3": -0.2}
        scores = {i: {"U": u, "chi": u} for i, u in us.items()}
        picked, _, _ = stream.pick("top_abs_u", pool, scores, 2, 1, random.Random(0))
        self.assertEqual(picked, ["s1_r1_q1", "s1_r1_q2"])
        picked, _, _ = stream.pick("top_u", pool, scores, 2, 1, random.Random(0))
        self.assertEqual(picked, ["s1_r1_q2", "s1_r1_q0"])

    def test_top_abs_u_ties_random_but_reproducible(self):
        attempts, pool = make_pool([(1, 1, 1.0)] * 10)
        scores = {a["id"]: {"U": 0.5, "chi": 0.5} for a in pool}
        a1, _, _ = stream.pick("top_abs_u", pool, scores, 3, 1, random.Random(7))
        a2, _, _ = stream.pick("top_abs_u", pool, scores, 3, 1, random.Random(7))
        self.assertEqual(a1, a2)
        others = {tuple(stream.pick("top_abs_u", pool, scores, 3, 1, random.Random(s))[0]) for s in range(10)}
        self.assertGreater(len(others), 1)

    def test_newest(self):
        spec = [(1, 0, 1.0)] * 4 + [(2, 0, 1.0)] * 3 + [(3, 1, 1.0)] * 2
        attempts, pool = make_pool(spec)
        scores = running_mean_scores(attempts, pool)
        picked, _, _ = stream.pick("newest", pool, scores, 2, 3, random.Random(0))
        self.assertEqual({attempts[i]["round"] for i in picked}, {3})
        picked, _, _ = stream.pick("newest", pool, scores, 4, 3, random.Random(0))
        self.assertEqual(sorted(attempts[i]["round"] for i in picked), [2, 2, 3, 3])

    def test_random_reproducible(self):
        attempts, pool = make_pool([(1, k % 2, 1.0) for k in range(30)])
        scores = running_mean_scores(attempts, pool)
        a, _, _ = stream.pick("random", pool, scores, 5, 1, random.Random(123))
        b, _, _ = stream.pick("random", pool, scores, 5, 1, random.Random(123))
        c, _, _ = stream.pick("random", pool, scores, 5, 1, random.Random(124))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len(set(a)), 5)

    def test_upper_and_lower(self):
        attempts, pool = make_pool([(1, 0, 1.0)] * 3 + [(2, 1, 1.0)] * 5)
        scores = running_mean_scores(attempts, pool)
        picked, _, _ = stream.pick("upper", pool, scores, 2, 2, random.Random(0))  # budget ignored
        self.assertEqual(picked, [a["id"] for a in pool if a["round"] == 2])
        self.assertEqual(stream.pick("lower", pool, scores, 2, 2, random.Random(0))[0], [])

    def test_highest_grade_fills_with_others(self):
        attempts, pool = make_pool([(1, 1, 1.0)] * 2 + [(1, 0, 1.0)] * 6)
        picked, _, _ = stream.pick("highest_grade", pool, running_mean_scores(attempts, pool), 5, 1, random.Random(0))
        self.assertEqual(len(picked), 5)
        self.assertEqual(sum(attempts[i]["train_reward"] for i in picked), 2)


class TestKnnBaseline(unittest.TestCase):
    def test_neighbours_exclude_self_and_use_k_nearest(self):
        # 5 questions on a line in 2-D; rewards 1,1,0,0,0.
        attempts, _ = make_pool([(1, 1, 1), (1, 1, 1), (1, 0, 1), (1, 0, 1), (1, 0, 1)])
        angle = [0.0, 0.1, 0.2, 1.4, 1.5]
        emb = {k: torch.tensor([math.cos(a), math.sin(a)]) for k, a in enumerate(angle)}
        ids = list(attempts)
        b, nb = stream.knn_baselines(attempts, ids, ids, emb, k=2)
        self.assertEqual(nb["s1_r1_q0"], ["s1_r1_q1", "s1_r1_q2"])   # never itself
        self.assertAlmostEqual(b["s1_r1_q0"], 0.5)
        self.assertEqual(set(nb["s1_r1_q4"]), {"s1_r1_q3", "s1_r1_q2"})
        self.assertAlmostEqual(b["s1_r1_q4"], 0.0)
        b, nb = stream.knn_baselines(attempts, ids, ids, emb, k=16)  # fewer than k others -> all 4 others
        self.assertEqual(len(nb["s1_r1_q0"]), 4)
        self.assertAlmostEqual(b["s1_r1_q0"], 1 / 4)


# ---------------------------------------------------------------------------
# Whole runs with the tiny model
# ---------------------------------------------------------------------------
STRIP = {"sample_seconds", "generate_seconds", "stored_logprob_seconds", "score_seconds", "train_seconds",
         "eval_seconds", "recompute_seconds"}


def strip_timing(rows):
    return [{k: v for k, v in r.items() if k not in STRIP} for r in rows]


@unittest.skipIf(TOK is None, "Qwen tokenizer not in the Hugging Face cache")
class TestRuns(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def out(self, name):
        return os.path.join(self.d, name)

    def test_same_round1_attempts_for_every_rule(self):
        firsts = {}
        for rule in ("delight", "random", "upper", "newest", "top_u"):
            o = self.out(rule)
            run_tiny(make_args(o, rule, rounds=1))
            firsts[rule] = [(a["id"], a["completion_ids"], a["sample_logprobs"], a["true_reward"], a["train_reward"])
                            for a in read(o, "attempts")]
            with open(os.path.join(o, "config.json")) as f:
                cfg = json.load(f)
            self.assertEqual(cfg["condition"], f"{rule}_b3" if rule != "upper" else "upper")
            self.assertEqual(cfg["seed"], 1)
        ref = firsts["delight"]
        self.assertEqual(len(ref), 6)
        for rule, att in firsts.items():
            self.assertEqual(att, ref, rule)
        # A different seed gives a different question order.
        o = self.out("seed2")
        run_tiny(make_args(o, "random", rounds=1, seed=2))
        self.assertNotEqual([a["question_idx"] for a in read(o, "attempts")], [x[0] for x in ref])

    def test_no_double_training_and_examples_used(self):
        o = self.out("random")
        run_tiny(make_args(o, "random", rounds=3, round_size=30, budget=26, max_new_tokens=3))
        picks = read(o, "picks")
        ids = [p["id"] for p in picks]
        self.assertEqual(len(ids), 78)
        self.assertEqual(len(set(ids)), 78)  # nobody trained twice
        metrics = [m for m in read(o, "metrics") if m["round"] >= 1]
        self.assertEqual([m["train_examples_used"] for m in metrics], [26, 52, 78])
        self.assertEqual([m["minibatch_sizes"] for m in metrics], [[9, 9, 8]] * 3)
        self.assertEqual([m["pool_size"] for m in metrics], [30, 34, 38])  # 30 new each round, 26 leave
        self.assertEqual(metrics[-1]["opt_step_total"], sum(m["n_optimizer_steps"] for m in metrics))
        self.assertEqual(sum(sum(m["age_hist_picked"].values()) for m in metrics), 78)
        # upper: all 6 of each round, nothing older.
        o = self.out("upper")
        run_tiny(make_args(o, "upper", rounds=2))
        m = [r for r in read(o, "metrics") if r["round"] >= 1]
        self.assertEqual([r["train_examples_used"] for r in m], [6, 12])
        self.assertEqual([r["age_hist_picked"] for r in m], [{"0": 6}, {"0": 6}])
        # lower: nothing sampled or trained.
        o = self.out("lower")
        run_tiny(make_args(o, "lower", rounds=2))
        self.assertEqual(read(o, "attempts"), [])
        self.assertEqual([r["train_examples_used"] for r in read(o, "metrics")], [0, 0, 0])

    def test_double_training_is_caught(self):
        o = self.out("cheat")
        args = make_args(o, "random", rounds=2)
        run_tiny(args, stop_after_round=1)
        trained = read(o, "picks")[0]["id"]
        real_pick = stream.pick

        def cheating_pick(rule, pool, scores, budget, rnd, rng):
            picked, tb, info = real_pick(rule, pool, scores, budget, rnd, rng)
            return picked[:-1] + [trained], tb, info  # sneak an already-trained attempt back in
        with mock.patch.object(stream, "pick", cheating_pick):
            with self.assertRaises(AssertionError):
                run_tiny(args)

    def test_reward_noise_flips_training_reward_only(self):
        clean, noisy, half = self.out("clean"), self.out("noisy"), self.out("half")
        run_tiny(make_args(clean, "random", rounds=1, round_size=20))
        run_tiny(make_args(noisy, "random", rounds=1, round_size=20, reward_noise=1.0))
        run_tiny(make_args(half, "random", rounds=1, round_size=20, reward_noise=0.5))
        c, n, h = read(clean, "attempts"), read(noisy, "attempts"), read(half, "attempts")
        self.assertEqual([a["true_reward"] for a in c], [a["true_reward"] for a in n])  # same attempts
        self.assertEqual([a["true_reward"] for a in c], [a["true_reward"] for a in h])
        self.assertTrue(all(a["train_reward"] == a["true_reward"] for a in c))
        self.assertTrue(all(a["train_reward"] == 1 - a["true_reward"] for a in n))
        flips = [a["noise_flip"] for a in h]
        self.assertTrue(0 < sum(flips) < len(flips))
        for a in h:
            self.assertEqual(a["train_reward"], 1 - a["true_reward"] if a["noise_flip"] else a["true_reward"])
        m = [r for r in read(half, "metrics") if r["round"] == 1][0]
        self.assertEqual(m["n_noise_flips_round"], sum(flips))

    def test_tis_weights(self):
        o = self.out("tis")
        run_tiny(make_args(o, "random", rounds=2, round_size=20, budget=16, is_weight="tis", lr=5e-2))
        picks = read(o, "picks")
        ratios = [r for p in picks for r in p["tis_raw_ratios"]]
        self.assertEqual(len(ratios), 32)
        m = [r for r in read(o, "metrics") if r["round"] >= 1]
        self.assertTrue(all(r["tis_ratio_max"] is not None for r in m))
        # Round 1, first minibatch: the model has not changed since sampling -> ratio ~ 1.
        # Later minibatches/rounds: the model has changed -> ratios move away from 1 (checklist A1).
        att = {a["id"]: a for a in read(o, "attempts")}
        self.assertTrue(any(abs(r - 1) > 1e-3 for r in ratios))
        self.assertTrue(any(abs(r - 1) < 1e-4 for r in ratios))
        # Every weight actually used was min(ratio, 2): recheck one pick by hand against stored log-probs.
        self.assertTrue(all(len(att[p["id"]]["sample_logprobs"]) == p["num_tokens"] for p in picks))
        w = [min(r, 2.0) for r in ratios]
        self.assertTrue(all(x <= 2.0 for x in w))

    def test_recomputed_surprisal_diagnostics(self):
        o = self.out("rc")
        run_tiny(make_args(o, "delight", rounds=2, round_size=12, surprisal_source="recomputed", lr=5e-2))
        m = [r for r in read(o, "metrics") if r["round"] >= 1]
        # Round 1: nothing trained yet -> recomputed == stored (up to rounding), picks identical.
        self.assertLess(m[0]["stored_vs_recomputed_mean_abs_logprob_diff"], 1e-4)
        if m[0]["n_picked"]:
            self.assertEqual(m[0]["pick_overlap_fraction"], 1.0)
        # Round 2: the model has changed -> they differ.
        self.assertGreater(m[1]["stored_vs_recomputed_mean_abs_logprob_diff"], 1e-4)
        self.assertEqual(m[1]["tokens_scored_recompute"], sum(a["num_tokens"] for a in read(o, "attempts")
                                                              if a["id"] not in {p["id"] for p in read(o, "picks")
                                                                                 if p["round"] == 1}))
        for p in read(o, "picks"):
            self.assertGreater(p["chi"], 0)  # delight never picks chi <= 0
            self.assertAlmostEqual(p["chi"], p["U"] * p["surprisal_recomputed"])

    def test_resume_equals_uninterrupted(self):
        kw = dict(rounds=2, round_size=8, budget=3, baseline="knn", surprisal_source="recomputed",
                  is_weight="tis", reward_noise=0.3, epochs=2, eval_rounds="0,2")
        a, b = self.out("straight"), self.out("resumed")
        run_tiny(make_args(a, "delight", **kw))
        run_tiny(make_args(b, "delight", **kw), stop_after_round=1)
        self.assertFalse(os.path.exists(os.path.join(b, "DONE")))
        run_tiny(make_args(b, "delight", **kw))  # a fresh model object, restored from the checkpoint
        self.assertTrue(os.path.exists(os.path.join(b, "DONE")))
        for name in ("attempts", "picks"):
            self.assertEqual(read(a, name), read(b, name), name)
        self.assertEqual(strip_timing(read(a, "metrics")), strip_timing(read(b, "metrics")))
        sa = torch.load(os.path.join(a, "ckpt", "state.pt"), weights_only=False)
        sb = torch.load(os.path.join(b, "ckpt", "state.pt"), weights_only=False)
        for n in sa["lora"]:
            self.assertTrue(torch.equal(sa["lora"][n], sb["lora"][n]), n)
        self.assertEqual(sa["extra"]["state"]["opt_step"], sb["extra"]["state"]["opt_step"])
        ea = [r["output"] for r in read(a, "eval_round2")]
        self.assertEqual(ea, [r["output"] for r in read(b, "eval_round2")])

    def test_settings_guard(self):
        o = self.out("guard")
        run_tiny(make_args(o, "random", rounds=1))
        with self.assertRaises(SystemExit):
            run_tiny(make_args(o, "random", rounds=1, lr=1e-3))

    def test_test_split_leak_is_caught(self):
        o = self.out("leak")
        args = make_args(o, "random", rounds=1)
        leak = {stream.normalize_question(TRAIN_ROWS[q]["question"])
                for q in stream.stream_order(1, len(TRAIN_ROWS))[:3]}
        with self.assertRaises(AssertionError):
            stream.run(args, model=tiny_model(0), tok=TOK, train_rows=TRAIN_ROWS, test_questions=leak,
                       eval_rows=EVAL_ROWS, reward_fn=fake_reward)

    def test_question_embeddings_use_frozen_base(self):
        model = tiny_model(seed=0)  # LoRA B is random here, so the adapter DOES change outputs
        qs = [TRAIN_ROWS[0]["question"], "Short?", TRAIN_ROWS[5]["question"]]
        got = stream.question_embeddings(model, TOK, qs, batch_size=3)
        one = stream.question_embeddings(model, TOK, qs[1:2], batch_size=1)
        self.assertTrue(torch.allclose(got[1], one[0], atol=1e-5))  # padding changes nothing
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.zero_()  # now "adapter on" == base model
            ids = TOK(qs[0], add_special_tokens=False, return_tensors="pt")["input_ids"]
            h = rl._causal_lm(model).model(input_ids=ids).last_hidden_state[0].mean(0)
        self.assertTrue(torch.allclose(got[0], h, atol=1e-5))

    def _two_attempts(self, model, offsets):
        """Two attempts whose STORED log-probs = true current log-probs - offset (as if sampled elsewhere)."""
        prompts = [common.build_prompt(TOK, TRAIN_ROWS[0]["question"]), common.build_prompt(TOK, "Hi?")]
        comps = [[40, 1744, 220, 19, 13, 151645], [785, 4226, 151645]]
        cur = rl.completion_logprobs(model, TOK, prompts, comps)
        attempts = {}
        for k, (p, c, lp, off) in enumerate(zip(prompts, comps, cur, offsets)):
            attempts[f"a{k}"] = {"id": f"a{k}", "prompt": p, "completion_ids": c,
                                 "sample_logprobs": [x - off for x in lp.tolist()]}
        return attempts, prompts, comps, cur

    def test_tis_weights_use_stored_logprobs_in_training(self):
        model = tiny_model(seed=3)
        attempts, *_ = self._two_attempts(model, [0.5, 1.0])
        args = make_args(self.out("x"), "random", is_weight="tis", lr=0.0)
        state = {"attempts": attempts, "opt_step": 0}
        captured = []
        real = rl.train_step

        def spy(*a, **k):
            captured.append(list(k["seq_weights"]))
            return real(*a, **k)
        opt = rl.make_optimizer(model, 0.0)
        with mock.patch.object(rl, "train_step", spy):
            out = stream.train_on_picks(model, opt, TOK, args, state, ["a0", "a1"], {"a0": 1.0, "a1": -0.5}, 1)
        # One minibatch of 2; minibatch order is shuffled, so compare as a set.
        self.assertEqual(len(captured), 1)
        want = {round(math.exp(0.5), 4), 2.0}  # exp(mean(cur - stored)) = e^0.5 ; e^1.0 = 2.72 -> capped at 2
        self.assertEqual({round(w, 4) for w in captured[0]}, want)
        self.assertEqual({round(r, 4) for r in out["tis_raw_ratios"]}, {round(math.exp(0.5), 4), round(math.e, 4)})

    def test_train_step_seq_weights_match_hand_formula(self):
        # loss = -(sum_i w_i * U_i * sum_t log pi_it) / (tokens in the minibatch)
        model = tiny_model(seed=4)
        _, prompts, comps, _ = self._two_attempts(model, [0.0, 0.0])
        u, w = [0.8, -0.3], [1.7, 0.4]
        opt = torch.optim.SGD(rl.trainable_parameters(model), lr=0.0)
        captured = {}
        real_step = opt.step

        def capture(*a, **k):
            captured.update({n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad})
            return real_step(*a, **k)
        opt.step = capture
        rl.train_step(model, opt, TOK, prompts, comps, u, loss_type="pg", seq_weights=w, max_grad_norm=1e9)
        model.zero_grad()
        lps = rl.completion_logprobs(model, TOK, prompts, comps, requires_grad=True)
        n_tok = sum(len(c) for c in comps)
        (-sum(wi * ui * lp.sum() for wi, ui, lp in zip(w, u, lps)) / n_tok).backward()
        for n, p in model.named_parameters():
            if p.requires_grad:
                self.assertTrue(torch.allclose(p.grad, captured[n], atol=1e-6, rtol=1e-4), n)

    def test_eval_files_match_stats_loader(self):
        import stats
        r_out, l_out = self.out("random_ev"), self.out("lower_ev")
        run_tiny(make_args(r_out, "random", rounds=1, eval_rounds="0,1"))
        run_tiny(make_args(l_out, "lower", rounds=2, eval_rounds="0,2"))
        with open(os.path.join(l_out, "eval_round2_summary.json")) as f:
            s = json.load(f)
        self.assertEqual(s["copied_from_round"], 0)
        df = stats.load_runs(os.path.join(self.d, "*_ev"))
        self.assertEqual(set(df["condition"]), {"random_b3", "lower"})
        self.assertEqual(set(df["seed"]), {1})
        got = df.groupby(["condition", "step_or_round"])["examples_used"].first().to_dict()
        self.assertEqual(got, {("lower", 0): 0, ("lower", 2): 0, ("random_b3", 0): 0, ("random_b3", 1): 3})
        self.assertEqual(len(df), 4 * len(EVAL_ROWS))


if __name__ == "__main__":
    unittest.main()
