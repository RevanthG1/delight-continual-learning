# Tests the statistics code: bootstrap comparisons, ship verdict, and run loading.
import json
import os
import sys
import tempfile
import unittest

import numpy as np

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from stats import (
    clear_difference,
    describe_difference,
    difficulty_slice,
    load_runs,
    mean_ci_over_seeds,
    paired_arrays,
    paired_bootstrap_diff,
    question_bootstrap_diff,
    ship_verdict,
    solution_steps,
)


# Makes fake right/wrong results for two conditions with a known true difference.
def simulate(n_seeds, n_questions, true_diff, rng):
    p_a = rng.uniform(0.2, 0.7, size=n_questions)
    p_b = p_a + true_diff
    a = (rng.random((n_seeds, n_questions)) < p_a).astype(float)
    b = (rng.random((n_seeds, n_questions)) < p_b).astype(float)
    return a, b


# Checks the two-level bootstrap that resamples seeds and questions.
class TestPairedBootstrap(unittest.TestCase):
    def test_all_wrong_vs_all_right(self):
        a = np.zeros((3, 300))
        b = np.ones((3, 300))
        r = paired_bootstrap_diff(a, b, n_boot=200)
        self.assertEqual(r["diff"], 1.0)
        self.assertEqual((r["ci_low"], r["ci_high"]), (1.0, 1.0))
        self.assertEqual(r["per_seed"], [1.0, 1.0, 1.0])

    # A planted 10 point gain should be recovered with a CI above zero.
    def test_known_difference_recovered(self):
        rng = np.random.default_rng(1)
        a = (rng.random((3, 300)) < 0.4).astype(float)
        b = a.copy()
        wrong = np.where(a[0] == 0)[0][:30]
        a[:, wrong] = 0
        b[:, wrong] = 1
        r = paired_bootstrap_diff(a, b, n_boot=2000)
        self.assertAlmostEqual(r["diff"], 0.10)
        self.assertTrue(r["ci_low"] > 0.0)
        self.assertTrue(r["ci_low"] < 0.10 < r["ci_high"])

    def test_direction_is_b_minus_a(self):
        a = np.ones((3, 50))
        b = np.zeros((3, 50))
        self.assertEqual(paired_bootstrap_diff(a, b, n_boot=100)["diff"], -1.0)

    def test_per_seed_differences(self):
        a = np.zeros((3, 10))
        b = np.zeros((3, 10))
        b[0, :1] = 1
        b[1, :2] = 1
        r = paired_bootstrap_diff(a, b, n_boot=100)
        np.testing.assert_allclose(r["per_seed"], [0.1, 0.2, 0.0])

    # A single base model row should be compared against every seed.
    def test_base_model_single_row_is_broadcast(self):
        a = np.zeros(20)
        b = np.zeros((3, 20))
        b[:, :5] = 1
        self.assertAlmostEqual(paired_bootstrap_diff(a, b, n_boot=100)["diff"], 0.25)

    def test_repeatable(self):
        rng = np.random.default_rng(0)
        a, b = simulate(3, 100, 0.05, rng)
        self.assertEqual(paired_bootstrap_diff(a, b, n_boot=500, seed=7),
                         paired_bootstrap_diff(a, b, n_boot=500, seed=7))

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            paired_bootstrap_diff(np.zeros((3, 10)), np.zeros((3, 11)))

    # Checks that the 95% CI contains the true difference often enough.
    def test_coverage(self):
        rng = np.random.default_rng(123)
        truth, hits, n_sims = 0.05, 0, 150
        for k in range(n_sims):
            a, b = simulate(3, 300, truth, rng)
            r = paired_bootstrap_diff(a, b, n_boot=400, seed=k)
            hits += r["ci_low"] <= truth <= r["ci_high"]
        coverage = hits / n_sims
        print(f"\n  bootstrap coverage in {n_sims} simulations: {coverage:.0%}")
        self.assertGreaterEqual(coverage, 0.85)


# Makes data where two seeds improve and the third gets slightly worse.
def seeds_disagree_example():
    a = np.zeros((3, 300))
    b = np.zeros((3, 300))
    b[0, :60] = 1
    b[1, :60] = 1
    a[2, :3] = 1
    return a, b


# Checks the question-level bootstrap.
class TestQuestionBootstrap(unittest.TestCase):

    def test_all_wrong_vs_all_right(self):
        r = question_bootstrap_diff(np.zeros((3, 300)), np.ones((3, 300)), n_boot=200)
        self.assertEqual((r["diff"], r["ci_low"], r["ci_high"]), (1.0, 1.0, 1.0))
        self.assertTrue(r["all_seeds_same_sign"])

    def test_known_difference_recovered(self):
        rng = np.random.default_rng(1)
        a = (rng.random((3, 300)) < 0.4).astype(float)
        b = a.copy()
        wrong = np.where(a[0] == 0)[0][:30]
        a[:, wrong] = 0
        b[:, wrong] = 1
        r = question_bootstrap_diff(a, b, n_boot=2000)
        self.assertAlmostEqual(r["diff"], 0.10)
        self.assertTrue(0 < r["ci_low"] < 0.10 < r["ci_high"])

    # A 97.5% interval should be wider than a 95% one.
    def test_wider_ci_at_975(self):
        rng = np.random.default_rng(0)
        a, b = simulate(3, 300, 0.05, rng)
        r95 = question_bootstrap_diff(a, b, n_boot=3000, ci=0.95)
        r975 = question_bootstrap_diff(a, b, n_boot=3000, ci=0.975)
        self.assertLess(r975["ci_low"], r95["ci_low"])
        self.assertGreater(r975["ci_high"], r95["ci_high"])
        self.assertEqual(r975["ci_level"], 0.975)

    # With no seed effects, this CI should be tighter than the two-level one.
    def test_narrower_than_two_level(self):
        rng = np.random.default_rng(5)
        a, b = simulate(3, 300, 0.05, rng)
        q = question_bootstrap_diff(a, b, n_boot=2000)
        t = paired_bootstrap_diff(a, b, n_boot=2000)
        self.assertLess(q["ci_high"] - q["ci_low"], t["ci_high"] - t["ci_low"])

    # The flag should be False when the seeds do not all move in the same direction.
    def test_same_sign_flag(self):
        a, b = seeds_disagree_example()
        r = question_bootstrap_diff(a, b, n_boot=500)
        np.testing.assert_allclose(r["per_seed"], [0.2, 0.2, -0.01])
        self.assertFalse(r["all_seeds_same_sign"])
        b2 = np.zeros((3, 10))
        b2[:2, 0] = 1
        self.assertFalse(question_bootstrap_diff(np.zeros((3, 10)), b2, n_boot=100)["all_seeds_same_sign"])

    # Checks CI coverage when there are no seed effects.
    def test_coverage_without_seed_effects(self):
        rng = np.random.default_rng(321)
        truth, hits, n_sims = 0.05, 0, 200
        for k in range(n_sims):
            a, b = simulate(3, 300, truth, rng)
            r = question_bootstrap_diff(a, b, n_boot=500, seed=k)
            hits += r["ci_low"] <= truth <= r["ci_high"]
        coverage = hits / n_sims
        print(f"\n  question-bootstrap coverage in {n_sims} simulations: {coverage:.0%}")
        self.assertGreaterEqual(coverage, 0.88)


# Checks the better, worse, or no clear difference decision.
class TestClearDifference(unittest.TestCase):
    def test_better(self):
        a = np.zeros((3, 300))
        b = np.zeros((3, 300))
        b[:, :60] = 1
        r = clear_difference(a, b, n_boot=500)
        self.assertEqual(r["direction"], "better")
        self.assertIn("secondary", r)
        self.assertIn("is better than", describe_difference(r, "A", "B"))

    def test_worse(self):
        a = np.zeros((3, 300))
        a[:, :60] = 1
        self.assertEqual(clear_difference(a, np.zeros((3, 300)), n_boot=500)["direction"], "worse")

    # The CI can exclude zero while seeds disagree, which should not count as clear.
    def test_ci_excludes_zero_but_seeds_disagree(self):
        a, b = seeds_disagree_example()
        r = clear_difference(a, b, n_boot=500)
        self.assertGreater(r["primary"]["ci_low"], 0)
        self.assertEqual(r["direction"], "none")
        self.assertIn("disagree", r["reason"])

    def test_no_difference(self):
        a = np.zeros((3, 50))
        self.assertEqual(clear_difference(a, a.copy(), n_boot=100)["direction"], "none")


# Checks the mean and t-based CI across seeds.
class TestMeanCI(unittest.TestCase):
    def test_three_seeds(self):
        mean, low, high = mean_ci_over_seeds([0.50, 0.52, 0.54])
        self.assertAlmostEqual(mean, 0.52)
        self.assertAlmostEqual(high - mean, 4.3027 * 0.02 / np.sqrt(3), places=4)
        self.assertAlmostEqual(mean - low, high - mean)

    def test_single_value(self):
        self.assertEqual(mean_ci_over_seeds([0.4]), (0.4, 0.4, 0.4))


# Checks that solutions are sorted into easy, medium, and hard by step count.
class TestDifficultySlice(unittest.TestCase):
    # Checks step counts and the easy/medium/hard cutoffs; blank lines are not steps.
    def test_examples(self):
        easy = "She has 3 apples.\nShe buys 2 more: 3+2=<<3+2=5>>5\n#### 5"
        medium = "a\nb\nc\nd\n#### 1"
        medium5 = "a\n\nb\nc\nd\ne\n#### 1"
        hard = "\n".join(["step"] * 6) + "\n#### 9"
        self.assertEqual(solution_steps(easy), 2)
        self.assertEqual(difficulty_slice(easy), "easy")
        self.assertEqual(difficulty_slice("a\nb\nc\n#### 2"), "easy")
        self.assertEqual(difficulty_slice(medium), "medium")
        self.assertEqual(solution_steps(medium5), 5)
        self.assertEqual(difficulty_slice(medium5), "medium")
        self.assertEqual(difficulty_slice(hard), "hard")

    def test_real_gsm8k_style(self):
        text = ("Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 duck eggs a day.\n"
                "She makes 9 * 2 = $<<9*2=18>>18 every day at the farmer's market.\n#### 18")
        self.assertEqual(difficulty_slice(text), "easy")


# Checks the rule for when a condition is good enough to ship.
class TestShipVerdict(unittest.TestCase):
    def setUp(self):
        self.slices = ["easy"] * 30 + ["medium"] * 30 + ["hard"] * 30
        self.a = np.zeros((3, 90))

    def test_ships_when_better_everywhere(self):
        b = np.zeros((3, 90))
        b[:, ::3] = 1
        v = ship_verdict(self.a, b, self.slices, n_boot=500)
        self.assertTrue(v["ships"])
        self.assertIn("SHIPS", v["verdict"])
        self.assertEqual(set(v["by_slice"]), {"easy", "medium", "hard"})

    def test_no_ship_when_not_better_overall(self):
        v = ship_verdict(self.a, self.a.copy(), self.slices, n_boot=500)
        self.assertFalse(v["ships"])
        self.assertFalse(v["better_overall"])
        self.assertIn("not clearly better", v["verdict"])

    def test_no_ship_when_worse_on_a_slice(self):
        a = np.zeros((3, 90))
        a[:, 60:] = 1
        b = np.zeros((3, 90))
        b[:, :60] = 1
        v = ship_verdict(a, b, self.slices, n_boot=500)
        self.assertTrue(v["better_overall"])
        self.assertEqual(v["worse_slices"], ["hard"])
        self.assertFalse(v["ships"])
        self.assertIn("clearly worse", v["verdict"])

    def test_no_ship_when_seeds_disagree(self):
        a, b = seeds_disagree_example()
        slices = ["easy"] * 100 + ["medium"] * 100 + ["hard"] * 100
        v = ship_verdict(a, b, slices, n_boot=500, ci=0.975)
        self.assertFalse(v["ships"])
        self.assertEqual(v["ci_level"], 0.975)
        self.assertIn("disagree", v["verdict"])


# Checks that run folders are read into one table.
class TestLoader(unittest.TestCase):
    def _write_run(self, root, name, config, files):
        folder = os.path.join(root, name)
        os.makedirs(folder)
        with open(os.path.join(folder, "config.json"), "w") as f:
            json.dump(config, f)
        for filename, rows in files.items():
            with open(os.path.join(folder, filename), "w") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")

    # Reads both folder styles and checks the columns, examples used, and pairing.
    def test_phase1_and_phase3_folders(self):
        def rows(correct):
            return [{"index": i, "strict_correct": c, "format_ok": True, "lenient_correct": c,
                     "gold_answer_text": "x\n#### 1", "output": "long text"}
                    for i, c in enumerate(correct)]

        with tempfile.TemporaryDirectory() as root:
            self._write_run(root, "grpo_s1", {"loss": "grpo", "seed": 1},
                            {"eval_step0.jsonl": rows([0, 0]), "eval_step50.jsonl": rows([1, 0])})
            self._write_run(root, "delight_s1", {"rule": "delight", "seed": 1},
                            {"eval_round2.jsonl": rows([1, 1]),
                             "metrics.jsonl": [{"round": 2, "train_examples_used": 52}]})
            df = load_runs(os.path.join(root, "*"))
            self.assertNotIn("output", df.columns)
            self.assertEqual(sorted(df["condition"].unique()), ["delight", "grpo"])
            grpo50 = df[(df.condition == "grpo") & (df.step_or_round == 50)]
            self.assertEqual(list(grpo50.strict_correct), [1.0, 0.0])
            self.assertEqual(df[df.condition == "delight"].examples_used.iloc[0], 52)
            self.assertTrue((df["slice"] == "easy").all())
            a, b, seeds, idx = paired_arrays(df, "grpo", "grpo", 50)
            self.assertEqual(seeds, [1])
            self.assertEqual(idx, [0, 1])

    def test_duplicate_condition_seed_is_an_error(self):
        with tempfile.TemporaryDirectory() as root:
            for name in ("run_a", "run_b"):
                self._write_run(root, name, {"condition": "grpo", "seed": 1},
                                {"eval_step0.jsonl": [{"index": 0, "strict_correct": 1}]})
            with self.assertRaises(ValueError):
                load_runs(os.path.join(root, "*"))


if __name__ == "__main__":
    unittest.main()


# Checks the option that makes the two-level bootstrap the primary test.
class TwoLevelPrimaryTest(unittest.TestCase):

    def test_swaps_primary_and_secondary(self):
        rng = np.random.default_rng(0)
        a = (rng.random((3, 300)) < 0.5).astype(float)
        b = (rng.random((3, 300)) < 0.6).astype(float)
        normal = clear_difference(a, b, n_boot=300)
        swapped = clear_difference(a, b, n_boot=300, two_level_primary=True)
        self.assertIn("two-level", swapped["primary"]["method"])
        self.assertIn("question", swapped["secondary"]["method"])
        self.assertEqual(normal["primary"]["ci_low"], swapped["secondary"]["ci_low"])
        self.assertEqual(normal["secondary"]["ci_high"], swapped["primary"]["ci_high"])

    def test_ship_verdict_passes_flag(self):
        rng = np.random.default_rng(1)
        a = (rng.random((3, 300)) < 0.5).astype(float)
        slices = ["easy"] * 100 + ["medium"] * 100 + ["hard"] * 100
        v = ship_verdict(a, a.copy(), slices, n_boot=200, two_level_primary=True)
        self.assertIn("two-level", v["overall"]["primary"]["method"])
        self.assertIn("two-level", v["by_slice"]["easy"]["primary"]["method"])
