"""
Tests for src/grader.py.

WHY: the grader decides what counts as "correct", both for our reported
scores and (later) for the RL reward. A single grader bug could make every
number in the project wrong, so we check many tricky cases here.

How to run (from the project folder):
    python3 -m unittest -v
"""

import os
import sys
import unittest

# Make "import grader" work no matter where the tests are started from:
# add the project's src/ folder to Python's search path.
_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from grader import (  # noqa: E402  (import after the path tweak on purpose)
    extract_boxed,
    grade,
    last_number_in_text,
    normalize_number,
    parse_gold,
)


def gold(n):
    """Build a fake GSM8K gold solution ending in '#### n'."""
    return "Some worked steps here.\n#### %s" % n


class TestParseGold(unittest.TestCase):
    def test_plain_integer(self):
        self.assertEqual(parse_gold(gold("18")), 18.0)

    def test_commas(self):
        self.assertEqual(parse_gold(gold("1,000")), 1000.0)

    def test_big_number_with_commas(self):
        self.assertEqual(parse_gold(gold("1,234,567")), 1234567.0)

    def test_negative(self):
        self.assertEqual(parse_gold(gold("-3")), -3.0)

    def test_decimal(self):
        self.assertEqual(parse_gold(gold("2.5")), 2.5)

    def test_extra_spaces(self):
        self.assertEqual(parse_gold("steps\n####   72  "), 72.0)

    def test_real_gsm8k_style(self):
        text = ("Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
                "Natalia sold 48+24 = <<48+24=72>>72 clips altogether.\n#### 72")
        self.assertEqual(parse_gold(text), 72.0)

    def test_missing_marker_raises(self):
        with self.assertRaises(ValueError):
            parse_gold("no answer marker here 5")


class TestExtractBoxed(unittest.TestCase):
    def test_simple(self):
        self.assertEqual(extract_boxed("so the answer is \\boxed{18}."), "18")

    def test_last_box_wins(self):
        self.assertEqual(extract_boxed("\\boxed{5} then \\boxed{7}"), "7")

    def test_nested_frac(self):
        self.assertEqual(extract_boxed("\\boxed{\\frac{1}{2}}"), "\\frac{1}{2}")

    def test_nested_text(self):
        self.assertEqual(extract_boxed("\\boxed{\\text{18}}"), "\\text{18}")

    def test_no_box(self):
        self.assertIsNone(extract_boxed("The answer is 18."))

    def test_unclosed_box(self):
        # Output was cut off before the box closed -> no answer.
        self.assertIsNone(extract_boxed("answer \\boxed{18"))

    def test_box_without_braces_rejected(self):
        self.assertIsNone(extract_boxed("answer \\boxed 18"))

    def test_space_before_brace_ok(self):
        self.assertEqual(extract_boxed("\\boxed {42}"), "42")

    def test_empty_text(self):
        self.assertIsNone(extract_boxed(""))


class TestNormalizeNumber(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(normalize_number("18"), 18.0)

    def test_commas(self):
        self.assertEqual(normalize_number("1,000"), 1000.0)

    def test_dollar(self):
        self.assertEqual(normalize_number("$18"), 18.0)

    def test_escaped_dollar_and_cents(self):
        self.assertEqual(normalize_number("\\$1,250.00"), 1250.0)

    def test_percent(self):
        self.assertEqual(normalize_number("50%"), 50.0)

    def test_escaped_percent(self):
        self.assertEqual(normalize_number("50\\%"), 50.0)

    def test_decimal_equal_to_integer(self):
        self.assertEqual(normalize_number("18.0"), 18.0)

    def test_negative(self):
        self.assertEqual(normalize_number("-7"), -7.0)

    def test_unicode_minus(self):
        self.assertEqual(normalize_number("−7"), -7.0)

    def test_latex_fraction(self):
        self.assertEqual(normalize_number("\\frac{1}{2}"), 0.5)

    def test_dfrac_negative(self):
        self.assertEqual(normalize_number("-\\dfrac{3}{4}"), -0.75)

    def test_slash_fraction(self):
        self.assertEqual(normalize_number("3/4"), 0.75)

    def test_divide_by_zero(self):
        self.assertIsNone(normalize_number("3/0"))

    def test_text_wrapped_number(self):
        self.assertEqual(normalize_number("\\text{18}"), 18.0)

    def test_text_unit(self):
        self.assertEqual(normalize_number("18 \\text{ dollars}"), 18.0)

    def test_plain_unit_word(self):
        self.assertEqual(normalize_number("18 dollars"), 18.0)

    def test_trailing_period(self):
        self.assertEqual(normalize_number("18."), 18.0)

    def test_degrees(self):
        self.assertEqual(normalize_number("90^\\circ"), 90.0)

    def test_latex_thin_space_thousands(self):
        self.assertEqual(normalize_number("1\\,000"), 1000.0)

    def test_two_numbers_rejected(self):
        self.assertIsNone(normalize_number("18 or 20"))

    def test_hedge_word_rejected(self):
        self.assertIsNone(normalize_number("18 or twenty"))

    def test_comma_list_rejected(self):
        self.assertIsNone(normalize_number("18, 20"))

    def test_equation_rejected(self):
        # Deliberate strictness choice: "x = 5" is NOT accepted.
        self.assertIsNone(normalize_number("x = 5"))
        self.assertIsNone(normalize_number("x=5"))

    def test_mixed_number_rejected(self):
        self.assertIsNone(normalize_number("1 1/2"))

    def test_two_units_with_numbers_rejected(self):
        self.assertIsNone(normalize_number("5 hours 30 minutes"))

    def test_words_only_rejected(self):
        self.assertIsNone(normalize_number("eighteen"))

    def test_empty_and_none(self):
        self.assertIsNone(normalize_number(""))
        self.assertIsNone(normalize_number(None))


class TestLastNumber(unittest.TestCase):
    def test_last_number_with_commas(self):
        self.assertEqual(last_number_in_text("first 3, then $1,000.50 total"), 1000.5)

    def test_range_not_negative(self):
        # "3-4" should give 4, not -4.
        self.assertEqual(last_number_in_text("pages 3-4"), 4.0)

    def test_no_numbers(self):
        self.assertIsNone(last_number_in_text("no digits here"))


class TestGrade(unittest.TestCase):
    def test_correct(self):
        r = grade("Step 1... so \\boxed{72}.", gold("72"))
        self.assertTrue(r["format_ok"])
        self.assertTrue(r["strict_correct"])
        self.assertTrue(r["lenient_correct"])
        self.assertEqual(r["pred"], 72.0)
        self.assertEqual(r["gold"], 72.0)

    def test_decimal_vs_integer_gold(self):
        r = grade("\\boxed{18.00}", gold("18"))
        self.assertTrue(r["strict_correct"])

    def test_commas_in_both(self):
        r = grade("Total: \\boxed{\\$1,000}", gold("1,000"))
        self.assertTrue(r["strict_correct"])

    def test_wrong_answer(self):
        r = grade("so \\boxed{71}", gold("72"))
        self.assertTrue(r["format_ok"])
        self.assertFalse(r["strict_correct"])
        self.assertFalse(r["lenient_correct"])
        self.assertEqual(r["pred"], 71.0)

    def test_missing_box_but_lenient_correct(self):
        # Right math, wrong format: strict says no, lenient says yes.
        r = grade("Adding up, the answer is 72.", gold("72"))
        self.assertFalse(r["format_ok"])
        self.assertFalse(r["strict_correct"])
        self.assertTrue(r["lenient_correct"])
        self.assertIsNone(r["pred"])

    def test_multiple_boxes_last_wins(self):
        r = grade("\\boxed{24} is May. Total \\boxed{72}", gold("72"))
        self.assertTrue(r["strict_correct"])
        r2 = grade("\\boxed{72} hmm, actually \\boxed{24}", gold("72"))
        self.assertFalse(r2["strict_correct"])

    def test_box_with_two_numbers_fails_strict(self):
        r = grade("\\boxed{72 or 73}", gold("72"))
        self.assertFalse(r["format_ok"])
        self.assertFalse(r["strict_correct"])

    def test_text_unit_in_box(self):
        r = grade("\\boxed{18 \\text{ dollars}}", gold("18"))
        self.assertTrue(r["strict_correct"])

    def test_negative_answer(self):
        r = grade("\\boxed{-5}", gold("-5"))
        self.assertTrue(r["strict_correct"])

    def test_fraction_answer_equals_decimal_gold(self):
        r = grade("\\boxed{\\frac{1}{2}}", gold("0.5"))
        self.assertTrue(r["strict_correct"])

    def test_percent_answer(self):
        r = grade("\\boxed{25\\%}", gold("25"))
        self.assertTrue(r["strict_correct"])

    def test_truncated_output(self):
        r = grade("Let me compute... 48 + 24 = 72, so \\boxed{7", gold("72"))
        self.assertFalse(r["format_ok"])
        self.assertFalse(r["strict_correct"])

    def test_close_but_not_equal(self):
        r = grade("\\boxed{18.01}", gold("18"))
        self.assertFalse(r["strict_correct"])


if __name__ == "__main__":
    unittest.main()
