"""
Tests for the parts of src/common.py that do not need a GPU:
the prompt text, the confidence interval, and the save/resume helpers.
"""

import os
import sys
import tempfile
import unittest

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from common import append_jsonl, build_messages, read_jsonl, wilson_interval  # noqa: E402


class TestPrompt(unittest.TestCase):
    def test_message_format(self):
        msgs = build_messages("What is 2+2?")
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0]["role"], "user")
        self.assertEqual(
            msgs[0]["content"],
            "What is 2+2?\nPlease reason step by step, and put your final answer within \\boxed{}.",
        )


class TestWilson(unittest.TestCase):
    def test_known_value(self):
        # 30 out of 100: standard Wilson 95% interval is about (0.219, 0.396).
        low, high = wilson_interval(30, 100)
        self.assertAlmostEqual(low, 0.2189, places=3)
        self.assertAlmostEqual(high, 0.3958, places=3)

    def test_edges_stay_in_range(self):
        low, high = wilson_interval(0, 300)
        self.assertAlmostEqual(low, 0.0, places=9)
        self.assertGreater(high, 0.0)
        low, high = wilson_interval(300, 300)
        self.assertLess(low, 1.0)
        self.assertAlmostEqual(high, 1.0, places=9)


class TestJsonl(unittest.TestCase):
    def test_resume_after_damaged_line(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r.jsonl")
            append_jsonl(path, [{"index": 1}])
            with open(path, "a") as f:
                f.write('{"index": 2, "half-writ')  # simulate a crash mid-line
            append_jsonl(path, [{"index": 3}])
            self.assertEqual([r["index"] for r in read_jsonl(path)], [1, 3])

    def test_missing_file(self):
        self.assertEqual(read_jsonl("/no/such/file.jsonl"), [])


if __name__ == "__main__":
    unittest.main()
