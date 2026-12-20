# Tests the shared helpers: prompt building, Wilson interval, and jsonl reading/writing.
import os
import sys
import tempfile
import unittest

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from common import append_jsonl, build_messages, read_jsonl, wilson_interval


# Checks that the prompt asks for step by step reasoning and a boxed answer.
class TestPrompt(unittest.TestCase):
    def test_message_format(self):
        msgs = build_messages("What is 2+2?")
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0]["role"], "user")
        self.assertEqual(
            msgs[0]["content"],
            "What is 2+2?\nPlease reason step by step, and put your final answer within \\boxed{}.",
        )


# Checks the Wilson confidence interval against a known value and at the edges.
class TestWilson(unittest.TestCase):
    def test_known_value(self):
        low, high = wilson_interval(30, 100)
        self.assertAlmostEqual(low, 0.2189, places=3)
        self.assertAlmostEqual(high, 0.3958, places=3)

    # Checks that 0 of 300 and 300 of 300 give bounds that stay inside 0 to 1.
    def test_edges_stay_in_range(self):
        low, high = wilson_interval(0, 300)
        self.assertAlmostEqual(low, 0.0, places=9)
        self.assertGreater(high, 0.0)
        low, high = wilson_interval(300, 300)
        self.assertLess(low, 1.0)
        self.assertAlmostEqual(high, 1.0, places=9)


# Checks that jsonl files can be appended to and read back safely.
class TestJsonl(unittest.TestCase):
    # A half-written line from a crash should be skipped, not break later appends.
    def test_resume_after_damaged_line(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r.jsonl")
            append_jsonl(path, [{"index": 1}])
            with open(path, "a") as f:
                f.write('{"index": 2, "half-writ')
            append_jsonl(path, [{"index": 3}])
            self.assertEqual([r["index"] for r in read_jsonl(path)], [1, 3])

    def test_missing_file(self):
        self.assertEqual(read_jsonl("/no/such/file.jsonl"), [])


if __name__ == "__main__":
    unittest.main()
