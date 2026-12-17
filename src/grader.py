"""
grader.py -- decides whether the model's answer to a GSM8K math problem is right.

WHY THIS FILE MATTERS
---------------------
In reinforcement learning (RL) the model gets a "reward" when it is right.
If the grader is sloppy, the model learns to exploit the sloppiness instead of
learning math (this is called "reward hacking"). So this grader is STRICT:

  * The model was told to put its final answer inside  \\boxed{...}.
  * We only accept the answer if that box contains exactly ONE number
    (after removing harmless decoration like "$", "%", commas or a unit word).
  * Anything ambiguous ("18 or 20", "x = 5", two numbers, no box at all)
    counts as wrong.

We ALSO compute a "lenient" score (just take the last number anywhere in the
text). We never use it as a reward. It is only a diagnostic: if lenient is
right but strict is wrong, the math was fine and only the formatting failed.

This file uses only the Python standard library, so it runs anywhere.

STRICTNESS CHOICES (deliberate, so they are written down here)
--------------------------------------------------------------
1. Only the LAST \\boxed{...} counts. Models sometimes box intermediate steps;
   the last box is the final answer.
2. The box must use curly braces: "\\boxed{18}". "\\boxed 18" is rejected.
   If the last box is never closed (output got cut off), it is rejected.
3. Inside the box we remove: $ and \\$, % and \\%, thousands commas
   ("1,000"), LaTeX spacing ("\\,", "\\ "), "^\\circ" (degrees), \\text{...}-style
   wrappers (we keep the words inside), and a final period.
4. Trailing unit WORDS are allowed and ignored: "18 dollars", "18 \\text{ cm}".
   They must contain only letters (no digits), so "5 hours 30 minutes" fails.
   Hedge words like "or", "and", "to", "about" after the number also fail
   ("18 or twenty"), because they mean the model gave more than one answer.
5. Words or symbols BEFORE the number are rejected: "x = 5", "x=5",
   "about 5", "total: 5" all FAIL. We chose this because the prompt asks for
   the final answer in the box, and accepting "x = 5" would mean also
   deciding about "x = 5 or 6", "5 = x", etc. Simpler and safer to reject.
6. A comma that is not a thousands separator (e.g. "18, 20" or "1,00")
   means "more than one number" -> rejected.
7. Fractions: "\\frac{1}{2}", "\\dfrac{1}{2}", "1/2" and "-\\frac{3}{4}" are
   accepted when the top and bottom are plain numbers. Mixed numbers like
   "1 1/2" are rejected (that is two numbers).
8. Two answers are equal if they differ by less than 0.000001 (1e-6),
   so 18.0 equals 18 and 0.50 equals 1/2.
"""

import math
import re
from typing import Optional

# How close two numbers must be to count as "equal".
TOLERANCE = 1e-6

# A plain number: optional digits, optional decimal part. Examples: 18, 18.5, .5
_PLAIN_NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"

# Words that, if they follow the number, mean the model gave more than one
# answer or hedged ("18 or twenty"), so the answer is rejected.
_HEDGE_WORDS = {"or", "and", "to", "plus", "minus", "times", "approximately",
                "about", "roughly", "between"}


# ---------------------------------------------------------------------------
# 1. Reading the official (gold) answer
# ---------------------------------------------------------------------------
def parse_gold(answer_text: str) -> float:
    """Return the official answer of a GSM8K problem as a float.

    GSM8K stores each solution as worked steps followed by a line like
    "#### 1,000". Everything after the LAST "####" is the official answer.
    We remove commas (thousands separators) and convert to a number.

    We raise an error (instead of returning None) if this fails, because a
    broken gold answer is a bug in our data handling, and we want to notice it
    loudly rather than silently mark every model answer as wrong.
    """
    if "####" not in answer_text:
        raise ValueError("Gold answer has no '####' marker: %r" % answer_text[-80:])
    tail = answer_text.split("####")[-1]
    value = normalize_number(tail)
    if value is None:
        raise ValueError("Could not read a number from gold answer: %r" % tail)
    return value


# ---------------------------------------------------------------------------
# 2. Finding the model's boxed answer
# ---------------------------------------------------------------------------
def extract_boxed(text: str) -> Optional[str]:
    """Return what is inside the LAST \\boxed{...} in the text, or None.

    WHY we count braces instead of using a simple pattern: answers can contain
    braces themselves, like \\boxed{\\frac{1}{2}}. A naive pattern would stop
    at the first "}" and return "\\frac{1" (wrong). So we walk forward one
    character at a time, counting "{" as +1 and "}" as -1, and stop when the
    count returns to zero -- that is the box's real closing brace.

    Returns None when there is no box, when the box has no "{", or when the
    last box is never closed (for example the output was cut off).
    """
    if not text:
        return None
    start = text.rfind("\\boxed")
    if start == -1:
        return None

    # Move past the word "\boxed" and any spaces after it.
    i = start + len("\\boxed")
    while i < len(text) and text[i].isspace():
        i += 1
    # Strict: the box must open with "{".
    if i >= len(text) or text[i] != "{":
        return None

    depth = 0
    content_start = i + 1
    for j in range(i, len(text)):
        ch = text[j]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[content_start:j]
    # We ran off the end of the text without closing the box.
    return None


# ---------------------------------------------------------------------------
# 3. Cleaning up a piece of text into a single number
# ---------------------------------------------------------------------------
def _unwrap_text_commands(s: str) -> str:
    """Replace \\text{abc} (and similar commands) with " abc ".

    Models often write units like \\text{ dollars} or wrap numbers like
    \\text{18}. We keep the words inside so later steps can decide whether
    they are a harmless unit word. Handles nested braces by brace counting.
    """
    pattern = re.compile(r"\\(?:text|textbf|textrm|mathrm|mathbf|mbox|textit)\s*\{")
    while True:
        m = pattern.search(s)
        if not m:
            return s
        depth = 0
        end = None
        for j in range(m.end() - 1, len(s)):
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
                if depth == 0:
                    end = j
                    break
        if end is None:
            # Unclosed wrapper: give up on unwrapping; the strict check later
            # will reject the leftover backslash.
            return s
        inner = s[m.end():end]
        s = s[:m.start()] + " " + inner + " " + s[end + 1:]


def _to_float(number_text: str) -> Optional[float]:
    """Turn "18", "18.5", "3/4" into a float. Returns None on division by zero."""
    if "/" in number_text:
        top, bottom = number_text.split("/")
        top_value, bottom_value = float(top), float(bottom)
        if bottom_value == 0:
            return None
        return top_value / bottom_value
    return float(number_text)


def normalize_number(s: Optional[str]) -> Optional[float]:
    """Clean up an answer string and return it as ONE number, or None.

    WHY: "18", "$18", "18.00", "18 dollars" and "\\text{18}" all mean the same
    answer, so we strip that decoration before comparing. But if after cleanup
    the text is not exactly one number (for example "18 or 20", "x = 5",
    "5 hours 30 minutes"), we return None, because we cannot be sure which
    number the model meant. See the STRICTNESS CHOICES at the top of the file.
    """
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None

    # Unicode minus sign (looks like "-" but is a different character).
    s = s.replace("\u2212", "-")

    # \text{...}, \mathrm{...} etc. -> keep the words inside.
    s = _unwrap_text_commands(s)

    # \dfrac and \tfrac are just display variants of \frac.
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")

    # Degrees: 90^\circ or 90^{\circ}  ->  90
    s = re.sub(r"\^\s*\{?\s*\\circ\s*\}?", "", s)

    # Dollar signs and percent signs (with or without a backslash).
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\%", "").replace("%", "")

    # LaTeX thin space used as a thousands separator: 1\,000 -> 1000
    s = re.sub(r"(?<=\d)\\,(?=\d{3}(?!\d))", "", s)
    # Any other LaTeX spacing commands become a normal space.
    s = re.sub(r"\\[,;:! ]", " ", s)
    s = s.replace("~", " ")

    # Thousands commas: only a comma followed by EXACTLY three digits.
    # "1,000,000" -> "1000000", but "18, 20" and "1,00" keep their comma
    # and will be rejected below.
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)

    s = s.strip()
    # A sentence-ending period after the answer: "18." -> "18"
    s = s.rstrip(".").strip()

    # Simple LaTeX fraction: \frac{a}{b}, with an optional minus in front.
    frac = re.fullmatch(
        r"(-?)\s*\\frac\s*\{\s*(-?)\s*(" + _PLAIN_NUMBER + r")\s*\}\s*"
        r"\{\s*(" + _PLAIN_NUMBER + r")\s*\}"
        r"(\s+[A-Za-z][A-Za-z\s]*)?",
        s,
    )
    if frac:
        outer_minus, inner_minus, top, bottom, _units = frac.groups()
        value = _to_float(top + "/" + bottom)
        if value is None:
            return None
        if (outer_minus == "-") != (inner_minus == "-"):
            value = -value
        return value

    # Everything else must be: [sign] number [/ number] [unit words].
    # Unit words may contain only letters, spaces and periods ("ft.", "a.m.").
    plain = re.fullmatch(
        r"([+-]?)\s*(" + _PLAIN_NUMBER + r"(?:\s*/\s*" + _PLAIN_NUMBER + r")?)"
        r"(\s*[A-Za-z][A-Za-z\s.]*)?",
        s,
    )
    if not plain:
        return None
    sign, number_text, units = plain.groups()
    # Words like "or"/"and"/"to" after the number signal a second answer
    # ("18 or twenty", "5 to six") rather than a unit, so we reject them.
    if units and _HEDGE_WORDS & set(units.lower().replace(".", " ").split()):
        return None
    value = _to_float(number_text.replace(" ", ""))
    if value is None:
        return None
    if sign == "-":
        value = -value
    return value


# ---------------------------------------------------------------------------
# 4. The lenient (diagnostic-only) extractor
# ---------------------------------------------------------------------------
# Numbers with thousands commas (1,000.5) are tried first, then plain numbers.
# "(?<!\d)" stops "3-4" from being read as "-4".
_ANY_NUMBER = re.compile(
    r"(?<!\d)-?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
)


def last_number_in_text(text: str) -> Optional[float]:
    """Return the last number that appears anywhere in the text, or None.

    This is deliberately simple and forgiving. It is used ONLY to diagnose
    "was the math right even though the format was wrong?" -- never as a reward.
    """
    if not text:
        return None
    matches = _ANY_NUMBER.findall(text.replace("\u2212", "-"))
    if not matches:
        return None
    return float(matches[-1].replace(",", ""))


# ---------------------------------------------------------------------------
# 5. Putting it together
# ---------------------------------------------------------------------------
def numbers_equal(a: Optional[float], b: Optional[float]) -> bool:
    """True if both numbers exist and differ by less than TOLERANCE."""
    if a is None or b is None:
        return False
    return math.isclose(a, b, rel_tol=0.0, abs_tol=TOLERANCE)


def grade(model_output: str, gold_answer_text: str) -> dict:
    """Grade one model output against one GSM8K gold solution.

    Returns a dictionary with:
      format_ok        -- True if there is a \\boxed{} that holds exactly one number.
      strict_correct   -- True if format_ok AND that number equals the gold answer.
                          THIS is the number we report and (later) reward.
      lenient_correct  -- True if the LAST number anywhere in the output equals
                          the gold answer. Diagnostic only.
      pred             -- the strict prediction (a float), or None.
      gold             -- the gold answer (a float).
      boxed_text       -- the raw text found inside the last box (or None),
                          handy when checking results by hand.
      lenient_pred     -- the number the lenient check used (or None).
    """
    gold = parse_gold(gold_answer_text)

    boxed_text = extract_boxed(model_output)
    pred = normalize_number(boxed_text)
    format_ok = pred is not None
    strict_correct = format_ok and numbers_equal(pred, gold)

    lenient_pred = last_number_in_text(model_output)
    lenient_correct = numbers_equal(lenient_pred, gold)

    return {
        "format_ok": format_ok,
        "strict_correct": strict_correct,
        "lenient_correct": lenient_correct,
        "pred": pred,
        "gold": gold,
        "boxed_text": boxed_text,
        "lenient_pred": lenient_pred,
    }
