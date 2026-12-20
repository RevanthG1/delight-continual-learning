# Grades GSM8K answers by comparing the model's final number to the gold answer.
import math
import re
from typing import Optional

TOLERANCE = 1e-6

_PLAIN_NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"

_HEDGE_WORDS = {"or", "and", "to", "plus", "minus", "times", "approximately",
                "about", "roughly", "between"}


# Reads the numeric gold answer after the '####' marker.
def parse_gold(answer_text: str) -> float:
    if "####" not in answer_text:
        raise ValueError("Gold answer has no '####' marker: %r" % answer_text[-80:])
    tail = answer_text.split("####")[-1]
    value = normalize_number(tail)
    if value is None:
        raise ValueError("Could not read a number from gold answer: %r" % tail)
    return value


# Returns the contents of the last \boxed{...} in the text, or None.
def extract_boxed(text: str) -> Optional[str]:
    if not text:
        return None
    start = text.rfind("\\boxed")
    if start == -1:
        return None

    i = start + len("\\boxed")
    while i < len(text) and text[i].isspace():
        i += 1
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
    return None


# Strips LaTeX text wrappers like \text{...} but keeps what is inside them.
def _unwrap_text_commands(s: str) -> str:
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
            return s
        inner = s[m.end():end]
        s = s[:m.start()] + " " + inner + " " + s[end + 1:]


# Converts a number string (plain or a/b fraction) to a float.
def _to_float(number_text: str) -> Optional[float]:
    if "/" in number_text:
        top, bottom = number_text.split("/")
        top_value, bottom_value = float(top), float(bottom)
        if bottom_value == 0:
            return None
        return top_value / bottom_value
    return float(number_text)


# Cleans an answer string (units, commas, $, %, fractions) and parses it as a number.
def normalize_number(s: Optional[str]) -> Optional[float]:
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None

    s = s.replace("\u2212", "-")

    s = _unwrap_text_commands(s)

    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")

    s = re.sub(r"\^\s*\{?\s*\\circ\s*\}?", "", s)

    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\%", "").replace("%", "")

    s = re.sub(r"(?<=\d)\\,(?=\d{3}(?!\d))", "", s)
    s = re.sub(r"\\[,;:! ]", " ", s)
    s = s.replace("~", " ")

    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)

    s = s.strip()
    s = s.rstrip(".").strip()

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

    plain = re.fullmatch(
        r"([+-]?)\s*(" + _PLAIN_NUMBER + r"(?:\s*/\s*" + _PLAIN_NUMBER + r")?)"
        r"(\s*[A-Za-z][A-Za-z\s.]*)?",
        s,
    )
    if not plain:
        return None
    sign, number_text, units = plain.groups()
    if units and _HEDGE_WORDS & set(units.lower().replace(".", " ").split()):
        return None
    value = _to_float(number_text.replace(" ", ""))
    if value is None:
        return None
    if sign == "-":
        value = -value
    return value


_ANY_NUMBER = re.compile(
    r"(?<!\d)-?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
)


# Returns the last number that appears anywhere in the text, or None.
def last_number_in_text(text: str) -> Optional[float]:
    if not text:
        return None
    matches = _ANY_NUMBER.findall(text.replace("\u2212", "-"))
    if not matches:
        return None
    return float(matches[-1].replace(",", ""))


# Checks whether two numbers match within a small tolerance.
def numbers_equal(a: Optional[float], b: Optional[float]) -> bool:
    if a is None or b is None:
        return False
    return math.isclose(a, b, rel_tol=0.0, abs_tol=TOLERANCE)


# Grades one answer: strict uses the boxed answer, lenient uses the last number.
def grade(model_output: str, gold_answer_text: str) -> dict:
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
