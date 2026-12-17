"""
common.py -- small helpers shared by every notebook in this project.

WHY THIS FILE EXISTS
--------------------
Later phases (RL training, final evaluation) must ask the model questions in
EXACTLY the same way as Phase 0 does. If the prompt changed even slightly
between "before training" and "after training", we could not tell whether a
score change came from training or from the new prompt. Keeping the prompt
and the generation code in one file, imported everywhere, prevents that.

Heavy libraries (torch) are imported inside the functions that need them, so
this file can still be imported (and tested) on a laptop without a GPU.
"""

import json
import math
import os

# The exact instruction added after every question. This is the standard
# "chain of thought" math prompt used by the Qwen team, which the model
# already knows how to follow.
PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------
def build_messages(question: str) -> list:
    """Return the chat messages for one math question.

    We send ONE user message: the question plus PROMPT_SUFFIX. We do not add
    our own system message, so Qwen's chat template inserts its default one
    ("You are Qwen, created by Alibaba Cloud. You are a helpful assistant.").
    """
    return [{"role": "user", "content": question.strip() + PROMPT_SUFFIX}]


def build_prompt(tokenizer, question: str) -> str:
    """Turn a question into the exact text string the model will see.

    apply_chat_template wraps the message in the special markers Qwen was
    trained with (<|im_start|>user ... <|im_end|>). add_generation_prompt=True
    adds "<|im_start|>assistant" at the end, which tells the model
    "now it's your turn to answer".
    """
    return tokenizer.apply_chat_template(
        build_messages(question),
        tokenize=False,
        add_generation_prompt=True,
    )


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
def _stop_token_ids(model, tokenizer) -> set:
    """Collect the token ids that mean "the model has finished its answer"."""
    ids = set()
    eos = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(eos, int):
        ids.add(eos)
    elif eos is not None:
        ids.update(eos)
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return ids


def generate_batch(model, tokenizer, prompts: list, max_new_tokens: int = 512) -> list:
    """Generate answers for a batch of prompts with GREEDY decoding.

    Greedy means: at every step pick the single most likely next token. There
    is no randomness, so running it twice gives the same answers -- good for
    a fair, repeatable exam.

    We also switch OFF the repetition penalty (set it to 1.0). Qwen's default
    settings use 1.05, which slightly changes the model's choices; we want
    plain greedy decoding so that every phase is measured the same way.

    Returns one dict per prompt:
      output      -- the generated text (special tokens removed)
      num_tokens  -- how many tokens the model generated (including its stop token)
      truncated   -- True if it never produced a stop token, i.e. it ran out
                     of room at max_new_tokens (its answer may be cut off)
    """
    import torch  # imported here so this file loads without torch installed

    # The tokenizer must pad on the LEFT for batched generation: the model
    # writes new tokens on the right, so all real text must end at the same spot.
    assert tokenizer.padding_side == "left", "tokenizer.padding_side must be 'left'"

    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,  # the chat template already added them
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,          # greedy
            temperature=None,         # these three only matter for sampling;
            top_p=None,               # setting them to None silences warnings
            top_k=None,               # about Qwen's sampling defaults
            repetition_penalty=1.0,   # plain greedy, no penalty
            pad_token_id=tokenizer.pad_token_id,
        )

    # Keep only the NEW tokens (everything after the prompt).
    prompt_length = inputs["input_ids"].shape[1]
    new_tokens = output_ids[:, prompt_length:].tolist()

    stop_ids = _stop_token_ids(model, tokenizer)
    results = []
    for row in new_tokens:
        # Find the first stop token. Everything after it is just padding.
        stop_position = next((k for k, tok in enumerate(row) if tok in stop_ids), None)
        if stop_position is None:
            kept = row
            truncated = True
        else:
            kept = row[: stop_position + 1]
            truncated = False
        results.append({
            "output": tokenizer.decode(kept, skip_special_tokens=True),
            "num_tokens": len(kept),
            "truncated": truncated,
        })
    return results


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple:
    """95% Wilson confidence interval for a success rate.

    WHY: with only 300 exam questions, an accuracy like 30% is not exact --
    a different set of 300 questions could give 27% or 34%. The interval
    shows that range of plausible "true" accuracies. Wilson's formula is
    used because it behaves well even when the rate is near 0% or 100%.

    Returns (low, high) as fractions between 0 and 1.
    """
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half_width = (z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))) / denominator
    return (max(0.0, centre - half_width), min(1.0, centre + half_width))


# ---------------------------------------------------------------------------
# Saving / loading results
# ---------------------------------------------------------------------------
def read_jsonl(path: str) -> list:
    """Read a .jsonl file (one JSON record per line) into a list of dicts.

    If Colab disconnected in the middle of writing, the last line may be
    half-written. We skip any line that is not valid JSON instead of crashing;
    that question will simply be generated again.
    """
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print("Skipping a damaged line in", path)
    return rows


def append_jsonl(path: str, rows: list) -> None:
    """Append records to a .jsonl file and push them to disk right away.

    Writing after every batch (instead of once at the end) means a Colab
    disconnect loses at most one batch of work.
    """
    # If a previous run died mid-line, start on a fresh line so the new
    # records are not glued onto the damaged one.
    needs_newline = False
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            needs_newline = f.read(1) != b"\n"
    with open(path, "a", encoding="utf-8") as f:
        if needs_newline:
            f.write("\n")
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
