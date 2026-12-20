# Shared helpers: prompts, greedy generation, confidence intervals, jsonl files.
import json
import math
import os

PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


# Wraps a question in a chat message with the step-by-step and boxed-answer request.
def build_messages(question: str) -> list:
    return [{"role": "user", "content": question.strip() + PROMPT_SUFFIX}]


# Turns a question into the model's chat-formatted prompt text.
def build_prompt(tokenizer, question: str) -> str:
    return tokenizer.apply_chat_template(
        build_messages(question),
        tokenize=False,
        add_generation_prompt=True,
    )


# Collects the token ids that mean the model has finished (end of sequence).
def _stop_token_ids(model, tokenizer) -> set:
    ids = set()
    eos = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(eos, int):
        ids.add(eos)
    elif eos is not None:
        ids.update(eos)
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return ids


# Greedily generates answers for a list of prompts and cuts each at its stop token.
def generate_batch(model, tokenizer, prompts: list, max_new_tokens: int = 512) -> list:
    import torch

    assert tokenizer.padding_side == "left", "tokenizer.padding_side must be 'left'"

    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            repetition_penalty=1.0,
            pad_token_id=tokenizer.pad_token_id,
        )

    prompt_length = inputs["input_ids"].shape[1]
    new_tokens = output_ids[:, prompt_length:].tolist()

    stop_ids = _stop_token_ids(model, tokenizer)
    results = []
    for row in new_tokens:
        # Finds the first stop token; if there is none, the output was truncated.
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


# Computes the 95% Wilson confidence interval for a success rate.
def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple:
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half_width = (z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))) / denominator
    return (max(0.0, centre - half_width), min(1.0, centre + half_width))


# Reads a jsonl file into a list of dicts, skipping blank or damaged lines.
def read_jsonl(path: str) -> list:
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


# Appends rows to a jsonl file and forces them to disk.
def append_jsonl(path: str, rows: list) -> None:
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
