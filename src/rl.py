# Core RL code: model loading, sampling, log-probs, losses, eval, checkpoints.
import json
import math
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import common
import grader

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

DEFAULT_SAMPLE_BATCH_SIZE = 128
DEFAULT_TRAIN_MICRO_BATCH = 8
DEFAULT_LOGPROB_BATCH_SIZE = 16
DEFAULT_GRAD_CKPT = True
EVAL_BATCH_SIZE = 32


# Picks the best available device: CUDA, then Apple MPS, then CPU.
def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Picks the default dtype for a device (bfloat16/float16 on CUDA, float32 otherwise).
def default_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.float32
    return torch.float32


# Seeds Python, numpy and torch random generators.
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Captures the random generator states so a run can be resumed exactly.
def get_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.backends.mps.is_available():
        state["torch_mps"] = torch.mps.get_rng_state()
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


# Restores random generator states saved by get_rng_state.
def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if "torch_mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["torch_mps"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


# Loads the tokenizer with left padding and a pad token.
def load_tokenizer(model_name: str = MODEL_NAME):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


# Adds LoRA adapters to the base model and keeps the trainable weights in float32.
def wrap_lora(base_model, lora_rank: int = 16, lora_alpha: int = 32, seed: int = 0):
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )
    torch.manual_seed(seed)
    model = get_peft_model(base_model, config, autocast_adapter_dtype=True)
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert "lora_" in name, f"unexpected trainable parameter {name}"
            if p.dtype != torch.float32:
                p.data = p.data.float()
    return model


# Loads the base model and tokenizer, adds LoRA, and returns them in eval mode.
def load_policy(model_name: str = MODEL_NAME, lora_rank: int = 16, lora_alpha: int = 32, seed: int = 0,
                device=None, dtype=None):
    from transformers import AutoModelForCausalLM

    device = torch.device(device) if device is not None else get_device()
    dtype = dtype if dtype is not None else default_dtype(device)
    tok = load_tokenizer(model_name)
    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    assert getattr(base.config, "attention_dropout", 0.0) == 0.0, "expected attention_dropout = 0"
    model = wrap_lora(base, lora_rank=lora_rank, lora_alpha=lora_alpha, seed=seed)
    model.to(device)
    model.eval()
    return model, tok


# Returns the parameters that are being trained (the LoRA weights).
def trainable_parameters(model) -> list:
    return [p for p in model.parameters() if p.requires_grad]


# Builds the AdamW optimizer over the trainable parameters.
def make_optimizer(model, lr: float):
    return torch.optim.AdamW(trainable_parameters(model), lr=lr, betas=(0.9, 0.99), weight_decay=0.0, eps=1e-8)


# Scales the learning rate up linearly over the first few steps.
def warmup_lr(step: int, base_lr: float, warmup_steps: int = 5) -> float:
    if step >= warmup_steps:
        return base_lr
    return base_lr * (step + 1) / (warmup_steps + 1)


# Returns the device the model's weights live on.
def _model_device(model) -> torch.device:
    return next(model.parameters()).device


# Cuts a generated row at its first stop token and reports whether it was truncated.
def _cut_at_stop(row: list, stop_ids: set) -> tuple:
    for k, t in enumerate(row):
        if t in stop_ids:
            return row[: k + 1], False
    return row, True


# Samples completions for the prompts at the given temperature, with optional log-probs.
def sample(model, tok, prompts: list, temperature: float = 1.0, max_new_tokens: int = 400,
           batch_size: int = DEFAULT_SAMPLE_BATCH_SIZE, return_logprobs: bool = True,
           logprob_batch_size: int = DEFAULT_LOGPROB_BATCH_SIZE) -> list:
    assert tok.padding_side == "left", "tokenizer.padding_side must be 'left'"
    device = _model_device(model)
    stop_ids = common._stop_token_ids(model, tok)
    was_training = model.training
    model.eval()
    results = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start:start + batch_size]
        inputs = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                do_sample=True,
                temperature=temperature,
                top_k=0,
                top_p=1.0,
                min_p=None,
                repetition_penalty=1.0,
                max_new_tokens=max_new_tokens,
                pad_token_id=tok.pad_token_id,
            )
        # Keeps only the newly generated tokens, dropping the prompt.
        new_tokens = out[:, inputs["input_ids"].shape[1]:].tolist()
        for row in new_tokens:
            kept, truncated = _cut_at_stop(row, stop_ids)
            results.append({
                "text": tok.decode(kept, skip_special_tokens=True),
                "completion_ids": kept,
                "num_tokens": len(kept),
                "truncated": truncated,
                "logprobs": None,
            })
    # Recomputes log-probs of the sampled tokens with a separate forward pass.
    if return_logprobs:
        lps = completion_logprobs(model, tok, prompts, [r["completion_ids"] for r in results],
                                  batch_size=logprob_batch_size, requires_grad=False)
        for r, lp in zip(results, lps):
            r["logprobs"] = lp.tolist()
    model.train(was_training)
    return results


# Sanity check: compares log-probs from generate() with recomputed ones.
def verify_sampling_logprobs(model, tok, prompts: list, max_new_tokens: int = 200) -> dict:
    assert tok.padding_side == "left"
    device = _model_device(model)
    stop_ids = common._stop_token_ids(model, tok)
    model.eval()
    inputs = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    with torch.no_grad():
        out = model.generate(**inputs, do_sample=True, temperature=1.0, top_k=0, top_p=1.0, min_p=None,
                             repetition_penalty=1.0, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                             output_scores=True, output_logits=True, return_dict_in_generate=True)
    new = out.sequences[:, inputs["input_ids"].shape[1]:]
    max_proc_diff = 0.0
    gen_lps, comps = [], []
    for i in range(new.shape[0]):
        kept, _ = _cut_at_stop(new[i].tolist(), stop_ids)
        comps.append(kept)
        lp_i = []
        for t, token in enumerate(kept):
            raw = out.logits[t][i].float()
            proc = out.scores[t][i].float()
            max_proc_diff = max(max_proc_diff, float((torch.log_softmax(raw, -1) - torch.log_softmax(proc, -1))
                                                     .abs().max().item()))
            lp_i.append(float(torch.log_softmax(raw, -1)[token].item()))
        gen_lps.append(lp_i)
    fresh = completion_logprobs(model, tok, prompts, comps, requires_grad=False)
    diffs = [abs(a - b) for g, f in zip(gen_lps, fresh) for a, b in zip(g, f.tolist())]
    return {
        "n_sequences": len(prompts),
        "n_tokens": len(diffs),
        "max_abs_diff": max(diffs),
        "mean_abs_diff": sum(diffs) / len(diffs),
        "max_processed_vs_raw_logsoftmax_diff": max_proc_diff,
    }


# Pads prompts on the left and completions on the right, and builds inputs and masks.
def _build_batch(tok, prompt_texts: list, completion_ids: list, device):
    assert tok.padding_side == "left", "tokenizer.padding_side must be 'left'"
    enc = tok(prompt_texts, return_tensors="pt", padding=True, add_special_tokens=False)
    batch = len(prompt_texts)
    longest = max(len(c) for c in completion_ids)
    comp = torch.full((batch, longest), tok.pad_token_id, dtype=torch.long)
    comp_mask = torch.zeros((batch, longest), dtype=torch.long)
    for i, c in enumerate(completion_ids):
        comp[i, :len(c)] = torch.tensor(c, dtype=torch.long)
        comp_mask[i, :len(c)] = 1
    input_ids = torch.cat([enc["input_ids"], comp], dim=1)
    attention_mask = torch.cat([enc["attention_mask"].long(), comp_mask], dim=1)
    position_ids = (attention_mask.cumsum(-1) - 1).masked_fill(attention_mask == 0, 0)
    return (input_ids.to(device), attention_mask.to(device), position_ids.to(device),
            comp.to(device), comp_mask.to(device))


# Returns the underlying language model without the LoRA wrapper.
def _causal_lm(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


# Computes the log-prob of each target token from hidden states for one chunk.
def _token_logprob_chunk(lm_head, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits = lm_head(hidden).float()
    return logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)


LOGIT_CHUNK = 1024


# Runs prompt + completion through the model and returns per-token completion log-probs.
def _forward_logprobs(model, tok, prompt_texts: list, completion_ids: list):
    device = _model_device(model)
    input_ids, attention_mask, position_ids, comp, comp_mask = _build_batch(tok, prompt_texts, completion_ids, device)
    batch, longest = comp.shape
    lm = _causal_lm(model)
    hidden = lm.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                      use_cache=False).last_hidden_state
    hidden = hidden[:, -(longest + 1):-1, :]
    real = comp_mask.bool()
    h_real, t_real = hidden[real], comp[real]

    # Computes log-probs in chunks, with checkpointing in training to save memory.
    pieces = []
    for s in range(0, h_real.shape[0], LOGIT_CHUNK):
        hc, tc = h_real[s:s + LOGIT_CHUNK], t_real[s:s + LOGIT_CHUNK]
        if torch.is_grad_enabled() and hc.requires_grad:
            pieces.append(torch.utils.checkpoint.checkpoint(_token_logprob_chunk, lm.lm_head, hc, tc,
                                                            use_reentrant=False))
        else:
            pieces.append(_token_logprob_chunk(lm.lm_head, hc, tc))
    lp_real = torch.cat(pieces)
    logp = torch.zeros((batch, longest), dtype=lp_real.dtype, device=device)
    logp = logp.masked_scatter(real, lp_real)
    return logp, comp_mask


# Turns gradient (activation) checkpointing on or off to trade compute for memory.
def set_gradient_checkpointing(model, enabled: bool) -> None:
    lm = _causal_lm(model)
    if hasattr(lm, "activation_checkpointing_enable"):
        if enabled:
            lm.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        else:
            lm.activation_checkpointing_disable()
    else:
        if enabled:
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            lm.gradient_checkpointing_disable()


# Cuts each row of a padded log-prob tensor back to its real length.
def unpad(logp_2d: torch.Tensor, lengths: list) -> list:
    return [logp_2d[i, :n] for i, n in enumerate(lengths)]


# Returns per-token log-probs of each completion, in length-sorted batches.
def completion_logprobs(model, tok, prompt_texts: list, completion_ids: list,
                        batch_size: int = DEFAULT_LOGPROB_BATCH_SIZE, requires_grad: bool = False) -> list:
    was_training = model.training
    model.eval()
    results = [None] * len(prompt_texts)
    order = sorted(range(len(prompt_texts)), key=lambda i: len(completion_ids[i]))
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        idx_nonempty = [i for i in idx if len(completion_ids[i]) > 0]
        for i in idx:
            if len(completion_ids[i]) == 0:
                results[i] = torch.zeros(0)
        if not idx_nonempty:
            continue
        with torch.set_grad_enabled(requires_grad):
            logp, _ = _forward_logprobs(model, tok, [prompt_texts[i] for i in idx_nonempty],
                                        [completion_ids[i] for i in idx_nonempty])
        for row, i in enumerate(idx_nonempty):
            lp = logp[row, :len(completion_ids[i])]
            results[i] = lp if requires_grad else lp.detach().cpu()
    model.train(was_training)
    return results


# Computes GRPO advantages: reward minus group mean, divided by group std.
def grpo_advantages(rewards, group_size: int):
    r = torch.as_tensor(rewards, dtype=torch.float64)
    assert r.numel() % group_size == 0, "number of rewards must be a multiple of group_size"
    groups = r.view(-1, group_size)
    mean = groups.mean(dim=1, keepdim=True)
    std = groups.std(dim=1, keepdim=True) if group_size > 1 else torch.zeros_like(mean)
    adv = (groups - mean) / (std + 1e-4)
    all_same = groups.max(dim=1).values == groups.min(dim=1).values
    adv[all_same] = 0.0
    return adv.view(-1).float(), float(all_same.float().mean().item())


# Policy-gradient loss: -advantage * log-prob, optionally weighted, averaged over tokens.
def pg_loss(token_logprobs_list: list, advantages, token_weights=None, num_tokens=None) -> torch.Tensor:
    if num_tokens is None:
        num_tokens = sum(int(lp.numel()) for lp in token_logprobs_list)
    total = None
    for i, lp in enumerate(token_logprobs_list):
        a = float(advantages[i])
        term = a * lp
        if token_weights is not None:
            w = token_weights[i]
            w = w.detach().to(lp.device, lp.dtype) if torch.is_tensor(w) else float(w)
            term = w * term
        term = term.sum()
        total = term if total is None else total + term
    if total is None:
        return torch.zeros(())
    return -total / num_tokens


# Gives each token the weight sigmoid(advantage * surprisal / eta).
def delight_token_weights(token_logprobs_detached: list, advantages, eta: float = 1.0) -> list:
    out = []
    for i, lp in enumerate(token_logprobs_detached):
        surprisal = -lp.detach()
        out.append(torch.sigmoid(float(advantages[i]) * surprisal / eta))
    return out


# Gives each sequence one weight sigmoid(advantage * mean surprisal / eta).
def delight_seq_weights(token_logprobs_detached: list, advantages, eta: float = 1.0) -> torch.Tensor:
    ws = []
    for i, lp in enumerate(token_logprobs_detached):
        mean_surprisal = float((-lp.detach()).mean().item()) if lp.numel() > 0 else 0.0
        ws.append(1.0 / (1.0 + math.exp(-float(advantages[i]) * mean_surprisal / eta)))
    return torch.tensor(ws, dtype=torch.float32)


LOSS_TYPES = ("pg", "grpo", "delight_tok", "delight_seq")


# Runs one training update on the attempts that have a nonzero advantage.
def train_step(model, optimizer, tok, prompt_texts: list, completion_ids: list, advantages,
               loss_type: str = "pg", eta: float = 1.0, micro_batch_size: int = DEFAULT_TRAIN_MICRO_BATCH,
               max_grad_norm: float = 1.0, num_tokens=None, seq_weights=None) -> dict:
    assert loss_type in LOSS_TYPES, f"unknown loss_type {loss_type}"
    advantages = [float(a) for a in advantages]
    lengths = [len(c) for c in completion_ids]
    if num_tokens is None:
        num_tokens = sum(lengths)
    stats = {"loss": 0.0, "grad_norm": None, "skipped": False, "n_trained_seqs": 0, "n_trained_tokens": 0,
             "mean_surprisal": None, "mean_gate": None, "dead_gate_share": None, "num_tokens": num_tokens}

    # Keeps only attempts with nonzero advantage and at least one token.
    active = [i for i in range(len(advantages)) if advantages[i] != 0.0 and lengths[i] > 0]
    if not active:
        stats["skipped"] = True
        return stats
    active.sort(key=lambda i: lengths[i])

    model.train()
    optimizer.zero_grad(set_to_none=True)
    surprisal_sum, gate_sum, dead_count, token_count = 0.0, 0.0, 0, 0
    for start in range(0, len(active), micro_batch_size):
        idx = active[start:start + micro_batch_size]
        logp, _ = _forward_logprobs(model, tok, [prompt_texts[i] for i in idx], [completion_ids[i] for i in idx])
        lps = unpad(logp, [lengths[i] for i in idx])
        adv = [advantages[i] for i in idx]
        detached = [lp.detach() for lp in lps]

        # Builds the per-token weights (gates) for the chosen loss type.
        if loss_type == "delight_tok":
            gates = delight_token_weights(detached, adv, eta)
        elif loss_type == "delight_seq":
            seq_w = delight_seq_weights(detached, adv, eta)
            gates = [seq_w[k].to(detached[k].device) * torch.ones_like(detached[k]) for k in range(len(idx))]
        else:
            gates = None
        weights = gates
        if seq_weights is not None:
            extra = [float(seq_weights[i]) for i in idx]
            weights = [extra[k] * (gates[k] if gates is not None else torch.ones_like(detached[k]))
                       for k in range(len(idx))]

        # Computes the loss for this micro-batch and accumulates its gradients.
        loss = pg_loss(lps, adv, weights, num_tokens=num_tokens)
        loss.backward()

        stats["loss"] += float(loss.item())
        for k in range(len(idx)):
            surprisal_sum += float((-detached[k]).sum().item())
            token_count += int(detached[k].numel())
            if gates is not None:
                gate_sum += float(gates[k].sum().item())
                dead_count += int(((gates[k] >= 0.45) & (gates[k] <= 0.55)).sum().item())
        del logp, lps, loss

    # Clips the gradient norm and steps the optimizer, skipping the step if it is not finite.
    params = trainable_parameters(model)
    grad_norm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
    grad_norm = float(grad_norm.item())
    stats["grad_norm"] = grad_norm
    if math.isfinite(grad_norm):
        optimizer.step()
    else:
        stats["skipped"] = True
        stats["nonfinite_grad"] = True
    optimizer.zero_grad(set_to_none=True)

    stats["n_trained_seqs"] = len(active)
    stats["n_trained_tokens"] = token_count
    stats["mean_surprisal"] = surprisal_sum / token_count
    if loss_type.startswith("delight"):
        stats["mean_gate"] = gate_sum / token_count
        stats["dead_gate_share"] = dead_count / token_count
    return stats


# Raises an error if the LoRA adapter is disabled, since eval would test the base model.
def _assert_adapter_active(model) -> None:
    for module in model.modules():
        if getattr(module, "disable_adapters", False) is True and hasattr(module, "lora_A"):
            raise RuntimeError("LoRA adapter is disabled; evaluation would measure the base model")


# Generates answers for the test rows, grades them, and returns rows plus a summary.
def evaluate(model, tok, test_rows: list, batch_size: int = EVAL_BATCH_SIZE, max_new_tokens: int = 512,
             progress: bool = False):
    _assert_adapter_active(model)
    was_training = model.training
    model.eval()
    rows = []
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, len(test_rows), batch_size):
            batch = test_rows[start:start + batch_size]
            prompts = [common.build_prompt(tok, r["question"]) for r in batch]
            gens = common.generate_batch(model, tok, prompts, max_new_tokens=max_new_tokens)
            for r, gen in zip(batch, gens):
                rows.append({
                    "index": r["index"],
                    "question": r["question"],
                    "gold_answer_text": r["answer"],
                    "output": gen["output"],
                    "truncated": gen["truncated"],
                    "num_tokens": gen["num_tokens"],
                    "max_new_tokens": max_new_tokens,
                    **grader.grade(gen["output"], r["answer"]),
                })
            if progress:
                print(f"  eval {len(rows)}/{len(test_rows)}  ({time.time() - t0:.0f}s)", flush=True)
    model.train(was_training)
    return rows, summarize_eval(rows, batch_size=batch_size, max_new_tokens=max_new_tokens,
                                seconds=time.time() - t0)


# Summarizes graded rows: accuracy, confidence interval, format rate, truncation, length.
def summarize_eval(rows: list, batch_size=None, max_new_tokens=None, seconds=None) -> dict:
    n = len(rows)
    n_strict = sum(bool(r["strict_correct"]) for r in rows)
    low, high = common.wilson_interval(n_strict, n)
    return {
        "n": n,
        "n_strict": n_strict,
        "strict_accuracy": n_strict / n,
        "strict_ci95": [low, high],
        "format_compliance": sum(bool(r["format_ok"]) for r in rows) / n,
        "lenient_accuracy": sum(bool(r["lenient_correct"]) for r in rows) / n,
        "truncation_rate": sum(bool(r["truncated"]) for r in rows) / n,
        "mean_num_tokens": sum(r["num_tokens"] for r in rows) / n,
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens,
        "seconds": seconds,
    }


PROJECT_DIR = os.path.dirname(_SRC_DIR)


# Loads a split of the GSM8K dataset.
def load_gsm8k(split: str):
    from datasets import load_dataset

    return load_dataset("openai/gsm8k", "main", split=split)


# Loads the fixed GSM8K test questions listed in the exam or dev id file.
def load_eval_rows(which: str) -> list:
    assert which in ("exam", "dev")
    with open(os.path.join(PROJECT_DIR, "data", f"{which}_ids.json")) as f:
        ids = json.load(f)
    test = load_gsm8k("test")
    return [{"index": i, "question": test[i]["question"], "answer": test[i]["answer"]} for i in ids]


# Returns a copy of the trainable LoRA weights.
def lora_state_dict(model) -> dict:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


# Loads saved LoRA weights into the model, failing if any are missing.
def load_lora_state_dict(model, state: dict) -> None:
    params = dict(model.named_parameters())
    missing = [n for n, p in params.items() if p.requires_grad and n not in state]
    assert not missing, f"checkpoint is missing LoRA weights: {missing[:3]}"
    with torch.no_grad():
        for n, v in state.items():
            params[n].copy_(v.to(params[n].device, params[n].dtype))


# Saves LoRA weights, optimizer, step and random states, writing a temp file first.
def save_checkpoint(path: str, model, optimizer, step: int, extra=None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "step": step,
        "lora": lora_state_dict(model),
        "optimizer": optimizer.state_dict(),
        "rng": get_rng_state(),
        "extra": extra or {},
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


# Loads a checkpoint into the model and optimizer and returns the saved payload.
def load_checkpoint(path: str, model, optimizer) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    load_lora_state_dict(model, payload["lora"])
    optimizer.load_state_dict(payload["optimizer"])
    set_rng_state(payload["rng"])
    return payload


# Collects library versions, device and git state for reproducibility.
def environment_info(model=None) -> dict:
    from importlib.metadata import version

    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": sys.platform,
        "device": str(get_device()),
    }
    for lib in ["transformers", "peft", "datasets", "accelerate", "numpy"]:
        try:
            info[lib] = version(lib)
        except Exception:
            info[lib] = None
    try:
        info["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_DIR, capture_output=True,
                                            text=True, timeout=10).stdout.strip() or None
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_DIR, capture_output=True,
                               text=True, timeout=10).stdout.strip()
        info["git_dirty"] = bool(dirty)
    except Exception:
        info["git_commit"] = None
    if model is not None:
        info["model_dtype"] = str(next(p for p in model.parameters() if not p.requires_grad).dtype)
        info["lora_dtype"] = str(trainable_parameters(model)[0].dtype)
        info["n_trainable_params"] = sum(p.numel() for p in trainable_parameters(model))
    return info
