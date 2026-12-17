"""
rl.py -- the reusable reinforcement-learning (RL) toolkit for Phases 1-4.

WHAT IS IN HERE (in the order a training step uses it)
-----------------------------------------------------
  get_device / set_seed           pick the GPU and make runs repeatable
  load_policy / wrap_lora         load Qwen and attach a small trainable "LoRA" adapter
  sample                          let the model attempt questions (random sampling, T = 1.0)
  completion_logprobs             score given answers token by token under the current model
  grpo_advantages                 turn 0/1 rewards into "better or worse than its group" numbers
  pg_loss                         the policy-gradient loss
  delight_token_weights /
  delight_seq_weights             the delight gate (Phase 2)
  train_step                      one optimizer update (memory-safe, micro-batched)
  evaluate                        the greedy exam, exactly as Phase 0
  save_checkpoint / load_checkpoint   so a run killed by laptop sleep can resume

A FEW WORDS USED BELOW
----------------------
  token        a word-piece; the model writes its answer one token at a time.
  log pi       "log-probability": the log of the probability the model gave to the
               token it actually wrote. Always <= 0. Close to 0 = the model was sure.
  surprisal    -log pi. Big = the token was a surprise (rare) for the model.
  advantage A  how much better this answer was than expected. Positive = good.
  LoRA         instead of changing all 500 million weights, we train two small extra
               matrices per layer (about 9 million numbers). The original weights stay
               frozen. LoRA's "B" matrix starts at zero, so a fresh adapter changes nothing.

Heavy libraries are imported at the top here (unlike common.py) because nothing in
this file is useful without torch.
"""

import json
import math
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch

# Make "import common" / "import grader" work whether this file is imported as
# "rl" (with src/ on the path) or as "src.rl".
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import common  # noqa: E402
import grader  # noqa: E402

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

# The seven kinds of weight matrices inside each Qwen layer. LoRA is attached to all of them
# (pre-registration: "LoRA on all linear layers").
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# Batch sizes chosen by benchmarking on the Apple M5 Pro (24 GB). See LOG.md for the timings.
DEFAULT_SAMPLE_BATCH_SIZE = 128     # attempts generated at once (64 -> 21 s, 128 -> 32 s per 128 on M5 Pro, fp32)
DEFAULT_TRAIN_MICRO_BATCH = 8       # answers per forward/backward chunk in train_step
DEFAULT_LOGPROB_BATCH_SIZE = 16     # answers per chunk when only scoring (no gradient)
DEFAULT_GRAD_CKPT = True            # gradient checkpointing during training (saves memory)
EVAL_BATCH_SIZE = 32                # fixed by the pre-registration (same as Phase 0)


# ---------------------------------------------------------------------------
# Device, precision and seeds
# ---------------------------------------------------------------------------
def get_device() -> torch.device:
    """Pick the fastest available hardware: an NVIDIA GPU, else the Apple GPU ("mps"), else the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def default_dtype(device: torch.device) -> torch.dtype:
    """The number format for the frozen base model on each kind of hardware.

    On the Mac (mps, M5 Pro) we measured bf16 vs fp32 on 2026-12-16:
      speed (64 attempts):  sampling 13.9 s vs 21.2 s, training step 18.0 s vs 23.2 s
      accuracy: stored log-probs vs generate()'s own, max |diff| 0.26 nats (bf16) vs 0.00004 (fp32)
    fp32 is chosen: bf16 is only ~1.3-1.5x faster, and its rounding noise in log-probs is as big
    as the effects Phases 2-4 look at (surprisal, stored vs recomputed log-probs).
    The LoRA adapter weights are ALWAYS kept in fp32 regardless (see wrap_lora).
    """
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.float32
    return torch.float32


def set_seed(seed: int) -> None:
    """Seed every random number generator we use (Python, numpy, torch on CPU and GPU).

    torch.manual_seed also seeds the Apple GPU and NVIDIA GPU generators, which is what
    the random sampling inside model.generate draws from.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rng_state() -> dict:
    """Snapshot of every random generator, saved in checkpoints so a resumed run continues the same random stream."""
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


def set_rng_state(state: dict) -> None:
    """Restore a snapshot made by get_rng_state."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if "torch_mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["torch_mps"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


# ---------------------------------------------------------------------------
# Loading the model
# ---------------------------------------------------------------------------
def load_tokenizer(model_name: str = MODEL_NAME):
    """Load the tokenizer, padding on the LEFT (needed for batched generation, as in Phase 0)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def wrap_lora(base_model, lora_rank: int = 16, lora_alpha: int = 32, seed: int = 0):
    """Attach a fresh LoRA adapter to every linear layer of the model.

    * The original weights are frozen (requires_grad=False).
    * The adapter's A matrices start random (drawn with `seed`, so the same seed gives the
      same adapter), its B matrices start at ZERO, so at the start the model's answers are
      exactly the base model's.
    * The adapter weights are stored in fp32 even if the base model is bf16, so the small
      updates of training are not lost to rounding.
    """
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )
    torch.manual_seed(seed)  # makes the random A matrices depend only on the seed
    model = get_peft_model(base_model, config, autocast_adapter_dtype=True)
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert "lora_" in name, f"unexpected trainable parameter {name}"
            if p.dtype != torch.float32:
                p.data = p.data.float()
    return model


def load_policy(model_name: str = MODEL_NAME, lora_rank: int = 16, lora_alpha: int = 32, seed: int = 0,
                device=None, dtype=None):
    """Load Qwen + a fresh LoRA adapter. Returns (model, tokenizer).

    device: defaults to get_device(). dtype: defaults to default_dtype(device).
    The model is built on the CPU first (so the LoRA initialisation is identical on every
    machine for a given seed) and then moved to the device.
    """
    from transformers import AutoModelForCausalLM

    device = torch.device(device) if device is not None else get_device()
    dtype = dtype if dtype is not None else default_dtype(device)
    tok = load_tokenizer(model_name)
    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    # No dropout anywhere, so train mode and eval mode give identical log-probs.
    assert getattr(base.config, "attention_dropout", 0.0) == 0.0, "expected attention_dropout = 0"
    model = wrap_lora(base, lora_rank=lora_rank, lora_alpha=lora_alpha, seed=seed)
    model.to(device)
    model.eval()
    return model, tok


def trainable_parameters(model) -> list:
    """The LoRA weights (the only weights that training changes)."""
    return [p for p in model.parameters() if p.requires_grad]


def make_optimizer(model, lr: float):
    """AdamW exactly as pre-registered: betas (0.9, 0.99), no weight decay."""
    return torch.optim.AdamW(trainable_parameters(model), lr=lr, betas=(0.9, 0.99), weight_decay=0.0, eps=1e-8)


def warmup_lr(step: int, base_lr: float, warmup_steps: int = 5) -> float:
    """Learning rate for update number `step` (counting from 0).

    Linear warm-up: updates 0..4 use 1/6, 2/6, ..., 5/6 of the full rate, and from
    update 5 onwards the rate is constant ("constant LR after 5 warmup steps").
    """
    if step >= warmup_steps:
        return base_lr
    return base_lr * (step + 1) / (warmup_steps + 1)


# ---------------------------------------------------------------------------
# Sampling (the model attempts questions)
# ---------------------------------------------------------------------------
def _model_device(model) -> torch.device:
    return next(model.parameters()).device


def _cut_at_stop(row: list, stop_ids: set) -> tuple:
    """Keep tokens up to and INCLUDING the first stop token. Returns (kept_ids, truncated)."""
    for k, t in enumerate(row):
        if t in stop_ids:
            return row[: k + 1], False
    return row, True


def sample(model, tok, prompts: list, temperature: float = 1.0, max_new_tokens: int = 400,
           batch_size: int = DEFAULT_SAMPLE_BATCH_SIZE, return_logprobs: bool = True,
           logprob_batch_size: int = DEFAULT_LOGPROB_BATCH_SIZE) -> list:
    """Generate ONE random completion per prompt. To get a group of 8 attempts, repeat the prompt 8 times.

    Sampling is plain: temperature 1.0, no top-k, no top-p, no repetition penalty, i.e. the
    model picks each next token with exactly the probability it assigns to it. (Qwen's own
    default settings use top-k 20 / top-p 0.8 / temperature 0.7, so we override them all.)

    Returns one dict per prompt:
      text            the answer text (special tokens removed), what the grader reads
      completion_ids  the generated token ids, up to and including the stop token if one was produced
      logprobs        list of log pi for each of those tokens under the model's own (temperature 1.0)
                      distribution, or None if return_logprobs=False. These are computed by a
                      separate no-gradient forward pass over prompt+answer (see completion_logprobs);
                      verify_sampling_logprobs (below) confirms they match what generate() used.
      num_tokens      len(completion_ids)
      truncated       True if no stop token was produced within max_new_tokens
    Padding after the stop token is never included anywhere.
    """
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
                top_k=0,                  # 0 = no top-k filtering
                top_p=1.0,                # 1.0 = no nucleus filtering
                min_p=None,
                repetition_penalty=1.0,   # no penalty
                max_new_tokens=max_new_tokens,
                pad_token_id=tok.pad_token_id,
            )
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
    if return_logprobs:
        lps = completion_logprobs(model, tok, prompts, [r["completion_ids"] for r in results],
                                  batch_size=logprob_batch_size, requires_grad=False)
        for r, lp in zip(results, lps):
            r["logprobs"] = lp.tolist()
    model.train(was_training)
    return results


def verify_sampling_logprobs(model, tok, prompts: list, max_new_tokens: int = 200) -> dict:
    """Check that the log-probs we store really are the probabilities generate() sampled from.

    Generates with the same settings as sample(), but asks generate() to also return
      * the raw logits (the model's scores before any filtering), and
      * the processed scores (after temperature / top-k / top-p / penalties).
    Two checks:
      1. processed == raw everywhere  -> nothing altered the distribution, so sampling was
         from the model's own temperature-1.0 distribution.
      2. log_softmax(raw logit)[chosen token] vs completion_logprobs() (a fresh forward pass)
         -> the stored log-probs match what generate() used (up to tiny rounding differences
         between generate's step-by-step computation and one full pass).
    Use only a few short prompts: generate() keeps a full-vocabulary copy for every step.
    """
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


# ---------------------------------------------------------------------------
# Scoring given answers (teacher forcing)
# ---------------------------------------------------------------------------
def _build_batch(tok, prompt_texts: list, completion_ids: list, device):
    """Lay out prompt + answer for a batch of sequences.

        [pad pad <prompt tokens>][<answer tokens> pad pad]
         left-padded prompt       right-padded answer

    Returns input_ids, attention_mask, position_ids, the answer ids [B, C] and a 0/1
    mask [B, C] marking real answer tokens. Position numbers are counted the same way
    model.generate counts them (pads get 0, real tokens 0, 1, 2, ...).
    """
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


def _causal_lm(model):
    """The underlying Qwen2ForCausalLM (with the LoRA layers inside it), whether or not it is PEFT-wrapped."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def _token_logprob_chunk(lm_head, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """log pi(target) for a chunk of positions: logit[target] - log(sum over vocab of exp(logit))."""
    logits = lm_head(hidden).float()
    return logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)


# Positions scored per chunk when turning hidden states into log-probs. One chunk's logits
# take chunk x 151,936 x 4 bytes (about 0.6 GB for 1024).
LOGIT_CHUNK = 1024


def _forward_logprobs(model, tok, prompt_texts: list, completion_ids: list):
    """One forward pass. Returns (logp [B, C], mask [B, C]); logp[i, t] = log pi of answer token t.

    Memory matters here because the vocabulary is 151,936 tokens wide: the full table of
    scores for 8 answers x 400 tokens would be ~2 GB in fp32, plus copies for training. So:
      1. run the transformer to get its final hidden state (896 numbers per position),
      2. keep only positions that predict a real answer token (no padding, no prompt),
      3. turn those into log-probs in chunks of LOGIT_CHUNK positions. When training, each
         chunk is "checkpointed": its scores are thrown away after the forward pass and
         recomputed during the backward pass, so only one chunk is ever in memory.
    The result is mathematically identical to log_softmax(model(...).logits).
    """
    device = _model_device(model)
    input_ids, attention_mask, position_ids, comp, comp_mask = _build_batch(tok, prompt_texts, completion_ids, device)
    batch, longest = comp.shape
    lm = _causal_lm(model)
    hidden = lm.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                      use_cache=False).last_hidden_state
    # The hidden state at position p predicts the token at position p+1. The answer occupies the
    # last `longest` positions, so the predicting positions are the `longest` positions before
    # the very last one (from the last prompt token to the second-to-last answer position).
    hidden = hidden[:, -(longest + 1):-1, :]
    real = comp_mask.bool()
    h_real, t_real = hidden[real], comp[real]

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
    logp = logp.masked_scatter(real, lp_real)  # padding positions stay 0 and are never used
    return logp, comp_mask


def set_gradient_checkpointing(model, enabled: bool) -> None:
    """Trade compute for memory during training: keep only each layer's input during the forward
    pass and recompute the rest during the backward pass (~30% slower, far less memory).
    Only active in training mode, so sampling and evaluation are unaffected."""
    lm = _causal_lm(model)
    # transformers 5 renamed these methods ("activation checkpointing"); fall back to the old names.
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


def unpad(logp_2d: torch.Tensor, lengths: list) -> list:
    """Turn a padded [B, C] tensor into a list of 1-D tensors, one per answer, dropping padding."""
    return [logp_2d[i, :n] for i, n in enumerate(lengths)]


def completion_logprobs(model, tok, prompt_texts: list, completion_ids: list,
                        batch_size: int = DEFAULT_LOGPROB_BATCH_SIZE, requires_grad: bool = False) -> list:
    """Per-token log pi of GIVEN answers under the CURRENT model ("teacher forcing").

    Used for: the sample-time log-probs (Phase 3 stores them), Phase 4's "recomputed
    surprisal", and checks. Returns a list of 1-D float tensors (one per answer, its length =
    number of answer tokens). Without gradients the tensors are on the CPU; with
    requires_grad=True they stay on the device attached to the graph (only use that for
    small batches: train_step is the memory-safe way to train).
    """
    was_training = model.training
    model.eval()
    results = [None] * len(prompt_texts)
    # Process answers in length order so each chunk has little padding (faster); results are
    # put back in the original order.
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


# ---------------------------------------------------------------------------
# Advantages and losses
# ---------------------------------------------------------------------------
def grpo_advantages(rewards, group_size: int):
    """GRPO advantages: compare each answer with the other answers to the SAME question.

    rewards must be ordered group by group: the first `group_size` rewards belong to
    question 1, the next `group_size` to question 2, and so on.

    For each group:  A = (r - group mean) / (group std + 0.0001).
    The std is the usual "sample" standard deviation (divides by n-1), as in TRL's GRPO
    and torch.std. If every answer in a group got the same reward (all right or all
    wrong), there is nothing to learn from the comparison, so every A in it is exactly 0.

    Returns (advantages as a float tensor, fraction of groups whose advantages are all 0).
    """
    r = torch.as_tensor(rewards, dtype=torch.float64)
    assert r.numel() % group_size == 0, "number of rewards must be a multiple of group_size"
    groups = r.view(-1, group_size)
    mean = groups.mean(dim=1, keepdim=True)
    std = groups.std(dim=1, keepdim=True) if group_size > 1 else torch.zeros_like(mean)
    adv = (groups - mean) / (std + 1e-4)
    all_same = groups.max(dim=1).values == groups.min(dim=1).values
    adv[all_same] = 0.0
    return adv.view(-1).float(), float(all_same.float().mean().item())


def pg_loss(token_logprobs_list: list, advantages, token_weights=None, num_tokens=None) -> torch.Tensor:
    """The policy-gradient loss, averaged over tokens.

        loss = - (sum over answers i, sum over tokens t of  w_it * A_i * log pi_it) / N

    In words: push UP the log-probability of every token in a good answer (A > 0) and push
    DOWN every token of a bad answer (A < 0), in proportion to A. N is the total number of
    answer tokens in the whole training batch ("token-level aggregation"), so a long answer
    counts more than a short one, token for token.

    token_logprobs_list  list of 1-D tensors (one per answer, with gradient), padding already removed
    advantages           one number per answer
    token_weights        optional, one entry per answer: a 1-D tensor (one weight per token,
                         e.g. the delight gate) or a single number for the whole answer.
                         Weights are treated as constants (no gradient flows through them).
    num_tokens           N. Defaults to the number of tokens in token_logprobs_list. When the
                         batch is split into chunks, pass the WHOLE batch's N so that the sum of
                         the chunk losses equals the full-batch loss exactly.
    """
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


def delight_token_weights(token_logprobs_detached: list, advantages, eta: float = 1.0) -> list:
    """The per-token delight gate (Phase 2, "delight-token").

        chi = A * surprisal = A * (-log pi)      w = sigmoid(chi / eta)

    The four cases (from the delight paper):
      rare token (big surprisal) in a GOOD answer  -> chi large positive -> w close to 1 (learn it fully)
      rare token in a BAD answer                    -> chi large negative -> w close to 0 (mostly ignore)
      common token (surprisal ~0), good or bad      -> chi ~ 0            -> w close to 0.5
    So delight keeps "happy surprises" and down-weights "unhappy surprises".
    Weights are detached: they scale the gradient but are not themselves trained.
    Returns a list of 1-D tensors (one weight per token).
    """
    out = []
    for i, lp in enumerate(token_logprobs_detached):
        surprisal = -lp.detach()
        out.append(torch.sigmoid(float(advantages[i]) * surprisal / eta))
    return out


def delight_seq_weights(token_logprobs_detached: list, advantages, eta: float = 1.0) -> torch.Tensor:
    """The per-answer delight gate (Phase 2, "delight-seq").

    Same as delight_token_weights, but the surprisal is the MEAN surprisal over the whole
    answer, so there is ONE weight per answer, applied to all of its tokens:
        w_i = sigmoid(A_i * mean_t(-log pi_it) / eta)
    Returns a 1-D tensor with one weight per answer (detached).
    """
    ws = []
    for i, lp in enumerate(token_logprobs_detached):
        mean_surprisal = float((-lp.detach()).mean().item()) if lp.numel() > 0 else 0.0
        ws.append(1.0 / (1.0 + math.exp(-float(advantages[i]) * mean_surprisal / eta)))
    return torch.tensor(ws, dtype=torch.float32)


# ---------------------------------------------------------------------------
# One training update
# ---------------------------------------------------------------------------
LOSS_TYPES = ("pg", "grpo", "delight_tok", "delight_seq")


def train_step(model, optimizer, tok, prompt_texts: list, completion_ids: list, advantages,
               loss_type: str = "pg", eta: float = 1.0, micro_batch_size: int = DEFAULT_TRAIN_MICRO_BATCH,
               max_grad_norm: float = 1.0, num_tokens=None, seq_weights=None) -> dict:
    """ONE optimizer update on a batch of answers, with the loss averaged over all their tokens.

    loss_type: "pg" / "grpo" (identical: plain policy gradient), "delight_tok", "delight_seq".
    seq_weights: optional extra constant weight per answer (e.g. Phase 4's importance ratio).
    num_tokens: the N in pg_loss; defaults to the total tokens of ALL answers given (including
    answers with A = 0, which add tokens to N but no gradient).

    Memory safety: the batch is processed in chunks of `micro_batch_size` answers; each chunk's
    loss is computed with the whole batch's N and back-propagated right away, so the gradients
    add up to exactly the full-batch gradient while only one chunk is in memory at a time.
    Answers with A = 0 are skipped (their gradient is exactly zero). If ALL answers have A = 0,
    nothing is computed and the optimizer does not step.

    Then: gradient norm clipped to max_grad_norm, one AdamW step.
    Returns a dict of statistics (loss, grad norm before clipping, delight diagnostics, ...).
    The learning rate is set by the caller (see warmup_lr).
    """
    assert loss_type in LOSS_TYPES, f"unknown loss_type {loss_type}"
    advantages = [float(a) for a in advantages]
    lengths = [len(c) for c in completion_ids]
    if num_tokens is None:
        num_tokens = sum(lengths)
    stats = {"loss": 0.0, "grad_norm": None, "skipped": False, "n_trained_seqs": 0, "n_trained_tokens": 0,
             "mean_surprisal": None, "mean_gate": None, "dead_gate_share": None, "num_tokens": num_tokens}

    active = [i for i in range(len(advantages)) if advantages[i] != 0.0 and lengths[i] > 0]
    if not active:
        stats["skipped"] = True
        return stats
    active.sort(key=lambda i: lengths[i])  # similar lengths together = less padding

    model.train()
    optimizer.zero_grad(set_to_none=True)
    surprisal_sum, gate_sum, dead_count, token_count = 0.0, 0.0, 0, 0
    for start in range(0, len(active), micro_batch_size):
        idx = active[start:start + micro_batch_size]
        logp, _ = _forward_logprobs(model, tok, [prompt_texts[i] for i in idx], [completion_ids[i] for i in idx])
        lps = unpad(logp, [lengths[i] for i in idx])
        adv = [advantages[i] for i in idx]
        detached = [lp.detach() for lp in lps]

        # The delight gate (one weight per token), if this loss uses one.
        if loss_type == "delight_tok":
            gates = delight_token_weights(detached, adv, eta)
        elif loss_type == "delight_seq":
            seq_w = delight_seq_weights(detached, adv, eta)
            gates = [seq_w[k].to(detached[k].device) * torch.ones_like(detached[k]) for k in range(len(idx))]
        else:
            gates = None
        # Final weights = gate x optional extra per-answer weight.
        weights = gates
        if seq_weights is not None:
            extra = [float(seq_weights[i]) for i in idx]
            weights = [extra[k] * (gates[k] if gates is not None else torch.ones_like(detached[k]))
                       for k in range(len(idx))]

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
    # Diagnostics are over the tokens that were actually trained on (answers with A != 0).
    stats["mean_surprisal"] = surprisal_sum / token_count
    if loss_type.startswith("delight"):
        stats["mean_gate"] = gate_sum / token_count
        stats["dead_gate_share"] = dead_count / token_count
    return stats


# ---------------------------------------------------------------------------
# Evaluation (the greedy exam, identical to Phase 0)
# ---------------------------------------------------------------------------
def _assert_adapter_active(model) -> None:
    """Refuse to evaluate if the LoRA adapter has been switched off (we'd be grading the base model)."""
    for module in model.modules():
        if getattr(module, "disable_adapters", False) is True and hasattr(module, "lora_A"):
            raise RuntimeError("LoRA adapter is disabled; evaluation would measure the base model")


def evaluate(model, tok, test_rows: list, batch_size: int = EVAL_BATCH_SIZE, max_new_tokens: int = 512,
             progress: bool = False):
    """Greedy exam, with exactly Phase 0's code: common.build_prompt, common.generate_batch, grader.grade.

    test_rows: list of dicts with keys "index", "question", "answer" (the GSM8K gold solution),
    in the order they should be asked (use the sorted exam ids, as Phase 0 did, so the
    batches of 32 are the same questions as in Phase 0).

    Returns (rows, summary). Each row has the same fields as Phase 0's results file. The
    summary has strict accuracy (+ 95% Wilson CI), format compliance, lenient accuracy,
    truncation rate and mean answer length.
    """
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


def summarize_eval(rows: list, batch_size=None, max_new_tokens=None, seconds=None) -> dict:
    """Headline numbers for a list of graded rows (same keys as Phase 0's summary, plus a few)."""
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


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
PROJECT_DIR = os.path.dirname(_SRC_DIR)


def load_gsm8k(split: str):
    """GSM8K "train" (7,473 questions) or "test" (1,319) from the Hugging Face cache."""
    from datasets import load_dataset

    return load_dataset("openai/gsm8k", "main", split=split)


def load_eval_rows(which: str) -> list:
    """The fixed exam (300) or dev (200) questions, in sorted-id order, as dicts for evaluate()."""
    assert which in ("exam", "dev")
    with open(os.path.join(PROJECT_DIR, "data", f"{which}_ids.json")) as f:
        ids = json.load(f)
    test = load_gsm8k("test")
    return [{"index": i, "question": test[i]["question"], "answer": test[i]["answer"]} for i in ids]


# ---------------------------------------------------------------------------
# Checkpoints (resume after the laptop sleeps or a session ends)
# ---------------------------------------------------------------------------
def lora_state_dict(model) -> dict:
    """Just the trainable LoRA weights, copied to the CPU."""
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def load_lora_state_dict(model, state: dict) -> None:
    """Copy saved LoRA weights back into the model (names must match exactly)."""
    params = dict(model.named_parameters())
    missing = [n for n, p in params.items() if p.requires_grad and n not in state]
    assert not missing, f"checkpoint is missing LoRA weights: {missing[:3]}"
    with torch.no_grad():
        for n, v in state.items():
            params[n].copy_(v.to(params[n].device, params[n].dtype))


def save_checkpoint(path: str, model, optimizer, step: int, extra=None) -> None:
    """Save LoRA weights + optimizer state + random-generator state + step, atomically.

    "Atomically": we write to a temporary file and then rename it, so a crash mid-save
    can never leave a half-written checkpoint behind (the old one stays valid).
    """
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


def load_checkpoint(path: str, model, optimizer) -> dict:
    """Restore a checkpoint made by save_checkpoint. Returns the saved payload (step, extra, ...)."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    load_lora_state_dict(model, payload["lora"])
    optimizer.load_state_dict(payload["optimizer"])
    set_rng_state(payload["rng"])
    return payload


# ---------------------------------------------------------------------------
# Record keeping
# ---------------------------------------------------------------------------
def environment_info(model=None) -> dict:
    """Versions of Python and the libraries, the hardware, and the git commit, for config.json."""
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
