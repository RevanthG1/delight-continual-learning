"""
Tests for src/rl.py. They run on the CPU in a few seconds, using:
  * hand-computed toy numbers for the loss / gate / advantage formulas, and
  * a TINY randomly-initialised Qwen2 model (2 layers, 32-wide) with the REAL Qwen
    tokenizer from the Hugging Face cache, for the parts that need a model.
The tiny model knows nothing, but the plumbing (padding, positions, gradients, LoRA)
is exactly the same as for the real model.

If the tokenizer is not in the cache (e.g. on a fresh machine without internet), the
model-based tests are skipped and say so.
"""

import math
import os
import sys
import tempfile
import unittest

import torch

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import rl  # noqa: E402


def _try_load_tokenizer():
    try:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        return rl.load_tokenizer(rl.MODEL_NAME)
    except Exception as e:  # pragma: no cover
        print("Skipping model tests, tokenizer unavailable:", e)
        return None


TOK = _try_load_tokenizer()


def tiny_model(seed=0):
    """A 2-layer Qwen2 with random weights, wrapped in LoRA, on the CPU, in fp32."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    config = Qwen2Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                         tie_word_embeddings=True)
    base = Qwen2ForCausalLM(config).float().eval()
    model = rl.wrap_lora(base, lora_rank=4, lora_alpha=8, seed=seed)
    # LoRA's B starts at 0 (so the adapter does nothing). For the log-prob tests we want the
    # adapter to actually matter, so give B small random values.
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05)
    return model


class TestPGLoss(unittest.TestCase):
    def test_hand_computed_value(self):
        # Answer 1: log pi = [-1, -2], A = +2.  Answer 2: log pi = [-0.5], A = -1.
        # sum of A*log pi = 2*(-1) + 2*(-2) + (-1)*(-0.5) = -2 - 4 + 0.5 = -5.5
        # N = 3 tokens  -> loss = -(-5.5)/3 = 1.8333...
        lps = [torch.tensor([-1.0, -2.0]), torch.tensor([-0.5])]
        loss = rl.pg_loss(lps, [2.0, -1.0])
        self.assertAlmostEqual(loss.item(), 5.5 / 3, places=6)

    def test_with_weights_and_given_num_tokens(self):
        lps = [torch.tensor([-1.0, -2.0]), torch.tensor([-0.5])]
        w = [torch.tensor([0.5, 1.0]), 0.25]  # per-token weights for answer 1, one weight for answer 2
        # sum w*A*lp = 0.5*2*(-1) + 1*2*(-2) + 0.25*(-1)*(-0.5) = -1 - 4 + 0.125 = -4.875; N given = 10
        loss = rl.pg_loss(lps, [2.0, -1.0], token_weights=w, num_tokens=10)
        self.assertAlmostEqual(loss.item(), 0.4875, places=6)

    def test_padding_excluded(self):
        # Same answers as test_hand_computed_value, stored padded with garbage values in the pad slots.
        padded = torch.tensor([[-1.0, -2.0], [-0.5, -999.0]])
        loss = rl.pg_loss(rl.unpad(padded, [2, 1]), [2.0, -1.0])
        self.assertAlmostEqual(loss.item(), 5.5 / 3, places=6)

    def test_chunks_add_up_to_full_batch(self):
        lps = [torch.tensor([-1.0, -2.0]), torch.tensor([-0.5]), torch.tensor([-0.1, -0.2, -0.3])]
        adv = [1.0, -2.0, 0.5]
        full = rl.pg_loss(lps, adv)
        part = rl.pg_loss(lps[:1], adv[:1], num_tokens=6) + rl.pg_loss(lps[1:], adv[1:], num_tokens=6)
        self.assertAlmostEqual(full.item(), part.item(), places=6)

    def test_weights_carry_no_gradient(self):
        lp = torch.tensor([-1.0, -2.0], requires_grad=True)
        w = torch.tensor([0.3, 0.7], requires_grad=True)
        rl.pg_loss([lp], [1.0], token_weights=[w]).backward()
        self.assertIsNone(w.grad)
        # d loss / d lp_t = -w_t * A / N
        self.assertTrue(torch.allclose(lp.grad, torch.tensor([-0.15, -0.35])))


class TestDelightGates(unittest.TestCase):
    def test_four_cases(self):
        rare, common_ = torch.tensor([-20.0]), torch.tensor([-1e-4])  # log pi of a rare / a common token
        good, bad = 1.0, -1.0
        w = rl.delight_token_weights([rare, rare, common_, common_], [good, bad, good, bad])
        self.assertGreater(w[0].item(), 0.99)        # rare + good -> ~1
        self.assertLess(w[1].item(), 0.01)           # rare + bad  -> ~0
        self.assertAlmostEqual(w[2].item(), 0.5, places=3)  # common -> ~0.5
        self.assertAlmostEqual(w[3].item(), 0.5, places=3)

    def test_token_formula_and_eta(self):
        lp = torch.tensor([-0.5, -2.0])
        w = rl.delight_token_weights([lp], [1.5], eta=2.0)[0]
        expected = torch.sigmoid(torch.tensor([1.5 * 0.5 / 2, 1.5 * 2.0 / 2]))
        self.assertTrue(torch.allclose(w, expected))

    def test_seq_uses_mean_surprisal(self):
        lps = [torch.tensor([-1.0, -3.0]), torch.tensor([-20.0, -20.0])]
        w = rl.delight_seq_weights(lps, [0.5, -1.0])
        self.assertAlmostEqual(w[0].item(), 1 / (1 + math.exp(-0.5 * 2.0)), places=6)  # mean surprisal 2
        self.assertLess(w[1].item(), 0.01)
        self.assertEqual(w.shape, (2,))


class TestAdvantages(unittest.TestCase):
    def test_known_rewards(self):
        adv, frac_zero = rl.grpo_advantages([1, 0, 0, 0, 1, 1, 1, 1], group_size=4)
        # Group 1: mean 0.25, sample std = sqrt(((0.75^2) + 3*(0.25^2))/3) = 0.5
        self.assertTrue(torch.allclose(adv[:4], torch.tensor([0.75, -0.25, -0.25, -0.25]) / (0.5 + 1e-4)))
        # Group 2: all equal -> exactly zero
        self.assertTrue(torch.equal(adv[4:], torch.zeros(4)))
        self.assertEqual(frac_zero, 0.5)

    def test_all_equal_non_integer(self):
        adv, frac_zero = rl.grpo_advantages([0.1] * 8, group_size=8)
        self.assertTrue(torch.equal(adv, torch.zeros(8)))
        self.assertEqual(frac_zero, 1.0)


class TestWarmup(unittest.TestCase):
    def test_schedule(self):
        lrs = [rl.warmup_lr(s, 6e-5, 5) for s in range(7)]
        self.assertAlmostEqual(lrs[0], 1e-5)
        self.assertAlmostEqual(lrs[4], 5e-5)
        self.assertEqual(lrs[5], 6e-5)
        self.assertEqual(lrs[6], 6e-5)


@unittest.skipIf(TOK is None, "Qwen tokenizer not in the Hugging Face cache")
class TestWithTinyModel(unittest.TestCase):
    def setUp(self):
        self.model = tiny_model()
        self.tok = TOK
        self.prompts = ["<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n",
                        "<|im_start|>user\nA much longer question about apples and oranges, "
                        "with many more tokens in it?<|im_end|>\n<|im_start|>assistant\n"]
        self.completions = [[40, 1744, 220, 19, 13, 151645], [785, 4226]]

    def _manual_logprobs(self, prompt, completion):
        """Unbatched, unpadded forward of prompt+completion; log_softmax by hand."""
        ids = self.tok(prompt, add_special_tokens=False)["input_ids"] + completion
        with torch.no_grad():
            logits = self.model(input_ids=torch.tensor([ids])).logits[0].float()
        logp = torch.log_softmax(logits, dim=-1)
        p = len(ids) - len(completion)
        return torch.tensor([logp[p - 1 + t, tok].item() for t, tok in enumerate(completion)])

    def test_completion_logprobs_matches_manual_with_left_padding(self):
        # The two prompts have different lengths, so the short one is left-padded in the batch,
        # and the completions have different lengths, so the short one is right-padded.
        got = rl.completion_logprobs(self.model, self.tok, self.prompts, self.completions, batch_size=2)
        for prompt, comp, lp in zip(self.prompts, self.completions, got):
            self.assertEqual(lp.shape, (len(comp),))
            want = self._manual_logprobs(prompt, comp)
            self.assertTrue(torch.allclose(lp, want, atol=1e-5), (lp, want))

    def test_cut_at_stop_keeps_stop_token_drops_padding(self):
        stop = {151645, 151643}
        self.assertEqual(rl._cut_at_stop([5, 6, 151645, 151643, 151643], stop), ([5, 6, 151645], False))
        self.assertEqual(rl._cut_at_stop([5, 151643, 151643], stop), ([5, 151643], False))  # <|endoftext|> as stop
        self.assertEqual(rl._cut_at_stop([5, 6, 7], stop), ([5, 6, 7], True))

    def test_sample_outputs_consistent(self):
        torch.manual_seed(0)
        out = rl.sample(self.model, self.tok, self.prompts * 2, max_new_tokens=12, batch_size=4)
        stop = {151645, 151643}
        for r in out:
            self.assertEqual(len(r["completion_ids"]), r["num_tokens"])
            self.assertEqual(len(r["logprobs"]), r["num_tokens"])
            self.assertTrue(all(lp <= 0 for lp in r["logprobs"]))
            if r["truncated"]:
                self.assertEqual(r["num_tokens"], 12)
            else:
                self.assertIn(r["completion_ids"][-1], stop)
            self.assertFalse(any(t in stop for t in r["completion_ids"][:-1]))
        check = rl.verify_sampling_logprobs(self.model, self.tok, self.prompts, max_new_tokens=12)
        self.assertEqual(check["max_processed_vs_raw_logsoftmax_diff"], 0.0)  # no top-k/top-p/penalty
        self.assertLess(check["max_abs_diff"], 1e-4)

    def test_completion_logprobs_with_grad(self):
        got = rl.completion_logprobs(self.model, self.tok, self.prompts, self.completions, requires_grad=True)
        self.assertTrue(all(lp.requires_grad for lp in got))

    def test_train_step_changes_lora_only(self):
        model = tiny_model(seed=1)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        opt = rl.make_optimizer(model, lr=1e-2)
        stats = rl.train_step(model, opt, self.tok, self.prompts, self.completions, [1.0, -1.0],
                              loss_type="delight_tok", micro_batch_size=1)
        self.assertFalse(stats["skipped"])
        self.assertTrue(math.isfinite(stats["grad_norm"]) and stats["grad_norm"] > 0)
        self.assertIsNotNone(stats["mean_gate"])
        changed_lora, changed_base = 0, 0
        for n, p in model.named_parameters():
            moved = not torch.equal(before[n], p.detach())
            if "lora_" in n:
                changed_lora += moved
            elif moved:
                changed_base += 1
        self.assertGreater(changed_lora, 0)
        self.assertEqual(changed_base, 0)

    def test_micro_batching_gives_same_gradient(self):
        def grads(mb, ckpt=False):
            model = tiny_model(seed=2)
            rl.set_gradient_checkpointing(model, ckpt)
            opt = torch.optim.SGD(rl.trainable_parameters(model), lr=0.0)  # lr 0: keep weights, inspect grads
            captured = {}
            orig_step = opt.step

            def step_and_capture(*a, **k):
                for n, p in model.named_parameters():
                    if p.grad is not None:
                        captured[n] = p.grad.detach().clone()
                return orig_step(*a, **k)
            opt.step = step_and_capture
            rl.train_step(model, opt, self.tok, self.prompts, self.completions, [0.7, -1.3],
                          loss_type="pg", micro_batch_size=mb, max_grad_norm=1e9)
            return captured
        g1, g2, g3 = grads(1), grads(2), grads(1, ckpt=True)
        self.assertEqual(g1.keys(), g2.keys())
        self.assertEqual(g1.keys(), g3.keys())
        self.assertGreater(len(g1), 0)
        for n in g1:
            self.assertTrue(torch.allclose(g1[n], g2[n], atol=1e-6), n)   # chunking changes nothing
            self.assertTrue(torch.allclose(g1[n], g3[n], atol=1e-6), n)   # checkpointing changes nothing

    def _train_step_grads(self, model, adv, loss_type, num_tokens=None):
        """Run rl.train_step with a do-nothing optimizer and return the gradients it computed."""
        opt = torch.optim.SGD(rl.trainable_parameters(model), lr=0.0)
        captured = {}
        orig_step = opt.step

        def step_and_capture(*a, **k):
            for n, p in model.named_parameters():
                if p.requires_grad:
                    captured[n] = p.grad.detach().clone()
            return orig_step(*a, **k)
        opt.step = step_and_capture
        rl.train_step(model, opt, self.tok, self.prompts, self.completions, adv, loss_type=loss_type,
                      micro_batch_size=2, max_grad_norm=1e9, num_tokens=num_tokens)
        return captured

    def test_train_step_gradient_matches_hand_formula(self):
        # Independent re-derivation: unbatched, unpadded forward passes, loss written out by hand.
        adv = [0.7, -1.3]
        n_tok = sum(len(c) for c in self.completions)
        for loss_type in ["pg", "delight_tok", "delight_seq"]:
            model = tiny_model(seed=6)
            got = self._train_step_grads(model, adv, loss_type)
            model.zero_grad()
            total = 0.0
            for prompt, comp, a in zip(self.prompts, self.completions, adv):
                ids = self.tok(prompt, add_special_tokens=False)["input_ids"] + comp
                logits = model(input_ids=torch.tensor([ids])).logits[0].float()
                p = len(ids) - len(comp)
                lp = torch.log_softmax(logits[p - 1:p - 1 + len(comp)], -1).gather(
                    -1, torch.tensor(comp)[:, None]).squeeze(-1)
                surprisal = -lp.detach()
                if loss_type == "pg":
                    w = torch.ones_like(lp)
                elif loss_type == "delight_tok":
                    w = torch.sigmoid(a * surprisal)
                else:
                    w = torch.sigmoid(a * surprisal.mean()) * torch.ones_like(lp)
                total = total + (w * a * lp).sum()
            (-total / n_tok).backward()
            for n, p in model.named_parameters():
                if p.requires_grad:
                    self.assertTrue(torch.allclose(p.grad, got[n], atol=1e-6, rtol=1e-4), (loss_type, n))

    def test_all_zero_advantages_skip(self):
        model = tiny_model(seed=3)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        opt = rl.make_optimizer(model, lr=1e-2)
        stats = rl.train_step(model, opt, self.tok, self.prompts, self.completions, [0.0, 0.0])
        self.assertTrue(stats["skipped"])
        for n, p in model.named_parameters():
            self.assertTrue(torch.equal(before[n], p.detach()))

    def test_fresh_lora_equals_base(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM
        torch.manual_seed(5)
        config = Qwen2Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2)
        base = Qwen2ForCausalLM(config).float().eval()
        ids = torch.tensor([[1, 2, 3, 4, 5]])
        with torch.no_grad():
            want = base(input_ids=ids).logits.clone()
            model = rl.wrap_lora(base, seed=0)
            got = model(input_ids=ids).logits
        self.assertTrue(torch.allclose(got, want))

    def test_checkpoint_roundtrip(self):
        model = tiny_model(seed=4)
        opt = rl.make_optimizer(model, lr=1e-2)
        rl.train_step(model, opt, self.tok, self.prompts, self.completions, [1.0, -1.0])
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ckpt", "state.pt")
            rl.save_checkpoint(path, model, opt, step=7)
            model2 = tiny_model(seed=99)
            opt2 = rl.make_optimizer(model2, lr=1e-2)
            payload = rl.load_checkpoint(path, model2, opt2)
        self.assertEqual(payload["step"], 7)
        for (n, p), (_, p2) in zip(model.named_parameters(), model2.named_parameters()):
            if p.requires_grad:
                self.assertTrue(torch.equal(p.detach(), p2.detach()), n)


if __name__ == "__main__":
    unittest.main()
