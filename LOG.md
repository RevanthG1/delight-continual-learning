# Project log: delight for budgeted continual learning

A running record of what we did, what happened, what we decided and why.
Each entry says **who** did what: "Claude" (Claude Code and its helper agents) or "Revanth".

---

## Research question

When a model keeps getting new one-try attempts but can only afford to train on a small fraction,
does choosing attempts by **delight** (advantage × surprisal) improve it more than simpler choices,
and does that still hold when the attempts were made by an older version of the model?

Scope we commit to: this is a small first test of the *continual-learning* half of Ronak Malde's
Dec 13, 2026 question. It does **not** test long agent tasks.

## Science rules (fixed before any results)

- Metrics, seeds and comparisons are written here **before** we look at results.
- At least 3 seeds per condition. Report mean and 95% confidence interval. Report every seed.
- Paired comparisons where possible (same questions, same seed order).
- A difference only counts if its 95% CI excludes zero; otherwise "no clear difference."
- Every setting is identical across rules except the rule itself. Delight gets no extra tuning.
- Ship rule (from Revanth's poker work): ship a change only if it's better overall **and** not
  significantly worse on any slice.
- If something looks too good, assume a bug first (exam leak, parser error, format learning).

---

## 2026-12-16 — Phase 0 kickoff

**Claude:**
- Read the handoff prompt and restated the research question (above).
- Started three helper agents in parallel:
  1. Prior-work search, academic papers (arXiv, Semantic Scholar, citations of arXiv 2603.14608).
  2. Prior-work search, code and social (GitHub, Hugging Face, X, blogs, Trajectory's public material).
  3. Draft of the Phase 0 code: strict grader + unit tests, pinned requirements, and a Colab
     notebook that scores the base model on the exam.
- Created this log.

**Proposed decisions (waiting for Revanth to approve):**
- **Prompt format:** Qwen's standard math prompt, "Please reason step by step, and put your final
  answer within \boxed{}." Reason: the base model already follows it, which reduces the
  "format learning" trap.
- **Three scores, not one:** strict accuracy (boxed answer correct), format compliance (a boxed
  number exists), and lenient accuracy (last number in the answer is correct). Reason: if strict
  accuracy rises but lenient doesn't, the model learned formatting, not math.
- **Exam + dev split:** from GSM8K's 1,319 test questions, a fixed 300-question **exam** and a
  separate 200-question **dev** set (seed 0, saved to files, never regenerated). Reason: we'll tune
  learning rate etc. on dev only, so the exam score is never quietly overfit by our own choices.
  This adds to the original plan, so it needs Revanth's OK.
- **Phase 0 metric:** strict accuracy on the 300-question exam, greedy decoding,
  max 512 new tokens, with a 95% Wilson confidence interval.

**Revanth decided (2026-12-16):**
- Approved the separate 200-question dev set (and with it, the other proposed decisions above).
- Chose to have Claude upload the project folder to Revanth's Google Drive (`MyDrive/delight-project/`)
  so Colab can read it.
- Asked Claude to create the private GitHub repo (account RevanthG1). Stays private until Revanth says otherwise.

**Claude (later, same day):**
- Reviewed the code agent's work: grader, 65 passing unit tests, pinned versions (confirmed on PyPI),
  notebook (not yet run: needs a GPU).
- Pushed to the private GitHub repo and uploaded the project folder to Revanth's Drive.
- Both prior-work searches finished; summary in `docs/prior_work.md`. Claude personally re-checked the
  two findings that matter most (open-instruct PR #1628; UAACC/grpo_exploration repo).

**Key prior-work finding:** delight as a *loss gate* on small LLMs has been tried informally (several
GitHub projects, incl. one with our exact model and task) with null results. Delight as a rule for
*choosing which one-try attempts to train on under a budget*, especially stale ones, appears untested.

**Proposed change :** shrink Phase 2 to a short replication; make Phases 3–4 the
core; add a pick-by-|advantage| baseline (Phase 3) and an importance-sampling baseline (Phase 4).

**Revanth decided (2026-12-16): shift focus.**
- Phase 2 becomes a short replication/calibration of delight as a GRPO loss gate (cite UAACC/grpo_exploration,
  teilomillet/retrain and others). Its job is to confirm our training setup works, not to claim novelty.
- Phases 3–4 (choosing one-try attempts under a 10% budget; stale vs. recomputed surprisal) are the core.
- Added baselines: pick-by-|advantage| in Phase 3; an importance-sampling-corrected baseline in Phase 4.
- We will never claim "first to implement delight for LLMs" (open-instruct PR #1628 and others did).

**Results:** none yet.
