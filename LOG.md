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

---

## 2026-12-16 (evening) — Phase 0 result, delegation, pre-registration

**Revanth decided:** "Continue working on this project until it is complete … swarm it … I allow everything.
You don't need to ask me any permissions." Target: done in ~2–3 days, resume automatically after usage resets.
Limits Claude keeps regardless: no spending money (free Colab / Kaggle / this Mac only), no making the repo
public, no posting or applying anywhere. Decisions Claude makes under this delegation are marked
**"Claude decided (delegated)"** so Revanth can review, overrule, and explain them.

**Phase 0 result (Colab T4, run by Claude driving Revanth's Chrome; Revanth approved the Drive connection):**
- Strict accuracy **46.7%** (140/300), 95% Wilson CI **41.1%–52.3%**. Qwen reports 49.6% for this model; consistent.
- Format compliance 94.0%; lenient accuracy 45.3%; truncated at 512 tokens 4.0%; mean answer length 307 tokens.
- Only 3 answers had the right number without being strict-correct, so formatting costs very little:
  there isn't much room for a "format-only" gain, which is good for us.
- Grader: 65/65 unit tests passed in Colab. Hand-check of 20 answers: sheet saved to
  `results/phase0_handcheck.csv` on Drive; Claude will do a first pass, Revanth makes the final call.
- Environment: Python 3.13, torch 2.14.1+cu130, Tesla T4, pinned libraries as in requirements.txt.

**Claude decided (delegated):**
- Main compute = this Mac (Apple M5 Pro, 24 GB, Metal GPU), which runs unattended without disconnects.
  Colab is the backup and the cross-check. Phase 0 will be re-run on the Mac so every comparison uses the same hardware.
- Full design for Phases 1–4 written in `docs/PREREGISTRATION.md` **before any training result exists.**

**Phase 0 hand-check, first pass (Claude):** read all 20 sampled answers (10 graded correct, 10 incorrect).
The grader agreed with a careful reading on **20/20**. All 10 "incorrect" answers are real model mistakes
(e.g. 204 + 160 + 330 written as 794; coin total $30 instead of $31; misread questions), not parsing errors.
Saved as `results/phase0_handcheck_review.csv`; the `human_verdict` column is left for Revanth's final call.
Also copied the Colab Phase 0 outputs into `results/phase0_colab_*` and confirmed the exam/dev id lists on
the Mac are byte-identical to Colab's.

**Stats/harness agent results + Amendment 1 (Claude, delegated, before any training result):**
- Exam difficulty slices: easy 148, medium 112, hard 40. No GSM8K test question exactly matches a train
  question (one near-duplicate exists, and it's in dev, not the exam), so there's no exam leakage through training data.
- "Probe the Harness" read in full: its four fake-win bugs were all harness/bookkeeping issues (attempts reused
  for many updates, a seed that never reached one arm, recomputed log-probs making an importance ratio exactly 1).
  Our checks for these are in `docs/harness_checklist.md`.
- The original statistics plan was too cautious (simulated 95% CIs covered 99–100%). Changed it **before seeing
  any result**: the primary CI is now a bootstrap over questions of seed-averaged differences, plus the requirement
  that all 3 seeds agree in sign; 97.5% CIs for the two Phase 3 primaries; a pilot (seed 0, dev set, no delight)
  to choose how many passes over the picked attempts per round. Full text: Amendment 1 in `docs/PREREGISTRATION.md`.
- Amendment 2 (before results): the new CI rule is reliable only if seed-to-seed spread is small, so we'll measure
  that spread in Phase 1 and switch to the more cautious CI if it's above 1.5 points. Honest power note: with 3 seeds we
  can reliably see effects of about 5+ points, not 2–3. Simulation in `results/stats_simulation_2026-12-16.txt`.
- Revanth asked that the project be strong enough to show Trajectory, with Sonnet/Haiku research deep dives after the
  20:10 usage reset. Planned in `docs/STATUS.md`. Amendment 3 (before results) adds optional production-relevant
  extensions: a noisy-grader "false delight" stress test, the GS1-style baseline as a main condition, and
  compute-cost reporting per rule.
