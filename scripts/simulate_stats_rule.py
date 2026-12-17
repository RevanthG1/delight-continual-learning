"""Coverage / false-positive / power simulation for the amended stats rule (Amendment 1).

Generative model (logit scale), for condition c in {A, B}, seed s, question q:
    logit p[c,s,q] = alpha_q + beta*[c==B] + shift[c,s] + eps[c,s,q]
    alpha_q  ~ N(0, 1.5)        question difficulty (shared by every model)
    shift    ~ N(0, sigma_seed) seed-level training luck (whole model better/worse)
    eps      ~ N(0, tau)        per-question quirks of each trained model
    correct  ~ Bernoulli(p)     (stands for which questions that model happens to get right)
Seed shifts of A and B in the same seed are independent (rho = 0, the harder case).
Truth = expected accuracy difference over NEW questions and NEW seeds.
"""
import sys, numpy as np
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from stats import question_bootstrap_diff, paired_bootstrap_diff

S, Q, TAU = 3, 300, 0.5
N_SIM = int(sys.argv[1]) if len(sys.argv) > 1 else 600  # usage: python scripts/simulate_stats_rule.py [n_sims]
N_BOOT = 1000
sig = lambda x: 1 / (1 + np.exp(-x))

def truth(beta, sigma_seed, rng, n=400_000):
    al = rng.normal(0, 1.5, n)
    pa = sig(al + rng.normal(0, sigma_seed, n) + rng.normal(0, TAU, n))
    pb = sig(al + beta + rng.normal(0, sigma_seed, n) + rng.normal(0, TAU, n))
    return (pb - pa).mean()

def beta_for(target, sigma_seed):
    if target == 0: return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = (lo + hi) / 2
        (lo, hi) = (mid, hi) if truth(mid, sigma_seed, np.random.default_rng(1)) < target else (lo, mid)
    return (lo + hi) / 2

def seed_sd_points(sigma_seed, rng, n=200_000):
    """SD across seeds of one condition's expected accuracy caused by the seed shift alone."""
    al = rng.normal(0, 1.5, n); e = rng.normal(0, TAU, n)
    accs = [sig(al + rng.normal(0, sigma_seed) + e).mean() for _ in range(200)]
    return 100 * np.std(accs)

def simulate(beta, sigma_seed, rng):
    al = rng.normal(0, 1.5, Q)
    def run(b):
        shift = rng.normal(0, sigma_seed, (S, 1))
        p = sig(al + b + shift + rng.normal(0, TAU, (S, Q)))
        return (rng.random((S, Q)) < p).astype(float)
    return run(0.0), run(beta)

print(f"3 seeds x 300 questions, tau={TAU}, {N_SIM} simulations per cell, {N_BOOT} bootstrap resamples\n")
print("seed-shift  seedSD  true   | Q-boot 95% cov | 2-level 95% cov | rule@95%: better / worse | rule@97.5%: better / worse")
for sigma_seed in (0.0, 0.05, 0.1, 0.2, 0.4):
    sd = seed_sd_points(sigma_seed, np.random.default_rng(2))
    for target in (0.0, 0.03, 0.05):
        beta = beta_for(target, sigma_seed)
        tr = truth(beta, sigma_seed, np.random.default_rng(3))
        rng = np.random.default_rng(100)
        cq = c2 = b95 = w95 = b975 = w975 = 0
        for k in range(N_SIM):
            a, b = simulate(beta, sigma_seed, rng)
            r = question_bootstrap_diff(a, b, n_boot=N_BOOT, seed=k, ci=0.95)
            r2 = question_bootstrap_diff(a, b, n_boot=N_BOOT, seed=k, ci=0.975)
            ps = np.array(r["per_seed"])
            cq += r["ci_low"] <= tr <= r["ci_high"]
            if k < N_SIM // 3:  # the two-level bootstrap is slower; fewer sims
                t = paired_bootstrap_diff(a, b, n_boot=N_BOOT, seed=k)
                c2 += t["ci_low"] <= tr <= t["ci_high"]
            b95 += r["ci_low"] > 0 and (ps > 0).all();  w95 += r["ci_high"] < 0 and (ps < 0).all()
            b975 += r2["ci_low"] > 0 and (ps > 0).all(); w975 += r2["ci_high"] < 0 and (ps < 0).all()
        n = N_SIM
        print(f"  {sigma_seed:4.2f}    {sd:4.1f}pt  {100*tr:+4.1f}pt | {cq/n:13.0%} | {c2/(n//3):14.0%} | "
              f"{b95/n:16.1%} / {w95/n:4.1%} | {b975/n:17.1%} / {w975/n:4.1%}", flush=True)
