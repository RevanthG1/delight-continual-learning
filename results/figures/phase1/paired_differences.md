# Paired differences vs `grpo`

Difference = condition minus reference, in percentage points of strict exam accuracy.
**Primary CI (95%):** question bootstrap, bootstrap over the exam questions of the per-question difference averaged over seeds (10000 resamples). **Other CI (95%, reported only):** two-level bootstrap, resamples seeds and questions (cautious: tends to be too wide).
Pre-registered rule (Amendment 1): a difference counts only if the primary CI excludes 0 **and** every seed's difference has the same sign.

| Step | Condition | Accuracy (mean) | Format OK | Lenient acc. | Difference | Primary CI | Other CI (reported only) | Per seed | Seeds agree? | Verdict |
|---:|---|---:|---:|---:|---:|---|---|---|---|---|
| 0 | grpo (reference) | 46.7% | 93.7% | 45.3% | | | | | | |
| 50 | grpo (reference) | 45.9% | 97.0% | 45.3% | | | | | | |
| 100 | grpo (reference) | 49.3% | 95.9% | 48.1% | | | | | | |
| 150 | grpo (reference) | 50.0% | 96.9% | 48.9% | | | | | | |
