# Phase 3 summary

Final round: 10. Accuracy is strict exam accuracy, mean over seeds (95% t-interval over seeds in brackets).

| Rule | Examples used | Accuracy | Format OK | Lenient acc. | Per seed |
|---|---:|---|---:|---:|---|
| delight_b51 | 510 | 48.1% [44.2%, 52.0%] | 93.9% | 48.2% | 48.7%, 46.3%, 49.3% |
| highest_grade_b51 | 510 | 46.8% [44.2%, 49.3%] | 94.6% | 45.3% | 47.7%, 47.0%, 45.7% |
| newest_b51 | 510 | 44.6% [40.6%, 48.5%] | 95.2% | 43.2% | 43.3%, 44.0%, 46.3% |
| random_b51 | 510 | 42.0% [26.9%, 57.1%] | 94.8% | 41.2% | 45.3%, 35.0%, 45.7% |
| upper | 2560 | 0.0% [0.0%, 0.0%] | 0.0% | 0.0% | 0.0%, 0.0%, 0.0% |

## Difficulty slices

Slice = number of lines in the reference solution before `####`: easy <= 3, medium 4-5, hard >= 6.

Exam questions per slice: easy 148, medium 112, hard 40

## Primary comparisons (2 of them, so each uses a 97.5% CI)

Difference = condition minus reference, in percentage points of strict exam accuracy.
**Primary CI (97.5%): two-level bootstrap**, resamples seeds and questions (cautious: tends to be too wide). Primary because the seed SD was above 1.5 points (Amendment 2). **Other CI (97.5%, reported only):** question bootstrap, bootstrap over the exam questions of the per-question difference averaged over seeds (10000 resamples).
Pre-registered rule (Amendment 1): a difference counts only if the primary CI excludes 0 **and** every seed's difference has the same sign.

### delight_b51 vs highest_grade_b51 (round 10)

| Slice | Questions | Difference | Primary CI | Other CI (reported only) | Per seed | Seeds agree? | Verdict |
|---|---:|---:|---|---|---|---|---|
| overall | 300 | +1.3 | -3.8 to +6.6 | -2.2 to +4.9 | +1.0, -0.7, +3.7 | no | no clear difference |
| easy | 148 | +0.2 | -7.4 to +8.1 | -5.0 to +5.6 | -2.7, -0.7, +4.1 | no | no clear difference |
| medium | 112 | +1.5 | -8.6 to +11.0 | -4.8 to +7.4 | +5.4, -4.5, +3.6 | no | no clear difference |
| hard | 40 | +5.0 | -5.8 to +17.5 | -1.7 to +12.5 | +2.5, +10.0, +2.5 | yes | no clear difference |

**Ship rule:** DOES NOT SHIP: delight_b51 is not clearly better than highest_grade_b51 overall (+1.3 points, 97.5% CI -3.8 to +6.6, per seed +1.0, -0.7, +3.7; 97.5% CI includes 0).

(A slice blocks shipping only if its verdict is **worse**.)

Plain reading: no clear difference between delight_b51 and highest_grade_b51 (97.5% CI includes 0): +1.3 points, 97.5% CI -3.8 to +6.6 (question-bootstrap CI -2.2 to +4.9); per seed: +1.0, -0.7, +3.7

### delight_b51 vs random_b51 (round 10)

| Slice | Questions | Difference | Primary CI | Other CI (reported only) | Per seed | Seeds agree? | Verdict |
|---|---:|---:|---|---|---|---|---|
| overall | 300 | +6.1 | -0.3 to +13.2 | +2.6 to +9.6 | +3.3, +11.3, +3.7 | yes | no clear difference |
| easy | 148 | +4.3 | -5.4 to +14.2 | -0.5 to +9.2 | -2.7, +10.8, +4.7 | no | no clear difference |
| medium | 112 | +8.0 | -2.4 to +17.9 | +1.8 to +14.3 | +10.7, +11.6, +1.8 | yes | no clear difference |
| hard | 40 | +7.5 | -2.5 to +19.2 | +2.5 to +14.2 | +5.0, +12.5, +5.0 | yes | no clear difference |

**Ship rule:** DOES NOT SHIP: delight_b51 is not clearly better than random_b51 overall (+6.1 points, 97.5% CI -0.3 to +13.2, per seed +3.3, +11.3, +3.7; 97.5% CI includes 0).

(A slice blocks shipping only if its verdict is **worse**.)

Plain reading: no clear difference between delight_b51 and random_b51 (97.5% CI includes 0): +6.1 points, 97.5% CI -0.3 to +13.2 (question-bootstrap CI +2.6 to +9.6); per seed: +3.3, +11.3, +3.7

