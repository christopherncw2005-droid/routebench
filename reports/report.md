# RouteBench report: run `main`

> **Simulated models.** This run used RouteBench's simulated backend, so the numbers show how the method behaves, not how any real model performs. Point `configs/models.toml` at real models to benchmark them.

## Setup

- Models: small = `sim-small` ($0.15/$0.6 per 1M input/output tokens), large = `sim-large` ($3.0/$15.0)
- Evaluation set: 360 prompts in 5 categories x 3 difficulty levels; 216 train / 144 test (stratified, no prompt appears in both)
- Learned router: logistic regression on TF-IDF and prompt-shape features; threshold 0.87 chosen on out-of-fold train predictions to stay within 1 point of large-only quality; AUC 0.72 (cross-validated), 0.79 (test)

## Offline results (test split)

![Quality against cost](figures/quality_vs_cost.png)

| Strategy | Quality | vs large only (95% CI) | Failure rate | Cost / 1k requests | Saving vs large | p50 latency | p95 latency | Answered by small |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Small only | 68.1% | -20.8 pts (-29.9 to -11.8) | 13.2% | $0.049 | 97% | 653 ms | 1,399 ms | 100% |
| Large only | 88.9% | baseline | 2.8% | $1.542 | 0% | 2,377 ms | 6,884 ms | 0% |
| Learned router | 86.8% | -2.1 pts (-4.9 to +0.0) | 2.8% | $1.194 | 23% | 2,025 ms | 6,258 ms | 33% |
| Cascade | 77.8% | -11.1 pts (-18.8 to -3.5) | 0.7% | $0.280 | 82% | 695 ms | 4,323 ms | 87% (rest escalated) |

![Outcomes by strategy](figures/outcomes_by_strategy.png)

## Failure analysis by category

![Quality by category](figures/quality_by_category.png)

Where the small model is enough, by category and difficulty (both models answered every prompt):

| Category | Difficulty | Small correct | Large correct | Only large correct | Both wrong |
|---|---|---:|---:|---:|---:|
| Classification | easy | 100% | 100% | 0% | 0% |
| Classification | medium | 88% | 96% | 12% | 0% |
| Classification | hard | 68% | 80% | 28% | 4% |
| Extraction | easy | 92% | 96% | 4% | 4% |
| Extraction | medium | 72% | 92% | 28% | 0% |
| Extraction | hard | 60% | 92% | 36% | 4% |
| Factual QA | easy | 93% | 80% | 7% | 0% |
| Factual QA | medium | 93% | 93% | 7% | 0% |
| Factual QA | hard | 40% | 67% | 33% | 27% |
| Math | easy | 97% | 100% | 3% | 0% |
| Math | medium | 67% | 97% | 33% | 0% |
| Math | hard | 33% | 77% | 53% | 13% |
| Reasoning | easy | 84% | 96% | 16% | 0% |
| Reasoning | medium | 48% | 76% | 36% | 16% |
| Reasoning | hard | 20% | 64% | 48% | 32% |

## Simulated online A/B tests

![A/B test results](figures/ab_tests.png)

### Cascade vs Large only: **DO NOT SHIP**

20,000 requests from 4,000 simulated users, split by user (2,031 control / 1,943 treatment users; SRM p = 0.16). Non-inferiority margin 2 points.

- Quality is not shown to be within the 2-point non-inferiority margin (diff -6.3 pts, 95% CI -7.2 to -5.3).
- Cost per request changes by -81% (significant).
- Failure-rate guardrail: pass (diff -3.02 pts, upper bound -2.63, limit +1).
- p95 latency guardrail: pass (ratio 0.76, 95% CI 0.73-0.80, limit 1.25).

| Category | Requests | Control quality | Treatment quality | Diff (95% CI) | Cost saving |
|---|---:|---:|---:|---:|---:|
| Classification | 6,115 | 91.7% | 89.9% | -1.8 pts (-3.3 to -0.4) | 85% |
| Extraction | 4,998 | 91.7% | 85.5% | -6.2 pts (-7.9 to -4.4) | 83% |
| Factual QA | 3,938 | 87.2% | 81.6% | -5.7 pts (-8.0 to -3.4) | 80% |
| Math | 2,973 | 89.9% | 77.8% | -12.1 pts (-14.7 to -9.5) | 75% |
| Reasoning | 1,976 | 84.0% | 71.4% | -12.6 pts (-16.2 to -9.0) | 71% |

### Learned router vs Large only: **DO NOT SHIP**

20,000 requests from 4,000 simulated users, split by user (2,026 control / 1,948 treatment users; SRM p = 0.22). Non-inferiority margin 2 points.

- Quality is not shown to be within the 2-point non-inferiority margin (diff -1.3 pts, 95% CI -2.2 to -0.4).
- Cost per request changes by -29% (significant).
- Failure-rate guardrail: BREACHED (diff +1.73 pts, upper bound +2.30, limit +1).
- p95 latency guardrail: pass (ratio 0.95, 95% CI 0.93-0.99, limit 1.25).

| Category | Requests | Control quality | Treatment quality | Diff (95% CI) | Cost saving |
|---|---:|---:|---:|---:|---:|
| Classification | 6,115 | 89.7% | 87.9% | -1.7 pts (-3.3 to -0.2) | 56% |
| Extraction | 4,998 | 91.3% | 90.8% | -0.4 pts (-2.0 to +1.2) | 19% |
| Factual QA | 3,938 | 86.9% | 82.5% | -4.4 pts (-6.6 to -2.1) | 20% |
| Math | 2,973 | 87.9% | 87.8% | -0.1 pts (-2.4 to +2.3) | 17% |
| Reasoning | 1,976 | 83.5% | 85.2% | +1.7 pts (-1.5 to +4.9) | 5% |

