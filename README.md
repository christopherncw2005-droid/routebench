# RouteBench

**Which LLM routing strategy gives the best answer quality for the money?**

RouteBench compares four ways of routing prompts between a cheap "small" model and a strong "large" model. It measures each one on answer quality, cost, latency, token usage and failure rate, first offline on a held-out evaluation set and then in a simulated online A/B test with proper statistics and guardrails.

Python and SQL (SQLite). No API key needed: a built-in simulated backend runs the whole pipeline. Point the config at any OpenAI-compatible API to benchmark real models.

> **About the numbers below.** They come from the simulated backend, so they show how the method behaves, not how any real model performs. The simulator's model "skills", prices and latencies are set in [`configs/models.toml`](configs/models.toml).

![Quality against cost](reports/figures/quality_vs_cost.png)

## Findings (simulated run)

| Strategy | Quality | vs large only (95% CI) | Cost / 1k requests | Saving | p95 latency |
|---|---:|---:|---:|---:|---:|
| Small only | 68.1% | -20.8 pts (-29.9 to -11.8) | $0.049 | 97% | 1,399 ms |
| Large only | 88.9% | baseline | $1.542 | 0% | 6,884 ms |
| Learned router | 86.8% | -2.1 pts (-4.9 to +0.0) | $1.194 | 23% | 6,258 ms |
| Cascade | 77.8% | -11.1 pts (-18.8 to -3.5) | $0.280 | 82% | 4,323 ms |

- **The cascade is cheap but leaks quality.** It escalates only when the small model's reply is badly formatted or the call fails. That catches broken output (its failure rate is the lowest of the four) but not answers that are well formatted and wrong, which make up 22% of what it returns. Format checks are not a substitute for a quality signal.
- **The learned router keeps most of the quality.** A logistic-regression classifier reads each prompt and predicts whether the small model will get it right (test AUC 0.79). At its tuned threshold it sends a third of prompts to the small model, saving 23% offline with a quality drop whose interval just reaches zero.
- **The A/B tests stopped both from shipping.** Over 20,000 simulated requests, the router cut cost by 29% and lost 1.3 points of quality, but its failure rate rose by 1.7 points, breaching the 1-point guardrail. The cascade cut cost by 81% but lost 6.3 points, far outside the 2-point non-inferiority margin.
- **Where the savings are.** By category, the router saved 56% on support-ticket classification for a 1.7-point quality drop, while factual questions lost 4.4 points. A category-aware policy (route classification small, keep factual QA on the large model) is the obvious next experiment.

![A/B test results](reports/figures/ab_tests.png)

The full report, with category and difficulty breakdowns, is in [`reports/report.md`](reports/report.md).

## How it works

```mermaid
flowchart LR
    A[Evaluation set<br/>360 prompts, 5 categories x 3 levels] --> B[Stratified train / test split<br/>+ leakage check]
    B --> C[Both models answer<br/>every prompt once]
    C --> D[Grade replies<br/>correct / wrong / invalid / error]
    D --> E[Train learned router<br/>on train split]
    D --> F[Replay 4 strategies<br/>on test split]
    E --> F
    F --> G[(SQLite)]
    G --> H[A/B simulator<br/>live calls, hashed users]
    G --> I[SQL analysis, report,<br/>Streamlit dashboard]
    H --> I
```

### The four strategies

| Strategy | Rule | Why it is in the comparison |
|---|---|---|
| `small_only` | Always the small model | Cost floor |
| `large_only` | Always the large model | Quality ceiling and the usual production default |
| `learned_router` | Classifier predicts whether the small model will be right; confident prompts go small | A routing decision made before any model is called |
| `cascade` | Small model first; escalate to large if the reply fails the format check or the call errors | Pays for two calls on escalation, but only when needed |

No strategy ever sees the reference answer, so each could run in production as written.

### Evaluation set

360 prompts, generated deterministically from code ([`src/routebench/dataset.py`](src/routebench/dataset.py)), across five categories at three difficulty levels:

| Category | Example | Graded as |
|---|---|---|
| Math | multi-step price and stock calculations | number, with tolerance |
| Extraction | pull order ID, customer, quantity and total out of a message with distracting numbers | JSON, every key checked |
| Classification | route a customer-support ticket (billing, delivery, technical, account) | one label |
| Factual QA | short general-knowledge questions, hand-written | match against accepted aliases |
| Reasoning | weekday arithmetic and ordering puzzles | one label |

Each reply gets two separate checks. A **format check** never looks at the answer key, so the cascade can use it in production. **Grading** then compares the reply with the reference. Every reply ends up as `correct`, `wrong_answer`, `invalid_format` or `provider_error`.

The split is stratified by category and difficulty (60/40). A leakage check fails the build if any test prompt also appears in train, and it reports near-duplicates (character 5-gram Jaccard ≥ 0.9) so templated overlap is visible rather than hidden.

### Metrics

- **Quality**: share of answers graded correct.
- **Failure rate**: share of replies that are badly formatted or errored, the failures a user actually sees.
- **Cost**: tokens times the configured price per million tokens, reported per 1,000 requests and per correct answer.
- **Latency**: p50 and p95. A cascade's latency includes both calls when it escalates.
- **Tokens**: average input and output tokens per request.

Offline comparisons with large-only use a paired bootstrap over the same test prompts.

### A/B testing method

- **Assignment**: users, not requests, are randomised by hashing `experiment:user_id`, so a user always sees the same arm.
- **Sample ratio mismatch**: a chi-square test on users per arm, the unit of randomisation. Checking request counts would raise false alarms, because one user's requests all land in the same arm.
- **Primary metric**: quality, using a **non-inferiority** test. A cheaper strategy may be slightly worse, but not by more than the margin (default 2 points).
- **Secondary metric**: cost per request, using a Welch t-test.
- **Guardrails**: the failure rate may rise by at most 1 point, and p95 latency by at most 25% (bootstrap interval on the ratio). Each guardrail is judged on its confidence interval, not the point estimate.
- **Decision**:
  - `SHIP` only if quality is non-inferior, cost is significantly lower and both guardrails pass.
  - `DO NOT SHIP` if quality is clearly worse than the margin or a guardrail is clearly breached.
  - `INCONCLUSIVE` otherwise, together with the sample size needed to decide.

The router's threshold is tuned to stay within 1 point of large-only on out-of-fold training predictions. That is deliberately tighter than the A/B margin, leaving room for noise.

## Quickstart

```bash
git clone https://github.com/christopherncw2005-droid/routebench.git
cd routebench
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dashboard,dev]"

routebench all                       # dataset -> offline evaluation -> 2 A/B tests -> report (about 10 s)
streamlit run app/dashboard.py       # interactive dashboard
pytest                               # 27 tests
```

You can also run the steps one at a time:

```bash
routebench build-dataset
routebench evaluate --tolerance 0.01
routebench abtest --control large_only --treatment learned_router --requests 20000 --margin 0.02
routebench report
```

### Benchmark real models

Edit [`configs/models.toml`](configs/models.toml): set `backend = "openai"` for both tiers, then choose `base_url`, `model` and prices. Any OpenAI-compatible API works, including OpenAI, OpenRouter, Groq, Together and a local Ollama server (`http://localhost:11434/v1`, no key needed). Then run:

```bash
export OPENAI_API_KEY=...
routebench evaluate --run-id real
routebench report --run-id real
```

The offline run makes 2 x 360 calls. For real models, keep A/B runs small (`--requests 500`): each request is a live call.

## Project layout

```
configs/models.toml          model tiers: backend, prices, simulator settings
src/routebench/
  dataset.py                 evaluation set, stratified split, leakage checks
  grading.py                 format checks and graders
  providers.py               simulated and OpenAI-compatible backends
  routers.py                 the four strategies and the learned router
  evaluate.py                offline evaluation and router training
  abtest.py                  online A/B simulator and decision rules
  stats.py                   proportion and Welch tests, bootstrap, SRM, sample size
  report.py                  charts and markdown report
  cli.py                     `routebench` command
sql/                         schema and analysis queries (strategy summary, categories, failures, model gap)
app/dashboard.py             Streamlit dashboard
data/eval_set.jsonl          the generated evaluation set (with split labels)
reports/                     latest report and figures
tests/                       pytest suite
```

## Limitations and next steps

- **Simulated models.** The simulator decides correctness from per-category skill settings; it does not generate language. The pipeline, graders and statistics are real, but the headline numbers are only as realistic as the config. A run on real models is the next step.
- **Templated prompts.** Most of the evaluation set is generated from templates, so train and test prompts can look alike (see `data/leakage_report.json`). This flatters the learned router. Splitting by template, or adding hand-written prompts, would give a harder test.
- **Request-level statistics.** The A/B analysis treats requests as independent. That holds in the simulator, where users don't differ, but real users do, and cluster-robust or user-level analysis would be needed.
- **Next experiments.** Combine the router with the cascade's format check, so a small-model reply that fails the check is escalated; this targets the failure-rate breach. Also try a category-aware policy, and an LLM-as-judge grader for open-ended prompts.

## License

MIT
