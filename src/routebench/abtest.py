"""Online A/B testing simulator.

Simulated users send requests drawn from a production-like traffic mix. Each user is
assigned to control or treatment by hashing their id (so a user always sees the same arm),
and every request is answered live by the arm's routing strategy with fresh model calls.

The analysis then answers one question: should the treatment replace the control?

* Sample ratio mismatch (SRM) check: did assignment split users as designed?
* Primary metric, answer quality: a non-inferiority test. A cheaper strategy is allowed to
  be slightly worse, but not by more than the margin (default 2 percentage points).
* Secondary metric, cost per request: Welch t-test and interval.
* Guardrails: failure rate must not rise by more than 1 point; p95 latency must not rise by
  more than 25%. Each is judged on its confidence interval, not its point estimate.
"""

from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .dataset import Item
from .grading import grade
from .providers import ModelConfig, make_provider, stable_seed
from .routers import Call, LearnedRouterModel, build_strategies
from .stats import (bootstrap_quantile_ratio, sample_size_noninferiority, srm_check, two_proportion_test,
                    welch_test)

DEFAULT_MIX = {"classification": 0.30, "extraction": 0.25, "factual_qa": 0.20, "math": 0.15, "reasoning": 0.10}


@dataclass
class ABConfig:
    experiment: str
    control: str = "large_only"
    treatment: str = "learned_router"
    n_requests: int = 20000
    n_users: int = 4000
    treatment_share: float = 0.5
    margin: float = 0.02                    # non-inferiority margin on quality (absolute)
    alpha: float = 0.05
    failure_guardrail: float = 0.01         # max allowed rise in failure rate (absolute)
    latency_guardrail_ratio: float = 1.25   # max allowed p95 latency ratio (treatment / control)
    seed: int = 11
    mix: dict = field(default_factory=lambda: dict(DEFAULT_MIX))


def assign_arm(experiment: str, user_id: str, treatment_share: float = 0.5) -> str:
    bucket = int(hashlib.sha256(f"{experiment}:{user_id}".encode()).hexdigest(), 16) % 10_000
    return "treatment" if bucket < treatment_share * 10_000 else "control"


def simulate(items: list[Item], configs: dict[str, ModelConfig], router: LearnedRouterModel | None,
             cfg: ABConfig, con: sqlite3.Connection) -> pd.DataFrame:
    pool = [it for it in items if it.split == "test"]
    by_cat = {c: [it for it in pool if it.category == c] for c in cfg.mix}
    cats = [c for c in cfg.mix if by_cat[c]]
    weights = np.array([cfg.mix[c] for c in cats], float)
    weights /= weights.sum()

    providers = {tier: make_provider(c) for tier, c in configs.items()}
    strategies = build_strategies(router)
    for name in (cfg.control, cfg.treatment):
        if name not in strategies:
            raise SystemExit(f"Unknown strategy {name!r}. Choose from: {', '.join(strategies)}")

    rng = np.random.default_rng(cfg.seed)
    rows = []
    for req in range(cfg.n_requests):
        user = f"u{rng.integers(cfg.n_users):05d}"
        arm = assign_arm(cfg.experiment, user, cfg.treatment_share)
        strategy_name = cfg.treatment if arm == "treatment" else cfg.control
        cat = cats[rng.choice(len(cats), p=weights)]
        item = by_cat[cat][rng.integers(len(by_cat[cat]))]
        call_seed = stable_seed("ab", cfg.experiment, req)

        def live(tier: str, it: Item, _seed=call_seed) -> Call:
            r = providers[tier].complete(it, _seed)
            outcome, _ = grade(it, r.text, r.error)
            return Call(tier, r, outcome, configs[tier].cost(r.input_tokens, r.output_tokens))

        o = strategies[strategy_name].run(item, live)
        rows.append((cfg.experiment, req, user, arm, strategy_name, item.id, o.route, o.outcome,
                     int(o.outcome == "correct"), o.latency_ms, o.cost_usd, o.input_tokens, o.output_tokens))

    con.execute("DELETE FROM ab_requests WHERE experiment = ?", (cfg.experiment,))
    con.executemany("INSERT INTO ab_requests VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    return load_requests(con, cfg.experiment)


def load_requests(con: sqlite3.Connection, experiment: str) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT r.*, p.category, p.difficulty FROM ab_requests r JOIN prompts p ON p.id = r.prompt_id "
        "WHERE r.experiment = ?", con, params=(experiment,))


def analyse(df: pd.DataFrame, cfg: ABConfig) -> dict:
    c, t = df[df.arm == "control"], df[df.arm == "treatment"]
    # SRM is checked on users, the unit of randomisation. Checking request counts instead would
    # flag false mismatches, because requests from the same user always land in the same arm.
    srm = srm_check(c.user_id.nunique(), t.user_id.nunique(), cfg.treatment_share)
    srm["requests_control"], srm["requests_treatment"] = len(c), len(t)

    quality = two_proportion_test(int(c.correct.sum()), len(c), int(t.correct.sum()), len(t),
                                  cfg.alpha, margin=cfg.margin)
    cost = welch_test(c.cost_usd.to_numpy(), t.cost_usd.to_numpy(), cfg.alpha)
    mean_latency = welch_test(c.latency_ms.to_numpy(), t.latency_ms.to_numpy(), cfg.alpha)
    p95 = bootstrap_quantile_ratio(c.latency_ms.to_numpy(), t.latency_ms.to_numpy(), 0.95, seed=cfg.seed)
    fail_c = c.outcome.isin(["invalid_format", "provider_error"])
    fail_t = t.outcome.isin(["invalid_format", "provider_error"])
    failures = two_proportion_test(int(fail_c.sum()), len(c), int(fail_t.sum()), len(t), cfg.alpha)

    by_category = []
    for cat, g in df.groupby("category"):
        gc, gt = g[g.arm == "control"], g[g.arm == "treatment"]
        if len(gc) and len(gt):
            r = two_proportion_test(int(gc.correct.sum()), len(gc), int(gt.correct.sum()), len(gt), cfg.alpha)
            by_category.append({"category": cat, "n": len(g), "quality_control": r.p_control,
                                "quality_treatment": r.p_treatment, "diff": r.diff, "ci_low": r.ci_low,
                                "ci_high": r.ci_high,
                                "cost_saving": 1 - gt.cost_usd.mean() / gc.cost_usd.mean()})

    needed = sample_size_noninferiority(quality.p_control, cfg.margin, cfg.alpha)

    # ---- decision
    reasons = []
    quality_ok = quality.p_noninferiority is not None and quality.p_noninferiority < cfg.alpha
    quality_bad = quality.ci_high < -cfg.margin
    cost_better = cost.ci_high < 0
    fail_pass, fail_breach = failures.ci_high <= cfg.failure_guardrail, failures.ci_low > cfg.failure_guardrail
    lat_pass, lat_breach = p95["ci_high"] <= cfg.latency_guardrail_ratio, p95["ci_low"] > cfg.latency_guardrail_ratio

    if srm["mismatch"]:
        decision = "INVALID"
        reasons.append("Traffic split does not match the design (SRM); fix assignment before reading results.")
    else:
        reasons.append(
            f"Quality {'is' if quality_ok else 'is not shown to be'} within the {cfg.margin * 100:.0f}-point "
            f"non-inferiority margin (diff {quality.diff * 100:+.1f} pts, 95% CI "
            f"{quality.ci_low * 100:+.1f} to {quality.ci_high * 100:+.1f}).")
        reasons.append(f"Cost per request changes by {cost.relative_change * 100:+.0f}% "
                       f"({'significant' if cost_better else 'not a significant saving'}).")
        reasons.append(f"Failure-rate guardrail: {'pass' if fail_pass else 'BREACHED' if fail_breach else 'unclear'} "
                       f"(diff {failures.diff * 100:+.2f} pts, upper bound {failures.ci_high * 100:+.2f}, "
                       f"limit +{cfg.failure_guardrail * 100:.0f}).")
        reasons.append(f"p95 latency guardrail: {'pass' if lat_pass else 'BREACHED' if lat_breach else 'unclear'} "
                       f"(ratio {p95['ratio']:.2f}, 95% CI {p95['ci_low']:.2f}-{p95['ci_high']:.2f}, "
                       f"limit {cfg.latency_guardrail_ratio:.2f}).")
        if quality_bad or fail_breach or lat_breach:
            decision = "DO NOT SHIP"
        elif quality_ok and cost_better and fail_pass and lat_pass:
            decision = "SHIP"
        else:
            decision = "INCONCLUSIVE"
            reasons.append(f"About {needed:,} requests per arm are needed to show non-inferiority at this margin "
                           f"if there is no true difference.")

    return {
        "config": asdict(cfg),
        "decision": decision,
        "reasons": reasons,
        "srm": srm,
        "quality": quality.as_dict(),
        "cost_per_request": cost.as_dict(),
        "mean_latency_ms": mean_latency.as_dict(),
        "p95_latency": p95,
        "failure_rate": failures.as_dict(),
        "by_category": by_category,
        "required_n_per_arm": needed,
        "treatment_route_mix": t.route.value_counts(normalize=True).round(4).to_dict(),
    }
