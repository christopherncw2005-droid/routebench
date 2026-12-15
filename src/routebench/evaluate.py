"""Offline evaluation.

1. Ask both model tiers every prompt once and grade the replies.
2. Train the learned router on the train split (label: did the small model get it right?)
   and choose its threshold with out-of-fold predictions.
3. Replay every strategy on the test split using the stored replies, so all four
   strategies are compared on exactly the same model outputs.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import store
from .dataset import Item
from .grading import grade
from .providers import ModelConfig, Response, make_provider
from .routers import Call, LearnedRouterModel, build_strategies, choose_threshold, make_router_model


def collect_responses(items: list[Item], configs: dict[str, ModelConfig], seed: int,
                      verbose: bool = True) -> dict[tuple[str, str], Call]:
    calls: dict[tuple[str, str], Call] = {}
    for tier, cfg in configs.items():
        provider = make_provider(cfg)
        for i, it in enumerate(items, 1):
            r: Response = provider.complete(it, seed)
            outcome, _ = grade(it, r.text, r.error)
            calls[(tier, it.id)] = Call(tier, r, outcome, cfg.cost(r.input_tokens, r.output_tokens))
            if verbose and cfg.backend != "simulated" and i % 25 == 0:
                print(f"  {tier}: {i}/{len(items)} prompts")
    return calls


def train_router(items: list[Item], calls: dict[tuple[str, str], Call], seed: int,
                 tolerance: float) -> tuple[LearnedRouterModel, dict]:
    train = [it for it in items if it.split == "train"]
    test = [it for it in items if it.split == "test"]

    def arrays(subset):
        sc = np.array([calls[("small", it.id)].outcome == "correct" for it in subset], dtype=int)
        lc = np.array([calls[("large", it.id)].outcome == "correct" for it in subset], dtype=int)
        scost = np.array([calls[("small", it.id)].cost_usd for it in subset])
        lcost = np.array([calls[("large", it.id)].cost_usd for it in subset])
        return sc, lc, scost, lcost

    X_train = [it.prompt for it in train]
    y_train, l_train, sc_train, lc_train = arrays(train)
    model = make_router_model(seed)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    p_oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    choice = choose_threshold(p_oof, y_train, l_train, sc_train, lc_train, tolerance)
    model.fit(X_train, y_train)
    router = LearnedRouterModel(model, choice["chosen"]["threshold"])

    y_test, *_ = arrays(test)
    p_test = router.p_small_ok([it.prompt for it in test])
    info = {
        "threshold": router.threshold,
        "tolerance": tolerance,
        "train_small_accuracy": float(y_train.mean()),
        "train_large_accuracy": float(l_train.mean()),
        "cv_auc": float(roc_auc_score(y_train, p_oof)) if len(set(y_train)) > 1 else None,
        "test_auc": float(roc_auc_score(y_test, p_test)) if len(set(y_test)) > 1 else None,
        "threshold_search": choice,
    }
    return router, info


def run_offline(items: list[Item], configs: dict[str, ModelConfig], con: sqlite3.Connection,
                run_id: str, seed: int, tolerance: float, artifacts_dir: Path) -> dict:
    store.clear_run(con, run_id)
    store.save_prompts(con, items)

    calls = collect_responses(items, configs, seed)
    con.executemany(
        "INSERT INTO responses VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        [(run_id, tier, configs[tier].name, pid, c.response.text, c.response.input_tokens,
          c.response.output_tokens, c.response.latency_ms, c.cost_usd, c.response.error, c.outcome,
          int(c.outcome in ("correct", "wrong_answer"))) for (tier, pid), c in calls.items()],
    )

    router, router_info = train_router(items, calls, seed, tolerance)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(router, artifacts_dir / f"router_{run_id}.joblib")

    def replay(tier: str, item: Item) -> Call:
        return calls[(tier, item.id)]

    rows = []
    for name, strategy in build_strategies(router).items():
        for it in items:
            if it.split != "test":
                continue
            o = strategy.run(it, replay)
            rows.append((run_id, name, it.id, o.route, o.final.tier, o.outcome, int(o.outcome == "correct"),
                         o.latency_ms, o.cost_usd, o.input_tokens, o.output_tokens))
    con.executemany("INSERT INTO strategy_results VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()

    info = {
        "seed": seed,
        "models": {t: {"name": c.name, "backend": c.backend, "price_input_per_m": c.price_input_per_m,
                       "price_output_per_m": c.price_output_per_m} for t, c in configs.items()},
        "n_prompts": len(items),
        "n_train": sum(it.split == "train" for it in items),
        "n_test": sum(it.split == "test" for it in items),
        "router": router_info,
    }
    store.save_run_info(con, run_id, info)
    return info


def summary_table(con: sqlite3.Connection, run_id: str) -> pd.DataFrame:
    """Strategy metrics with latency percentiles and comparisons against large_only."""
    df = store.query(con, "strategy_summary", run_id=run_id)
    lat = pd.read_sql_query("SELECT strategy, latency_ms FROM strategy_results WHERE run_id = ?", con,
                            params=(run_id,))
    pct = lat.groupby("strategy")["latency_ms"].quantile([0.5, 0.95]).unstack()
    pct.columns = ["p50_latency_ms", "p95_latency_ms"]
    df = df.merge(pct, left_on="strategy", right_index=True)
    base = df.set_index("strategy").loc["large_only"]
    df["quality_vs_large_pp"] = (df["quality"] - base["quality"]) * 100
    df["cost_saving_vs_large"] = 1 - df["cost_per_1k_requests"] / base["cost_per_1k_requests"]
    df["correct_per_dollar"] = df["quality"] / (df["cost_per_1k_requests"] / 1000)
    return df
