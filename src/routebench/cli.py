"""Command line interface: `routebench <command>`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from . import store
from .abtest import ABConfig, analyse, simulate
from .dataset import build_dataset, leakage_report, load_items, save_items, stratified_split
from .evaluate import run_offline, summary_table
from .providers import load_model_configs

ROOT = Path.cwd()
DEFAULTS = {
    "data": Path("data/eval_set.jsonl"),
    "config": Path("configs/models.toml"),
    "db": Path("runs/routebench.db"),
    "reports": Path("reports"),
}
DEFAULT_EXPERIMENTS = [
    ("router_vs_large", "large_only", "learned_router"),
    ("cascade_vs_large", "large_only", "cascade"),
]


def _print_table(df: pd.DataFrame) -> None:
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df.to_string(index=False))


def cmd_build_dataset(a) -> None:
    items = stratified_split(build_dataset(seed=a.seed), test_share=a.test_share, seed=a.seed)
    report = leakage_report(items)
    if report["exact_overlap"]:
        raise SystemExit(f"Leakage: {len(report['exact_overlap'])} test prompts also appear in train.")
    save_items(items, a.data)
    (a.data.parent / "leakage_report.json").write_text(json.dumps(report, indent=2))
    counts = pd.crosstab([pd.Series([i.category for i in items], name="category")],
                         pd.Series([i.split for i in items], name="split"))
    print(f"Wrote {len(items)} prompts to {a.data}")
    print(counts.to_string())
    print(f"Leakage check: 0 exact overlaps; near-duplicates (templated prompts): "
          f"{report['near_duplicates_by_category']}")


def cmd_evaluate(a) -> None:
    items = load_items(a.data)
    configs = load_model_configs(a.config)
    con = store.connect(a.db)
    print(f"Offline run '{a.run_id}': small={configs['small'].name} large={configs['large'].name}")
    info = run_offline(items, configs, con, a.run_id, a.seed, a.tolerance, a.db.parent / "artifacts")
    r = info["router"]
    print(f"Learned router: threshold {r['threshold']:.2f}, cross-validated AUC {r['cv_auc']:.3f}, "
          f"test AUC {r['test_auc']:.3f}")
    df = summary_table(con, a.run_id)
    cols = ["strategy", "n", "quality", "failure_rate", "cost_per_1k_requests", "p50_latency_ms",
            "p95_latency_ms", "quality_vs_large_pp", "cost_saving_vs_large"]
    _print_table(df[cols].round(3))


def _run_ab(a, experiment: str, control: str, treatment: str, con) -> dict:
    items = load_items(a.data)
    configs = load_model_configs(a.config)
    router_path = a.db.parent / "artifacts" / f"router_{a.run_id}.joblib"
    router = joblib.load(router_path) if router_path.exists() else None
    cfg = ABConfig(experiment=experiment, control=control, treatment=treatment, n_requests=a.requests,
                   n_users=a.users, margin=a.margin, seed=getattr(a, "ab_seed", a.seed))
    df = simulate(items, configs, router, cfg, con)
    result = analyse(df, cfg)
    store.save_ab_result(con, experiment, result)
    print(f"\nA/B test '{experiment}': {control} (control) vs {treatment} (treatment), {len(df):,} requests")
    print(f"Decision: {result['decision']}")
    for r in result["reasons"]:
        print(f"  - {r}")
    return result


def cmd_abtest(a) -> None:
    con = store.connect(a.db)
    store.load_run_info(con, a.run_id)
    name = a.experiment or f"{a.treatment}_vs_{a.control}"
    _run_ab(a, name, a.control, a.treatment, con)


def cmd_report(a) -> None:
    from .report import build_report
    con = store.connect(a.db)
    path = build_report(con, a.run_id, a.out)
    print(f"Report written to {path}")


def cmd_all(a) -> None:
    cmd_build_dataset(a)
    print()
    cmd_evaluate(a)
    con = store.connect(a.db)
    for name, control, treatment in DEFAULT_EXPERIMENTS:
        _run_ab(a, name, control, treatment, con)
    print()
    cmd_report(a)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="routebench", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, *, seed: int):
        sp.add_argument("--data", type=Path, default=DEFAULTS["data"], help="evaluation set (JSONL)")
        sp.add_argument("--config", type=Path, default=DEFAULTS["config"], help="model settings (TOML)")
        sp.add_argument("--db", type=Path, default=DEFAULTS["db"], help="SQLite results database")
        sp.add_argument("--run-id", default="main", help="name of the offline run")
        sp.add_argument("--seed", type=int, default=seed)

    sp = sub.add_parser("build-dataset", help="generate the evaluation set and train/test split")
    common(sp, seed=7)
    sp.add_argument("--test-share", type=float, default=0.4)
    sp.set_defaults(func=cmd_build_dataset)

    sp = sub.add_parser("evaluate", help="offline evaluation of all four strategies")
    common(sp, seed=7)
    sp.add_argument("--tolerance", type=float, default=0.01,
                    help="quality the learned router may give up vs large_only when choosing its threshold")
    sp.set_defaults(func=cmd_evaluate)

    sp = sub.add_parser("abtest", help="simulate an online A/B test between two strategies")
    common(sp, seed=11)
    sp.add_argument("--experiment", default=None)
    sp.add_argument("--control", default="large_only")
    sp.add_argument("--treatment", default="learned_router")
    sp.add_argument("--requests", type=int, default=20000)
    sp.add_argument("--users", type=int, default=4000)
    sp.add_argument("--margin", type=float, default=0.02, help="non-inferiority margin for quality")
    sp.set_defaults(func=cmd_abtest)

    sp = sub.add_parser("report", help="write charts and a markdown report")
    common(sp, seed=7)
    sp.add_argument("--out", type=Path, default=DEFAULTS["reports"])
    sp.set_defaults(func=cmd_report)

    sp = sub.add_parser("all", help="build dataset, evaluate, run both A/B tests and write the report")
    common(sp, seed=7)
    sp.add_argument("--test-share", type=float, default=0.4)
    sp.add_argument("--tolerance", type=float, default=0.01)
    sp.add_argument("--requests", type=int, default=20000)
    sp.add_argument("--users", type=int, default=4000)
    sp.add_argument("--margin", type=float, default=0.02)
    sp.add_argument("--ab-seed", type=int, default=11, help="seed for simulated A/B traffic")
    sp.add_argument("--out", type=Path, default=DEFAULTS["reports"])
    sp.set_defaults(func=cmd_all)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
