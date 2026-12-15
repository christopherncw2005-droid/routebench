"""Static report: PNG charts plus a markdown summary (reports/report.md)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import store  # noqa: E402
from .evaluate import summary_table  # noqa: E402
from .routers import STRATEGIES  # noqa: E402
from .stats import paired_bootstrap_diff  # noqa: E402

# Validated categorical slots (fixed order: identity follows the strategy, never its rank)
COLORS = {"small_only": "#257de0", "large_only": "#f47230", "learned_router": "#00b894", "cascade": "#f2a600"}
# Outcomes use hues the strategies don't, so blue/orange/aqua/yellow always mean a strategy.
# "Correct" is a receding gray so the failure segments carry the chart.
OUTCOME_COLORS = {"correct": "#c4c4c4", "wrong_answer": "#6a4ce2", "invalid_format": "#ee7fac",
                  "provider_error": "#ec4647"}
LABELS = {"small_only": "Small only", "large_only": "Large only", "learned_router": "Learned router",
          "cascade": "Cascade"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CATEGORY_LABELS = {"classification": "Classification", "extraction": "Extraction", "factual_qa": "Factual QA",
                   "math": "Math", "reasoning": "Reasoning"}


def _style() -> None:
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
        "ytick.color": TEXT2, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": TEXT,
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
        "figure.facecolor": "white",
    })


def _offline_cis(con: sqlite3.Connection, run_id: str) -> dict[str, dict]:
    df = pd.read_sql_query("SELECT strategy, prompt_id, correct FROM strategy_results WHERE run_id = ?", con,
                           params=(run_id,))
    wide = df.pivot(index="prompt_id", columns="strategy", values="correct")
    out = {}
    for s in wide.columns:
        out[s] = paired_bootstrap_diff(wide["large_only"].to_numpy(), wide[s].to_numpy(), seed=1)
        # interval for the level itself (same resampling idea, against zero)
        lvl = paired_bootstrap_diff(np.zeros(len(wide)), wide[s].to_numpy(), seed=1)
        out[s]["level_low"], out[s]["level_high"] = lvl["ci_low"], lvl["ci_high"]
    return out


def chart_frontier(summary: pd.DataFrame, cis: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for _, r in summary.iterrows():
        s = r["strategy"]
        ci = cis[s]
        ax.errorbar(r["cost_per_1k_requests"], r["quality"] * 100,
                    yerr=[[r["quality"] * 100 - ci["level_low"] * 100], [ci["level_high"] * 100 - r["quality"] * 100]],
                    fmt="o", ms=9, color=COLORS[s], ecolor=COLORS[s], elinewidth=2, capsize=0,
                    markeredgecolor="white", markeredgewidth=2, zorder=3)
        left = s == "learned_router"   # sits just left of large_only, so label it on its left side
        ax.annotate(f"{LABELS[s]}\n{r['quality'] * 100:.1f}% at ${r['cost_per_1k_requests']:.2f}",
                    (r["cost_per_1k_requests"], r["quality"] * 100), xytext=(-10 if left else 10, 0),
                    textcoords="offset points", fontsize=9, color=TEXT, va="center",
                    ha="right" if left else "left")
    ax.set_xscale("log")
    ax.set_xlabel("Cost per 1,000 requests (USD, log scale)")
    ax.set_ylabel("Answers correct (%)")
    ax.set_title("Quality against cost on the held-out test set", pad=24)
    ax.text(0, 1.03, "Up and to the left is better. Vertical bars show 95% bootstrap intervals.",
            transform=ax.transAxes, color=TEXT2, fontsize=9)
    lo = summary["cost_per_1k_requests"].min() / 1.8
    hi = summary["cost_per_1k_requests"].max() * 4
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:g}"))
    fig.savefig(path)
    plt.close(fig)


def chart_categories(cat: pd.DataFrame, path: Path) -> None:
    cats = sorted(cat["category"].unique())
    strategies = [s for s in STRATEGIES if s in set(cat["strategy"])]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    width = 0.19
    x = np.arange(len(cats))
    for i, s in enumerate(strategies):
        vals = [cat[(cat.strategy == s) & (cat.category == c)]["quality"].iloc[0] * 100 for c in cats]
        ax.bar(x + (i - (len(strategies) - 1) / 2) * width, vals, width * 0.88, color=COLORS[s], label=LABELS[s],
               zorder=3)
    ax.set_xticks(x, [CATEGORY_LABELS[c] for c in cats])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Answers correct (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Quality by prompt category")
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, 1.0), fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    fig.savefig(path)
    plt.close(fig)


def chart_outcomes(con: sqlite3.Connection, run_id: str, path: Path) -> None:
    df = pd.read_sql_query("SELECT strategy, outcome, COUNT(*) n FROM strategy_results WHERE run_id = ? "
                           "GROUP BY strategy, outcome", con, params=(run_id,))
    wide = df.pivot(index="strategy", columns="outcome", values="n").fillna(0)
    wide = wide.div(wide.sum(axis=1), axis=0) * 100
    order = [s for s in reversed(STRATEGIES) if s in wide.index]
    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    left = np.zeros(len(order))
    for o in ["correct", "wrong_answer", "invalid_format", "provider_error"]:
        vals = wide.reindex(order)[o].to_numpy() if o in wide else np.zeros(len(order))
        ax.barh(order, vals, left=left, color=OUTCOME_COLORS[o], height=0.55, edgecolor="white", linewidth=1.5,
                label=o.replace("_", " ").capitalize(), zorder=3)
        for y, (v, l0) in enumerate(zip(vals, left)):
            if v >= 6:
                ax.text(l0 + v / 2, y, f"{v:.0f}%", ha="center", va="center", fontsize=8.5,
                        color="white" if o == "wrong_answer" else TEXT)
        left += vals
    ax.set_yticks(range(len(order)), [LABELS[s] for s in order])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of test prompts (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("What users would receive, by strategy", pad=10)
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.28), fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def chart_ab(results: dict[str, dict], path: Path) -> None:
    exps = list(results)
    panels = [
        ("Quality (pts)", lambda r: (r["quality"]["diff"] * 100, r["quality"]["ci_low"] * 100,
                                     r["quality"]["ci_high"] * 100), lambda r: -r["config"]["margin"] * 100,
         "margin"),
        ("Cost per request (%)", lambda r: (r["cost_per_request"]["relative_change"] * 100,
                                            r["cost_per_request"]["ci_low"] / r["cost_per_request"]["mean_control"] * 100,
                                            r["cost_per_request"]["ci_high"] / r["cost_per_request"]["mean_control"] * 100),
         None, None),
        ("Failure rate (pts)", lambda r: (r["failure_rate"]["diff"] * 100, r["failure_rate"]["ci_low"] * 100,
                                          r["failure_rate"]["ci_high"] * 100),
         lambda r: r["config"]["failure_guardrail"] * 100, "limit"),
        ("p95 latency (%)", lambda r: ((r["p95_latency"]["ratio"] - 1) * 100, (r["p95_latency"]["ci_low"] - 1) * 100,
                                       (r["p95_latency"]["ci_high"] - 1) * 100),
         lambda r: (r["config"]["latency_guardrail_ratio"] - 1) * 100, "limit"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.2 + 0.45 * len(exps)), sharey=True)
    ys = np.arange(len(exps))
    for ax, (title, fn, ref, ref_label) in zip(axes, panels):
        for y, e in zip(ys, exps):
            r = results[e]
            v, lo, hi = fn(r)
            col = COLORS.get(r["config"]["treatment"], TEXT)
            ax.plot([lo, hi], [y, y], color=col, lw=2.5, solid_capstyle="round", zorder=3)
            ax.plot(v, y, "o", ms=9, color=col, markeredgecolor="white", markeredgewidth=2, zorder=4)
        ax.axvline(0, color=TEXT2, lw=1, zorder=2)
        if ref is not None:
            rv = ref(results[exps[0]])
            ax.axvline(rv, color=TEXT2, lw=1, ls=(0, (3, 3)), zorder=2)
            ax.text(rv, len(exps) - 0.45, f" {ref_label}", color=TEXT2, fontsize=8, va="bottom")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.6, len(exps) - 0.2)
    labels = [f"{LABELS[results[e]['config']['treatment']]}\nvs {LABELS[results[e]['config']['control']]}\n"
              f"→ {results[e]['decision']}" for e in exps]
    axes[0].set_yticks(ys, labels, fontsize=9)
    fig.suptitle("A/B tests: treatment minus control, with 95% intervals", x=0.01, ha="left",
                 fontweight="bold", color=TEXT, y=1.04)
    fig.savefig(path)
    plt.close(fig)


def _pct(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%"


def build_report(con: sqlite3.Connection, run_id: str, out_dir: Path) -> Path:
    _style()
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    info = store.load_run_info(con, run_id)
    summary = summary_table(con, run_id)
    summary["order"] = summary["strategy"].map(STRATEGIES.index)
    summary = summary.sort_values("order")
    cis = _offline_cis(con, run_id)
    cat = store.query(con, "category_breakdown", run_id=run_id)
    gap = store.query(con, "model_gap", run_id=run_id)
    ab = store.load_ab_results(con)

    chart_frontier(summary, cis, fig_dir / "quality_vs_cost.png")
    chart_categories(cat, fig_dir / "quality_by_category.png")
    chart_outcomes(con, run_id, fig_dir / "outcomes_by_strategy.png")
    if ab:
        chart_ab(ab, fig_dir / "ab_tests.png")

    simulated = any(m["backend"] == "simulated" for m in info["models"].values())
    r = info["router"]
    lines = [f"# RouteBench report: run `{run_id}`", ""]
    if simulated:
        lines += ["> **Simulated models.** This run used RouteBench's simulated backend, so the numbers show how the "
                  "method behaves, not how any real model performs. Point `configs/models.toml` at real models "
                  "to benchmark them.", ""]
    lines += [
        "## Setup", "",
        f"- Models: small = `{info['models']['small']['name']}` "
        f"(${info['models']['small']['price_input_per_m']}/${info['models']['small']['price_output_per_m']} per 1M "
        f"input/output tokens), large = `{info['models']['large']['name']}` "
        f"(${info['models']['large']['price_input_per_m']}/${info['models']['large']['price_output_per_m']})",
        f"- Evaluation set: {info['n_prompts']} prompts in 5 categories x 3 difficulty levels; "
        f"{info['n_train']} train / {info['n_test']} test (stratified, no prompt appears in both)",
        f"- Learned router: logistic regression on TF-IDF and prompt-shape features; threshold "
        f"{r['threshold']:.2f} chosen on out-of-fold train predictions to stay within "
        f"{r['tolerance'] * 100:.0f} point of large-only quality; AUC {r['cv_auc']:.2f} (cross-validated), "
        f"{r['test_auc']:.2f} (test)",
        "",
        "## Offline results (test split)", "",
        "![Quality against cost](figures/quality_vs_cost.png)", "",
        "| Strategy | Quality | vs large only (95% CI) | Failure rate | Cost / 1k requests | Saving vs large | "
        "p50 latency | p95 latency | Answered by small |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, s in summary.iterrows():
        ci = cis[s["strategy"]]
        vs = ("baseline" if s["strategy"] == "large_only" else
              f"{ci['diff'] * 100:+.1f} pts ({ci['ci_low'] * 100:+.1f} to {ci['ci_high'] * 100:+.1f})")
        lines.append(
            f"| {LABELS[s['strategy']]} | {_pct(s['quality'])} | {vs} | {_pct(s['failure_rate'])} | "
            f"${s['cost_per_1k_requests']:.3f} | {_pct(s['cost_saving_vs_large'], 0)} | "
            f"{s['p50_latency_ms']:,.0f} ms | {s['p95_latency_ms']:,.0f} ms | "
            f"{_pct(s['share_small_only'], 0)}{' (rest escalated)' if s['strategy'] == 'cascade' else ''} |")
    lines += ["", "![Outcomes by strategy](figures/outcomes_by_strategy.png)", "",
              "## Failure analysis by category", "",
              "![Quality by category](figures/quality_by_category.png)", "",
              "Where the small model is enough, by category and difficulty (both models answered every prompt):", "",
              "| Category | Difficulty | Small correct | Large correct | Only large correct | Both wrong |",
              "|---|---|---:|---:|---:|---:|"]
    for _, g in gap.iterrows():
        lines.append(f"| {CATEGORY_LABELS[g['category']]} | {g['difficulty']} | {_pct(g['small_quality'], 0)} | "
                     f"{_pct(g['large_quality'], 0)} | {_pct(g['small_fail_large_ok'], 0)} | {_pct(g['both_fail'], 0)} |")
    if ab:
        lines += ["", "## Simulated online A/B tests", "",
                  "![A/B test results](figures/ab_tests.png)", ""]
        for name, res in ab.items():
            c = res["config"]
            q, cost = res["quality"], res["cost_per_request"]
            lines += [f"### {LABELS[c['treatment']]} vs {LABELS[c['control']]}: **{res['decision']}**", "",
                      f"{c['n_requests']:,} requests from {c['n_users']:,} simulated users, split by user "
                      f"({res['srm']['n_control']:,} control / {res['srm']['n_treatment']:,} treatment users; "
                      f"SRM p = {res['srm']['p_value']:.2f}). Non-inferiority margin {c['margin'] * 100:.0f} points.", ""]
            lines += [f"- {reason}" for reason in res["reasons"]]
            lines += ["", "| Category | Requests | Control quality | Treatment quality | Diff (95% CI) | Cost saving |",
                      "|---|---:|---:|---:|---:|---:|"]
            for b in res["by_category"]:
                lines.append(f"| {CATEGORY_LABELS[b['category']]} | {b['n']:,} | {_pct(b['quality_control'])} | "
                             f"{_pct(b['quality_treatment'])} | {b['diff'] * 100:+.1f} pts ({b['ci_low'] * 100:+.1f} "
                             f"to {b['ci_high'] * 100:+.1f}) | {_pct(b['cost_saving'], 0)} |")
            lines.append("")
    path = out_dir / "report.md"
    path.write_text("\n".join(lines) + "\n")
    return path
