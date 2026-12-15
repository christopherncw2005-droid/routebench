"""RouteBench dashboard.

Run from the repo root after `routebench all`:

    streamlit run app/dashboard.py
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routebench import store  # noqa: E402
from routebench.evaluate import summary_table  # noqa: E402
from routebench.report import CATEGORY_LABELS, COLORS, LABELS, OUTCOME_COLORS  # noqa: E402
from routebench.routers import STRATEGIES  # noqa: E402

DB = ROOT / "runs" / "routebench.db"
STRATEGY_SCALE = alt.Scale(domain=[LABELS[s] for s in STRATEGIES], range=[COLORS[s] for s in STRATEGIES])

st.set_page_config(page_title="RouteBench", layout="wide")


@st.cache_resource
def connect() -> sqlite3.Connection:
    return sqlite3.connect(DB, check_same_thread=False)


if not DB.exists():
    st.error("No results yet. Run `routebench all` from the repo root first.")
    st.stop()

con = connect()
runs = [r[0] for r in con.execute("SELECT run_id FROM run_info ORDER BY created_at DESC")]
run_id = st.sidebar.selectbox("Offline run", runs)
info = store.load_run_info(con, run_id)

st.title("RouteBench")
st.caption("Which LLM routing strategy gives the best quality for the money?")
if any(m["backend"] == "simulated" for m in info["models"].values()):
    st.info("This run used simulated models: the numbers show how the method works, not how a real model performs.")

summary = summary_table(con, run_id)
summary["Strategy"] = summary["strategy"].map(LABELS)
summary = summary.sort_values("strategy", key=lambda s: s.map(STRATEGIES.index))

tab_overview, tab_cat, tab_fail, tab_ab = st.tabs(["Overview", "By category", "Failure explorer", "A/B tests"])

with tab_overview:
    cols = st.columns(4)
    for col, (_, r) in zip(cols, summary.iterrows()):
        col.metric(r["Strategy"], f"{r['quality'] * 100:.1f}% correct",
                   f"{r['cost_saving_vs_large'] * 100:.0f}% cheaper than large" if r["strategy"] != "large_only"
                   else "baseline", delta_color="off")

    chart = alt.Chart(summary).mark_circle(size=220, stroke="white", strokeWidth=2).encode(
        x=alt.X("cost_per_1k_requests:Q", scale=alt.Scale(type="log"), title="Cost per 1,000 requests (USD, log)"),
        y=alt.Y("quality:Q", axis=alt.Axis(format="%"), title="Answers correct", scale=alt.Scale(zero=False)),
        color=alt.Color("Strategy:N", scale=STRATEGY_SCALE),
        tooltip=["Strategy", alt.Tooltip("quality:Q", format=".1%"),
                 alt.Tooltip("cost_per_1k_requests:Q", format="$.3f", title="cost / 1k"),
                 alt.Tooltip("p95_latency_ms:Q", format=",.0f", title="p95 latency (ms)")],
    )
    labels = chart.mark_text(align="left", dx=12, fontSize=12).encode(text="Strategy:N", color=alt.value("#333"))
    st.altair_chart((chart + labels).properties(height=380), width="stretch")

    table = summary[["Strategy", "quality", "quality_vs_large_pp", "failure_rate", "cost_per_1k_requests",
                     "cost_saving_vs_large", "p50_latency_ms", "p95_latency_ms", "share_small_only",
                     "escalation_rate"]]
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "quality": st.column_config.NumberColumn("Quality", format="percent"),
        "quality_vs_large_pp": st.column_config.NumberColumn("vs large (pts)", format="%+.1f"),
        "failure_rate": st.column_config.NumberColumn("Failure rate", format="percent"),
        "cost_per_1k_requests": st.column_config.NumberColumn("Cost / 1k", format="$%.3f"),
        "cost_saving_vs_large": st.column_config.NumberColumn("Saving", format="percent"),
        "p50_latency_ms": st.column_config.NumberColumn("p50 ms", format="%d"),
        "p95_latency_ms": st.column_config.NumberColumn("p95 ms", format="%d"),
        "share_small_only": st.column_config.NumberColumn("Small only", format="percent"),
        "escalation_rate": st.column_config.NumberColumn("Escalated", format="percent"),
    })
    r = info["router"]
    st.caption(f"Learned router threshold {r['threshold']:.2f}; AUC {r['cv_auc']:.2f} cross-validated, "
               f"{r['test_auc']:.2f} on test. {info['n_test']} test prompts.")

with tab_cat:
    cat = store.query(con, "category_breakdown", run_id=run_id)
    cat["Strategy"] = cat["strategy"].map(LABELS)
    cat["Category"] = cat["category"].map(CATEGORY_LABELS)
    bars = alt.Chart(cat).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("Category:N", title=None),
        xOffset=alt.XOffset("Strategy:N", sort=[LABELS[s] for s in STRATEGIES]),
        y=alt.Y("quality:Q", axis=alt.Axis(format="%"), title="Answers correct"),
        color=alt.Color("Strategy:N", scale=STRATEGY_SCALE),
        tooltip=["Category", "Strategy", alt.Tooltip("quality:Q", format=".1%"), "n",
                 alt.Tooltip("share_handled_by_small:Q", format=".0%", title="handled by small")],
    ).properties(height=380)
    st.altair_chart(bars, width="stretch")
    gap = store.query(con, "model_gap", run_id=run_id)
    st.subheader("Where the small model is enough")
    st.dataframe(gap, hide_index=True, width="stretch")

with tab_fail:
    rows = pd.read_sql_query(
        """SELECT s.strategy, p.category, p.difficulty, s.outcome, s.route, p.prompt, p.reference,
                  r.text AS reply, s.cost_usd, s.latency_ms
           FROM strategy_results s
           JOIN prompts p ON p.id = s.prompt_id
           JOIN responses r ON r.run_id = s.run_id AND r.prompt_id = s.prompt_id AND r.tier = s.final_tier
           WHERE s.run_id = ? AND s.outcome <> 'correct'""", con, params=(run_id,))
    c1, c2, c3 = st.columns(3)
    pick_s = c1.multiselect("Strategy", STRATEGIES, default=["learned_router"], format_func=LABELS.get)
    pick_c = c2.multiselect("Category", sorted(rows.category.unique()), format_func=CATEGORY_LABELS.get)
    pick_o = c3.multiselect("Outcome", list(OUTCOME_COLORS)[1:])
    view = rows[rows.strategy.isin(pick_s)]
    if pick_c:
        view = view[view.category.isin(pick_c)]
    if pick_o:
        view = view[view.outcome.isin(pick_o)]
    st.caption(f"{len(view)} failed answers")
    st.dataframe(view, hide_index=True, width="stretch")

with tab_ab:
    results = store.load_ab_results(con)
    if not results:
        st.write("No A/B tests yet. Run `routebench abtest`.")
    for name, res in results.items():
        c = res["config"]
        st.subheader(f"{LABELS[c['treatment']]} vs {LABELS[c['control']]}: {res['decision']}")
        for reason in res["reasons"]:
            st.write(f"- {reason}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Quality change", f"{res['quality']['diff'] * 100:+.1f} pts")
        m2.metric("Cost change", f"{res['cost_per_request']['relative_change'] * 100:+.0f}%")
        m3.metric("Failure-rate change", f"{res['failure_rate']['diff'] * 100:+.2f} pts")
        m4.metric("p95 latency ratio", f"{res['p95_latency']['ratio']:.2f}x")
        st.dataframe(pd.DataFrame(res["by_category"]), hide_index=True, width="stretch")
        with st.expander("Full result (JSON)"):
            st.code(json.dumps(res, indent=2), language="json")
