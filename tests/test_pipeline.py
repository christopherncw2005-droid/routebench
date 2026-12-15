"""End-to-end run on the simulated backend with a small A/B test."""

from pathlib import Path

import pytest

from routebench import store
from routebench.abtest import ABConfig, analyse, simulate
from routebench.dataset import build_dataset, stratified_split
from routebench.evaluate import run_offline, summary_table
from routebench.providers import SimulatedProvider, load_model_configs
from routebench.routers import Call, Cascade, StrategyOutcome

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "models.toml"


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rb")
    items = stratified_split(build_dataset(seed=7), seed=7)
    configs = load_model_configs(CONFIG)
    con = store.connect(tmp / "rb.db")
    info = run_offline(items, configs, con, "t", seed=7, tolerance=0.01, artifacts_dir=tmp / "art")
    return items, configs, con, info, tmp


def test_offline_run_scores_all_strategies(run):
    items, _, con, info, _ = run
    df = summary_table(con, "t").set_index("strategy")
    assert set(df.index) == {"small_only", "large_only", "learned_router", "cascade"}
    assert (df["n"] == info["n_test"]).all()
    assert df.loc["small_only", "cost_per_1k_requests"] < df.loc["cascade", "cost_per_1k_requests"]
    assert df.loc["cascade", "cost_per_1k_requests"] < df.loc["large_only", "cost_per_1k_requests"]
    assert df.loc["large_only", "quality"] > df.loc["small_only", "quality"]
    assert 0.5 < info["router"]["cv_auc"] <= 1


def test_simulator_is_reproducible(run):
    items, configs, *_ = run
    p = SimulatedProvider(configs["small"])
    assert p.complete(items[0], 1) == p.complete(items[0], 1)


def test_cascade_escalates_only_on_bad_format(run):
    items, configs, *_ = run
    item = next(i for i in items if i.answer_type == "number")
    good = SimulatedProvider(configs["small"]).complete(item, 1)
    calls = []

    def fake(tier, it, text):
        r = good.__class__(text, 10, 5, 100.0, None)
        calls.append(tier)
        return Call(tier, r, "x", 0.001)

    out: StrategyOutcome = Cascade().run(item, lambda t, it: fake(t, it, "42"))
    assert out.route == "small" and calls == ["small"]
    calls.clear()
    out = Cascade().run(item, lambda t, it: fake(t, it, "no idea" if t == "small" else "42"))
    assert out.route == "small>large" and calls == ["small", "large"]


def test_ab_simulation_and_analysis(run):
    import joblib
    items, configs, con, _, tmp = run
    router = joblib.load(tmp / "art" / "router_t.joblib")
    cfg = ABConfig(experiment="t_ab", control="large_only", treatment="cascade", n_requests=3000, n_users=800)
    df = simulate(items, configs, router, cfg, con)
    assert len(df) == 3000
    # each user always sees one arm
    assert (df.groupby("user_id")["arm"].nunique() == 1).all()
    res = analyse(df, cfg)
    assert res["decision"] in {"SHIP", "DO NOT SHIP", "INCONCLUSIVE", "INVALID"}
    assert not res["srm"]["mismatch"]
    assert res["cost_per_request"]["relative_change"] < 0
