"""The four routing strategies compared by RouteBench.

small_only      always use the cheap model (cost floor)
large_only      always use the strong model (quality ceiling, the usual production default)
learned_router  a logistic-regression classifier reads the prompt and predicts whether the
                small model will get it right; confident prompts go small, the rest go large
cascade         ask the small model first; if its reply fails the format check or the call
                errors, escalate to the large model (pays for both calls on escalation)

A strategy only sees the prompt and the model replies, never the reference answer, so each
one could run in production as written.
"""

from __future__ import annotations

import inspect
import math
import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .dataset import Item
from .grading import validate
from .providers import Response

STRATEGIES = ["small_only", "large_only", "learned_router", "cascade"]


@dataclass
class Call:
    tier: str
    response: Response
    outcome: str
    cost_usd: float


@dataclass
class StrategyOutcome:
    route: str
    calls: list[Call] = field(default_factory=list)

    @property
    def final(self) -> Call:
        return self.calls[-1]

    @property
    def outcome(self) -> str:
        return self.final.outcome

    @property
    def latency_ms(self) -> float:
        return sum(c.response.latency_ms for c in self.calls)

    @property
    def cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.calls)

    @property
    def input_tokens(self) -> int:
        return sum(c.response.input_tokens for c in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(c.response.output_tokens for c in self.calls)


CallFn = Callable[[str, Item], Call]


# --------------------------------------------------------------------------- learned router

_NUM = re.compile(r"\d+(?:\.\d+)?")


def prompt_features(texts) -> np.ndarray:
    """Cheap, model-free signals of how hard a prompt is."""
    rows = []
    for t in texts:
        nums = _NUM.findall(t)
        rows.append([
            math.log1p(len(t)),
            len(nums),
            max((len(n.replace(".", "")) for n in nums), default=0),
            t.count("%"),
            t.count(".") + t.count("?"),
        ])
    return np.asarray(rows, dtype=float)


def make_router_model(seed: int = 0):
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        make_pipeline(FunctionTransformer(prompt_features), StandardScaler()),
    )
    # Regularisation strength 1/2: newer scikit-learn spells it alpha, older versions C.
    params = inspect.signature(LogisticRegression).parameters
    reg = {"alpha": 0.5} if "alpha" in params else {"C": 2.0}
    return make_pipeline(features, LogisticRegression(max_iter=3000, random_state=seed, **reg))


@dataclass
class LearnedRouterModel:
    model: object
    threshold: float

    def p_small_ok(self, prompts: list[str]) -> np.ndarray:
        return self.model.predict_proba(prompts)[:, 1]


def choose_threshold(p: np.ndarray, small_correct: np.ndarray, large_correct: np.ndarray,
                     small_cost: np.ndarray, large_cost: np.ndarray, tolerance: float) -> dict:
    """Cheapest threshold whose routed quality stays within `tolerance` of always-large.

    Uses out-of-fold probabilities on the training split, so the choice is not tuned on test data.
    """
    target = large_correct.mean() - tolerance
    grid = []
    for thr in np.round(np.linspace(0.05, 0.99, 95), 2):
        go_small = p >= thr
        quality = np.where(go_small, small_correct, large_correct).mean()
        cost = np.where(go_small, small_cost, large_cost).mean()
        grid.append({"threshold": float(thr), "quality": float(quality), "cost": float(cost),
                     "share_small": float(go_small.mean())})
    ok = [g for g in grid if g["quality"] >= target]
    best = min(ok, key=lambda g: (g["cost"], -g["quality"])) if ok else max(grid, key=lambda g: g["quality"])
    return {"chosen": best, "target_quality": float(target), "grid": grid}


# --------------------------------------------------------------------------- strategies

class Strategy:
    name = "base"

    def run(self, item: Item, call: CallFn) -> StrategyOutcome:  # pragma: no cover - interface
        raise NotImplementedError


class SmallOnly(Strategy):
    name = "small_only"

    def run(self, item, call):
        return StrategyOutcome("small", [call("small", item)])


class LargeOnly(Strategy):
    name = "large_only"

    def run(self, item, call):
        return StrategyOutcome("large", [call("large", item)])


class LearnedRouter(Strategy):
    name = "learned_router"

    def __init__(self, router: LearnedRouterModel):
        self.router = router
        self._cache: dict[str, float] = {}

    def p_small_ok(self, prompt: str) -> float:
        if prompt not in self._cache:
            self._cache[prompt] = float(self.router.p_small_ok([prompt])[0])
        return self._cache[prompt]

    def run(self, item, call):
        tier = "small" if self.p_small_ok(item.prompt) >= self.router.threshold else "large"
        return StrategyOutcome(tier, [call(tier, item)])


class Cascade(Strategy):
    name = "cascade"

    def run(self, item, call):
        first = call("small", item)
        if first.response.error is None and validate(item, first.response.text):
            return StrategyOutcome("small", [first])
        return StrategyOutcome("small>large", [first, call("large", item)])


def build_strategies(router: LearnedRouterModel | None) -> dict[str, Strategy]:
    out: dict[str, Strategy] = {"small_only": SmallOnly(), "large_only": LargeOnly(), "cascade": Cascade()}
    if router is not None:
        out["learned_router"] = LearnedRouter(router)
    return {k: out[k] for k in STRATEGIES if k in out}
