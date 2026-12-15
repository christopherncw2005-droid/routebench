"""Model backends.

``SimulatedProvider`` lets the whole pipeline run with no API key and no network.
It does not generate language: it decides, from per-category skill settings in
``configs/models.toml``, whether the model answers correctly, gives a plausible wrong
answer, replies in the wrong format or fails outright, and draws realistic token counts
and latencies. Its replies still go through the same graders as real model output.

``OpenAICompatibleProvider`` calls any OpenAI-style ``/chat/completions`` endpoint
(OpenAI, OpenRouter, Groq, Together, a local Ollama server and so on) using only the
standard library.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .dataset import DIFFICULTIES, Item
from .grading import format_reference

SYSTEM_PROMPT = ("You are a precise assistant. Follow the requested answer format exactly and "
                 "reply with the answer only, without explanation.")


@dataclass
class Response:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    error: str | None = None


@dataclass
class ModelConfig:
    tier: str
    name: str
    backend: str
    price_input_per_m: float
    price_output_per_m: float
    timeout_s: float
    raw: dict

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return input_tokens / 1e6 * self.price_input_per_m + output_tokens / 1e6 * self.price_output_per_m


def load_model_configs(path: Path) -> dict[str, ModelConfig]:
    with path.open("rb") as f:
        cfg = tomllib.load(f)
    out = {}
    for tier in ("small", "large"):
        c = cfg[tier]
        name = c["name"] if c["backend"] == "simulated" else c["model"]
        out[tier] = ModelConfig(tier, name, c["backend"], float(c["price_input_per_m"]),
                                float(c["price_output_per_m"]), float(c.get("timeout_s", 30)), c)
    return out


def stable_seed(*parts: object) -> int:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:8], "big")


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


class Provider:
    config: ModelConfig

    def complete(self, item: Item, seed: int) -> Response:  # pragma: no cover - interface
        raise NotImplementedError


class SimulatedProvider(Provider):
    DIFF_TOKEN_FACTOR = {"easy": 0.6, "medium": 1.0, "hard": 1.6}

    def __init__(self, config: ModelConfig):
        self.config = config
        self.sim = config.raw["sim"]

    def _p_correct(self, item: Item) -> float:
        base = self.sim["skill"][item.category][DIFFICULTIES.index(item.difficulty)]
        # every prompt gets its own fixed "hardness", shared by all models, so the same prompts
        # tend to be hard for both tiers (as with real models)
        jitter = (random.Random(stable_seed("hardness", item.id)).random() - 0.5) * 0.16
        return min(0.995, max(0.01, base - jitter))

    def _malformed(self, item: Item, rng: random.Random) -> str:
        if item.answer_type == "number":
            return rng.choice(["I need more information to work this out.",
                               "It depends on how the discount is applied.",
                               "Roughly a few hundred."])
        if item.answer_type == "json":
            keys = list(item.reference.keys())
            if rng.random() < 0.5:
                return f"The {keys[0].replace('_', ' ')} is {item.reference[keys[0]]}."
            partial = {k: item.reference[k] for k in keys[:-1]}
            return json.dumps(partial)
        if item.answer_type == "label":
            if item.category == "classification":
                return f"This looks like a {item.distractors[0]} or {item.reference} issue."
            return "It is not possible to tell from the information given."
        return "I am not completely sure, but it could be one of several possible answers here."

    def complete(self, item: Item, seed: int) -> Response:
        rng = random.Random(stable_seed(self.config.name, item.id, seed))
        s = self.sim
        input_tokens = estimate_tokens(SYSTEM_PROMPT) + estimate_tokens(item.prompt)
        mean_out = s["output_tokens_mean"] * self.DIFF_TOKEN_FACTOR[item.difficulty]
        output_tokens = max(2, int(rng.gauss(mean_out, mean_out * 0.35)))
        latency = (s["latency_base_ms"] + s["latency_per_output_token_ms"] * output_tokens) \
            * math.exp(rng.gauss(0, s["latency_sigma"]))
        if rng.random() < s["slow_tail_rate"]:
            latency *= s["slow_tail_multiplier"]

        if latency > self.config.timeout_s * 1000:
            return Response("", input_tokens, 0, self.config.timeout_s * 1000, "timeout")
        if rng.random() < s["error_rate"]:
            return Response("", input_tokens, 0, latency * 0.3, rng.choice(["rate_limited", "server_error"]))

        if rng.random() < self._p_correct(item):
            text = format_reference(item)
        elif rng.random() < s["malformed_share"] or not item.distractors:
            text = self._malformed(item, rng)
        else:
            text = rng.choice(item.distractors)
        return Response(text, input_tokens, output_tokens, latency)


class OpenAICompatibleProvider(Provider):
    def __init__(self, config: ModelConfig):
        self.config = config
        self.base_url = config.raw["base_url"].rstrip("/")
        key_env = config.raw.get("api_key_env", "OPENAI_API_KEY")
        self.api_key = os.environ.get(key_env, "")
        if not self.api_key and "localhost" not in self.base_url and "127.0.0.1" not in self.base_url:
            raise RuntimeError(f"Set the {key_env} environment variable to use {config.name}.")

    def complete(self, item: Item, seed: int) -> Response:
        body = {
            "model": self.config.raw["model"],
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": item.prompt}],
            "temperature": 0,
            "max_tokens": 300,
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
                payload = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            code = "rate_limited" if e.code == 429 else f"http_{e.code}"
            return Response("", estimate_tokens(item.prompt), 0, (time.perf_counter() - start) * 1000, code)
        except (urllib.error.URLError, TimeoutError) as e:
            kind = "timeout" if "timed out" in str(e) else "network_error"
            return Response("", estimate_tokens(item.prompt), 0, (time.perf_counter() - start) * 1000, kind)
        latency = (time.perf_counter() - start) * 1000
        text = payload["choices"][0]["message"].get("content") or ""
        usage = payload.get("usage") or {}
        return Response(text.strip(), int(usage.get("prompt_tokens", estimate_tokens(item.prompt))),
                        int(usage.get("completion_tokens", estimate_tokens(text))), latency)


def make_provider(config: ModelConfig) -> Provider:
    if config.backend == "simulated":
        return SimulatedProvider(config)
    if config.backend == "openai":
        return OpenAICompatibleProvider(config)
    raise ValueError(f"unknown backend {config.backend!r}")
