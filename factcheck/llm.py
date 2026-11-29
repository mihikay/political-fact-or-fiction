"""One small interface over two model backends: Claude (API) and Ollama (local).

Both return a validated Pydantic object plus token usage, so the rest of the
code never cares which model answered.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Type, TypeVar

import requests
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

# USD per million tokens (input, output, cache read). Source: Anthropic pricing, Nov 2026.
# Writing the 5-minute cache costs 1.25x the input price.
CACHE_WRITE_MULT = 1.25
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    # Possible server-side fallback models
    "claude-opus-5": (5.00, 25.00, 0.50),
    "claude-opus-4-8": (5.00, 25.00, 0.50),
    "claude-sonnet-5": (2.00, 10.00, 0.20),
}


class ModelRefused(Exception):
    pass


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    seconds: float = 0.0
    cost_usd: float = 0.0
    by_model: dict = field(default_factory=dict)

    def add(self, model: str, inp: int, out: int, cached: int, secs: float, cache_write: int = 0) -> None:
        self.calls += 1
        self.input_tokens += inp + cache_write
        self.output_tokens += out
        self.cache_read_tokens += cached
        self.cache_write_tokens += cache_write
        self.seconds += secs
        p = PRICES.get(model)
        if p:
            self.cost_usd += (inp * p[0] + cache_write * p[0] * CACHE_WRITE_MULT
                              + out * p[1] + cached * p[2]) / 1e6
        self.by_model[model] = self.by_model.get(model, 0) + 1


class Claude:
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium"):
        import anthropic

        # FACTCHECK_ANTHROPIC_API_KEY lets you use a separate key just for this project.
        alt_key = os.environ.get("FACTCHECK_ANTHROPIC_API_KEY")
        if alt_key:
            self.client = anthropic.Anthropic(api_key=alt_key, base_url="https://api.anthropic.com")
        else:
            self.client = anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.usage = Usage()

    def parse(self, system: str, user: str, schema: Type[T], max_tokens: int = 8000) -> T:
        t0 = time.time()
        kwargs = dict(
            model=self.model,
            max_tokens=max_tokens,
            # The system prompt (rules + data catalog) is identical on every call, so cache it.
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_format=schema,
            output_config={"effort": self.effort},
        )
        if self.model in ("claude-opus-5-5", "claude-sonnet-5-5"):
            # If a safety classifier declines (rare for this task), retry on a fallback model server-side.
            resp = self.client.beta.messages.parse(betas=["server-side-fallback-2026-07-01"],
                                                   fallbacks="default", **kwargs)
        else:
            resp = self.client.beta.messages.parse(**kwargs)
        u = resp.usage
        # Price by the model that actually answered (a server-side fallback can switch it).
        served = getattr(resp, "model", None)
        self.usage.add(served if served in PRICES else self.model, u.input_tokens, u.output_tokens,
                       u.cache_read_input_tokens or 0, time.time() - t0,
                       cache_write=u.cache_creation_input_tokens or 0)
        if resp.stop_reason == "refusal":
            raise ModelRefused(str(resp.stop_details))
        if resp.parsed_output is None:
            raise ValueError(f"No structured output (stop_reason={resp.stop_reason})")
        return resp.parsed_output


class Ollama:
    """Free local model through Ollama's HTTP API, with JSON-schema constrained output."""

    def __init__(self, model: str = "qwen2.5:7b-instruct", host: str | None = None):
        self.model = model
        self.host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self.usage = Usage()

    def parse(self, system: str, user: str, schema: Type[T], max_tokens: int = 4000) -> T:
        last_err = None
        for _ in range(2):  # small models sometimes produce invalid values; one retry
            t0 = time.time()
            r = requests.post(f"{self.host}/api/chat", timeout=900, json={
                "model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "format": schema.model_json_schema(),
                "stream": False,
                "options": {"temperature": 0, "num_predict": max_tokens, "num_ctx": 16384},
            })
            r.raise_for_status()
            data = r.json()
            self.usage.add(self.model, data.get("prompt_eval_count", 0), data.get("eval_count", 0), 0,
                           time.time() - t0)
            try:
                return schema.model_validate(json.loads(data["message"]["content"]))
            except (ValidationError, json.JSONDecodeError) as e:
                last_err = e
        raise ValueError(f"Local model returned invalid output: {last_err}")


def make(backend: str, model: str | None = None):
    if backend == "claude":
        return Claude(model or "claude-opus-5-5")
    if backend == "ollama":
        return Ollama(model or "qwen2.5:7b-instruct")
    raise ValueError(backend)
