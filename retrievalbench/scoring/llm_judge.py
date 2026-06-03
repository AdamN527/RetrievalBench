"""LLM-as-judge quality scoring across configurable evaluation dimensions.

The judge rates each retrieved (query, document) pair on one or more
user-defined dimensions (e.g. relevance, specificity, faithfulness). Backends
are pluggable: a deterministic offline ``MockJudge`` for tests/CI plus hosted
backends for Anthropic and OpenAI and a local HuggingFace text-generation
backend.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Dimension:
    """A single quality axis the LLM scores documents on."""

    name: str
    description: str
    min_score: float = 1.0
    max_score: float = 5.0
    weight: float = 1.0

    def normalize(self, raw: float) -> float:
        """Map a raw score onto [0, 1] for cross-dimension aggregation."""
        span = self.max_score - self.min_score
        if span <= 0:
            return 0.0
        return max(0.0, min(1.0, (raw - self.min_score) / span))


@dataclass
class Judgment:
    """The judge's verdict for one (query, document) pair."""

    scores: dict[str, float]
    rationale: str = ""
    raw_response: str = field(default="", repr=False)


SYSTEM_PROMPT = (
    "You are a meticulous evaluator of information-retrieval quality. "
    "You are given a user query and a document that a retrieval system returned "
    "for it. Rate the document on each requested dimension. Respond with a "
    "single JSON object and nothing else."
)


def build_prompt(query: str, document: str, dimensions: Sequence[Dimension]) -> str:
    """Construct the judging prompt, requesting a strict JSON response."""
    lines = ["Rate the document on the following dimensions:"]
    for d in dimensions:
        lines.append(
            f"- {d.name} (integer {int(d.min_score)}-{int(d.max_score)}): {d.description}"
        )
    schema_keys = ", ".join(f'"{d.name}": <number>' for d in dimensions)
    lines += [
        "",
        f"Query:\n{query}",
        "",
        f"Document:\n{document}",
        "",
        "Respond with JSON exactly of the form:",
        f'{{{schema_keys}, "rationale": "<one short sentence>"}}',
    ]
    return "\n".join(lines)


def parse_response(text: str, dimensions: Sequence[Dimension]) -> Judgment:
    """Extract dimension scores from a (possibly noisy) model response."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    payload: dict = {}
    if match:
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            payload = {}

    scores: dict[str, float] = {}
    for d in dimensions:
        value = payload.get(d.name)
        try:
            raw = float(value)
        except (TypeError, ValueError):
            raw = d.min_score  # missing/garbled -> worst score, fail closed
        scores[d.name] = max(d.min_score, min(d.max_score, raw))

    return Judgment(scores=scores, rationale=str(payload.get("rationale", "")), raw_response=text)


class LLMJudge(ABC):
    """Base class. Subclasses implement ``_generate`` to call a model."""

    name: str = "judge"

    @abstractmethod
    def _generate(self, prompt: str) -> str:
        """Return the raw model completion for a single prompt."""

    def judge(self, query: str, document: str, dimensions: Sequence[Dimension]) -> Judgment:
        prompt = build_prompt(query, document, dimensions)
        response = self._generate(prompt)
        return parse_response(response, dimensions)


class MockJudge(LLMJudge):
    """Deterministic offline judge based on lexical overlap.

    It does not need a model or network, which makes the whole pipeline
    testable and lets users try the tool before wiring up an API key. Scores
    correlate with query/document token overlap so they behave sensibly in
    demos, but they are *not* a substitute for a real LLM judge.
    """

    name = "mock"

    def __init__(self, dimensions: Sequence[Dimension] | None = None):
        self._dimensions = list(dimensions) if dimensions else []

    def _generate(self, prompt: str) -> str:  # pragma: no cover - unused path
        return "{}"

    def judge(self, query: str, document: str, dimensions: Sequence[Dimension]) -> Judgment:
        q_tokens = set(re.findall(r"\w+", query.lower()))
        d_tokens = set(re.findall(r"\w+", document.lower()))
        overlap = len(q_tokens & d_tokens) / len(q_tokens) if q_tokens else 0.0

        scores: dict[str, float] = {}
        for i, d in enumerate(dimensions):
            # Spread dimensions out a little so they are not all identical.
            adj = min(1.0, max(0.0, overlap + 0.05 * ((i % 3) - 1)))
            scores[d.name] = round(d.min_score + adj * (d.max_score - d.min_score), 3)
        return Judgment(scores=scores, rationale=f"lexical overlap={overlap:.2f}")


class AnthropicJudge(LLMJudge):
    """Judge backed by the Anthropic Messages API."""

    name = "anthropic"

    def __init__(self, model: str = "claude-haiku-4-5-20251001", api_key: str | None = None,
                 max_tokens: int = 512):
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError("AnthropicJudge requires: pip install 'retrievalbench[anthropic]'") from exc
        self._client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.max_tokens = max_tokens

    def _generate(self, prompt: str) -> str:  # pragma: no cover - network
        msg = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in msg.content if block.type == "text")


class OpenAIJudge(LLMJudge):
    """Judge backed by the OpenAI Chat Completions API."""

    name = "openai"

    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None,
                 max_tokens: int = 512):
        try:
            import openai
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError("OpenAIJudge requires: pip install 'retrievalbench[openai]'") from exc
        self._client = openai.OpenAI(api_key=api_key)
        self.model = model
        self.max_tokens = max_tokens

    def _generate(self, prompt: str) -> str:  # pragma: no cover - network
        resp = self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        return resp.choices[0].message.content or "{}"


class HFJudge(LLMJudge):
    """Judge backed by a local HuggingFace text-generation pipeline."""

    name = "huggingface"

    def __init__(self, model: str = "Qwen/Qwen2.5-0.5B-Instruct", max_new_tokens: int = 256,
                 device: str | None = None):
        try:
            from transformers import pipeline
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError("HFJudge requires: pip install 'retrievalbench[dense]'") from exc
        self._pipe = pipeline("text-generation", model=model, device=device)
        self.max_new_tokens = max_new_tokens

    def _generate(self, prompt: str) -> str:  # pragma: no cover - heavy model
        full = f"{SYSTEM_PROMPT}\n\n{prompt}"
        out = self._pipe(full, max_new_tokens=self.max_new_tokens, return_full_text=False)
        return out[0]["generated_text"]


_JUDGE_BACKENDS = {
    "mock": MockJudge,
    "anthropic": AnthropicJudge,
    "openai": OpenAIJudge,
    "huggingface": HFJudge,
}


def build_judge(provider: str, **kwargs) -> LLMJudge:
    """Factory used by the config layer to instantiate a judge backend."""
    provider = provider.lower()
    if provider not in _JUDGE_BACKENDS:
        raise ValueError(
            f"Unknown judge provider {provider!r}. Supported: {sorted(_JUDGE_BACKENDS)}"
        )
    return _JUDGE_BACKENDS[provider](**kwargs)
