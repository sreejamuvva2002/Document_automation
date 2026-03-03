from __future__ import annotations

import json
import re
from dataclasses import dataclass

import httpx

from models import LLMJudgment

PROMPT_TEMPLATE = """You are a strict relevance evaluator.

USECASE:
{golden_summary}

DOCUMENT:
{doc_text}

Return JSON:
{{
relevant: true/false,
confidence: 0-1,
reason: string
}}
"""

_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "by", "at", "is", "are", "be", "as", "that", "this"
}


class LLMJudge:
    async def judge(self, golden_summary: str, doc_text: str, semantic_score: float) -> LLMJudgment:
        raise NotImplementedError


class RuleBasedJudge(LLMJudge):
    async def judge(self, golden_summary: str, doc_text: str, semantic_score: float) -> LLMJudgment:
        overlap = self._keyword_overlap(golden_summary, doc_text)
        confidence = max(0.0, min(1.0, 0.5 * semantic_score + 0.5 * overlap))
        relevant = confidence >= 0.60
        reason = (
            f"rule_based overlap={overlap:.3f}, semantic={semantic_score:.3f}"
            if relevant
            else f"rule_based weak overlap={overlap:.3f}, semantic={semantic_score:.3f}"
        )
        return LLMJudgment(relevant=relevant, confidence=confidence, reason=reason)

    @staticmethod
    def _keyword_overlap(golden_summary: str, doc_text: str) -> float:
        gs_tokens = {
            t for t in re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", golden_summary.lower()) if t not in _STOPWORDS
        }
        doc_tokens = {
            t for t in re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", doc_text.lower()) if t not in _STOPWORDS
        }
        if not gs_tokens or not doc_tokens:
            return 0.0
        return len(gs_tokens & doc_tokens) / len(gs_tokens)


@dataclass(slots=True)
class OpenAIJudge(LLMJudge):
    api_key: str
    model: str
    max_doc_chars: int = 12000
    timeout_seconds: float = 60.0

    async def judge(self, golden_summary: str, doc_text: str, semantic_score: float) -> LLMJudgment:
        prompt = PROMPT_TEMPLATE.format(
            golden_summary=golden_summary.strip(),
            doc_text=doc_text[: self.max_doc_chars],
        )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a strict relevance evaluator."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            response = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            body = response.json()

        content = body["choices"][0]["message"]["content"]
        return parse_llm_json(content)


def parse_llm_json(raw: str) -> LLMJudgment:
    text = raw.strip()
    if not text:
        raise ValueError("LLM returned empty content")

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Could not locate JSON object in response: {text[:200]}")

    snippet = text[start : end + 1]
    data = json.loads(snippet)

    relevant = bool(data.get("relevant", False))
    confidence = float(data.get("confidence", 0.0))
    confidence = max(0.0, min(1.0, confidence))
    reason = str(data.get("reason", "no_reason"))

    return LLMJudgment(relevant=relevant, confidence=confidence, reason=reason)


def build_judge(provider: str, api_key: str | None, model: str, max_doc_chars: int) -> LLMJudge:
    if provider == "openai":
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when --llm-provider openai")
        return OpenAIJudge(api_key=api_key, model=model, max_doc_chars=max_doc_chars)
    return RuleBasedJudge()
