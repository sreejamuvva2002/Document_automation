from __future__ import annotations

from collections import Counter

from models import Document, FilterResult


class BasicFilter:
    def __init__(self, min_length: int = 300) -> None:
        self.min_length = min_length

    def evaluate(self, doc: Document) -> FilterResult:
        if not doc.text.strip():
            return FilterResult(accepted=False, reason="empty_text")

        if doc.length < self.min_length:
            return FilterResult(accepted=False, reason="too_short")

        if self._is_unreadable(doc.text):
            return FilterResult(accepted=False, reason="unreadable")

        return FilterResult(accepted=True, reason="accepted")

    @staticmethod
    def _is_unreadable(text: str) -> bool:
        if not text:
            return True

        total = len(text)
        alnum_count = sum(char.isalnum() for char in text)
        ratio = alnum_count / max(1, total)
        if ratio < 0.35:
            return True

        sampled = text[:5000]
        words = [w.lower() for w in sampled.split() if len(w) > 1]
        if len(words) < 30:
            return False

        counts = Counter(words)
        most_common_word, count = counts.most_common(1)[0]
        repetitive_ratio = count / len(words)
        return repetitive_ratio > 0.25 and len(most_common_word) > 2
