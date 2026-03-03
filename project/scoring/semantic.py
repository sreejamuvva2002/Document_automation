from __future__ import annotations

import asyncio
import logging
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from models import Document


class SemanticScorer:
    def __init__(self, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.embedding_model = embedding_model
        self.backend_used = "unknown"

    async def score(self, golden_summary: str, docs: Sequence[Document]) -> dict[str, float]:
        if not docs:
            return {}
        return await asyncio.to_thread(self._score_sync, golden_summary, docs)

    def _score_sync(self, golden_summary: str, docs: Sequence[Document]) -> dict[str, float]:
        try:
            scores = self._score_with_sentence_transformers(golden_summary, docs)
            self.backend_used = "sentence_transformers"
            return scores
        except Exception:
            scores = self._score_with_tfidf(golden_summary, docs)
            self.backend_used = "tfidf_fallback"
            return scores

    def _score_with_sentence_transformers(
        self, golden_summary: str, docs: Sequence[Document]
    ) -> dict[str, float]:
        # Suppress noisy HF/transformers loader logs; keep hard failures as exceptions.
        logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
        logging.getLogger("transformers").setLevel(logging.ERROR)
        try:
            from transformers.utils import logging as transformers_logging

            transformers_logging.set_verbosity_error()
        except Exception:
            pass

        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(self.embedding_model)
        corpus = [golden_summary] + [doc.text for doc in docs]
        vectors = model.encode(corpus, normalize_embeddings=True)

        golden_vec = vectors[0]
        doc_vecs = vectors[1:]
        raw_scores = np.dot(doc_vecs, golden_vec)
        normalized = np.clip((raw_scores + 1.0) / 2.0, 0.0, 1.0)

        return {doc.id: float(score) for doc, score in zip(docs, normalized)}

    @staticmethod
    def _score_with_tfidf(golden_summary: str, docs: Sequence[Document]) -> dict[str, float]:
        corpus = [golden_summary] + [doc.text for doc in docs]
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        matrix = vectorizer.fit_transform(corpus)

        golden_vec = matrix[0]
        doc_matrix = matrix[1:]
        scores = cosine_similarity(doc_matrix, golden_vec).reshape(-1)
        clipped = np.clip(scores, 0.0, 1.0)
        return {doc.id: float(score) for doc, score in zip(docs, clipped)}
