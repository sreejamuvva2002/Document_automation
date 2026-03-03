from __future__ import annotations

import asyncio
from typing import Iterable

from config import parse_args
from evaluation.metrics import EvaluationMetrics, compute_metrics
from filters.basic_filters import BasicFilter
from llm.judge import LLMJudgment, build_judge
from loaders.document_loader import DocumentLoader
from models import Decision, Document, ScoredDocument
from scoring.semantic import SemanticScorer
from utils.io import discover_files, load_labels, read_golden_summary
from utils.logging_utils import write_results_jsonl


def aggregate_score(semantic_score: float, llm_confidence: float) -> tuple[float, Decision]:
    final_score = 0.7 * semantic_score + 0.3 * llm_confidence
    if final_score >= 0.75:
        return final_score, Decision.VERIFIED
    if final_score >= 0.5:
        return final_score, Decision.REVIEW
    return final_score, Decision.REJECT


def lookup_label(labels: dict[str, bool], doc: Document) -> bool | None:
    return labels.get(doc.id, labels.get(doc.source_path.stem, labels.get(doc.source_path.name)))


async def judge_documents(
    docs: Iterable[Document],
    golden_summary: str,
    semantic_scores: dict[str, float],
    llm_provider: str,
    api_key: str | None,
    model: str,
    max_doc_chars: int,
    concurrency: int,
) -> dict[str, LLMJudgment]:
    judge = build_judge(llm_provider, api_key, model, max_doc_chars)
    semaphore = asyncio.Semaphore(concurrency)
    results: dict[str, LLMJudgment] = {}

    async def _one(doc: Document) -> None:
        async with semaphore:
            semantic = semantic_scores.get(doc.id, 0.0)
            try:
                result = await judge.judge(golden_summary=golden_summary, doc_text=doc.text, semantic_score=semantic)
            except Exception as exc:
                result = LLMJudgment(
                    relevant=False,
                    confidence=0.0,
                    reason=f"llm_error:{type(exc).__name__}",
                )
            results[doc.id] = result

    await asyncio.gather(*[_one(doc) for doc in docs])
    return results


def print_metrics(metrics: EvaluationMetrics) -> None:
    print(f"Precision: {metrics.precision:.4f}")
    print(f"Recall: {metrics.recall:.4f}")
    print(f"F1: {metrics.f1:.4f}")
    print(f"Accuracy: {metrics.accuracy:.4f}")
    print(f"Confusion Matrix: {metrics.confusion_matrix}")


async def run() -> None:
    settings = parse_args()

    golden_summary = read_golden_summary(settings.golden_summary_text, settings.golden_summary_file)
    labels = load_labels(settings.labels_file)

    all_paths = discover_files(
        pdf_dir=settings.pdf_dir,
        html_dir=settings.html_dir,
        data_dir=settings.data_dir,
    )
    if settings.test_mode:
        all_paths = all_paths[: settings.test_limit]

    loader = DocumentLoader()
    loaded_docs = await loader.load_documents(all_paths)
    print(f"Loaded docs: {len(loaded_docs)}")

    basic_filter = BasicFilter(min_length=settings.min_length)
    accepted_docs: list[Document] = []
    filtered_out: dict[str, str] = {}

    for doc in loaded_docs:
        outcome = basic_filter.evaluate(doc)
        if outcome.accepted:
            accepted_docs.append(doc)
        else:
            filtered_out[doc.id] = outcome.reason

    print(f"Filtered docs: {len(accepted_docs)}")

    semantic_scorer = SemanticScorer()
    semantic_scores = await semantic_scorer.score(golden_summary, accepted_docs)
    print(f"Semantic backend: {semantic_scorer.backend_used}")

    llm_results = await judge_documents(
        docs=accepted_docs,
        golden_summary=golden_summary,
        semantic_scores=semantic_scores,
        llm_provider=settings.llm_provider,
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        max_doc_chars=settings.llm_max_chars,
        concurrency=settings.llm_concurrency,
    )

    scored: list[ScoredDocument] = []
    for doc in loaded_docs:
        if doc.id in filtered_out:
            scored.append(
                ScoredDocument(
                    doc=doc,
                    semantic_score=0.0,
                    llm_confidence=0.0,
                    final_score=0.0,
                    decision=Decision.REJECT,
                    reason=filtered_out[doc.id],
                    predicted_relevant=False,
                    ground_truth_relevant=lookup_label(labels, doc),
                )
            )
            continue

        semantic_score = semantic_scores.get(doc.id, 0.0)
        llm = llm_results.get(doc.id, LLMJudgment(relevant=False, confidence=0.0, reason="missing_llm"))
        final_score, decision = aggregate_score(semantic_score=semantic_score, llm_confidence=llm.confidence)

        scored.append(
            ScoredDocument(
                doc=doc,
                semantic_score=semantic_score,
                llm_confidence=llm.confidence,
                final_score=final_score,
                decision=decision,
                reason=llm.reason,
                predicted_relevant=final_score >= 0.5,
                ground_truth_relevant=lookup_label(labels, doc),
            )
        )

    write_results_jsonl(settings.output_log, scored)

    verified_count = sum(1 for item in scored if item.decision == Decision.VERIFIED)
    review_count = sum(1 for item in scored if item.decision == Decision.REVIEW)
    reject_count = sum(1 for item in scored if item.decision == Decision.REJECT)
    print(f"Verified docs: {verified_count}")
    print(f"Review docs: {review_count}")
    print(f"Rejected docs: {reject_count}")

    labelled = [item for item in scored if item.ground_truth_relevant is not None]
    if labelled:
        metrics = compute_metrics(
            y_true=[bool(item.ground_truth_relevant) for item in labelled],
            y_pred=[item.predicted_relevant for item in labelled],
        )
    else:
        print("No ground-truth labels matched for this run; metrics default to 0.0.")
        metrics = EvaluationMetrics(
            precision=0.0,
            recall=0.0,
            f1=0.0,
            accuracy=0.0,
            confusion_matrix=[[0, 0], [0, 0]],
        )

    print_metrics(metrics)


if __name__ == "__main__":
    asyncio.run(run())
