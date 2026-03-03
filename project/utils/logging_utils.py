from __future__ import annotations

import json
from pathlib import Path

from models import ScoredDocument


def write_results_jsonl(path: Path, results: list[ScoredDocument]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in results:
            row = {
                "doc_id": item.doc.id,
                "semantic_score": round(item.semantic_score, 6),
                "llm_confidence": round(item.llm_confidence, 6),
                "final_score": round(item.final_score, 6),
                "decision": item.decision.value,
                "reason": item.reason,
            }
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
