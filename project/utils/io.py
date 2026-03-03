from __future__ import annotations

import csv
import json
from pathlib import Path


def discover_files(pdf_dir: Path, html_dir: Path, data_dir: Path | None = None) -> list[Path]:
    if data_dir and data_dir.exists():
        # Prefer recursive discovery from a shared data root.
        pdf_files = sorted(data_dir.rglob("*.pdf"))
        html_files = sorted(data_dir.rglob("*.htm")) + sorted(data_dir.rglob("*.html"))
        txt_files = sorted(data_dir.rglob("*.txt"))
        deduped = list(dict.fromkeys(pdf_files + html_files + txt_files))
        return deduped

    files: list[Path] = []
    if pdf_dir.exists():
        files.extend(sorted(pdf_dir.rglob("*.pdf")))
    if html_dir.exists():
        files.extend(sorted(html_dir.rglob("*.htm")))
        files.extend(sorted(html_dir.rglob("*.html")))
        files.extend(sorted(html_dir.rglob("*.txt")))
    return files


def read_golden_summary(text: str | None, path: Path | None) -> str:
    if text and text.strip() and text.strip() != "{PASTE_GOLDEN_SUMMARY_HERE}":
        return text.strip()
    if path and path.exists():
        file_text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if file_text:
            return file_text
    raise ValueError(
        "Golden summary is missing. Pass --golden-summary-text or --golden-summary-file."
    )


def load_labels(path: Path | None) -> dict[str, bool]:
    if not path or not path.exists():
        return {}

    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k): bool(v) for k, v in raw.items()}
        raise ValueError("labels JSON must be an object mapping doc_id -> bool")

    labels: dict[str, bool] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if "doc_id" not in reader.fieldnames or "relevant" not in reader.fieldnames:
            raise ValueError("labels CSV must have doc_id,relevant columns")
        for row in reader:
            raw_value = str(row["relevant"]).strip().lower()
            labels[str(row["doc_id"])] = raw_value in {"1", "true", "yes", "y"}

    return labels
