from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class Settings:
    data_dir: Path
    pdf_dir: Path
    html_dir: Path
    golden_summary_text: str | None
    golden_summary_file: Path | None
    labels_file: Path | None
    output_log: Path
    test_mode: bool
    test_limit: int
    min_length: int
    llm_provider: str
    openai_api_key: str | None
    openai_model: str
    llm_max_chars: int
    llm_concurrency: int


def parse_args() -> Settings:
    parser = argparse.ArgumentParser(description="Document verification pipeline")
    parser.add_argument("--data-dir", type=Path, default=Path("project/Data"))
    parser.add_argument("--pdf-dir", type=Path, default=Path("project/Data/corpus_gnem_battery"))
    parser.add_argument("--html-dir", type=Path, default=Path("project/Data/corpus_gnem_battery"))
    parser.add_argument("--golden-summary-text", type=str, default=None)
    parser.add_argument("--golden-summary-file", type=Path, default=None)
    parser.add_argument("--labels-file", type=Path, default=None)
    parser.add_argument("--output-log", type=Path, default=Path("project/logs/results.jsonl"))
    parser.add_argument("--test-limit", type=int, default=10)
    parser.add_argument("--full-run", action="store_true")
    parser.add_argument("--min-length", type=int, default=300)
    parser.add_argument("--llm-provider", choices=["rule_based", "openai"], default="rule_based")
    parser.add_argument("--openai-model", type=str, default="gpt-4.1-mini")
    parser.add_argument("--llm-max-chars", type=int, default=12000)
    parser.add_argument("--llm-concurrency", type=int, default=8)

    args = parser.parse_args()

    return Settings(
        data_dir=args.data_dir,
        pdf_dir=args.pdf_dir,
        html_dir=args.html_dir,
        golden_summary_text=args.golden_summary_text,
        golden_summary_file=args.golden_summary_file,
        labels_file=args.labels_file,
        output_log=args.output_log,
        test_mode=not args.full_run,
        test_limit=args.test_limit,
        min_length=args.min_length,
        llm_provider=args.llm_provider,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_model=args.openai_model,
        llm_max_chars=args.llm_max_chars,
        llm_concurrency=max(1, args.llm_concurrency),
    )
