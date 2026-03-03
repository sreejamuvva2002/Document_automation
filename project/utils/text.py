from __future__ import annotations

import hashlib
from pathlib import Path


def stable_doc_id(path: Path) -> str:
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:10]
    return f"{path.stem}_{digest}"


def clean_text(text: str) -> str:
    return " ".join(text.split())
