from __future__ import annotations

import asyncio
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

from models import Document
from utils.text import clean_text, stable_doc_id


class DocumentLoader:
    def __init__(self, max_workers: int = 8) -> None:
        self._max_workers = max_workers

    async def load_documents(self, paths: list[Path]) -> list[Document]:
        semaphore = asyncio.Semaphore(self._max_workers)

        async def _load(path: Path) -> Document:
            async with semaphore:
                text = await asyncio.to_thread(self._read_file, path)
                cleaned = clean_text(text)
                return Document(
                    id=stable_doc_id(path),
                    source_path=path,
                    text=cleaned,
                    length=len(cleaned),
                )

        tasks = [_load(path) for path in paths]
        return await asyncio.gather(*tasks)

    def _read_file(self, path: Path) -> str:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return self._read_pdf(path)
        if suffix in {".html", ".htm"}:
            return self._read_html(path)
        if suffix == ".txt":
            return self._read_txt(path)
        return ""

    @staticmethod
    def _read_pdf(path: Path) -> str:
        try:
            reader = PdfReader(str(path))
            page_text = [page.extract_text() or "" for page in reader.pages]
            return "\n".join(page_text)
        except Exception:
            return ""

    @staticmethod
    def _read_html(path: Path) -> str:
        try:
            raw = path.read_text(encoding="utf-8", errors="ignore")
            soup = BeautifulSoup(raw, "html.parser")
            return soup.get_text(separator=" ", strip=True)
        except Exception:
            return ""

    @staticmethod
    def _read_txt(path: Path) -> str:
        try:
            return path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return ""
