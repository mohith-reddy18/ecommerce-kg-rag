"""Chunking pipeline reused from Intelligent-RAG with overlap and page-level metadata tags."""

from __future__ import annotations

import re

CHUNK_SIZE = 700
CHUNK_OVERLAP = 175


def clean_text(text: str) -> str:
    """Remove unnecessary spaces and blank lines from extracted text."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n+", "\n", text)
    return text.strip()


def create_chunks(text: str, *, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Divide text into smaller chunks with overlap, preferring newline boundaries."""
    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        if end < text_length:
            newline_pos = text.rfind("\n", start + chunk_size // 2, end)
            if newline_pos != -1:
                end = newline_pos

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        start = max(end - chunk_overlap, start + 1)

    return chunks


def process_pages(extracted_pages: list[dict]) -> list[dict]:
    """Clean extracted page text, chunk with overlap, and prepend compact document/page tags."""
    all_chunks: list[dict] = []

    for page in extracted_pages:
        cleaned_text = clean_text(page.get("text") or "")
        if not cleaned_text:
            continue

        page_chunks = create_chunks(cleaned_text)
        filename = str(page["filename"])
        page_number = int(page["page_number"])
        prefix = f"[Document: {filename} | Page {page_number}]\n"

        for chunk_index, chunk_text in enumerate(page_chunks):
            metadata = {
                "filename": filename,
                "page_number": page_number,
                "chunk_index": chunk_index,
                "extraction_method": str(page.get("extraction_method") or "digital"),
            }
            if page.get("document_id") is not None:
                metadata["document_id"] = str(page["document_id"])

            all_chunks.append(
                {
                    "text": f"{prefix}{chunk_text}",
                    "metadata": metadata,
                }
            )

    return all_chunks

