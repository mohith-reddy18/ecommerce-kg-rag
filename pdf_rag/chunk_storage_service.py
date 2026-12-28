"""Per-chunk JSON artifact persistence ported from Intelligent-RAG."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any


def save_chunks_to_files(
    *,
    chunks_dir: Path,
    chunks: list[dict[str, Any]],
    original_filename: str,
    document_id: str,
) -> str:
    """Save every chunk as an individual JSON file under <chunks_dir>/<safe_name>_<doc_id[:8]>/."""
    pdf_name = Path(original_filename).stem
    safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", pdf_name)
    folder_name = f"{safe_name}_{document_id[:8]}"
    folder_path = chunks_dir / folder_name

    # Clear prior files on overwrite so chunk numbering never holds stale entries.
    if folder_path.exists():
        shutil.rmtree(folder_path, ignore_errors=True)
    folder_path.mkdir(parents=True, exist_ok=True)

    for index, chunk in enumerate(chunks, start=1):
        chunk_data = {
            "original_filename": original_filename,
            "text": chunk["text"],
            "metadata": chunk["metadata"],
        }
        chunk_file = folder_path / f"chunk_{index:04d}.json"
        chunk_file.write_text(json.dumps(chunk_data, ensure_ascii=False, indent=4), encoding="utf-8")

    return str(folder_path)


def delete_chunk_folders(chunks_dir: Path, document_id: str) -> int:
    """Remove persisted chunk folder(s) belonging to document_id."""
    if not chunks_dir.exists() or len(document_id) < 8:
        return 0
    removed = 0
    for folder in chunks_dir.glob(f"*_{document_id[:8]}"):
        if folder.is_dir():
            shutil.rmtree(folder, ignore_errors=True)
            removed += 1
    return removed

