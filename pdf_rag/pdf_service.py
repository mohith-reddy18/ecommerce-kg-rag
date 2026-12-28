"""PDF extraction pipeline reused from Intelligent-RAG: digital text, OCR, and unique image handling."""

from __future__ import annotations

import hashlib
import io
import logging
import os
from typing import Any, Callable

logger = logging.getLogger(__name__)

# Default Windows Tesseract location preserved from Intelligent-RAG
DEFAULT_TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

VISION_OCR_PROMPT = (
    "Transcribe all readable text from this document page accurately. "
    "Preserve headings, titles, dates, and table structure using clean plain text or Markdown. "
    "Do not summarize or add commentary; return only the transcribed content."
)

IMAGE_DESCRIPTION_PROMPT = (
    "Extract all information from the provided document image(s) (charts, diagrams, tables, or plots). "
    "Transcribe any embedded text, labels, formulas, and table values accurately, and describe key quantitative values "
    "or trends shown in plots. Do not add filler commentary; return only the extracted content."
)

from pdf_rag.gemini_client import (
    FALLBACK_MODEL as FALLBACK_GEMINI_MODEL,
    PRIMARY_MODEL as PRIMARY_GEMINI_MODEL,
    generate_content_with_fallback,
)

ProgressCallback = Callable[[str, str, dict[str, Any]], None]


def _configure_tesseract(pytesseract_mod: Any, tesseract_cmd: str | None = None) -> None:
    if tesseract_cmd and os.path.exists(tesseract_cmd):
        pytesseract_mod.pytesseract.tesseract_cmd = tesseract_cmd
    elif os.path.exists(DEFAULT_TESSERACT_PATH):
        pytesseract_mod.pytesseract.tesseract_cmd = DEFAULT_TESSERACT_PATH


def _extract_text_with_tesseract(png_bytes: bytes, *, tesseract_cmd: str | None = None) -> str:
    import pytesseract
    from PIL import Image

    _configure_tesseract(pytesseract, tesseract_cmd)
    image = Image.open(io.BytesIO(png_bytes))
    return str(pytesseract.image_to_string(image, lang="eng") or "").strip()


def _call_gemini_vision(contents: list[Any], api_key: str) -> str:
    """Gemini Vision call matching Intelligent-RAG (gemini-3.8-flash -> gemini-3.5-flash-lite, attempts=4)."""
    return generate_content_with_fallback(
        contents=contents,
        models=(PRIMARY_GEMINI_MODEL, FALLBACK_GEMINI_MODEL),
        api_key=api_key,
    )


def _extract_text_with_vision_or_ocr(
    png_bytes: bytes,
    *,
    gemini_api_key: str | None = None,
    tesseract_cmd: str | None = None,
) -> tuple[str, str]:
    """Transcribe scanned pages using optional Gemini Vision, falling back to Tesseract OCR."""
    if gemini_api_key:
        try:
            from google.genai import types

            vision_text = _call_gemini_vision(
                [types.Part.from_bytes(data=png_bytes, mime_type="image/png"), VISION_OCR_PROMPT],
                api_key=gemini_api_key,
            )
            if vision_text:
                return vision_text, "gemini_vision"
        except Exception as exc:
            logger.warning("Gemini Vision OCR failed, falling back to Tesseract: %s", type(exc).__name__)

    return _extract_text_with_tesseract(png_bytes, tesseract_cmd=tesseract_cmd), "ocr"


def _to_png_bytes(raw_image_bytes: bytes) -> bytes:
    """Normalize PDF-embedded image format into PNG bytes."""
    from PIL import Image

    image = Image.open(io.BytesIO(raw_image_bytes))
    if image.mode not in ("RGB", "RGBA"):
        image = image.convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _describe_images_with_vision_or_ocr(
    image_bytes_list: list[bytes],
    *,
    gemini_api_key: str | None = None,
    tesseract_cmd: str | None = None,
) -> tuple[str, str]:
    """Extract text/data from unique embedded images using optional Gemini Vision or Tesseract OCR."""
    if not image_bytes_list:
        return "", ""

    if gemini_api_key:
        try:
            from google.genai import types

            contents: list[Any] = [
                types.Part.from_bytes(data=png_bytes, mime_type="image/png")
                for png_bytes in image_bytes_list
            ]
            contents.append(IMAGE_DESCRIPTION_PROMPT)
            vision_text = _call_gemini_vision(contents=contents, api_key=gemini_api_key)
            if vision_text:
                return vision_text, "gemini_vision"
        except Exception as exc:
            logger.warning("Gemini Vision image extraction failed, falling back to OCR: %s", type(exc).__name__)

    ocr_parts: list[str] = []
    for png_bytes in image_bytes_list:
        try:
            text = _extract_text_with_tesseract(png_bytes, tesseract_cmd=tesseract_cmd)
            if text:
                ocr_parts.append(text)
        except Exception as exc:
            # Gracefully skip if Tesseract binary is missing in a minimal container.
            logger.warning("Tesseract OCR unavailable for embedded image: %s", type(exc).__name__)
            break

    if ocr_parts:
        return "\n\n".join(ocr_parts), "ocr"
    return "", ""


def _collect_unique_page_images(pdf: Any) -> dict[int, list[bytes]]:
    """Collect embedded images per page, skipping logos/headers/watermarks repeated across pages."""
    page_hashes: list[list[tuple[str, bytes]]] = []
    hash_page_counts: dict[str, int] = {}

    for page in pdf:
        seen_on_page: set[str] = set()
        items: list[tuple[str, bytes]] = []
        for img_info in page.get_images(full=True):
            xref = img_info[0]
            try:
                extracted = pdf.extract_image(xref)
                raw_bytes = extracted.get("image")
            except Exception:
                continue
            if not raw_bytes:
                continue
            img_hash = hashlib.sha256(raw_bytes).hexdigest()
            if img_hash in seen_on_page:
                continue
            seen_on_page.add(img_hash)
            hash_page_counts[img_hash] = hash_page_counts.get(img_hash, 0) + 1
            items.append((img_hash, raw_bytes))
        page_hashes.append(items)

    unique_by_page: dict[int, list[bytes]] = {}
    for page_index, items in enumerate(page_hashes):
        unique_pngs: list[bytes] = []
        for img_hash, raw_bytes in items:
            if hash_page_counts.get(img_hash, 0) > 1:
                continue
            try:
                unique_pngs.append(_to_png_bytes(raw_bytes))
            except Exception:
                continue
        if unique_pngs:
            unique_by_page[page_index] = unique_pngs

    return unique_by_page


def extract_pdf(
    file_content: bytes,
    filename: str,
    document_id: str | None = None,
    *,
    gemini_api_key: str | None = None,
    tesseract_cmd: str | None = None,
    progress_callback: ProgressCallback | None = None,
) -> list[dict[str, Any]]:
    """Extract digital text per page with OCR fallback for scanned and image-heavy pages."""
    import pymupdf

    extracted_pages: list[dict[str, Any]] = []
    pdf = None
    ocr_pages_count = 0

    try:
        pdf = pymupdf.open(stream=file_content, filetype="pdf")
        total_pages = len(pdf)
        if progress_callback:
            progress_callback(
                "pdf.extraction_started",
                "running",
                {"filename": filename, "document_id": document_id, "total_pages": total_pages},
            )

        unique_images_by_page = _collect_unique_page_images(pdf)
        digital_texts = [page.get_text("text").strip() for page in pdf]
        scanned_pngs: dict[int, bytes] = {}

        for page_index, digital_text in enumerate(digital_texts):
            if len(digital_text) < 30:
                pixmap = pdf[page_index].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
                scanned_pngs[page_index] = pixmap.tobytes("png")

        ocr_needed_pages = set(scanned_pngs.keys()) | set(unique_images_by_page.keys())
        if ocr_needed_pages and progress_callback:
            progress_callback(
                "pdf.ocr_started",
                "running",
                {"filename": filename, "document_id": document_id, "ocr_pages": len(ocr_needed_pages)},
            )

        for page_index, digital_text in enumerate(digital_texts):
            text = digital_text
            method = "digital"

            if page_index in scanned_pngs:
                try:
                    ocr_text, ocr_method = _extract_text_with_vision_or_ocr(
                        scanned_pngs[page_index],
                        gemini_api_key=gemini_api_key,
                        tesseract_cmd=tesseract_cmd,
                    )
                    if ocr_text and len(ocr_text) >= len(digital_text):
                        text = ocr_text
                        method = ocr_method
                        ocr_pages_count += 1
                except Exception as exc:
                    logger.warning(
                        "OCR failed on %s page %d (%s); keeping digital text.",
                        filename,
                        page_index + 1,
                        type(exc).__name__,
                    )
                    if not digital_text:
                        raise RuntimeError(
                            f"OCR failed on scanned page {page_index + 1} ({type(exc).__name__})."
                        ) from exc
            elif page_index in unique_images_by_page:
                visual_text, visual_method = _describe_images_with_vision_or_ocr(
                    unique_images_by_page[page_index],
                    gemini_api_key=gemini_api_key,
                    tesseract_cmd=tesseract_cmd,
                )
                if visual_text:
                    text = f"{digital_text}\n\n[Visual Content]\n{visual_text}" if digital_text else visual_text
                    method = f"digital+{visual_method}" if digital_text else visual_method
                    ocr_pages_count += 1

            if text:
                page_data: dict[str, Any] = {
                    "filename": filename,
                    "page_number": page_index + 1,
                    "text": text,
                    "extraction_method": method,
                }
                if document_id is not None:
                    page_data["document_id"] = document_id
                extracted_pages.append(page_data)

        if ocr_needed_pages and progress_callback:
            progress_callback(
                "pdf.ocr_completed",
                "completed",
                {"filename": filename, "document_id": document_id, "ocr_pages_processed": ocr_pages_count},
            )

        if progress_callback:
            progress_callback(
                "pdf.extraction_completed",
                "completed",
                {
                    "filename": filename,
                    "document_id": document_id,
                    "total_pages": total_pages,
                    "extracted_pages": len(extracted_pages),
                },
            )
        return extracted_pages

    except pymupdf.FileDataError as error:
        raise ValueError(f"Corrupted or unreadable PDF '{filename}': {error}") from error
    except RuntimeError:
        raise
    except Exception as error:
        raise ValueError(f"Unable to process PDF '{filename}': {error}") from error
    finally:
        if pdf is not None:
            pdf.close()

