"""Focused tests for Approach B: FastAPI POST /api/pdfs/search + Business MCP PDF proxy tools."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import uvicorn
from fastapi.testclient import TestClient
from mcp import Client

from api.app import create_app
from business_mcp_server.config import (
    APPROVED_BUSINESS_MCP_TOOLS,
    APPROVED_PDF_MCP_TOOLS,
    BusinessMCPServerSettings,
)
from business_mcp_server.pdf_adapters import (
    list_pdf_documents_via_backend,
    search_pdf_documents_via_backend,
)
from business_mcp_server.server import create_business_mcp_app
from sql_guard.executor import SQLExecutionResult
from sql_guard.validator import SQLValidator, ValidatedSQL

TEST_API_KEY = "internal-pdf-search-key-0123456789abcdef"
VALID_DOC_ID = "0123456789abcdef"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _FakePool:
    class _Cur:
        def __enter__(self) -> "_FakePool._Cur":
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def execute(self, _sql: str) -> None:
            return None

        def fetchone(self) -> dict[str, int]:
            return {"ok": 1}

    class _Conn:
        def __enter__(self) -> "_FakePool._Conn":
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def cursor(self) -> "_FakePool._Cur":
            return _FakePool._Cur()

    def connection(self) -> "_FakePool._Conn":
        return _FakePool._Conn()

    def close(self) -> None:
        return None


class _FakeExecutor:
    def __init__(self) -> None:
        self.calls: list[ValidatedSQL] = []

    def execute(self, validated: ValidatedSQL) -> SQLExecutionResult:
        self.calls.append(validated)
        return SQLExecutionResult(
            success=True,
            sql=validated.validated_sql,
            columns=["id", "name"],
            rows=[{"id": 1, "name": "Catalog Row"}],
            row_count=1,
            duration_ms=1.5,
            truncated=False,
        )

    def close(self) -> None:
        return None


def _make_fake_pdf_service(*, fail: bool = False, empty: bool = False) -> MagicMock:
    pdf_svc = MagicMock()
    pdf_svc.settings = SimpleNamespace(is_ephemeral_warning=True, max_files_per_upload=10)
    pdf_svc.list_documents.return_value = [
        {
            "document_id": VALID_DOC_ID,
            "filename": "return_policy.pdf",
            "page_count": 3,
            "chunk_count": 9,
            "extraction_methods": ["digital"],
            "size_bytes": 12345,
            "uploaded_at": "2026-12-29T10:00:00+00:00",
        }
    ]
    if fail:
        pdf_svc.retrieve.side_effect = RuntimeError("SECRET_PATH=/var/data/db/secret_password")
    elif empty:
        pdf_svc.retrieve.return_value = SimpleNamespace(chunks=[], citations=[], reranked=False)
    else:
        pdf_svc.retrieve.return_value = SimpleNamespace(
            chunks=[
                {
                    "text": "Returns are accepted within 30 days of delivery. " + ("x" * 1500),
                    "cosine_similarity": 0.81,
                    "bm25_score": 0.92,
                    "hybrid_score": 0.854,
                    "rerank_score": None,
                    "metadata": {
                        "document_id": VALID_DOC_ID,
                        "filename": "return_policy.pdf",
                        "page_number": 2,
                        "extraction_method": "digital",
                    },
                }
            ],
            citations=[
                {
                    "kind": "pdf",
                    "document_id": VALID_DOC_ID,
                    "filename": "return_policy.pdf",
                    "page_number": 2,
                    "extraction_method": "digital",
                    "score": 0.854,
                    "excerpt": "Returns are accepted within 30 days of delivery.",
                }
            ],
            reranked=False,
        )
    return pdf_svc


def _make_fake_backend_service(pdf_svc: MagicMock) -> MagicMock:
    svc = MagicMock()
    svc.startup.return_value = None
    svc.close.return_value = None
    svc._get_pdf_service.return_value = pdf_svc
    return svc


class _LiveBackend:
    def __init__(self, pdf_svc: MagicMock) -> None:
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.app = create_app(service=_make_fake_backend_service(pdf_svc))
        self._server = uvicorn.Server(
            uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="error")
        )
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def __enter__(self) -> "_LiveBackend":
        self._thread.start()
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if self._server.started:
                break
            time.sleep(0.05)
        assert self._server.started, "Backend server failed to start"
        return self

    def __exit__(self, *_: Any) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5.0)


class _LiveMCP:
    def __init__(
        self,
        *,
        pdf_base_url: str,
        pdf_api_key: str = TEST_API_KEY,
        pdf_timeout: float = 5.0,
        pdf_max_response_bytes: int = 1_048_576,
    ) -> None:
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        self.executor = _FakeExecutor()
        self.settings = BusinessMCPServerSettings(
            host="127.0.0.1",
            port=self.port,
            mcp_path="/mcp",
            allowed_hosts=("127.0.0.1:*", "localhost:*"),
            allowed_origins=("http://127.0.0.1:*",),
            pdf_backend_base_url=pdf_base_url,
            pdf_backend_api_key=pdf_api_key,
            pdf_backend_timeout_seconds=pdf_timeout,
            pdf_max_response_bytes=pdf_max_response_bytes,
        )
        self.app = create_business_mcp_app(
            settings=self.settings,
            sql_validator=SQLValidator(validate_via_db=False),
            sql_executor=self.executor,  # type: ignore[arg-type]
            pg_pool=_FakePool(),  # type: ignore[arg-type]
        )
        self._server = uvicorn.Server(
            uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="error")
        )
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def __enter__(self) -> "_LiveMCP":
        self._thread.start()
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if self._server.started:
                break
            time.sleep(0.05)
        assert self._server.started, "MCP server failed to start"
        return self

    def __exit__(self, *_: Any) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# 1. Backend POST /api/pdfs/search API key, validation, rate limit, sanitization
# ---------------------------------------------------------------------------

def test_backend_pdf_search_auth_validation_empty_and_sanitized_errors() -> None:
    pdf_svc = _make_fake_pdf_service()
    app = create_app(service=_make_fake_backend_service(pdf_svc))
    client = TestClient(app)

    # Unconfigured PDF_BACKEND_API_KEY -> 503 fail-closed
    with patch.dict("os.environ", {"PDF_BACKEND_API_KEY": ""}, clear=False):
        assert client.post("/api/pdfs/search", json={"query": "return window"}).status_code == 503

    with patch.dict("os.environ", {"PDF_BACKEND_API_KEY": TEST_API_KEY}, clear=False):
        # Missing & wrong key -> 401
        assert client.post("/api/pdfs/search", json={"query": "return window"}).status_code == 401
        assert (
            client.post(
                "/api/pdfs/search",
                json={"query": "return window"},
                headers={"X-PDF-Search-Key": "wrong-key-value-123456"},
            ).status_code
            == 401
        )

        # Valid key -> 200 with untrusted_source=True, capped text excerpt, citations
        r_ok = client.post(
            "/api/pdfs/search",
            json={
                "query": "return window",
                "top_k": 5,
                "document_ids": [VALID_DOC_ID],
                "filename": "return_policy.pdf",
            },
            headers={"X-PDF-Search-Key": TEST_API_KEY},
        )
        assert r_ok.status_code == 200
        data = r_ok.json()
        assert data["status"] == "ok"
        assert data["untrusted_source"] is True
        assert data["chunk_count"] == 1
        assert len(data["chunks"][0]["text"]) == 1200
        assert len(data["citations"]) == 1
        assert data["citations"][0]["page_number"] == 2
        assert TEST_API_KEY not in r_ok.text
        pdf_svc.retrieve.assert_called_once_with(
            query="return window",
            top_k=5,
            document_ids=[VALID_DOC_ID],
            filename="return_policy.pdf",
        )

        # Invalid inputs rejected
        assert client.post("/api/pdfs/search", json={"query": "a"}, headers={"X-PDF-Search-Key": TEST_API_KEY}).status_code == 422
        assert client.post("/api/pdfs/search", json={"query": "valid", "top_k": 25}, headers={"X-PDF-Search-Key": TEST_API_KEY}).status_code == 422
        assert client.post("/api/pdfs/search", json={"query": "valid", "document_ids": ["NOT_HEX"]}, headers={"X-PDF-Search-Key": TEST_API_KEY}).status_code == 400
        assert client.post("/api/pdfs/search", json={"query": "valid", "document_ids": [VALID_DOC_ID] * 11}, headers={"X-PDF-Search-Key": TEST_API_KEY}).status_code == 422

    # Backend internal exception sanitized (503, no secret path)
    fail_app = create_app(service=_make_fake_backend_service(_make_fake_pdf_service(fail=True)))
    fail_client = TestClient(fail_app)
    with patch.dict("os.environ", {"PDF_BACKEND_API_KEY": TEST_API_KEY}, clear=False):
        r_err = fail_client.post(
            "/api/pdfs/search",
            json={"query": "return window"},
            headers={"X-PDF-Search-Key": TEST_API_KEY},
        )
        assert r_err.status_code == 503
        assert "SECRET_PATH" not in r_err.text
        assert "secret_password" not in r_err.text

    # Empty search results -> 200 ok with 0 chunks
    empty_app = create_app(service=_make_fake_backend_service(_make_fake_pdf_service(empty=True)))
    empty_client = TestClient(empty_app)
    with patch.dict("os.environ", {"PDF_BACKEND_API_KEY": TEST_API_KEY}, clear=False):
        r_empty = empty_client.post(
            "/api/pdfs/search",
            json={"query": "nonexistent clause"},
            headers={"X-PDF-Search-Key": TEST_API_KEY},
        )
        assert r_empty.status_code == 200
        assert r_empty.json()["chunk_count"] == 0
        assert r_empty.json()["chunks"] == []


def test_backend_pdf_search_rate_limited() -> None:
    app = create_app(service=_make_fake_backend_service(_make_fake_pdf_service(empty=True)))
    client = TestClient(app)
    with patch.dict(
        "os.environ",
        {"PDF_BACKEND_API_KEY": TEST_API_KEY, "RATE_LIMIT_RETRIEVE_PER_MINUTE": "2"},
        clear=False,
    ):
        # Fresh app picks up rate limit setting
        limited_app = create_app(service=_make_fake_backend_service(_make_fake_pdf_service(empty=True)))
        lc = TestClient(limited_app)
        hdr = {"X-PDF-Search-Key": TEST_API_KEY}
        assert lc.post("/api/pdfs/search", json={"query": "returns"}, headers=hdr).status_code == 200
        assert lc.post("/api/pdfs/search", json={"query": "returns"}, headers=hdr).status_code == 200
        assert lc.post("/api/pdfs/search", json={"query": "returns"}, headers=hdr).status_code == 429
    _ = client


# ---------------------------------------------------------------------------
# 2. Live MCP Server (7 tools: 5 PG + 2 PDF) <-> Live FastAPI Backend proxy
# ---------------------------------------------------------------------------

def test_mcp_exposes_seven_tools_and_proxies_pdf_and_pg() -> None:
    pdf_svc = _make_fake_pdf_service()
    with patch.dict("os.environ", {"PDF_BACKEND_API_KEY": TEST_API_KEY}, clear=False):
        with _LiveBackend(pdf_svc) as backend, _LiveMCP(pdf_base_url=backend.base_url) as mcp_srv:
            async def _run() -> tuple[list[str], dict[str, dict[str, Any]]]:
                async with Client(mcp_srv.url, read_timeout_seconds=10.0) as client:
                    tools = [t.name for t in (await client.list_tools()).tools]
                    results: dict[str, dict[str, Any]] = {}
                    for name, args in [
                        ("browse_active_catalog", {"limit": 5}),
                        ("analyze_product_performance", {"sort_by": "revenue", "limit": 5}),
                        ("rollup_category_hierarchy", {"include_empty": True}),
                        ("summarize_product_reviews", {"limit": 5}),
                        ("list_active_offers", {"active_only": True}),
                        ("list_pdf_documents", {}),
                        ("search_pdf_documents", {"query": "return policy", "top_k": 3, "document_ids": [VALID_DOC_ID]}),
                    ]:
                        res = await client.call_tool(name, args)
                        txt = "".join(str(getattr(i, "text", "")) for i in (getattr(res, "content", None) or []))
                        results[name] = json.loads(txt)
                    return tools, results

            tool_names, out = asyncio.run(_run())

            expected = set(APPROVED_BUSINESS_MCP_TOOLS) | set(APPROVED_PDF_MCP_TOOLS)
            assert set(tool_names) == expected
            assert len(tool_names) == 7

            # All 5 PG tools still work unchanged.
            for pg_tool in APPROVED_BUSINESS_MCP_TOOLS:
                assert out[pg_tool]["status"] == "ok"
            assert len(mcp_srv.executor.calls) == 5

            # list_pdf_documents works.
            pdf_list = out["list_pdf_documents"]
            assert pdf_list["status"] == "ok"
            assert pdf_list["document_count"] == 1
            assert pdf_list["documents"][0]["filename"] == "return_policy.pdf"

            # search_pdf_documents works and preserves untrusted_source=True + citations.
            pdf_search = out["search_pdf_documents"]
            assert pdf_search["status"] == "ok"
            assert pdf_search["untrusted_source"] is True
            assert pdf_search["chunk_count"] == 1
            assert pdf_search["citations"][0]["page_number"] == 2
            assert TEST_API_KEY not in json.dumps(pdf_search)


def test_pg_tools_survive_pdf_backend_down_and_bad_key_and_invalid_inputs() -> None:
    dead_port = _free_port()
    with _LiveMCP(pdf_base_url=f"http://127.0.0.1:{dead_port}", pdf_timeout=1.5) as mcp_srv:
        async def _run_dead() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
            async with Client(mcp_srv.url, read_timeout_seconds=8.0) as client:
                pg_res = await client.call_tool("browse_active_catalog", {"limit": 3})
                list_res = await client.call_tool("list_pdf_documents", {})
                search_res = await client.call_tool("search_pdf_documents", {"query": "returns"})
                return (
                    json.loads("".join(getattr(i, "text", "") for i in pg_res.content)),
                    json.loads("".join(getattr(i, "text", "") for i in list_res.content)),
                    json.loads("".join(getattr(i, "text", "") for i in search_res.content)),
                )

        pg_out, list_out, search_out = asyncio.run(_run_dead())
        assert pg_out["status"] == "ok"
        assert list_out["status"] == "error"
        assert list_out["error_code"] in {"timeout", "service_unavailable"}
        assert search_out["status"] == "error"
        assert search_out["error_code"] in {"timeout", "service_unavailable"}

    # Wrong internal API key on MCP side -> sanitized error (key not leaked)
    pdf_svc = _make_fake_pdf_service()
    with patch.dict("os.environ", {"PDF_BACKEND_API_KEY": TEST_API_KEY}, clear=False):
        with _LiveBackend(pdf_svc) as backend:
            wrong_cfg = BusinessMCPServerSettings(
                pdf_backend_base_url=backend.base_url,
                pdf_backend_api_key="wrong-key-value-1234567890",
                pdf_backend_timeout_seconds=5.0,
            )
            bad_out = json.loads(
                search_pdf_documents_via_backend(settings=wrong_cfg, query="returns")
            )
            assert bad_out["status"] == "error"
            assert bad_out["error_code"] == "service_unavailable"
            assert "wrong-key-value" not in json.dumps(bad_out)

            # Invalid document_id & oversized response guard
            inv_out = json.loads(
                search_pdf_documents_via_backend(
                    settings=wrong_cfg, query="returns", document_ids=["invalid!"]
                )
            )
            assert inv_out["error_code"] == "invalid_arguments"

            tiny_cfg = BusinessMCPServerSettings(
                pdf_backend_base_url=backend.base_url,
                pdf_backend_api_key=TEST_API_KEY,
                pdf_backend_timeout_seconds=5.0,
                pdf_max_response_bytes=16,
            )
            big_list = json.loads(list_pdf_documents_via_backend(settings=tiny_cfg))
            assert big_list["error_code"] == "response_too_large"


def test_business_mcp_adapter_has_no_pdf_ml_or_chroma_imports() -> None:
    import subprocess
    import sys

    code = (
        "import sys; from business_mcp_server.server import app; "
        "bad = [m for m in ('chromadb','fitz','pymupdf','pytesseract','PIL','torch',"
        "'sentence_transformers','onnxruntime','google.genai') if m in sys.modules]; "
        "assert not bad, bad; print('CLEAN_IMPORTS_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr} stdout={proc.stdout}"
    assert "CLEAN_IMPORTS_OK" in proc.stdout

