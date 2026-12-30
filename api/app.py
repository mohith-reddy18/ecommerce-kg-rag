"""FastAPI application with LangGraph orchestration, HttpOnly cookie sessions, and threads API."""

import asyncio
import hmac
import logging
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from urllib.parse import urlparse

import psycopg
from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from psycopg_pool import PoolTimeout

from api.auth import (
    PersonaAuthorizationError,
    Principal,
    get_authorized_personas,
    resolve_request_principal,
)
from api.config import AppSettings, load_settings
from api.events import EventStreamEmitter, ExecutionEvent, format_sse_frame
from api.middleware import ProductionSecurityMiddleware
from api.observability import log_event
from api.schemas import (
    ChatRequest,
    ChatResponse,
    DeleteThreadResponse,
    GraphResponse,
    HealthResponse,
    PDFDeleteResponse,
    PDFDocumentOut,
    PDFListResponse,
    PDFSearchChunkOut,
    PDFSearchCitationOut,
    PDFSearchRequest,
    PDFSearchResponse,
    PDFUploadItemResult,
    PDFUploadResponse,
    PersonaOut,
    PersonaSkillsUpdateRequest,
    PersonasResponse,
    RetrieveRequest,
    RetrieveResponse,
    ThreadCreateRequest,
    ThreadListResponse,
    ThreadMessagesResponse,
    ThreadOut,
)
from api.service import EcommerceRAGService
from db.pg_connection import PostgresConfigError, PostgresConnectionError
from knowledge_graph.neo4j_connection import Neo4jConfigError, Neo4jConnectionError
from persistence.conversation_store import ThreadNotFoundError
from personas_core.registry import PersonaNotFoundError
from persistence.session_cookies import (
    CookieSettings,
    clear_session_cookie,
    load_cookie_settings,
    read_session_id_from_request,
    set_session_cookie,
)
from retrieval.hybrid_retriever import RetrievalError
from semantic_gen.groq_client import GroqConfigError, GroqGenerationError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def create_app(
    settings: AppSettings | None = None,
    service: EcommerceRAGService | None = None,
    cookie_settings: CookieSettings | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application (supports injecting a mock service in tests)."""
    resolved_settings = settings or load_settings()
    resolved_cookie_settings = cookie_settings or load_cookie_settings()

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        if service is not None:
            fastapi_app.state.rag_service = service
        else:
            fastapi_app.state.rag_service = EcommerceRAGService(settings=resolved_settings)
        fastapi_app.state.rag_service.startup()
        try:
            yield
        finally:
            svc: EcommerceRAGService | None = getattr(fastapi_app.state, "rag_service", None)
            if svc is not None and service is None:
                svc.close()

    fastapi_app = FastAPI(
        title="E-commerce Knowledge Graph RAG API",
        description=(
            "Hybrid Graph RAG backend combining Sentence Transformers + Neo4j AuraDB "
            "vector search and graph traversal, LangChain + Groq NL2SQL, LangGraph orchestration, "
            "PostgreSQL checkpointing, and read-only PostgreSQL execution."
        ),
        version="2.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    allowed_origins = [o for o in resolved_settings.cors_origins if o != "*"]
    if len(allowed_origins) != len(resolved_settings.cors_origins):
        logger.warning("Wildcard '*' removed from CORS_ORIGINS because credentials=True requires explicit origins.")

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    allowed_origin_set = {o.rstrip("/").lower() for o in allowed_origins}
    fastapi_app.add_middleware(
        ProductionSecurityMiddleware,
        allowed_origin_set=allowed_origin_set,
    )

    def verify_csrf_origin(request: Request) -> None:
        """Reject cross-site mutating requests whose browser Origin/Referer is not an allowed frontend origin."""
        if request.method in ("GET", "HEAD", "OPTIONS"):
            return
        raw_origin = request.headers.get("origin")
        raw_referer = request.headers.get("referer")
        candidate = raw_origin or raw_referer
        if not candidate:
            return
        parsed = urlparse(candidate)
        if not parsed.scheme or not parsed.netloc:
            raise HTTPException(status_code=403, detail="CSRF verification failed: invalid Origin.")
        origin_norm = f"{parsed.scheme}://{parsed.netloc}".lower()
        self_origin = f"{request.url.scheme}://{request.url.netloc}".lower()
        if origin_norm != self_origin and origin_norm not in allowed_origin_set:
            raise HTTPException(status_code=403, detail="CSRF verification failed: untrusted Origin.")

    if service is not None:
        fastapi_app.state.rag_service = service

    def get_service(request: Request) -> EcommerceRAGService:
        if not hasattr(request.app.state, "rag_service"):
            request.app.state.rag_service = EcommerceRAGService(settings=resolved_settings)
        return request.app.state.rag_service

    def resolve_session(
        request: Request,
        response: Response,
        svc: EcommerceRAGService,
    ) -> str:
        """Verify HMAC signature AND server-side expiry/revocation; clear stale cookies when replaced."""
        raw_cookie = request.cookies.get(resolved_cookie_settings.cookie_name)
        candidate_sid = read_session_id_from_request(request, resolved_cookie_settings)
        session_id, is_new = svc.ensure_session(candidate_sid)
        if raw_cookie and (candidate_sid is None or is_new or candidate_sid != session_id):
            clear_session_cookie(response, resolved_cookie_settings)
        if is_new or candidate_sid != session_id:
            set_session_cookie(response, session_id, resolved_cookie_settings)
        return session_id

    def resolve_optional_active_session(
        request: Request,
        response: Response,
        svc: EcommerceRAGService,
    ) -> str | None:
        """Validate an optional incoming session cookie against server-side state, clearing if stale."""
        raw_cookie = request.cookies.get(resolved_cookie_settings.cookie_name)
        if not raw_cookie:
            return None
        candidate_sid = read_session_id_from_request(request, resolved_cookie_settings)
        if candidate_sid is None:
            clear_session_cookie(response, resolved_cookie_settings)
            return None
        try:
            is_active = svc.validate_session(candidate_sid)
        except Exception:
            # Do not break non-persistence read routes (e.g. /api/personas) when DB is transiently offline.
            return None
        if not is_active:
            clear_session_cookie(response, resolved_cookie_settings)
            return None
        return candidate_sid

    @fastapi_app.exception_handler(Exception)
    async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled backend error: %s", type(exc).__name__)
        headers: dict[str, str] = {}
        req_origin = (request.headers.get("origin") or "").strip().rstrip("/").lower()
        if req_origin and req_origin in allowed_origin_set:
            headers["Access-Control-Allow-Origin"] = request.headers["origin"].strip()
            headers["Access-Control-Allow-Credentials"] = "true"
            headers["Vary"] = "Origin"
        return JSONResponse(
            status_code=500,
            content={"detail": "An internal server error occurred. Check backend logs for details."},
            headers=headers,
        )

    @fastapi_app.get(
        "/api/health",
        response_model=HealthResponse,
        response_model_exclude_none=True,
        tags=["System"],
    )
    def health_endpoint(svc: EcommerceRAGService = Depends(get_service)) -> HealthResponse:
        """Check connectivity and readiness of PostgreSQL, Neo4j Knowledge Graph, Neo4j vector index, and Groq."""
        return svc.check_health()

    @fastapi_app.post("/api/session/revoke", tags=["Session"])
    def revoke_session_endpoint(
        request: Request,
        response: Response,
        svc: EcommerceRAGService = Depends(get_service),
    ) -> dict[str, bool]:
        """Revoke the active browser session server-side and clear the HttpOnly session cookie."""
        verify_csrf_origin(request)
        candidate_sid = read_session_id_from_request(request, resolved_cookie_settings)
        revoked = False
        if candidate_sid:
            try:
                revoked = svc.revoke_session(candidate_sid)
            except (PostgresConfigError, PostgresConnectionError, psycopg.OperationalError, psycopg.InterfaceError, PoolTimeout) as exc:
                raise HTTPException(
                    status_code=503,
                    detail=f"PostgreSQL service unavailable: {type(exc).__name__}",
                ) from exc
        clear_session_cookie(response, resolved_cookie_settings)
        return {"revoked": revoked}

    @fastapi_app.get("/api/personas", response_model=PersonasResponse, tags=["Personas"])
    def list_personas_endpoint(
        request: Request,
        response: Response,
        svc: EcommerceRAGService = Depends(get_service),
    ) -> PersonasResponse:
        """Return ONLY personas authorized for the caller's session principal (with session skill overrides)."""
        active_sid = resolve_optional_active_session(request, response, svc)
        principal = resolve_request_principal(
            session_id=active_sid or "anonymous",
            registry=svc._get_persona_registry(),
        )
        return svc.list_personas(principal=principal, session_id=active_sid)

    @fastapi_app.put("/api/personas/{persona_id}/skills", response_model=PersonaOut, tags=["Personas"])
    def update_persona_skills_endpoint(
        persona_id: str,
        payload: PersonaSkillsUpdateRequest,
        request: Request,
        response: Response,
        svc: EcommerceRAGService = Depends(get_service),
    ) -> PersonaOut:
        """Update session-scoped skills assigned to an authorized persona (never mutates shared YAML)."""
        verify_csrf_origin(request)
        try:
            session_id = resolve_session(request, response, svc)
            principal = resolve_request_principal(
                session_id=session_id,
                registry=svc._get_persona_registry(),
            )
            return svc.update_persona_skills(
                persona_id=persona_id,
                skill_names=payload.skill_names,
                session_id=session_id,
                principal=principal,
            )
        except PersonaAuthorizationError as exc:
            raise HTTPException(status_code=403, detail=str(exc), headers=_cookie_headers(response)) from exc
        except (PersonaNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc), headers=_cookie_headers(response)) from exc
        except (PostgresConfigError, PostgresConnectionError, psycopg.OperationalError, psycopg.InterfaceError, PoolTimeout) as exc:
            raise HTTPException(
                status_code=503,
                detail=f"PostgreSQL service unavailable: {type(exc).__name__}",
            ) from exc

    @fastapi_app.delete("/api/personas/{persona_id}/skills", response_model=PersonaOut, tags=["Personas"])
    def reset_persona_skills_endpoint(
        persona_id: str,
        request: Request,
        response: Response,
        svc: EcommerceRAGService = Depends(get_service),
    ) -> PersonaOut:
        """Reset a persona's skills back to its default YAML configuration for this session."""
        verify_csrf_origin(request)
        try:
            session_id = resolve_session(request, response, svc)
            principal = resolve_request_principal(
                session_id=session_id,
                registry=svc._get_persona_registry(),
            )
            return svc.reset_persona_skills(
                persona_id=persona_id,
                session_id=session_id,
                principal=principal,
            )
        except PersonaAuthorizationError as exc:
            raise HTTPException(status_code=403, detail=str(exc), headers=_cookie_headers(response)) from exc
        except (PersonaNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc), headers=_cookie_headers(response)) from exc
        except (PostgresConfigError, PostgresConnectionError, psycopg.OperationalError, psycopg.InterfaceError, PoolTimeout) as exc:
            raise HTTPException(
                status_code=503,
                detail=f"PostgreSQL service unavailable: {type(exc).__name__}",
            ) from exc

    @fastapi_app.get("/api/graph", response_model=GraphResponse, tags=["Graph"])
    def graph_endpoint(
        request: Request,
        response: Response,
        svc: EcommerceRAGService = Depends(get_service),
    ) -> GraphResponse:
        """Return the actual Neo4j AuraDB Knowledge Graph nodes and relationships."""
        try:
            active_sid = resolve_optional_active_session(request, response, svc)
            principal = resolve_request_principal(
                session_id=active_sid or "anonymous",
                registry=svc._get_persona_registry(),
            )
            if not principal.authorized_personas:
                raise HTTPException(status_code=403, detail="No roles authorized to inspect graph.")
            return svc.get_knowledge_graph()
        except (Neo4jConfigError, Neo4jConnectionError) as exc:
            log_event(logger, logging.ERROR, "graph.unavailable", error=type(exc).__name__)
            raise HTTPException(status_code=503, detail="Knowledge Graph service is temporarily unavailable.") from exc

    @fastapi_app.post("/api/retrieve", response_model=RetrieveResponse, tags=["Retrieval"])
    def retrieve_endpoint(
        payload: RetrieveRequest,
        request: Request,
        response: Response,
        svc: EcommerceRAGService = Depends(get_service),
    ) -> RetrieveResponse:
        """Debug endpoint to inspect Neo4j vector search + graph hybrid schema retrieval."""
        try:
            active_sid = resolve_optional_active_session(request, response, svc)
            principal = resolve_request_principal(
                session_id=active_sid or "anonymous",
                registry=svc._get_persona_registry(),
            )
            return svc.retrieve(payload, principal=principal)
        except PersonaAuthorizationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (RetrievalError, PersonaNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (Neo4jConfigError, Neo4jConnectionError) as exc:
            log_event(logger, logging.ERROR, "retrieve.unavailable", error=type(exc).__name__)
            raise HTTPException(status_code=503, detail="Retrieval service is temporarily unavailable.") from exc

    @fastapi_app.post("/api/threads", response_model=ThreadOut, status_code=201, tags=["Threads"])
    def create_thread_endpoint(
        request: Request,
        response: Response,
        payload: ThreadCreateRequest | None = None,
        svc: EcommerceRAGService = Depends(get_service),
    ) -> ThreadOut:
        """Create a persistent conversation thread owned by the active cookie session."""
        verify_csrf_origin(request)
        try:
            session_id = resolve_session(request, response, svc)
            return svc.create_thread(
                session_id=session_id,
                title=payload.title if payload else None,
            )
        except (PostgresConfigError, PostgresConnectionError, psycopg.OperationalError, psycopg.InterfaceError, PoolTimeout) as exc:
            raise HTTPException(
                status_code=503,
                detail=f"PostgreSQL service unavailable: {type(exc).__name__}",
            ) from exc

    @fastapi_app.get("/api/threads", response_model=ThreadListResponse, tags=["Threads"])
    def list_threads_endpoint(
        request: Request,
        response: Response,
        svc: EcommerceRAGService = Depends(get_service),
    ) -> ThreadListResponse:
        """List conversation threads owned by the active cookie session."""
        try:
            session_id = resolve_session(request, response, svc)
            return svc.list_threads(session_id=session_id)
        except (PostgresConfigError, PostgresConnectionError, psycopg.OperationalError, psycopg.InterfaceError, PoolTimeout) as exc:
            raise HTTPException(
                status_code=503,
                detail=f"PostgreSQL service unavailable: {type(exc).__name__}",
            ) from exc

    def _cookie_headers(response: Response) -> dict[str, str]:
        """Preserve Set-Cookie headers when FastAPI raises HTTPException."""
        hdrs: dict[str, str] = {}
        for k, v in response.raw_headers:
            if k.lower() == b"set-cookie":
                hdrs["Set-Cookie"] = v.decode("latin-1")
        return hdrs

    @fastapi_app.get(
        "/api/threads/{thread_id}/messages",
        response_model=ThreadMessagesResponse,
        tags=["Threads"],
    )
    def get_thread_messages_endpoint(
        thread_id: str,
        request: Request,
        response: Response,
        svc: EcommerceRAGService = Depends(get_service),
    ) -> ThreadMessagesResponse:
        """Retrieve all persisted messages and metadata for a session-owned thread."""
        try:
            session_id = resolve_session(request, response, svc)
            return svc.get_thread_messages(session_id=session_id, thread_id=thread_id)
        except ThreadNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail=str(exc),
                headers=_cookie_headers(response),
            ) from exc
        except (PostgresConfigError, PostgresConnectionError, psycopg.OperationalError, psycopg.InterfaceError, PoolTimeout) as exc:
            raise HTTPException(
                status_code=503,
                detail=f"PostgreSQL service unavailable: {type(exc).__name__}",
            ) from exc

    @fastapi_app.delete(
        "/api/threads/{thread_id}",
        response_model=DeleteThreadResponse,
        tags=["Threads"],
    )
    def delete_thread_endpoint(
        thread_id: str,
        request: Request,
        response: Response,
        svc: EcommerceRAGService = Depends(get_service),
    ) -> DeleteThreadResponse:
        """Delete a conversation thread owned by the active cookie session."""
        verify_csrf_origin(request)
        try:
            session_id = resolve_session(request, response, svc)
            return svc.delete_thread(session_id=session_id, thread_id=thread_id)
        except ThreadNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail=str(exc),
                headers=_cookie_headers(response),
            ) from exc
        except (PostgresConfigError, PostgresConnectionError, psycopg.OperationalError, psycopg.InterfaceError, PoolTimeout) as exc:
            raise HTTPException(
                status_code=503,
                detail=f"PostgreSQL service unavailable: {type(exc).__name__}",
            ) from exc

    @fastapi_app.post("/api/chat", response_model=ChatResponse, tags=["Chat"])
    def chat_endpoint(
        payload: ChatRequest,
        request: Request,
        response: Response,
        svc: EcommerceRAGService = Depends(get_service),
    ) -> ChatResponse:
        """Answer a natural-language question via LangGraph RAG and persist the turn."""
        verify_csrf_origin(request)
        try:
            session_id = resolve_session(request, response, svc)
            principal = resolve_request_principal(
                session_id=session_id,
                registry=svc._get_persona_registry(),
            )
            return svc.chat(payload, session_id=session_id, principal=principal)
        except PersonaAuthorizationError as exc:
            log_event(logger, logging.WARNING, "chat.forbidden", reason=str(exc))
            raise HTTPException(status_code=403, detail=str(exc), headers=_cookie_headers(response)) from exc
        except ThreadNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc), headers=_cookie_headers(response)) from exc
        except (RetrievalError, PersonaNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc), headers=_cookie_headers(response)) from exc
        except (
            GroqConfigError,
            Neo4jConfigError,
            Neo4jConnectionError,
            PostgresConfigError,
            PostgresConnectionError,
            psycopg.OperationalError,
            psycopg.InterfaceError,
            PoolTimeout,
        ) as exc:
            log_event(logger, logging.ERROR, "chat.service_unavailable", error=type(exc).__name__)
            raise HTTPException(
                status_code=503,
                detail="A required backend service is temporarily unavailable. Please retry.",
            ) from exc
        except GroqGenerationError as exc:
            log_event(logger, logging.ERROR, "chat.upstream_llm_error", error=type(exc).__name__)
            raise HTTPException(
                status_code=502,
                detail="The language model could not complete this request right now. Please retry.",
            ) from exc

    @fastapi_app.post("/api/chat/stream", tags=["Chat"])
    async def chat_stream_endpoint(
        payload: ChatRequest,
        request: Request,
        svc: EcommerceRAGService = Depends(get_service),
    ) -> StreamingResponse:
        """Real-time SSE endpoint streaming observable persona, skill, tool, DB, and answer events."""
        verify_csrf_origin(request)
        temp_resp = Response()
        def _precheck() -> tuple[str, Principal]:
            sid = resolve_session(request, temp_resp, svc)
            registry = svc._get_persona_registry()
            princ = resolve_request_principal(
                session_id=sid,
                registry=registry,
            )
            # Pre-validate persona authorization before opening the SSE stream.
            from api.auth import authorize_persona

            authorize_persona(princ, payload.persona, registry)
            return sid, princ

        try:
            session_id, principal = await asyncio.to_thread(_precheck)
        except PersonaAuthorizationError as exc:
            raise HTTPException(status_code=403, detail=str(exc), headers=_cookie_headers(temp_resp)) from exc
        except PersonaNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc), headers=_cookie_headers(temp_resp)) from exc
        except (PostgresConfigError, PostgresConnectionError, psycopg.OperationalError, psycopg.InterfaceError, PoolTimeout) as exc:
            raise HTTPException(
                status_code=503,
                detail="A required backend service is temporarily unavailable. Please retry.",
                headers=_cookie_headers(temp_resp),
            ) from exc

        loop = asyncio.get_running_loop()
        event_queue: asyncio.Queue[ExecutionEvent | None] = asyncio.Queue(maxsize=256)
        cancel_event = threading.Event()
        _terminal_event_types = frozenset({"request.completed", "request.failed", "request.cancelled"})

        def _put_with_backpressure(item: ExecutionEvent | None, priority: bool = False) -> None:
            if event_queue.full():
                if not priority:
                    # Drop oldest non-terminal queued event rather than blocking producer.
                    drained: list[ExecutionEvent | None] = []
                    dropped = False
                    while not event_queue.empty():
                        try:
                            cur = event_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                        if not dropped and cur is not None and cur.event_type not in _terminal_event_types:
                            dropped = True
                            continue
                        drained.append(cur)
                    for cur in drained:
                        try:
                            event_queue.put_nowait(cur)
                        except asyncio.QueueFull:
                            break
                    if not dropped and event_queue.full():
                        return
                else:
                    # Guarantee terminal events and EOF sentinel are always delivered.
                    drained_p: list[ExecutionEvent | None] = []
                    evicted = False
                    while not event_queue.empty():
                        try:
                            cur = event_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                        if not evicted and cur is not None and cur.event_type not in _terminal_event_types:
                            evicted = True
                            continue
                        drained_p.append(cur)
                    if not evicted and drained_p:
                        drained_p.pop(0)
                    for cur in drained_p:
                        try:
                            event_queue.put_nowait(cur)
                        except asyncio.QueueFull:
                            break
            try:
                event_queue.put_nowait(item)
            except asyncio.QueueFull:
                pass

        def _enqueue(ev: ExecutionEvent) -> None:
            is_priority = ev.event_type in _terminal_event_types
            try:
                loop.call_soon_threadsafe(_put_with_backpressure, ev, is_priority)
            except RuntimeError:
                pass

        emitter = EventStreamEmitter(
            thread_id=payload.thread_id or "",
            sink=_enqueue,
            cancel_event=cancel_event,
        )

        def _worker() -> None:
            try:
                emitter.emit(
                    "request.started",
                    stage="request",
                    status="running",
                    data={"question_len": len(payload.question)},
                )
                result = svc.chat(
                    payload,
                    session_id=session_id,
                    principal=principal,
                    event_emitter=emitter,
                )
                if not emitter.is_cancelled():
                    emitter.emit(
                        "request.completed",
                        stage="request",
                        status="completed",
                        data={"response": result.model_dump()},
                        persist=False,
                        sanitize=False,
                    )
            except InterruptedError:
                emitter.emit(
                    "request.cancelled",
                    stage="request",
                    status="cancelled",
                    data={"reason": "Client disconnected or cancelled request."},
                    persist=False,
                )
            except (PersonaAuthorizationError, ThreadNotFoundError, RetrievalError, PersonaNotFoundError, ValueError) as exc:
                emitter.emit(
                    "request.failed",
                    stage="request",
                    status="failed",
                    data={"error": str(exc)[:200]},
                    persist=False,
                )
            except Exception as exc:
                log_event(logger, logging.ERROR, "chat_stream.failed", error=type(exc).__name__)
                emitter.emit(
                    "request.failed",
                    stage="request",
                    status="failed",
                    data={"error": "Unable to complete request right now. Please retry."},
                    persist=False,
                )
            finally:
                emitter.close()
                try:
                    loop.call_soon_threadsafe(_put_with_backpressure, None, True)
                except RuntimeError:
                    pass

        worker_thread = threading.Thread(target=_worker, daemon=True)
        worker_thread.start()

        async def _sse_generator():
            try:
                while True:
                    if await request.is_disconnected():
                        cancel_event.set()
                        break
                    try:
                        ev = await asyncio.wait_for(event_queue.get(), timeout=1.0)
                    except asyncio.TimeoutError:
                        # Periodic SSE heartbeat keeps proxies/browsers from closing idle connections.
                        yield ": keep-alive\n\n"
                        continue
                    if ev is None:
                        break
                    yield format_sse_frame(ev)
            finally:
                cancel_event.set()

        sse_headers = {
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        }
        sse_headers.update(_cookie_headers(temp_resp))
        return StreamingResponse(
            _sse_generator(),
            media_type="text/event-stream",
            headers=sse_headers,
        )

    # ------------------------------------------------------------------
    # PDF RAG document management & real-time SSE ingestion endpoints
    # ------------------------------------------------------------------

    _DOC_ID_RE = re.compile(r"^[a-f0-9]{16}$")

    def _is_placeholder_secret(val: str) -> bool:
        low = val.strip().lower()
        return not low or "your_" in low or "replace_with" in low or low in {"changeme", "placeholder"}

    def _verify_pdf_search_api_key(request: Request) -> None:
        """Fail-closed constant-time verification of internal X-PDF-Search-Key header."""
        expected = (os.environ.get("PDF_BACKEND_API_KEY") or "").strip()
        if not expected or _is_placeholder_secret(expected) or len(expected) < 16:
            log_event(logger, logging.ERROR, "pdf_search.api_key_unconfigured")
            raise HTTPException(
                status_code=503,
                detail="PDF search service authentication is not configured.",
            )
        supplied = (request.headers.get("x-pdf-search-key") or "").strip()
        if not supplied or not hmac.compare_digest(
            supplied.encode("utf-8"), expected.encode("utf-8")
        ):
            log_event(logger, logging.WARNING, "pdf_search.auth_rejected")
            raise HTTPException(status_code=401, detail="Unauthorized.")

    @fastapi_app.post("/api/pdfs/search", response_model=PDFSearchResponse, tags=["PDFs"])
    def search_pdfs_endpoint(
        payload: PDFSearchRequest,
        request: Request,
        svc: EcommerceRAGService = Depends(get_service),
    ) -> PDFSearchResponse:
        """Read-only internal PDF hybrid search endpoint protected by X-PDF-Search-Key."""
        _verify_pdf_search_api_key(request)
        query = payload.query.strip()
        if len(query) < 2:
            raise HTTPException(status_code=400, detail="query must be at least 2 characters.")

        clean_doc_ids: list[str] | None = None
        if payload.document_ids is not None:
            clean_doc_ids = []
            for raw_id in payload.document_ids:
                cleaned_id = str(raw_id or "").strip().lower()
                if not _DOC_ID_RE.match(cleaned_id):
                    raise HTTPException(
                        status_code=400,
                        detail="Each document_id must be exactly 16 lowercase hex characters.",
                    )
                if cleaned_id not in clean_doc_ids:
                    clean_doc_ids.append(cleaned_id)
            if not clean_doc_ids:
                clean_doc_ids = None

        clean_filename = (payload.filename or "").strip() or None
        t0 = time.monotonic()
        try:
            res = svc._get_pdf_service().retrieve(
                query=query,
                top_k=payload.top_k,
                document_ids=clean_doc_ids,
                filename=clean_filename,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            log_event(logger, logging.ERROR, "pdf_search.failed", error=type(exc).__name__)
            raise HTTPException(
                status_code=503,
                detail="PDF search is temporarily unavailable.",
            ) from exc

        chunks_out: list[PDFSearchChunkOut] = []
        for ch in (res.chunks or []):
            meta = ch.get("metadata") or {}
            chunks_out.append(
                PDFSearchChunkOut(
                    document_id=str(meta.get("document_id") or ""),
                    filename=str(meta.get("filename") or "document.pdf"),
                    page_number=int(meta.get("page_number") or 1),
                    extraction_method=str(meta.get("extraction_method") or "digital"),
                    cosine_similarity=ch.get("cosine_similarity"),
                    bm25_score=ch.get("bm25_score"),
                    hybrid_score=ch.get("hybrid_score"),
                    rerank_score=ch.get("rerank_score"),
                    text=str(ch.get("text") or "")[:1200],
                )
            )
        citations_out = [
            PDFSearchCitationOut(
                kind=str(ct.get("kind") or "pdf"),
                document_id=str(ct.get("document_id") or ""),
                filename=str(ct.get("filename") or "document.pdf"),
                page_number=int(ct.get("page_number") or 1),
                extraction_method=str(ct.get("extraction_method") or "digital"),
                score=float(ct.get("score") or 0.0),
                excerpt=str(ct.get("excerpt") or "")[:280],
            )
            for ct in (res.citations or [])
        ]
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
        log_event(
            logger,
            logging.INFO,
            "pdf_search.completed",
            chunk_count=len(chunks_out),
            citation_count=len(citations_out),
            reranked=bool(res.reranked),
            duration_ms=elapsed_ms,
        )
        return PDFSearchResponse(
            status="ok",
            untrusted_source=True,
            query=query,
            chunk_count=len(chunks_out),
            reranked=bool(res.reranked),
            chunks=chunks_out,
            citations=citations_out,
            duration_ms=elapsed_ms,
        )

    @fastapi_app.get("/api/pdfs", response_model=PDFListResponse, tags=["PDFs"])
    def list_pdfs_endpoint(
        svc: EcommerceRAGService = Depends(get_service),
    ) -> PDFListResponse:
        """List all PDF documents indexed in ChromaDB (separate from Neo4j vector indexes)."""
        pdf_svc = svc._get_pdf_service()
        docs = [PDFDocumentOut(**d) for d in pdf_svc.list_documents()]
        return PDFListResponse(
            documents=docs,
            ephemeral_storage_warning=bool(getattr(pdf_svc.settings, "is_ephemeral_warning", False)),
        )

    @fastapi_app.post("/api/pdfs/upload", response_model=PDFUploadResponse, tags=["PDFs"])
    async def upload_pdfs_endpoint(
        request: Request,
        response: Response,
        files: list[UploadFile] = File(...),
        svc: EcommerceRAGService = Depends(get_service),
    ) -> PDFUploadResponse:
        """Upload and index one or more PDF documents with SHA-256 deduplication."""
        verify_csrf_origin(request)
        resolve_session(request, response, svc)
        pdf_svc = svc._get_pdf_service()
        max_files = int(getattr(pdf_svc.settings, "max_files_per_upload", 10))
        if not files:
            raise HTTPException(status_code=400, detail="Please select at least one PDF file.")
        if len(files) > max_files:
            raise HTTPException(status_code=400, detail=f"Maximum {max_files} PDF files per upload.")

        items: list[PDFUploadItemResult] = []
        for upload in files:
            filename = str(upload.filename or "document.pdf")
            try:
                content = await upload.read()
                res = await asyncio.to_thread(
                    pdf_svc.ingest_pdf,
                    file_content=content,
                    filename=filename,
                )
                items.append(
                    PDFUploadItemResult(
                        status=res["status"],
                        document_id=res.get("document_id"),
                        filename=res.get("filename", filename),
                        page_count=int(res.get("page_count") or 0),
                        chunk_count=int(res.get("chunk_count") or 0),
                        extraction_methods=list(res.get("extraction_methods") or []),
                        size_bytes=int(res.get("size_bytes") or len(content)),
                        message=str(res.get("message") or ""),
                    )
                )
            except (ValueError, RuntimeError) as exc:
                items.append(
                    PDFUploadItemResult(
                        status="error",
                        filename=filename,
                        message=str(exc),
                        error=type(exc).__name__,
                    )
                )
            except Exception as exc:
                log_event(logger, logging.ERROR, "pdf_upload.failed", error=type(exc).__name__)
                items.append(
                    PDFUploadItemResult(
                        status="error",
                        filename=filename,
                        message="Failed to process and index PDF.",
                        error=type(exc).__name__,
                    )
                )
        return PDFUploadResponse(results=items)

    @fastapi_app.post("/api/pdfs/upload/stream", tags=["PDFs"])
    async def upload_pdfs_stream_endpoint(
        request: Request,
        files: list[UploadFile] = File(...),
        svc: EcommerceRAGService = Depends(get_service),
    ) -> StreamingResponse:
        """Stream real SSE progress events while ingesting one or more uploaded PDFs."""
        verify_csrf_origin(request)
        temp_resp = Response()
        resolve_session(request, temp_resp, svc)
        pdf_svc = svc._get_pdf_service()
        max_files = int(getattr(pdf_svc.settings, "max_files_per_upload", 10))
        if not files:
            raise HTTPException(status_code=400, detail="Please select at least one PDF file.")
        if len(files) > max_files:
            raise HTTPException(status_code=400, detail=f"Maximum {max_files} PDF files per upload.")

        # Read file bytes on request coroutine before handing off to worker thread.
        payloads: list[tuple[str, bytes]] = []
        for upload in files:
            payloads.append((str(upload.filename or "document.pdf"), await upload.read()))

        loop = asyncio.get_running_loop()
        event_queue: asyncio.Queue[ExecutionEvent | None] = asyncio.Queue(maxsize=256)
        cancel_event = threading.Event()

        def _enqueue(ev: ExecutionEvent | None) -> None:
            try:
                event_queue.put_nowait(ev)
            except asyncio.QueueFull:
                try:
                    event_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                try:
                    event_queue.put_nowait(ev)
                except asyncio.QueueFull:
                    pass

        emitter = EventStreamEmitter(
            thread_id="pdf_upload",
            sink=lambda ev: loop.call_soon_threadsafe(_enqueue, ev),
            cancel_event=cancel_event,
        )

        def _progress(ev_type: str, ev_status: str, ev_data: dict[str, Any]) -> None:
            emitter.emit(ev_type, stage="pdf", status=ev_status, data=ev_data, persist=False)

        def _worker() -> None:
            results: list[dict[str, Any]] = []
            try:
                for idx in range(len(payloads)):
                    filename, content = payloads[idx]
                    payloads[idx] = ("", b"")
                    if cancel_event.is_set():
                        del content
                        break
                    try:
                        res = pdf_svc.ingest_pdf(
                            file_content=content,
                            filename=filename,
                            progress_callback=_progress,
                        )
                        results.append(res)
                    except (ValueError, RuntimeError) as exc:
                        results.append(
                            {
                                "status": "error",
                                "filename": filename,
                                "message": str(exc),
                                "error": type(exc).__name__,
                            }
                        )
                    except Exception as exc:
                        log_event(logger, logging.ERROR, "pdf_upload_stream.failed", error=type(exc).__name__)
                        results.append(
                            {
                                "status": "error",
                                "filename": filename,
                                "message": "Failed to process and index PDF.",
                                "error": type(exc).__name__,
                            }
                        )
                    finally:
                        del content
                emitter.emit(
                    "request.completed",
                    stage="request",
                    status="completed",
                    data={"results": results},
                    persist=False,
                    sanitize=False,
                )
            finally:
                emitter.close()
                try:
                    loop.call_soon_threadsafe(_enqueue, None)
                except RuntimeError:
                    pass

        threading.Thread(target=_worker, daemon=True).start()

        async def _sse_gen():
            try:
                while True:
                    if await request.is_disconnected():
                        cancel_event.set()
                        break
                    try:
                        ev = await asyncio.wait_for(event_queue.get(), timeout=1.0)
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    if ev is None:
                        break
                    yield format_sse_frame(ev)
            finally:
                cancel_event.set()

        sse_headers = {
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        }
        sse_headers.update(_cookie_headers(temp_resp))
        return StreamingResponse(
            _sse_gen(),
            media_type="text/event-stream",
            headers=sse_headers,
        )

    @fastapi_app.delete("/api/pdfs/{document_id}", response_model=PDFDeleteResponse, tags=["PDFs"])
    def delete_pdf_endpoint(
        document_id: str,
        request: Request,
        response: Response,
        svc: EcommerceRAGService = Depends(get_service),
    ) -> PDFDeleteResponse:
        """Delete an indexed PDF's vectors from ChromaDB and remove its stored original file."""
        verify_csrf_origin(request)
        resolve_session(request, response, svc)
        try:
            res = svc._get_pdf_service().delete_document(document_id)
            return PDFDeleteResponse(**res)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc), headers=_cookie_headers(response)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc), headers=_cookie_headers(response)) from exc

    return fastapi_app


app = create_app()
