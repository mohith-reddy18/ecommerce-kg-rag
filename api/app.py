"""FastAPI application with LangGraph orchestration, HttpOnly cookie sessions, and threads API."""

import logging
from contextlib import asynccontextmanager
from urllib.parse import urlparse

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from psycopg_pool import PoolTimeout

from api.auth import (
    PersonaAuthorizationError,
    Principal,
    get_authorized_personas,
    resolve_request_principal,
)
from api.config import AppSettings, load_settings
from api.middleware import ProductionSecurityMiddleware
from api.observability import log_event
from api.schemas import (
    ChatRequest,
    ChatResponse,
    DeleteThreadResponse,
    GraphResponse,
    HealthResponse,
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
        """Read and verify rag_sid HttpOnly cookie, issuing/persisting a session when absent or invalid."""
        candidate_sid = read_session_id_from_request(request, resolved_cookie_settings)
        session_id, is_new = svc.ensure_session(candidate_sid)
        if is_new or candidate_sid != session_id:
            set_session_cookie(response, session_id, resolved_cookie_settings)
        return session_id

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

    @fastapi_app.get("/api/health", response_model=HealthResponse, tags=["System"])
    def health_endpoint(svc: EcommerceRAGService = Depends(get_service)) -> HealthResponse:
        """Check connectivity and readiness of PostgreSQL, Neo4j Knowledge Graph, Neo4j vector index, and Groq."""
        return svc.check_health()

    @fastapi_app.get("/api/personas", response_model=PersonasResponse, tags=["Personas"])
    def list_personas_endpoint(
        request: Request,
        response: Response,
        svc: EcommerceRAGService = Depends(get_service),
    ) -> PersonasResponse:
        """Return ONLY personas authorized for the caller's session principal."""
        candidate_sid = read_session_id_from_request(request, resolved_cookie_settings)
        principal = resolve_request_principal(
            session_id=candidate_sid or "anonymous",
            registry=svc._get_persona_registry(),
        )
        return svc.list_personas(principal=principal)

    @fastapi_app.get("/api/graph", response_model=GraphResponse, tags=["Graph"])
    def graph_endpoint(
        request: Request,
        svc: EcommerceRAGService = Depends(get_service),
    ) -> GraphResponse:
        """Return the actual Neo4j AuraDB Knowledge Graph nodes and relationships."""
        try:
            candidate_sid = read_session_id_from_request(request, resolved_cookie_settings)
            principal = resolve_request_principal(
                session_id=candidate_sid or "anonymous",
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
        svc: EcommerceRAGService = Depends(get_service),
    ) -> RetrieveResponse:
        """Debug endpoint to inspect Neo4j vector search + graph hybrid schema retrieval."""
        try:
            candidate_sid = read_session_id_from_request(request, resolved_cookie_settings)
            principal = resolve_request_principal(
                session_id=candidate_sid or "anonymous",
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
            raise HTTPException(status_code=404, detail=str(exc)) from exc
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
            raise HTTPException(status_code=404, detail=str(exc)) from exc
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
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ThreadNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (RetrievalError, PersonaNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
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

    return fastapi_app


app = create_app()
