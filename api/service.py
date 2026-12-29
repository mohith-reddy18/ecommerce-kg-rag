"""Service orchestration layer connecting LangGraph, LangChain, Neo4j, and PostgreSQL."""

from __future__ import annotations

import logging
import threading
import time
import uuid
import weakref
from typing import Any

from api.auth import (
    Principal,
    authorize_persona,
    compute_effective_permissions,
    get_authorized_personas,
    resolve_request_principal,
)
from api.config import AppSettings, load_settings
from api.memory_monitor import log_memory_stage
from api.observability import log_event
from api.schemas import (
    ChatRequest,
    ChatResponse,
    DeleteThreadResponse,
    GraphResponse,
    HealthComponentStatus,
    HealthResponse,
    PersonaOut,
    PersonaSkillOut,
    PersonasResponse,
    QueryResultsOut,
    RetrieveRequest,
    RetrieveResponse,
    ThreadListResponse,
    ThreadMessageOut,
    ThreadMessagesResponse,
    ThreadOut,
)
from db.pg_connection import (
    PostgresConfigError,
    PostgresConnectionError,
    PostgresPoolManager,
)
from embeddings.embedder import SchemaEmbedder
from embeddings.neo4j_vector_store import (
    DEFAULT_EMBEDDING_DIMENSION,
    Neo4jVectorStore,
    Neo4jVectorStoreError,
)
from knowledge_graph.neo4j_connection import (
    Neo4jConfigError,
    Neo4jConnectionError,
    Neo4jConnectionManager,
)
from nl2sql.answer_generator import GroqAnswerGenerator
from nl2sql.sql_generator import GroqSQLGenerator
from orchestration.checkpointer import PostgresCheckpointManager, get_checkpoint_delete_fn
from orchestration.state import build_initial_turn_state
from orchestration.workflow import EcommerceRAGWorkflow
from persistence.conversation_store import (
    ConversationRepository,
    PostgresConversationStore,
    ThreadRecord,
)
from persistence.schema import APP_SCHEMA_NAME
from personas_core.registry import PersonaRegistry, get_default_persona_registry
from personas_core.skill_selector import RoleSkillSelector
from retrieval.hybrid_retriever import HybridRetriever, RetrievalResult
from semantic_gen.groq_client import (
    GroqConfigError,
    GroqSemanticClient,
    get_groq_api_key,
    get_groq_model,
)
from sql_guard.executor import ReadOnlyPostgresExecutor
from sql_guard.validator import SQLValidator

logger = logging.getLogger(__name__)


def _thread_to_out(rec: ThreadRecord) -> ThreadOut:
    return ThreadOut(
        thread_id=rec.thread_id,
        title=rec.title,
        created_at=rec.created_at,
        updated_at=rec.updated_at,
        message_count=rec.message_count,
    )


class EcommerceRAGService:
    """Orchestrates LangGraph RAG workflow, PostgresSaver checkpointing, and persistent threads."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        retriever: HybridRetriever | None = None,
        sql_generator: GroqSQLGenerator | None = None,
        answer_generator: GroqAnswerGenerator | None = None,
        sql_validator: SQLValidator | None = None,
        sql_executor: ReadOnlyPostgresExecutor | None = None,
        neo4j_conn: Neo4jConnectionManager | None = None,
        pg_readonly_pool: PostgresPoolManager | None = None,
        pg_admin_pool: PostgresPoolManager | None = None,
        conversation_store: ConversationRepository | None = None,
        checkpointer: Any | None = None,
        persona_registry: PersonaRegistry | None = None,
        skill_selector: RoleSkillSelector | None = None,
        agent_chat_model: Any | None = None,
        pdf_service: Any | None = None,
        pg_mcp_client: Any | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self._injected_sql_generator = sql_generator is not None
        self._agent_chat_model = agent_chat_model
        self._pdf_service = pdf_service
        self._pg_mcp_client = pg_mcp_client
        self._owns_pg_mcp_client = pg_mcp_client is None
        self._neo4j_conn = neo4j_conn
        self._owns_neo4j = neo4j_conn is None

        self._pg_readonly_pool = pg_readonly_pool
        self._owns_pg_readonly = pg_readonly_pool is None

        self._pg_admin_pool = pg_admin_pool
        self._owns_pg_admin = pg_admin_pool is None
        self._conversation_store = conversation_store

        self._injected_checkpointer = checkpointer
        self._checkpoint_manager: PostgresCheckpointManager | None = None
        self._workflow: EcommerceRAGWorkflow | None = None

        self._vector_store: Neo4jVectorStore | None = None
        self._retriever = retriever
        self._sql_generator = sql_generator
        self._answer_generator = answer_generator
        self._sql_validator = sql_validator
        self._sql_executor = sql_executor
        self._persona_registry = persona_registry
        self._skill_selector = skill_selector
        self._component_lock = threading.RLock()
        self._thread_locks_guard = threading.Lock()
        self._thread_locks: weakref.WeakValueDictionary[str, threading.Lock] = (
            weakref.WeakValueDictionary()
        )

    def _get_thread_lock(self, thread_id: str) -> threading.Lock:
        with self._thread_locks_guard:
            lock = self._thread_locks.get(thread_id)
            if lock is None:
                lock = threading.Lock()
                self._thread_locks[thread_id] = lock
            return lock

    def startup(self) -> None:
        """Initialize persistent conversation tables and LangGraph PostgresSaver once on startup."""
        try:
            store = self._get_conversation_store()
            store.ensure_schema()
        except (PostgresConfigError, PostgresConnectionError) as exc:
            logger.warning("Conversation persistence deferred at startup: %s", exc)

        if self._injected_checkpointer is None:
            try:
                mgr = self._get_checkpoint_manager()
                mgr.setup()
            except (PostgresConfigError, PostgresConnectionError) as exc:
                logger.warning("LangGraph PostgresSaver setup deferred at startup: %s", exc)

    def _get_pg_readonly_pool(self) -> PostgresPoolManager:
        if self._pg_readonly_pool is None:
            self._pg_readonly_pool = PostgresPoolManager(readonly=True)
            self._owns_pg_readonly = True
        return self._pg_readonly_pool

    def _get_pg_admin_pool(self) -> PostgresPoolManager:
        if self._pg_admin_pool is None:
            self._pg_admin_pool = PostgresPoolManager(readonly=False)
            self._owns_pg_admin = True
        return self._pg_admin_pool

    def _get_conversation_store(self) -> ConversationRepository:
        if self._conversation_store is None:
            admin_pool = self._get_pg_admin_pool()
            self._conversation_store = PostgresConversationStore(
                pg_pool=admin_pool,
                schema_name=APP_SCHEMA_NAME,
            )
        return self._conversation_store

    def _get_checkpoint_manager(self) -> PostgresCheckpointManager:
        if self._checkpoint_manager is None:
            self._checkpoint_manager = PostgresCheckpointManager()
        return self._checkpoint_manager

    def _get_checkpointer(self) -> Any:
        if self._injected_checkpointer is not None:
            return self._injected_checkpointer
        return self._get_checkpoint_manager().setup()

    def _get_workflow(self) -> EcommerceRAGWorkflow:
        if self._workflow is None:
            cp = None
            try:
                cp = self._get_checkpointer()
            except (PostgresConfigError, PostgresConnectionError) as exc:
                logger.warning("Running LangGraph workflow without PostgreSQL checkpointer: %s", exc)
            self._workflow = EcommerceRAGWorkflow(
                get_retriever=self._get_retriever,
                get_sql_generator=self._get_sql_generator,
                get_sql_validator=self._get_sql_validator,
                get_sql_executor=self._get_sql_executor,
                get_answer_generator=self._get_answer_generator,
                get_skill_selector=self._get_skill_selector,
                get_persona_registry=self._get_persona_registry,
                get_agent_chat_model=self._get_agent_chat_model,
                get_pdf_service=self._get_pdf_service,
                get_pg_mcp_client=self._get_pg_mcp_client,
                retrieval_top_k=self.settings.retrieval_top_k,
                retrieval_max_tables=self.settings.retrieval_max_tables,
                checkpointer=cp,
            )
        return self._workflow

    def _get_pg_mcp_client(self) -> Any | None:
        """Lazily initialize the Streamable HTTP PostgreSQL MCP client when PG_MCP_ENABLED=true."""
        with self._component_lock:
            if self._pg_mcp_client is not None:
                return self._pg_mcp_client
            if not getattr(self.settings, "pg_mcp_enabled", False):
                return None
            from mcp_client.config import load_pg_mcp_client_settings
            from mcp_client.pg_mcp_client import PostgresMCPClient

            mcp_settings = load_pg_mcp_client_settings()
            if not mcp_settings.enabled:
                return None
            self._pg_mcp_client = PostgresMCPClient(settings=mcp_settings)
            self._owns_pg_mcp_client = True
            return self._pg_mcp_client

    def _get_pdf_service(self) -> Any:
        """Lazily initialize PDFRAGService matching Intelligent-RAG (shares embedder only when model matches)."""
        with self._component_lock:
            if self._pdf_service is None:
                from pdf_rag.config import load_pdf_settings
                from pdf_rag.pipeline import PDFRAGService

                pdf_cfg = load_pdf_settings()
                embedder = (
                    SchemaEmbedder(
                        model_name=self.settings.embedding_model,
                        provider=self.settings.embedding_provider,
                    )
                    if pdf_cfg.embedding_model == self.settings.embedding_model
                    else None
                )
                self._pdf_service = PDFRAGService(settings=pdf_cfg, embedder=embedder)
            return self._pdf_service

    def _get_persona_registry(self) -> PersonaRegistry:
        with self._component_lock:
            if self._persona_registry is None:
                self._persona_registry = get_default_persona_registry()
            return self._persona_registry

    def _get_skill_selector(self) -> RoleSkillSelector:
        registry = self._get_persona_registry()
        with self._component_lock:
            if self._skill_selector is None:
                self._skill_selector = RoleSkillSelector(registry=registry)
            return self._skill_selector

    def _get_agent_chat_model(self) -> Any | None:
        """Reuse ChatGroq client for skill-specific tool calls (skipped when unit tests inject fake SQL gen)."""
        if self._agent_chat_model is not None:
            return self._agent_chat_model
        if self._injected_sql_generator:
            return None
        sql_gen = self._get_sql_generator()
        runner = getattr(sql_gen, "_runner", None)
        if runner is not None and hasattr(runner, "_build_chat_model"):
            try:
                return runner._build_chat_model(temperature=0.0)
            except Exception:
                return None
        return None

    def _build_persona_out(
        self,
        *,
        active_principal: Principal,
        persona_cfg: Any,
        registry: PersonaRegistry,
        skill_override: list[str] | None = None,
    ) -> PersonaOut:
        eff_tables, eff_blocked = compute_effective_permissions(active_principal, persona_cfg)
        return PersonaOut(
            **persona_cfg.to_public_dict(
                is_default=(persona_cfg.id == active_principal.default_persona_id),
                skill_items=registry.get_role_skills_index(
                    persona_cfg.id,
                    include_instructions=True,
                    skill_override=skill_override,
                ),
                effective_allowed_tables=eff_tables,
                effective_blocked_columns=eff_blocked,
            ),
            is_customized=(skill_override is not None),
        )

    def list_personas(
        self,
        principal: Principal | None = None,
        *,
        session_id: str | None = None,
    ) -> PersonasResponse:
        registry = self._get_persona_registry()
        active_principal = principal or resolve_request_principal("anonymous", registry)
        overrides: dict[str, list[str]] = {}
        if session_id:
            try:
                overrides = self._get_conversation_store().get_session_persona_skills(session_id)
            except Exception:
                overrides = {}
        authorized_list = get_authorized_personas(active_principal, registry)
        items = [
            self._build_persona_out(
                active_principal=active_principal,
                persona_cfg=p,
                registry=registry,
                skill_override=overrides.get(p.id),
            )
            for p in authorized_list
        ]
        available_skills = [
            PersonaSkillOut(
                name=sk.name,
                domain=sk.domain,
                description=sk.description,
                instructions=sk.instructions,
                tools=list(sk.tools),
            )
            for sk in registry.list_skills()
        ]
        return PersonasResponse(
            personas=items,
            default_persona_id=active_principal.default_persona_id,
            available_skills=available_skills,
        )

    def update_persona_skills(
        self,
        *,
        persona_id: str,
        skill_names: list[str],
        session_id: str,
        principal: Principal,
    ) -> PersonaOut:
        registry = self._get_persona_registry()
        persona_cfg = authorize_persona(principal, persona_id, registry)
        validated: list[str] = []
        seen: set[str] = set()
        for raw in skill_names:
            slug = str(raw or "").strip().lower()
            if not slug:
                continue
            if registry.get_skill(slug) is None:
                raise ValueError(f"Unknown skill '{raw}'.")
            if slug not in seen:
                seen.add(slug)
                validated.append(slug)
        saved = self._get_conversation_store().set_session_persona_skills(
            session_id, persona_cfg.id, validated
        )
        return self._build_persona_out(
            active_principal=principal,
            persona_cfg=persona_cfg,
            registry=registry,
            skill_override=saved,
        )

    def reset_persona_skills(
        self,
        *,
        persona_id: str,
        session_id: str,
        principal: Principal,
    ) -> PersonaOut:
        registry = self._get_persona_registry()
        persona_cfg = authorize_persona(principal, persona_id, registry)
        self._get_conversation_store().reset_session_persona_skills(session_id, persona_cfg.id)
        return self._build_persona_out(
            active_principal=principal,
            persona_cfg=persona_cfg,
            registry=registry,
            skill_override=None,
        )

    def _reset_owned_pg_readonly(self) -> None:
        if self._owns_pg_readonly and self._pg_readonly_pool is not None:
            try:
                self._pg_readonly_pool.close()
            finally:
                self._pg_readonly_pool = None
                if self._sql_validator is not None:
                    self._sql_validator.pg_pool = None
                if self._sql_executor is not None and self._sql_executor._owns_pool is False:
                    self._sql_executor._pool = None

    def _get_vector_store(self, embedding_dimension: int | None = None) -> Neo4jVectorStore:
        neo4j_conn = None
        try:
            neo4j_conn = self._get_neo4j_conn()
        except (Neo4jConfigError, Neo4jConnectionError):
            neo4j_conn = None

        if self._vector_store is None:
            self._vector_store = Neo4jVectorStore(
                neo4j_conn=neo4j_conn,
                table_index_name=self.settings.neo4j_table_vector_index,
                column_index_name=self.settings.neo4j_column_vector_index,
                embedding_model=self.settings.embedding_model,
                embedding_dimension=embedding_dimension or DEFAULT_EMBEDDING_DIMENSION,
            )
        elif neo4j_conn is not None and self._vector_store._neo4j_conn is None:
            self._vector_store._neo4j_conn = neo4j_conn
        return self._vector_store

    def _get_neo4j_conn(self) -> Neo4jConnectionManager:
        if self._neo4j_conn is None:
            self._neo4j_conn = Neo4jConnectionManager()
            self._owns_neo4j = True
        return self._neo4j_conn

    def _reset_owned_neo4j(self) -> None:
        if self._owns_neo4j and self._neo4j_conn is not None:
            try:
                self._neo4j_conn.close()
            finally:
                self._neo4j_conn = None
                if self._retriever is not None and hasattr(self._retriever, "_neo4j_conn"):
                    self._retriever._neo4j_conn = None
                if self._vector_store is not None:
                    self._vector_store._neo4j_conn = None

    def _get_retriever(self) -> HybridRetriever:
        with self._component_lock:
            if self._retriever is None:
                embedder = SchemaEmbedder(
                    model_name=self.settings.embedding_model,
                    provider=self.settings.embedding_provider,
                )
                vector_store = self._get_vector_store(embedding_dimension=embedder.embedding_dimension)
                neo4j_conn = None
                try:
                    neo4j_conn = self._get_neo4j_conn()
                except (Neo4jConfigError, Neo4jConnectionError):
                    neo4j_conn = None
                self._retriever = HybridRetriever(
                    embedder=embedder,
                    vector_store=vector_store,
                    neo4j_conn=neo4j_conn,
                    table_index_name=self.settings.neo4j_table_vector_index,
                    column_index_name=self.settings.neo4j_column_vector_index,
                )
            elif (
                hasattr(self._retriever, "_neo4j_conn")
                and self._retriever._neo4j_conn is None
                and self._neo4j_conn is not None
            ):
                self._retriever._neo4j_conn = self._neo4j_conn
                if getattr(self._retriever, "_vector_store", None) is not None:
                    self._retriever._vector_store._neo4j_conn = self._neo4j_conn
            return self._retriever

    def _get_sql_generator(self) -> GroqSQLGenerator:
        with self._component_lock:
            if self._sql_generator is None:
                self._sql_generator = GroqSQLGenerator()
            return self._sql_generator

    def _get_answer_generator(self) -> GroqAnswerGenerator:
        with self._component_lock:
            if self._answer_generator is None:
                self._answer_generator = GroqAnswerGenerator()
            return self._answer_generator

    def _get_sql_validator(self) -> SQLValidator:
        if self._sql_validator is None:
            pg_pool = None
            try:
                pg_pool = self._get_pg_readonly_pool()
            except (PostgresConfigError, PostgresConnectionError):
                pg_pool = None
            self._sql_validator = SQLValidator(
                schema_path=self.settings.schema_path,
                pg_pool=pg_pool,
                pg_schema=self.settings.pg_schema,
                max_rows=self.settings.sql_max_rows,
            )
        elif (
            getattr(self._sql_validator, "validate_via_db", False)
            and getattr(self._sql_validator, "pg_pool", "SET") is None
        ):
            try:
                self._sql_validator.pg_pool = self._get_pg_readonly_pool()
            except (PostgresConfigError, PostgresConnectionError):
                pass
        return self._sql_validator

    def _get_sql_executor(self) -> ReadOnlyPostgresExecutor:
        if self._sql_executor is None:
            pg_pool = None
            try:
                pg_pool = self._get_pg_readonly_pool()
            except (PostgresConfigError, PostgresConnectionError):
                pg_pool = None
            self._sql_executor = ReadOnlyPostgresExecutor(
                pg_pool=pg_pool,
                timeout_seconds=self.settings.sql_timeout_seconds,
                schema_name=self.settings.pg_schema,
            )
        elif (
            hasattr(self._sql_executor, "_pool")
            and self._sql_executor._pool is None
            and getattr(self._sql_executor, "_owns_pool", True) is False
        ):
            try:
                self._sql_executor._pool = self._get_pg_readonly_pool()
            except (PostgresConfigError, PostgresConnectionError):
                pass
        return self._sql_executor

    # ------------------------------------------------------------------
    # Session & Persistent Thread APIs
    # ------------------------------------------------------------------

    def ensure_session(self, candidate_session_id: str | None) -> tuple[str, bool]:
        """Validate cookie session in PostgreSQL (expiry + revocation) or issue a new session."""
        return self._get_conversation_store().ensure_session(candidate_session_id)

    def validate_session(self, candidate_session_id: str | None) -> bool:
        """Check server-side whether a signed cookie session is active (non-expired, non-revoked)."""
        return self._get_conversation_store().validate_session(candidate_session_id)

    def revoke_session(self, session_id: str | None) -> bool:
        """Revoke a session server-side so it cannot be reused."""
        return self._get_conversation_store().revoke_session(session_id)

    def cleanup_expired_sessions(self, grace_seconds: int = 86400) -> int:
        """Remove expired or long-revoked sessions safely without touching active sessions."""
        return self._get_conversation_store().cleanup_expired_sessions(grace_seconds=grace_seconds)

    def create_thread(self, session_id: str, title: str | None = None) -> ThreadOut:
        rec = self._get_conversation_store().create_thread(session_id=session_id, title=title)
        return _thread_to_out(rec)

    def list_threads(self, session_id: str) -> ThreadListResponse:
        threads = self._get_conversation_store().list_threads(session_id=session_id)
        return ThreadListResponse(threads=[_thread_to_out(t) for t in threads])

    def get_thread_messages(self, session_id: str, thread_id: str) -> ThreadMessagesResponse:
        store = self._get_conversation_store()
        thread = store.get_thread(session_id=session_id, thread_id=thread_id)
        msgs = store.get_thread_messages(session_id=session_id, thread_id=thread_id)
        return ThreadMessagesResponse(
            thread=_thread_to_out(thread),
            messages=[
                ThreadMessageOut(
                    message_id=m.message_id,
                    thread_id=m.thread_id,
                    role=m.role,  # type: ignore[arg-type]
                    content=m.content,
                    metadata=m.metadata_json,
                    created_at=m.created_at,
                )
                for m in msgs
            ],
        )

    def delete_thread(self, session_id: str, thread_id: str) -> DeleteThreadResponse:
        store = self._get_conversation_store()
        store.delete_thread(session_id=session_id, thread_id=thread_id)
        try:
            cp = self._get_checkpointer()
            del_fn = get_checkpoint_delete_fn(cp)
            if del_fn is not None:
                del_fn(thread_id)
        except Exception as exc:
            logger.warning("Checkpoint cleanup skipped for thread %s: %s", thread_id, exc)
        return DeleteThreadResponse(deleted=True, thread_id=thread_id)

    # ------------------------------------------------------------------
    # Health, Graph, Retrieval & LangGraph Chat
    # ------------------------------------------------------------------

    def check_health(self) -> HealthResponse:
        """Check PostgreSQL, Neo4j Graph, Neo4j Vector Index, and Groq health without leaking secrets."""
        try:
            pg_pool = self._get_pg_readonly_pool()
            table_count = pg_pool.verify_connectivity()
            pg_status = HealthComponentStatus(
                status="ok",
                details=(
                    f"Connected (read-only role '{pg_pool.config.user}') to "
                    f"'{pg_pool.config.database}', {table_count} tables available."
                ),
            )
        except PostgresConfigError as exc:
            pg_status = HealthComponentStatus(status="error", details=str(exc))
        except PostgresConnectionError as exc:
            self._reset_owned_pg_readonly()
            pg_status = HealthComponentStatus(status="error", details=str(exc))
        except Exception as exc:
            self._reset_owned_pg_readonly()
            pg_status = HealthComponentStatus(
                status="error",
                details=f"PostgreSQL unavailable: {type(exc).__name__}",
            )

        try:
            neo4j_conn = self._get_neo4j_conn()
            neo4j_conn.verify_connectivity()
            neo4j_status = HealthComponentStatus(
                status="ok",
                details=f"Connected to AuraDB database '{neo4j_conn.config.database}'.",
            )
        except (Neo4jConfigError, Neo4jConnectionError) as exc:
            self._reset_owned_neo4j()
            neo4j_status = HealthComponentStatus(status="error", details=str(exc))
        except Exception as exc:
            self._reset_owned_neo4j()
            neo4j_status = HealthComponentStatus(
                status="error",
                details=f"Neo4j check failed: {type(exc).__name__}",
            )

        try:
            if neo4j_status.status != "ok":
                raise Neo4jVectorStoreError("Neo4j AuraDB connection unavailable.")
            vector_store = self._get_vector_store()
            indexes = vector_store.get_vector_indexes_status()
            counts = vector_store.count_embedded_nodes()
            t_state = indexes[self.settings.neo4j_table_vector_index].get("state")
            c_state = indexes[self.settings.neo4j_column_vector_index].get("state")
            emb_tables = counts.get("embedded_tables", 0)
            emb_cols = counts.get("embedded_columns", 0)
            if t_state == "ONLINE" and c_state == "ONLINE" and emb_tables > 0 and emb_cols > 0:
                vector_status = HealthComponentStatus(
                    status="ok",
                    details=(
                        f"Indexes '{self.settings.neo4j_table_vector_index}' & "
                        f"'{self.settings.neo4j_column_vector_index}' ONLINE "
                        f"({emb_tables} Tables, {emb_cols} Columns embedded)."
                    ),
                )
            else:
                vector_status = HealthComponentStatus(
                    status="error",
                    details=(
                        f"Vector indexes: {self.settings.neo4j_table_vector_index}={t_state}, "
                        f"{self.settings.neo4j_column_vector_index}={c_state} "
                        f"({emb_tables} Tables, {emb_cols} Columns embedded)."
                    ),
                )
        except (Neo4jVectorStoreError, Neo4jConfigError, Neo4jConnectionError) as exc:
            vector_status = HealthComponentStatus(status="error", details=str(exc))
        except Exception as exc:
            vector_status = HealthComponentStatus(
                status="error",
                details=f"Neo4j vector index check failed: {type(exc).__name__}",
            )

        try:
            get_groq_api_key()
            model = get_groq_model()
            groq_status = HealthComponentStatus(
                status="ok",
                details=f"Configured (model='{model}').",
            )
        except GroqConfigError:
            groq_status = HealthComponentStatus(
                status="error",
                details="GROQ_API_KEY is not configured.",
            )

        mcp_status: HealthComponentStatus | None = None
        mcp_client = self._get_pg_mcp_client()
        if mcp_client is not None:
            ok, details = mcp_client.check_health()
            mcp_status = HealthComponentStatus(status="ok" if ok else "error", details=details)

        all_ok = all(
            s.status == "ok"
            for s in (pg_status, neo4j_status, vector_status, groq_status)
        )
        return HealthResponse(
            status="healthy" if all_ok else "degraded",
            postgresql=pg_status,
            neo4j=neo4j_status,
            neo4j_vector_index=vector_status,
            groq=groq_status,
            postgresql_mcp=mcp_status,
        )

    def get_knowledge_graph(self) -> GraphResponse:
        """Fetch all Table/Column nodes and HAS_COLUMN/REFERENCES edges from Neo4j AuraDB."""

        def _fetch_graph(tx: Any) -> dict[str, Any]:
            tables = [
                dict(rec)
                for rec in tx.run(
                    "MATCH (t:Table) "
                    "RETURN t.id AS id, t.table_name AS table_name, "
                    "t.description AS description, t.primary_keys AS primary_keys "
                    "ORDER BY t.table_name"
                )
            ]
            columns = [
                dict(rec)
                for rec in tx.run(
                    "MATCH (c:Column) "
                    "RETURN c.id AS id, c.column_name AS column_name, "
                    "c.parent_table AS parent_table, c.data_type AS data_type, "
                    "c.description AS description, c.is_primary_key AS is_primary_key, "
                    "c.is_foreign_key AS is_foreign_key, c.not_null AS not_null "
                    "ORDER BY c.parent_table, c.column_name"
                )
            ]
            has_cols = [
                dict(rec)
                for rec in tx.run(
                    "MATCH (t:Table)-[r:HAS_COLUMN]->(c:Column) "
                    "RETURN t.id AS source, c.id AS target, "
                    "t.table_name AS source_table, c.column_name AS source_column "
                    "ORDER BY t.table_name, c.column_name"
                )
            ]
            refs = [
                dict(rec)
                for rec in tx.run(
                    "MATCH (src:Column)-[r:REFERENCES]->(tgt:Column) "
                    "RETURN r.id AS id, src.id AS source, tgt.id AS target, "
                    "r.source_table AS source_table, r.source_column AS source_column, "
                    "r.referenced_table AS referenced_table, r.referenced_column AS referenced_column, "
                    "r.on_delete AS on_delete, r.description AS description "
                    "ORDER BY r.source_table, r.source_column"
                )
            ]
            return {"tables": tables, "columns": columns, "has_cols": has_cols, "refs": refs}

        try:
            neo4j_conn = self._get_neo4j_conn()
            database = neo4j_conn.config.database
            raw = neo4j_conn.execute_read(_fetch_graph)
        except Neo4jConnectionError:
            self._reset_owned_neo4j()
            raise

        nodes: list[dict[str, Any]] = []
        for t in raw["tables"]:
            nodes.append(
                {
                    "id": str(t["id"]),
                    "node_type": "table",
                    "label": str(t["table_name"]),
                    "table_name": str(t["table_name"]),
                    "description": str(t.get("description") or ""),
                    "primary_keys": str(t.get("primary_keys") or ""),
                }
            )
        for c in raw["columns"]:
            nodes.append(
                {
                    "id": str(c["id"]),
                    "node_type": "column",
                    "label": f"{c['parent_table']}.{c['column_name']}",
                    "table_name": str(c["parent_table"]),
                    "column_name": str(c["column_name"]),
                    "data_type": str(c.get("data_type") or "TEXT"),
                    "description": str(c.get("description") or ""),
                    "is_primary_key": bool(c.get("is_primary_key", False)),
                    "is_foreign_key": bool(c.get("is_foreign_key", False)),
                    "not_null": bool(c.get("not_null", False)),
                }
            )

        edges: list[dict[str, Any]] = []
        for hc in raw["has_cols"]:
            src_t = str(hc["source_table"])
            src_c = str(hc["source_column"])
            edges.append(
                {
                    "id": f"HAS_COLUMN:{src_t}.{src_c}",
                    "edge_type": "HAS_COLUMN",
                    "source": str(hc["source"]),
                    "target": str(hc["target"]),
                    "source_table": src_t,
                    "source_column": src_c,
                    "description": f"{src_t} has column {src_c}.",
                }
            )
        for rf in raw["refs"]:
            edges.append(
                {
                    "id": str(rf["id"]),
                    "edge_type": "REFERENCES",
                    "source": str(rf["source"]),
                    "target": str(rf["target"]),
                    "source_table": str(rf["source_table"]),
                    "source_column": str(rf["source_column"]),
                    "referenced_table": str(rf["referenced_table"]),
                    "referenced_column": str(rf["referenced_column"]),
                    "on_delete": str(rf.get("on_delete") or "NO ACTION"),
                    "description": str(rf.get("description") or ""),
                }
            )

        return GraphResponse(
            database=database,
            table_count=len(raw["tables"]),
            column_count=len(raw["columns"]),
            has_column_count=len(raw["has_cols"]),
            references_count=len(raw["refs"]),
            nodes=nodes,
            edges=edges,
        )

    def retrieve(
        self,
        request: RetrieveRequest,
        *,
        principal: Principal | None = None,
    ) -> RetrieveResponse:
        """Run role-scoped Hybrid Retrieval for debugging and inspection."""
        start = time.monotonic()
        registry = self._get_persona_registry()
        active_principal = principal or resolve_request_principal("anonymous", registry)
        active_persona = authorize_persona(active_principal, None, registry)
        eff_tables, eff_blocked = compute_effective_permissions(active_principal, active_persona)
        retriever = self._get_retriever()
        try:
            try:
                result: RetrievalResult = retriever.retrieve(
                    question=request.question,
                    top_k=request.top_k or self.settings.retrieval_top_k,
                    max_tables=request.max_tables or self.settings.retrieval_max_tables,
                    expand_neighbors=request.expand_neighbors,
                    allowed_tables=eff_tables,
                    blocked_columns=eff_blocked,
                )
            except TypeError:
                result = retriever.retrieve(
                    question=request.question,
                    top_k=request.top_k or self.settings.retrieval_top_k,
                    max_tables=request.max_tables or self.settings.retrieval_max_tables,
                    expand_neighbors=request.expand_neighbors,
                )
        except Neo4jConnectionError:
            self._reset_owned_neo4j()
            raise
        elapsed_ms = (time.monotonic() - start) * 1000.0
        log_event(
            logger,
            logging.INFO,
            "retrieve.completed",
            persona=active_persona.id,
            table_count=len(result.tables),
            rel_count=len(result.relationships),
            duration_ms=round(elapsed_ms, 2),
        )
        payload = result.to_dict()
        payload["duration_ms"] = round(elapsed_ms, 2)
        return RetrieveResponse(**payload)

    def chat(
        self,
        request: ChatRequest,
        *,
        session_id: str | None = None,
        principal: Principal | None = None,
        event_emitter: Any | None = None,
    ) -> ChatResponse:
        """Execute stateful LangGraph RAG workflow and persist turn messages cleanly."""
        from api.events import reset_active_emitter, set_active_emitter

        emitter_token = set_active_emitter(event_emitter)
        pipeline_start = time.monotonic()
        log_memory_stage("chat.start")
        try:
            store = self._get_conversation_store()
            active_session_id = session_id or store.ensure_session(None)[0]

            # 0. Authorize requested persona server-side & compute independent RBAC intersection.
            registry = self._get_persona_registry()
            active_principal = principal or resolve_request_principal(active_session_id, registry)
            active_persona = authorize_persona(active_principal, request.persona, registry)
            eff_tables, eff_blocked = compute_effective_permissions(active_principal, active_persona)

            # 1. Resolve or create thread safely (verifying session ownership when thread_id is given).
            if request.thread_id:
                thread_rec = store.get_thread(active_session_id, request.thread_id)
                active_thread_id = thread_rec.thread_id
            else:
                thread_rec = store.create_thread(active_session_id)
                active_thread_id = thread_rec.thread_id

            if event_emitter is not None:
                event_emitter.set_thread_id(active_thread_id)
                event_emitter.emit(
                    "request.accepted",
                    stage="request",
                    status="completed",
                    data={"thread_id": active_thread_id, "persona": active_persona.name},
                )

            # 2-5 serialize per thread_id so concurrent requests on the same thread do not
            # interleave LangGraph checkpoints or duplicate history reads.
            thread_lock = self._get_thread_lock(active_thread_id)
            with thread_lock:
                # 2. Idempotency check if caller supplied client_request_id.
                if request.client_request_id:
                    cached = store.get_cached_assistant_response(
                        active_session_id, active_thread_id, request.client_request_id
                    )
                    if cached is not None:
                        return ChatResponse(**cached)

                # 3. Load persisted history from PostgreSQL; fall back to request.history only if thread is empty.
                persisted_history = store.get_recent_history(active_session_id, active_thread_id, limit=12)
                if persisted_history:
                    effective_history = persisted_history
                else:
                    effective_history = [{"role": m.role, "content": m.content} for m in request.history]

                logger.info(
                    "Processing chat request (thread=%s, question_len=%d)",
                    active_thread_id,
                    len(request.question),
                )

                # 4. Run LangGraph StateGraph with thread_id checkpoint config.
                skill_overrides: dict[str, list[str]] = {}
                try:
                    skill_overrides = store.get_session_persona_skills(active_session_id)
                except Exception:
                    skill_overrides = {}
                persona_skill_override = skill_overrides.get(active_persona.id)

                initial_state = build_initial_turn_state(
                    question=request.question,
                    thread_id=active_thread_id,
                    session_id=active_session_id,
                    conversation_history=effective_history,
                    persona=active_persona.id,
                    persona_name=active_persona.name,
                    persona_description=active_persona.description,
                    persona_domains=list(active_persona.domains),
                    authorized_allowed_tables=sorted(eff_tables),
                    authorized_blocked_columns=sorted(eff_blocked),
                    active_persona_skills=persona_skill_override,
                )
                workflow = self._get_workflow()
                try:
                    final_state = workflow.run(
                        initial_state,
                        thread_id=active_thread_id,
                        top_k=request.top_k,
                    )
                except Neo4jConnectionError:
                    self._reset_owned_neo4j()
                    raise

                if event_emitter is not None and event_emitter.is_cancelled():
                    raise InterruptedError("Request cancelled by client.")

                total_ms = round((time.monotonic() - pipeline_start) * 1000.0, 2)
                timings = dict(final_state.get("timings") or {})
                timings.pop("top_k_override", None)
                timings["total_ms"] = total_ms
                sql_exec_ms = round(float(timings.get("sql_exec_ms", 0.0)), 2)

                q_res_dict = final_state.get("query_results") or {}
                sql_to_show = final_state.get("validated_sql") or final_state.get("generated_sql")
                if final_state.get("answerable") is False:
                    sql_to_show = None

                timeline = event_emitter.snapshot_timeline() if event_emitter is not None else []
                response_obj = ChatResponse(
                    question=request.question,
                    thread_id=active_thread_id,
                    answerable=bool(final_state.get("answerable", False)),
                    answer=str(final_state.get("answer") or ""),
                    generated_sql=sql_to_show,
                    sql_explanation=final_state.get("sql_explanation"),
                    retrieved_tables=list(final_state.get("retrieved_tables") or []),
                    relevant_relationships=list(final_state.get("relevant_relationships") or []),
                    query_results=QueryResultsOut(
                        columns=list(q_res_dict.get("columns") or []),
                        rows=list(q_res_dict.get("rows") or []),
                        row_count=int(q_res_dict.get("row_count") or 0),
                        truncated=bool(q_res_dict.get("truncated") or False),
                    ),
                    citations=list(final_state.get("citations") or []),
                    pdf_citations=list(final_state.get("pdf_citations") or []),
                    persona=str(final_state.get("persona") or active_persona.id),
                    persona_name=str(final_state.get("persona_name") or active_persona.name),
                    persona_domains=list(final_state.get("persona_domains") or active_persona.domains),
                    loaded_skills=list(final_state.get("loaded_skills") or []),
                    unlocked_tools=list(final_state.get("unlocked_tools") or []),
                    skill_tool_calls=list(final_state.get("skill_tool_calls") or []),
                    agent_tool_calls=list(final_state.get("agent_tool_calls") or []),
                    execution_timeline=timeline,
                    timings=timings,
                    execution_duration_ms=total_ms,
                    sql_duration_ms=sql_exec_ms,
                    error=final_state.get("error"),
                )

                # 5. Persist user & assistant messages with full evidence metadata in PostgreSQL.
                store.save_turn_messages(
                    session_id=active_session_id,
                    thread_id=active_thread_id,
                    user_content=request.question,
                    assistant_content=response_obj.answer,
                    assistant_metadata=response_obj.model_dump(),
                    client_request_id=request.client_request_id,
                )
                log_event(
                    logger,
                    logging.INFO,
                    "chat.completed",
                    thread_id=active_thread_id,
                    persona=response_obj.persona,
                    loaded_skills=response_obj.loaded_skills,
                    tool_call_count=len(response_obj.skill_tool_calls) + len(response_obj.agent_tool_calls),
                    answerable=response_obj.answerable,
                    retrieval_ms=timings.get("retrieval_ms"),
                    skill_select_ms=timings.get("skill_select_ms"),
                    agent_tools_ms=timings.get("agent_tools_ms"),
                    sql_gen_ms=timings.get("sql_gen_ms"),
                    sql_exec_ms=timings.get("sql_exec_ms"),
                    answer_ms=timings.get("answer_ms"),
                    total_ms=total_ms,
                )
                log_memory_stage("chat.end", extra=f"thread={active_thread_id}")
                return response_obj
        finally:
            reset_active_emitter(emitter_token)

    def close(self) -> None:
        if self._owns_neo4j and self._neo4j_conn is not None:
            self._neo4j_conn.close()
        if self._owns_pg_readonly and self._pg_readonly_pool is not None:
            self._pg_readonly_pool.close()
        if self._owns_pg_admin and self._pg_admin_pool is not None:
            self._pg_admin_pool.close()
        if self._checkpoint_manager is not None:
            self._checkpoint_manager.close()
        if self._sql_executor is not None and hasattr(self._sql_executor, "close"):
            self._sql_executor.close()
        if self._owns_pg_mcp_client and self._pg_mcp_client is not None and hasattr(self._pg_mcp_client, "close"):
            self._pg_mcp_client.close()
