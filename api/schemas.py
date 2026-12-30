"""Pydantic request and response schemas for the FastAPI RAG API."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthComponentStatus(BaseModel):
    status: Literal["ok", "error"]
    details: str


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded"]
    postgresql: HealthComponentStatus
    neo4j: HealthComponentStatus
    neo4j_vector_index: HealthComponentStatus
    groq: HealthComponentStatus
    postgresql_mcp: HealthComponentStatus | None = None


class RetrievedColumnOut(BaseModel):
    column_name: str
    data_type: str
    description: str
    is_primary_key: bool
    is_foreign_key: bool
    not_null: bool = False
    default_value: str = ""
    similarity_score: float = 0.0
    selection_reason: str


class RetrievedTableOut(BaseModel):
    table_name: str
    description: str
    primary_keys: list[str]
    score: float
    selection_reason: str
    is_seed: bool
    is_join_bridge: bool
    columns: list[RetrievedColumnOut]


class RetrievedRelationshipOut(BaseModel):
    id: str
    source_table: str
    source_column: str
    referenced_table: str
    referenced_column: str
    on_update: str
    on_delete: str
    description: str
    selection_reason: str


class SemanticHitOut(BaseModel):
    doc_id: str
    document_type: str
    table_name: str
    column_name: str | None = None
    similarity: float
    description: str


class RetrieveRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=30)
    max_tables: int | None = Field(default=None, ge=1, le=50)
    expand_neighbors: bool = True


class RetrieveResponse(BaseModel):
    question: str
    tables: list[RetrievedTableOut]
    relationships: list[RetrievedRelationshipOut]
    semantic_hits: list[SemanticHitOut]
    prompt_context: str
    duration_ms: float


class ChatHistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    thread_id: str | None = None
    history: list[ChatHistoryMessage] = Field(default_factory=list)
    top_k: int | None = Field(default=None, ge=1, le=30)
    persona: str | None = Field(default=None, max_length=64)
    client_request_id: str | None = Field(default=None, max_length=128)


class PersonaSkillOut(BaseModel):
    name: str
    domain: str = "general"
    description: str
    instructions: str = ""
    tools: list[str] = Field(default_factory=list)


class PersonaOut(BaseModel):
    id: str
    name: str
    description: str
    icon: str
    domains: list[str] = Field(default_factory=list)
    analytical_approach: str = ""
    reasoning_priorities: list[str] = Field(default_factory=list)
    response_structure: str = ""
    recommendation_style: str = ""
    allowed_tables: list[str] = Field(default_factory=list)
    blocked_columns: list[str] = Field(default_factory=list)
    skills: list[PersonaSkillOut] = Field(default_factory=list)
    skill_count: int = 0
    is_default: bool = False
    is_customized: bool = False


class PersonaSkillsUpdateRequest(BaseModel):
    skill_names: list[str] = Field(default_factory=list, max_length=20)


class PersonasResponse(BaseModel):
    personas: list[PersonaOut]
    default_persona_id: str
    available_skills: list[PersonaSkillOut] = Field(default_factory=list)


class QueryResultsOut(BaseModel):
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False


class ChatResponse(BaseModel):
    question: str
    thread_id: str | None = None
    answerable: bool
    answer: str
    generated_sql: str | None = None
    sql_explanation: str | None = None
    retrieved_tables: list[RetrievedTableOut] = Field(default_factory=list)
    relevant_relationships: list[RetrievedRelationshipOut] = Field(default_factory=list)
    query_results: QueryResultsOut = Field(default_factory=QueryResultsOut)
    citations: list[dict[str, Any]] = Field(default_factory=list)
    pdf_citations: list[dict[str, Any]] = Field(default_factory=list)
    persona: str = "overall_bi"
    persona_name: str = "Overall Business Intelligence"
    persona_domains: list[str] = Field(default_factory=list)
    loaded_skills: list[str] = Field(default_factory=list)
    unlocked_tools: list[str] = Field(default_factory=list)
    skill_tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    agent_tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    execution_timeline: list[dict[str, Any]] = Field(default_factory=list)
    timings: dict[str, float] = Field(default_factory=dict)
    execution_duration_ms: float = 0.0
    sql_duration_ms: float = 0.0
    error: str | None = None


class ThreadCreateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)


class ThreadOut(BaseModel):
    thread_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0


class ThreadListResponse(BaseModel):
    threads: list[ThreadOut]


class ThreadMessageOut(BaseModel):
    message_id: str
    thread_id: str
    role: Literal["user", "assistant"]
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class ThreadMessagesResponse(BaseModel):
    thread: ThreadOut
    messages: list[ThreadMessageOut]


class PDFDocumentOut(BaseModel):
    document_id: str
    filename: str
    page_count: int = 0
    chunk_count: int = 0
    extraction_methods: list[str] = Field(default_factory=list)
    size_bytes: int = 0
    uploaded_at: str | None = None


class PDFListResponse(BaseModel):
    documents: list[PDFDocumentOut] = Field(default_factory=list)
    ephemeral_storage_warning: bool = False


class PDFUploadItemResult(BaseModel):
    status: Literal["indexed", "duplicate", "error"]
    document_id: str | None = None
    filename: str
    page_count: int = 0
    chunk_count: int = 0
    extraction_methods: list[str] = Field(default_factory=list)
    size_bytes: int = 0
    message: str = ""
    error: str | None = None


class PDFUploadResponse(BaseModel):
    results: list[PDFUploadItemResult] = Field(default_factory=list)


class PDFDeleteResponse(BaseModel):
    deleted: bool
    document_id: str
    deleted_chunks: int = 0


class PDFSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)
    document_ids: list[str] | None = Field(default=None, max_length=10)
    filename: str | None = Field(default=None, max_length=160)


class PDFSearchChunkOut(BaseModel):
    document_id: str = ""
    filename: str = "document.pdf"
    page_number: int = 1
    extraction_method: str = "digital"
    cosine_similarity: float | None = None
    bm25_score: float | None = None
    hybrid_score: float | None = None
    rerank_score: float | None = None
    text: str = ""


class PDFSearchCitationOut(BaseModel):
    kind: str = "pdf"
    document_id: str = ""
    filename: str = "document.pdf"
    page_number: int = 1
    extraction_method: str = "digital"
    score: float = 0.0
    excerpt: str = ""


class PDFSearchResponse(BaseModel):
    status: Literal["ok"] = "ok"
    untrusted_source: bool = True
    query: str
    chunk_count: int = 0
    reranked: bool = False
    chunks: list[PDFSearchChunkOut] = Field(default_factory=list)
    citations: list[PDFSearchCitationOut] = Field(default_factory=list)
    duration_ms: float = 0.0


class DeleteThreadResponse(BaseModel):
    deleted: bool
    thread_id: str


class GraphNodeOut(BaseModel):
    id: str
    node_type: Literal["table", "column"]
    label: str
    table_name: str
    column_name: str | None = None
    data_type: str | None = None
    description: str = ""
    primary_keys: str | None = None
    is_primary_key: bool = False
    is_foreign_key: bool = False
    not_null: bool = False


class GraphEdgeOut(BaseModel):
    id: str
    edge_type: Literal["HAS_COLUMN", "REFERENCES"]
    source: str
    target: str
    source_table: str
    source_column: str
    referenced_table: str | None = None
    referenced_column: str | None = None
    on_delete: str | None = None
    description: str = ""


class GraphResponse(BaseModel):
    database: str
    table_count: int
    column_count: int
    has_column_count: int
    references_count: int
    nodes: list[GraphNodeOut]
    edges: list[GraphEdgeOut]
