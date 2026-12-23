"""Hybrid Graph RAG retrieval using Neo4j AuraDB vector search and graph traversal."""

from dataclasses import dataclass, field
from typing import Any

from embeddings.embedder import DEFAULT_EMBEDDING_MODEL, SchemaEmbedder
from embeddings.neo4j_vector_store import (
    DEFAULT_COLUMN_VECTOR_INDEX,
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_TABLE_VECTOR_INDEX,
    Neo4jVectorStore,
    Neo4jVectorStoreError,
)
from knowledge_graph.neo4j_connection import Neo4jConnectionManager

FETCH_TABLES_AND_COLUMNS_CYPHER = """
MATCH (t:Table)
WHERE t.table_name IN $table_names
OPTIONAL MATCH (t)-[:HAS_COLUMN]->(c:Column)
RETURN t.table_name AS table_name,
       t.description AS table_description,
       t.primary_keys AS primary_keys,
       collect({
           column_name: c.column_name,
           data_type: c.data_type,
           description: c.description,
           is_primary_key: c.is_primary_key,
           is_foreign_key: c.is_foreign_key,
           not_null: c.not_null,
           default_value: c.default_value
       }) AS columns
ORDER BY t.table_name
"""

FETCH_NEIGHBOR_TABLES_CYPHER = """
MATCH (t:Table)-[:HAS_COLUMN]->(:Column)-[r:REFERENCES]-(:Column)<-[:HAS_COLUMN]-(nbr:Table)
WHERE t.table_name IN $seed_tables AND NOT nbr.table_name IN $seed_tables
WITH nbr.table_name AS neighbor_table,
     collect(DISTINCT r.id) AS via_ref_ids,
     count(DISTINCT r.id) AS connection_count,
     sum(CASE WHEN r.referenced_table = nbr.table_name THEN 2 ELSE 1 END) AS priority_score
RETURN neighbor_table,
       via_ref_ids,
       connection_count,
       priority_score
ORDER BY priority_score DESC, connection_count DESC, neighbor_table ASC
"""

FETCH_SECOND_HOP_PARENTS_CYPHER = """
MATCH (t:Table)-[:HAS_COLUMN]->(:Column)-[r:REFERENCES]->(:Column)<-[:HAS_COLUMN]-(parent:Table)
WHERE t.table_name IN $hop1_tables AND NOT parent.table_name IN $excluded_tables
WITH parent,
     collect(DISTINCT t.table_name) AS via_tables,
     collect(DISTINCT r.id) AS via_ref_ids
WITH parent,
     via_tables[0] AS via_table,
     via_ref_ids[0] AS via_ref_id,
     size(via_tables) AS hop1_links,
     count { (:Table)-[:HAS_COLUMN]->(:Column)-[:REFERENCES]->(:Column)<-[:HAS_COLUMN]-(parent) } AS graph_in_degree
RETURN parent.table_name AS parent_table,
       via_table,
       via_ref_id,
       hop1_links,
       graph_in_degree
ORDER BY hop1_links DESC, graph_in_degree DESC, parent_table ASC
"""

FETCH_SHORTEST_JOIN_PATHS_CYPHER = """
UNWIND $pairs AS pair
MATCH (t1:Table {table_name: pair.src}), (t2:Table {table_name: pair.dst})
MATCH p = shortestPath((t1)-[:HAS_COLUMN|REFERENCES*..12]-(t2))
RETURN pair.src AS src_table,
       pair.dst AS dst_table,
       [n IN nodes(p) WHERE n:Table | n.table_name] AS path_tables,
       [r IN relationships(p) WHERE type(r) = 'REFERENCES' | r.id] AS ref_ids
"""

FETCH_RELATIONSHIPS_FOR_TABLES_CYPHER = """
MATCH (src_t:Table)-[:HAS_COLUMN]->(src_c:Column)-[r:REFERENCES]->(tgt_c:Column)<-[:HAS_COLUMN]-(tgt_t:Table)
WHERE src_t.table_name IN $table_names AND tgt_t.table_name IN $table_names
RETURN DISTINCT r.id AS id,
       r.source_table AS source_table,
       r.source_column AS source_column,
       r.referenced_table AS referenced_table,
       r.referenced_column AS referenced_column,
       r.on_update AS on_update,
       r.on_delete AS on_delete,
       r.description AS description
ORDER BY r.source_table, r.source_column
"""


class RetrievalError(RuntimeError):
    """Raised when hybrid semantic + graph retrieval fails."""


@dataclass(frozen=True)
class SemanticHit:
    """Single Neo4j in-node vector similarity hit on a Table or Column node."""

    doc_id: str
    document_type: str
    table_name: str
    column_name: str | None
    similarity: float
    description: str


@dataclass
class RetrievedColumn:
    """Column metadata enriched with semantic score and selection explanation."""

    column_name: str
    data_type: str
    description: str
    is_primary_key: bool
    is_foreign_key: bool
    not_null: bool = False
    default_value: str = ""
    similarity_score: float = 0.0
    selection_reason: str = "Included as part of selected table"


@dataclass
class RetrievedTable:
    """Table metadata enriched with columns, ranking score, and selection explanation."""

    table_name: str
    description: str
    primary_keys: list[str]
    score: float
    selection_reason: str
    is_seed: bool = False
    is_join_bridge: bool = False
    columns: list[RetrievedColumn] = field(default_factory=list)


@dataclass(frozen=True)
class RetrievedRelationship:
    """Foreign-key relationship verified in Neo4j AuraDB."""

    id: str
    source_table: str
    source_column: str
    referenced_table: str
    referenced_column: str
    on_update: str
    on_delete: str
    description: str
    selection_reason: str


@dataclass
class RetrievalResult:
    """Structured output of Hybrid Graph RAG retrieval."""

    question: str
    tables: list[RetrievedTable]
    relationships: list[RetrievedRelationship]
    semantic_hits: list[SemanticHit]
    prompt_context: str

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "question": self.question,
            "tables": [
                {
                    "table_name": t.table_name,
                    "description": t.description,
                    "primary_keys": t.primary_keys,
                    "score": round(t.score, 4),
                    "selection_reason": t.selection_reason,
                    "is_seed": t.is_seed,
                    "is_join_bridge": t.is_join_bridge,
                    "columns": [
                        {
                            "column_name": c.column_name,
                            "data_type": c.data_type,
                            "description": c.description,
                            "is_primary_key": c.is_primary_key,
                            "is_foreign_key": c.is_foreign_key,
                            "not_null": c.not_null,
                            "default_value": c.default_value,
                            "similarity_score": round(c.similarity_score, 4),
                            "selection_reason": c.selection_reason,
                        }
                        for c in t.columns
                    ],
                }
                for t in self.tables
            ],
            "relationships": [
                {
                    "id": r.id,
                    "source_table": r.source_table,
                    "source_column": r.source_column,
                    "referenced_table": r.referenced_table,
                    "referenced_column": r.referenced_column,
                    "on_update": r.on_update,
                    "on_delete": r.on_delete,
                    "description": r.description,
                    "selection_reason": r.selection_reason,
                }
                for r in self.relationships
            ],
            "semantic_hits": [
                {
                    "doc_id": h.doc_id,
                    "document_type": h.document_type,
                    "table_name": h.table_name,
                    "column_name": h.column_name,
                    "similarity": round(h.similarity, 4),
                    "description": h.description,
                }
                for h in self.semantic_hits
            ],
            "prompt_context": self.prompt_context,
        }


def _format_prompt_context(
    tables: list[RetrievedTable],
    relationships: list[RetrievedRelationship],
) -> str:
    """Format retrieved schema elements and join paths for the NL2SQL LLM prompt."""
    lines: list[str] = ["### Retrieved PostgreSQL Tables and Columns"]
    for tbl in tables:
        pk_text = ", ".join(tbl.primary_keys) if tbl.primary_keys else "None"
        lines.append(
            f"\nTable `{tbl.table_name}` (Primary Key: {pk_text}) — {tbl.description}"
        )
        for col in tbl.columns:
            flags: list[str] = []
            if col.is_primary_key:
                flags.append("PK")
            if col.is_foreign_key:
                flags.append("FK")
            if col.not_null:
                flags.append("NOT NULL")
            flag_str = f" [{', '.join(flags)}]" if flags else ""
            lines.append(
                f"  - {col.column_name} ({col.data_type}){flag_str}: {col.description}"
            )

    lines.append("\n### Foreign-Key Join Relationships (from Neo4j Knowledge Graph)")
    if relationships:
        for rel in relationships:
            lines.append(
                f"  - {rel.source_table}.{rel.source_column} = "
                f"{rel.referenced_table}.{rel.referenced_column} "
                f"({rel.description})"
            )
    else:
        lines.append("  - None between the selected tables.")

    return "\n".join(lines)


class HybridRetriever:
    """Combines Neo4j AuraDB vector similarity search with Neo4j foreign-key graph traversal."""

    def __init__(
        self,
        embedder: SchemaEmbedder | None = None,
        vector_store: Neo4jVectorStore | None = None,
        neo4j_conn: Neo4jConnectionManager | None = None,
        table_index_name: str = DEFAULT_TABLE_VECTOR_INDEX,
        column_index_name: str = DEFAULT_COLUMN_VECTOR_INDEX,
        min_seed_similarity: float = 0.22,
        seed_score_ratio: float = 0.58,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._neo4j_conn = neo4j_conn
        self._table_index_name = table_index_name
        self._column_index_name = column_index_name
        self._min_seed_similarity = min_seed_similarity
        self._seed_score_ratio = seed_score_ratio

    def _get_embedder(self) -> SchemaEmbedder:
        if self._embedder is None:
            self._embedder = SchemaEmbedder(model_name=DEFAULT_EMBEDDING_MODEL)
        return self._embedder

    def _get_vector_store(self) -> Neo4jVectorStore:
        if self._vector_store is None:
            embedder = self._get_embedder()
            self._vector_store = Neo4jVectorStore(
                neo4j_conn=self._neo4j_conn,
                table_index_name=self._table_index_name,
                column_index_name=self._column_index_name,
                embedding_model=embedder.model_name,
                embedding_dimension=embedder.embedding_dimension or DEFAULT_EMBEDDING_DIMENSION,
            )
        elif self._neo4j_conn is not None and getattr(self._vector_store, "_neo4j_conn", None) is None:
            self._vector_store._neo4j_conn = self._neo4j_conn
        return self._vector_store

    def retrieve(
        self,
        question: str,
        top_k: int = 8,
        max_tables: int = 9,
        expand_neighbors: bool = True,
        allowed_tables: set[str] | frozenset[str] | None = None,
        blocked_columns: set[str] | frozenset[str] | None = None,
    ) -> RetrievalResult:
        """Retrieve relevant schema context via Table/Column vector indexes and Neo4j graph traversal."""
        cleaned_question = (question or "").strip()
        if not cleaned_question:
            raise RetrievalError("Question cannot be empty.")

        allowed_lower = (
            {str(t).strip().lower() for t in allowed_tables if str(t).strip()}
            if allowed_tables is not None
            else None
        )
        blocked_cols_lower = (
            {str(c).strip().lower() for c in blocked_columns if str(c).strip()}
            if blocked_columns
            else set()
        )

        embedder = self._get_embedder()
        vector_store = self._get_vector_store()

        query_vector = embedder.embed_texts([cleaned_question])[0]
        try:
            vec_k = max(4, top_k // 2 + 1)
            if allowed_lower is not None:
                # Over-fetch slightly so role filtering doesn't starve permitted tables.
                vec_k = max(vec_k, len(allowed_lower))
            col_k = max(top_k, len(allowed_lower) * 2) if allowed_lower is not None else top_k
            table_rows = vector_store.query_similar_tables(
                query_vector,
                top_k=vec_k,
            )
            col_rows = vector_store.query_similar_columns(
                query_vector,
                top_k=col_k,
            )
        except Neo4jVectorStoreError as exc:
            raise RetrievalError(str(exc)) from exc

        merged_hits_by_id: dict[str, SemanticHit] = {}
        for hit in self._parse_vector_hits(table_rows) + self._parse_vector_hits(col_rows):
            existing = merged_hits_by_id.get(hit.doc_id)
            if existing is None or hit.similarity > existing.similarity:
                merged_hits_by_id[hit.doc_id] = hit

        all_semantic_hits = sorted(
            merged_hits_by_id.values(),
            key=lambda h: h.similarity,
            reverse=True,
        )
        if not all_semantic_hits:
            raise RetrievalError("No embedded Table or Column nodes found in Neo4j vector indexes.")

        if allowed_lower is not None:
            semantic_hits = [
                h
                for h in all_semantic_hits
                if h.table_name.lower() in allowed_lower
                and (
                    not h.column_name
                    or f"{h.table_name.lower()}.{h.column_name.lower()}" not in blocked_cols_lower
                )
            ]
            if not semantic_hits:
                return RetrievalResult(
                    question=cleaned_question,
                    tables=[],
                    relationships=[],
                    semantic_hits=[],
                    prompt_context="",
                )
        else:
            semantic_hits = all_semantic_hits

        # Aggregate best semantic score and explanation per table and per column.
        table_scores: dict[str, float] = {}
        table_reasons: dict[str, str] = {}
        column_scores: dict[tuple[str, str], float] = {}
        column_reasons: dict[tuple[str, str], str] = {}

        for hit in semantic_hits:
            t_name = hit.table_name
            if t_name not in table_scores or hit.similarity > table_scores[t_name]:
                table_scores[t_name] = hit.similarity
                if hit.document_type == "table":
                    table_reasons[t_name] = (
                        f"Semantic match on table description (similarity={hit.similarity:.2f})"
                    )
                else:
                    table_reasons[t_name] = (
                        f"Semantic match via column '{hit.column_name}' "
                        f"(similarity={hit.similarity:.2f})"
                    )

            if hit.document_type == "column" and hit.column_name:
                col_key = (t_name, hit.column_name)
                if col_key not in column_scores or hit.similarity > column_scores[col_key]:
                    column_scores[col_key] = hit.similarity
                    column_reasons[col_key] = (
                        f"Direct semantic match (similarity={hit.similarity:.2f})"
                    )

        seed_tables = sorted(
            table_scores.keys(),
            key=lambda name: table_scores[name],
            reverse=True,
        )

        # Query Neo4j AuraDB for join-path bridge tables, neighbors, columns, and relationships.
        if self._neo4j_conn is not None:
            graph_data = self._query_neo4j(
                conn=self._neo4j_conn,
                seed_tables=seed_tables,
                table_scores=table_scores,
                max_tables=max_tables,
                expand_neighbors=expand_neighbors,
                min_seed_similarity=self._min_seed_similarity,
                seed_score_ratio=self._seed_score_ratio,
                allowed_tables=allowed_lower,
            )
        else:
            with Neo4jConnectionManager() as conn:
                graph_data = self._query_neo4j(
                    conn=conn,
                    seed_tables=seed_tables,
                    table_scores=table_scores,
                    max_tables=max_tables,
                    expand_neighbors=expand_neighbors,
                    min_seed_similarity=self._min_seed_similarity,
                    seed_score_ratio=self._seed_score_ratio,
                    allowed_tables=allowed_lower,
                )

        bridge_reasons: dict[str, str] = graph_data["bridge_reasons"]
        neighbor_reasons: dict[str, str] = graph_data["neighbor_reasons"]
        selected_names: list[str] = graph_data["selected_tables"]

        retrieved_tables: list[RetrievedTable] = []
        for t_row in graph_data["table_rows"]:
            t_name = t_row["table_name"]
            if t_name not in selected_names:
                continue

            is_seed = t_name in table_scores
            is_bridge = t_name in bridge_reasons
            if is_seed:
                score = table_scores[t_name]
                reason = table_reasons[t_name]
                if is_bridge:
                    reason = f"{reason}; {bridge_reasons[t_name]}"
            elif is_bridge:
                score = 0.55
                reason = bridge_reasons[t_name]
            else:
                score = 0.35
                reason = neighbor_reasons.get(t_name, "Connected via foreign key in Neo4j")

            pk_raw = t_row.get("primary_keys") or ""
            pks = [p.strip() for p in pk_raw.split(",") if p.strip()] if isinstance(pk_raw, str) else list(pk_raw)

            cols: list[RetrievedColumn] = []
            seen_cols: set[str] = set()
            for col_row in t_row.get("columns", []):
                c_name = col_row.get("column_name")
                if not c_name or c_name in seen_cols:
                    continue
                if f"{t_name.lower()}.{c_name.lower()}" in blocked_cols_lower:
                    continue
                seen_cols.add(c_name)
                col_key = (t_name, c_name)
                col_score = column_scores.get(col_key, 0.0)
                if col_key in column_reasons:
                    col_reason = column_reasons[col_key]
                elif col_row.get("is_primary_key"):
                    col_reason = "Primary key of selected table"
                elif col_row.get("is_foreign_key"):
                    col_reason = "Foreign-key join column of selected table"
                else:
                    col_reason = f"Column of selected table '{t_name}'"

                cols.append(
                    RetrievedColumn(
                        column_name=c_name,
                        data_type=str(col_row.get("data_type", "TEXT")),
                        description=str(col_row.get("description", "")),
                        is_primary_key=bool(col_row.get("is_primary_key", False)),
                        is_foreign_key=bool(col_row.get("is_foreign_key", False)),
                        not_null=bool(col_row.get("not_null", False)),
                        default_value=str(col_row.get("default_value", "")),
                        similarity_score=col_score,
                        selection_reason=col_reason,
                    )
                )

            cols.sort(
                key=lambda c: (c.similarity_score, c.is_primary_key, c.is_foreign_key),
                reverse=True,
            )

            retrieved_tables.append(
                RetrievedTable(
                    table_name=t_name,
                    description=str(t_row.get("table_description", "")),
                    primary_keys=pks,
                    score=score,
                    selection_reason=reason,
                    is_seed=is_seed,
                    is_join_bridge=is_bridge,
                    columns=cols,
                )
            )

        retrieved_tables.sort(
            key=lambda t: (t.is_seed, t.is_join_bridge, t.score),
            reverse=True,
        )

        relationships: list[RetrievedRelationship] = []
        seen_rel_ids: set[str] = set()
        for r_row in graph_data["relationship_rows"]:
            r_id = str(r_row["id"])
            if r_id in seen_rel_ids:
                continue
            seen_rel_ids.add(r_id)
            src_t = str(r_row["source_table"])
            ref_t = str(r_row["referenced_table"])
            relationships.append(
                RetrievedRelationship(
                    id=r_id,
                    source_table=src_t,
                    source_column=str(r_row["source_column"]),
                    referenced_table=ref_t,
                    referenced_column=str(r_row["referenced_column"]),
                    on_update=str(r_row.get("on_update", "NO ACTION")),
                    on_delete=str(r_row.get("on_delete", "NO ACTION")),
                    description=str(r_row.get("description", "")),
                    selection_reason=(
                        f"Neo4j REFERENCES edge connecting retrieved tables '{src_t}' and '{ref_t}'"
                    ),
                )
            )

        prompt_context = _format_prompt_context(retrieved_tables, relationships)
        return RetrievalResult(
            question=cleaned_question,
            tables=retrieved_tables,
            relationships=relationships,
            semantic_hits=semantic_hits,
            prompt_context=prompt_context,
        )

    @staticmethod
    def _parse_vector_hits(rows: list[dict[str, Any]]) -> list[SemanticHit]:
        hits: list[SemanticHit] = []
        for row in rows:
            doc_id = str(row.get("doc_id") or "")
            table_name = str(row.get("table_name") or "")
            if not doc_id or not table_name:
                continue
            sim = max(0.0, min(1.0, float(row.get("similarity") or 0.0)))
            hits.append(
                SemanticHit(
                    doc_id=doc_id,
                    document_type=str(row.get("document_type") or ""),
                    table_name=table_name,
                    column_name=row.get("column_name"),
                    similarity=sim,
                    description=str(row.get("description") or row.get("text") or ""),
                )
            )
        return hits

    @staticmethod
    def _query_neo4j(
        conn: Neo4jConnectionManager,
        seed_tables: list[str],
        table_scores: dict[str, float],
        max_tables: int,
        expand_neighbors: bool,
        min_seed_similarity: float = 0.22,
        seed_score_ratio: float = 0.58,
        allowed_tables: set[str] | None = None,
    ) -> dict[str, Any]:
        # Adaptively filter seeds relative to the query's top similarity score (capped at 4 seeds)
        # instead of blindly pulling weakly scoring tail tables into Neo4j traversal.
        top_score = table_scores.get(seed_tables[0], 0.0) if seed_tables else 0.0
        cutoff = max(min_seed_similarity, top_score * seed_score_ratio)
        strong_seeds = [t for t in seed_tables if table_scores.get(t, 0.0) >= cutoff]
        if not strong_seeds and seed_tables:
            strong_seeds = [seed_tables[0]]

        if expand_neighbors and max_tables >= 5:
            seed_budget = min(len(strong_seeds), max(4, max_tables - 2))
        else:
            seed_budget = max(1, min(len(strong_seeds), max_tables))
        top_seeds = strong_seeds[:seed_budget]
        pairs = [
            {"src": top_seeds[i], "dst": top_seeds[j]}
            for i in range(len(top_seeds))
            for j in range(i + 1, len(top_seeds))
        ]

        def _read_graph(tx: Any) -> dict[str, Any]:
            bridge_reasons: dict[str, str] = {}
            bridge_tables: set[str] = set()

            if pairs:
                for rec in tx.run(FETCH_SHORTEST_JOIN_PATHS_CYPHER, pairs=pairs):
                    path_tables = list(rec["path_tables"] or [])
                    if allowed_tables is not None and any(
                        str(pt).lower() not in allowed_tables for pt in path_tables
                    ):
                        continue
                    for pt in path_tables:
                        if pt not in top_seeds:
                            bridge_tables.add(pt)
                            bridge_reasons[pt] = (
                                f"Essential bridge table on Neo4j join path between "
                                f"'{rec['src_table']}' and '{rec['dst_table']}'"
                            )

            essential: list[str] = list(top_seeds)
            for bt in sorted(bridge_tables):
                if bt not in essential:
                    essential.append(bt)

            # Enforce max_tables while NEVER dropping essential join-path bridge tables.
            effective_limit = max(max_tables, len(bridge_tables) + min(len(top_seeds), 2))
            if len(essential) > effective_limit:
                kept = [t for t in essential if t in bridge_tables]
                for t in top_seeds:
                    if t not in kept and len(kept) < effective_limit:
                        kept.append(t)
                essential = kept

            neighbor_reasons: dict[str, str] = {}
            hop1_rows = (
                [dict(rec) for rec in tx.run(FETCH_NEIGHBOR_TABLES_CYPHER, seed_tables=top_seeds)]
                if expand_neighbors
                else []
            )
            # First add outgoing-FK 1-hop neighbors (priority_score >= 2 * connection_count or primary links)
            # and key transactional links, keeping room for 2-hop FK parents (e.g., order_items -> orders -> customers).
            hop1_outgoing = [
                r
                for r in hop1_rows
                if int(r.get("priority_score", r["connection_count"])) > int(r["connection_count"])
            ]
            hop1_incoming = [
                r
                for r in hop1_rows
                if int(r.get("priority_score", r["connection_count"])) <= int(r["connection_count"])
            ]

            hop1_added: list[str] = []
            hop1_reserve = 2 if max_tables >= 7 else 0
            # Include outgoing FK parent tables and semantically supported 1-hop neighbors
            # rather than blindly backfilling unrelated leaf child tables to max_tables.
            supported_incoming = [
                r for r in hop1_incoming if table_scores.get(str(r["neighbor_table"]), 0.0) >= min_seed_similarity
            ]
            for rec in hop1_outgoing + supported_incoming:
                if len(essential) >= max_tables - hop1_reserve and rec in supported_incoming:
                    break
                if len(essential) >= max_tables:
                    break
                nbr = str(rec["neighbor_table"])
                if allowed_tables is not None and nbr.lower() not in allowed_tables:
                    continue
                if nbr not in essential:
                    essential.append(nbr)
                    hop1_added.append(nbr)
                    if nbr in table_scores:
                        neighbor_reasons[nbr] = (
                            f"1-hop foreign-key neighbor in Neo4j & semantic hit "
                            f"(similarity={table_scores[nbr]:.2f})"
                        )
                    else:
                        neighbor_reasons[nbr] = (
                            f"1-hop foreign-key neighbor in Neo4j ({rec['connection_count']} link(s))"
                        )

            # Expand outgoing FK parents of newly added 1-hop tables (ordered by graph centrality)
            # to complete 2-hop parent paths without padding unrelated child tables.
            if expand_neighbors and hop1_added and len(essential) < max_tables:
                for rec in tx.run(
                    FETCH_SECOND_HOP_PARENTS_CYPHER,
                    hop1_tables=hop1_added,
                    excluded_tables=essential,
                ):
                    parent = str(rec["parent_table"])
                    if allowed_tables is not None and parent.lower() not in allowed_tables:
                        continue
                    if parent not in essential:
                        essential.append(parent)
                        neighbor_reasons[parent] = (
                            f"2-hop foreign-key parent of '{rec['via_table']}' in Neo4j"
                        )
                    if len(essential) >= max_tables:
                        break

            table_rows = [
                dict(rec)
                for rec in tx.run(FETCH_TABLES_AND_COLUMNS_CYPHER, table_names=essential)
            ]
            relationship_rows = [
                dict(rec)
                for rec in tx.run(FETCH_RELATIONSHIPS_FOR_TABLES_CYPHER, table_names=essential)
            ]

            return {
                "selected_tables": essential,
                "bridge_reasons": bridge_reasons,
                "neighbor_reasons": neighbor_reasons,
                "table_rows": table_rows,
                "relationship_rows": relationship_rows,
            }

        return conn.execute_read(_read_graph)

