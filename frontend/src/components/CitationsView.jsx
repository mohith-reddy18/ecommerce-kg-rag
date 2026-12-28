import React, { useEffect, useMemo, useRef } from "react";
import {
  ArrowRight,
  BookOpen,
  Columns3,
  Database,
  FileText,
  GitBranch,
  Info,
  Key,
  Layers,
  Link2,
  MessageSquare,
  Table2,
  Terminal,
} from "lucide-react";
import { buildResponseCitations } from "../utils/querySubgraph.js";

export default function CitationsView({
  assistantMessages,
  selectedMessage,
  onSelectMessage,
  highlightedCitationId = null,
  onInspectGraphNode,
  onGoToChat,
}) {
  const citationRefs = useRef({});

  const data = selectedMessage?.data || {};
  const citations = useMemo(() => {
    if (!selectedMessage) return null;
    return buildResponseCitations(data);
  }, [selectedMessage, data]);

  useEffect(() => {
    if (!highlightedCitationId) return;
    const el = citationRefs.current[highlightedCitationId];
    if (el && typeof el.scrollIntoView === "function") {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, [highlightedCitationId, selectedMessage?.id]);

  if (!assistantMessages.length || !selectedMessage || !citations) {
    return (
      <div className="panel-card empty-panel">
        <BookOpen size={34} className="empty-icon" />
        <h2>No Citations Selected Yet</h2>
        <p>
          Ask a question in the Chat tab, then click any numbered citation or{" "}
          <strong>View Citations</strong> on an assistant response to inspect the exact tables,
          columns, Neo4j JOIN relationships, generated SQL, and PostgreSQL rows used.
        </p>
        <button type="button" className="btn-primary" onClick={onGoToChat}>
          <MessageSquare size={15} />
          Go to Chat
        </button>
      </div>
    );
  }

  const results = data.query_results || { columns: [], rows: [], row_count: 0 };

  return (
    <div className="tab-scroll-area">
      <div className="panel-card">
        <div className="section-head">
          <div>
            <h2>Response Citations &amp; Evidence</h2>
            <p className="muted-text">
              Grounded strictly in the selected response&apos;s executed SQL, Neo4j foreign-key
              joins, and Neo4j vector retrieval context.
            </p>
          </div>
          {assistantMessages.length > 1 && (
            <label className="response-picker">
              <span>Response:</span>
              <select
                value={selectedMessage.id}
                onChange={(e) => onSelectMessage(e.target.value)}
              >
                {assistantMessages.map((msg, idx) => (
                  <option key={msg.id} value={msg.id}>
                    #{idx + 1}: {(msg.data?.question || msg.content).slice(0, 52)}
                  </option>
                ))}
              </select>
            </label>
          )}
        </div>

        <div className="question-banner">
          <div className="banner-label">Original Question</div>
          <div className="banner-value">{data.question || "Assistant Response"}</div>
          <div className="banner-answer">{selectedMessage.content}</div>
        </div>

        <div className="kg-stats" style={{ marginTop: 12 }}>
          <span className="stat-pill">
            <Table2 size={14} />
            {citations.sqlTableCitations.length} SQL Tables Used
          </span>
          <span className="stat-pill">
            <Columns3 size={14} />
            {citations.totalSqlColumnsCount} SQL Columns Used
          </span>
          <span className="stat-pill">
            <GitBranch size={14} />
            {citations.sqlRelationshipCitations.length} JOIN Relationships Used
          </span>
          <span className="stat-pill stat-pill-db">
            <Layers size={14} />
            {citations.contextTables.length} Additional Context Tables
          </span>
          {Array.isArray(data.pdf_citations) && data.pdf_citations.length > 0 && (
            <span className="stat-pill">
              <FileText size={14} />
              {data.pdf_citations.length} PDF Page Citation{data.pdf_citations.length === 1 ? "" : "s"}
            </span>
          )}
        </div>
      </div>

      {Array.isArray(data.pdf_citations) && data.pdf_citations.length > 0 && (
        <div className="panel-card">
          <h3>
            <FileText size={16} /> PDF Document Sources
          </h3>
          <div className="citations-pdf-list">
            {data.pdf_citations.map((pc, idx) => (
              <div key={`${pc.document_id || pc.filename}-${pc.page_number}-${idx}`} className="citations-pdf-card">
                <div className="citations-pdf-head">
                  <span>
                    {pc.filename} — Page {pc.page_number}
                  </span>
                  <span className="role-pill-soft">{pc.extraction_method || "digital"}</span>
                </div>
                {pc.excerpt && <p className="citations-pdf-excerpt">{pc.excerpt}</p>}
              </div>
            ))}
          </div>
        </div>
      )}

      {!citations.hasVerifiedSources && !(Array.isArray(data.pdf_citations) && data.pdf_citations.length > 0) && (
        <div className="panel-card">
          <div className="chat-citations-empty">
            <Info size={16} />
            <span>
              {data.answerable === false
                ? "No database sources were used — this question cannot be answered using the e-commerce schema."
                : data.error || "No SQL query was successfully executed for this response."}
            </span>
          </div>
        </div>
      )}

      <div className="citations-grid">
        <section className="panel-card">
          <div className="card-title-row">
            <h3>
              <Table2 size={17} />
              Tables &amp; Columns Used in SQL ({citations.sqlTableCitations.length})
            </h3>
            <span className="muted-small">Click any table or column to inspect it in the graph</span>
          </div>

          {citations.sqlTableCitations.length === 0 ? (
            <p className="muted-text">No SQL tables were used to answer this response.</p>
          ) : (
            <div className="citation-tables-list">
              {citations.sqlTableCitations.map((tbl) => {
                const isHighlighted = highlightedCitationId === tbl.citationId;
                return (
                  <div
                    key={tbl.table_name}
                    ref={(el) => {
                      citationRefs.current[tbl.citationId] = el;
                    }}
                    className={`citation-table-card ${
                      isHighlighted ? "citation-highlighted" : ""
                    }`}
                  >
                    <div className="citation-table-head">
                      <div className="badge-group">
                        <span className="citation-num-badge">[{tbl.index}]</span>
                        <button
                          type="button"
                          className="node-jump-btn"
                          onClick={() =>
                            onInspectGraphNode(`table:${tbl.table_name}`, tbl.table_name)
                          }
                        >
                          <Table2 size={14} />
                          <span>{tbl.table_name}</span>
                        </button>
                      </div>
                      <div className="badge-group">
                        <span className="badge badge-sql">Used in SQL</span>
                        {tbl.is_seed && <span className="badge badge-seed">Semantic</span>}
                        {tbl.is_join_bridge && <span className="badge badge-bridge">Join Bridge</span>}
                      </div>
                    </div>
                    <p className="citation-desc">{tbl.description}</p>
                    <p className="citation-reason">{tbl.selection_reason}</p>

                    <div className="citation-cols-wrap">
                      {tbl.columns.length === 0 ? (
                        <div className="citation-col-row">
                          <span className="muted-small">
                            Queried via wildcard/aggregate scan (no individual columns named in SQL).
                          </span>
                        </div>
                      ) : (
                        tbl.columns.map((col) => (
                          <div key={`${tbl.table_name}.${col.column_name}`} className="citation-col-row">
                            <div className="citation-col-top">
                              <button
                                type="button"
                                className="col-jump-btn"
                                onClick={() =>
                                  onInspectGraphNode(
                                    `column:${tbl.table_name}.${col.column_name}`,
                                    tbl.table_name
                                  )
                                }
                              >
                                <code>{col.column_name}</code>
                              </button>
                              <span className="col-type">{col.data_type}</span>
                              <span className="badge badge-sql">Referenced in SQL</span>
                              {col.is_primary_key && (
                                <span className="badge badge-pk">
                                  <Key size={10} /> PK
                                </span>
                              )}
                              {col.is_foreign_key && (
                                <span className="badge badge-fk">
                                  <Link2 size={10} /> FK
                                </span>
                              )}
                            </div>
                            <div className="citation-col-desc">{col.description}</div>
                          </div>
                        ))
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {citations.contextTables.length > 0 && (
            <details className="detail-panel citation-context-panel">
              <summary>
                <Layers size={14} />
                <span>
                  Additional Retrieved Schema Context ({citations.contextTables.length} table
                  {citations.contextTables.length === 1 ? "" : "s"} — Context Only, Not Used in SQL)
                </span>
              </summary>
              <div className="detail-body">
                <p className="detail-note">
                  These tables were retrieved by Neo4j vector search / graph expansion and provided
                  as prompt context, but were not queried in the final SQL.
                </p>
                <div className="citation-tables-list">
                  {citations.contextTables.map((tbl) => (
                    <div key={tbl.table_name} className="citation-table-card">
                      <div className="citation-table-head">
                        <button
                          type="button"
                          className="node-jump-btn"
                          onClick={() =>
                            onInspectGraphNode(`table:${tbl.table_name}`, tbl.table_name)
                          }
                        >
                          <Table2 size={14} />
                          <span>{tbl.table_name}</span>
                        </button>
                        <div className="badge-group">
                          <span className="badge badge-neutral">Context Only</span>
                          {tbl.is_seed && <span className="badge badge-seed">Semantic</span>}
                          {tbl.is_join_bridge && <span className="badge badge-bridge">Join Bridge</span>}
                          <span className="badge badge-neutral">
                            Score {(tbl.score ?? 0).toFixed(2)}
                          </span>
                        </div>
                      </div>
                      <p className="citation-desc">{tbl.description}</p>
                      <p className="citation-reason">{tbl.selection_reason}</p>
                    </div>
                  ))}
                </div>
              </div>
            </details>
          )}
        </section>

        <div className="citations-side-col">
          <section className="panel-card">
            <h3>
              <GitBranch size={17} />
              Foreign-Key Relationships Used in JOINs ({citations.sqlRelationshipCitations.length})
            </h3>
            {citations.sqlRelationshipCitations.length === 0 ? (
              <p className="muted-text">
                No foreign-key JOIN relationships were used in this query.
              </p>
            ) : (
              <ul className="citation-rel-list">
                {citations.sqlRelationshipCitations.map((rel) => {
                  const isHighlighted = highlightedCitationId === rel.citationId;
                  return (
                    <li
                      key={rel.id}
                      ref={(el) => {
                        citationRefs.current[rel.citationId] = el;
                      }}
                      className={`citation-rel-item ${
                        isHighlighted ? "citation-highlighted" : ""
                      }`}
                    >
                      <div className="rel-link-row">
                        <span className="citation-num-badge">[{rel.index}]</span>
                        <button
                          type="button"
                          className="col-jump-btn"
                          onClick={() =>
                            onInspectGraphNode(
                              `column:${rel.source_table}.${rel.source_column}`,
                              rel.source_table
                            )
                          }
                        >
                          <code>
                            {rel.source_table}.{rel.source_column}
                          </code>
                        </button>
                        <ArrowRight size={14} className="arrow-muted" />
                        <button
                          type="button"
                          className="col-jump-btn"
                          onClick={() =>
                            onInspectGraphNode(
                              `column:${rel.referenced_table}.${rel.referenced_column}`,
                              rel.referenced_table
                            )
                          }
                        >
                          <code>
                            {rel.referenced_table}.{rel.referenced_column}
                          </code>
                        </button>
                        <span className="badge badge-sql">Used in JOIN</span>
                      </div>
                      <p className="citation-col-desc">{rel.description}</p>
                    </li>
                  );
                })}
              </ul>
            )}

            {citations.contextRelationships.length > 0 && (
              <details className="detail-panel citation-context-panel">
                <summary>
                  <GitBranch size={14} />
                  <span>
                    Additional Neo4j Context Relationships ({citations.contextRelationships.length}{" "}
                    — Not Joined in SQL)
                  </span>
                </summary>
                <div className="detail-body">
                  <ul className="citation-rel-list">
                    {citations.contextRelationships.map((rel) => (
                      <li key={rel.id} className="citation-rel-item">
                        <div className="rel-link-row">
                          <code>
                            {rel.source_table}.{rel.source_column}
                          </code>
                          <ArrowRight size={14} className="arrow-muted" />
                          <code>
                            {rel.referenced_table}.{rel.referenced_column}
                          </code>
                          <span className="badge badge-neutral">Context Only</span>
                        </div>
                        <p className="citation-col-desc">{rel.description}</p>
                      </li>
                    ))}
                  </ul>
                </div>
              </details>
            )}
          </section>

          <section className="panel-card">
            <h3>
              <Terminal size={17} />
              Generated SQL
            </h3>
            {data.generated_sql ? (
              <>
                {data.sql_explanation && <p className="citation-desc">{data.sql_explanation}</p>}
                <pre className="sql-code">{data.generated_sql}</pre>
              </>
            ) : (
              <p className="muted-text">
                {data.sql_explanation || "No SQL was executed for this response."}
              </p>
            )}
          </section>

          <section className="panel-card">
            <h3>
              <Database size={17} />
              PostgreSQL Query Results ({results.row_count || 0} row{results.row_count === 1 ? "" : "s"})
            </h3>
            {results.columns && results.columns.length > 0 ? (
              results.rows.length === 0 ? (
                <p className="muted-text">Query returned 0 matching rows.</p>
              ) : (
                <div className="table-scroll">
                  <table className="results-table">
                    <thead>
                      <tr>
                        {results.columns.map((col) => (
                          <th key={col}>{col}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {results.rows.map((row, idx) => (
                        <tr key={idx}>
                          {results.columns.map((col) => (
                            <td key={col}>
                              {row[col] === null || row[col] === undefined ? "NULL" : String(row[col])}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )
            ) : (
              <p className="muted-text">No result table available.</p>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
