import React, { useMemo } from "react";
import { AlertCircle, BookOpen, Clock, Database, FileText, GitBranch, Info, Sparkles, Table2, Terminal, User } from "lucide-react";
import { buildResponseCitations } from "../utils/querySubgraph.js";
import ExecutionTimeline from "./ExecutionTimeline.jsx";

function formatColumnPreview(columns) {
  if (!columns || columns.length === 0) {
    return "";
  }
  const names = columns.slice(0, 3).map((c) => c.column_name);
  if (columns.length > 3) {
    names.push(`+${columns.length - 3}`);
  }
  return `(${names.join(", ")})`;
}

export default function ChatMessage({ message, isSelected, onViewCitations }) {
  const data = message.data || {};
  const results = data.query_results || { columns: [], rows: [], row_count: 0 };
  const hasError = Boolean(message.error || data.error);
  const errorText = message.error || data.error;

  const citations = useMemo(() => {
    if (message.role === "user" || message.error) return null;
    return buildResponseCitations(message.data || {});
  }, [message.role, message.error, message.data]);

  if (message.role === "user") {
    const userRoleName = data.persona_name;
    return (
      <div className="msg-row msg-row-user">
        <div className="msg-bubble msg-user">
          <div className="msg-user-header">
            <div className="msg-role">You</div>
            {userRoleName && <span className="user-persona-tag">{userRoleName}</span>}
          </div>
          <p className="msg-text">{message.content}</p>
        </div>
      </div>
    );
  }

  const hasInspectableEvidence = Boolean(
    !message.error &&
      (citations?.inlineCitations?.length > 0 ||
        (data.pdf_citations && data.pdf_citations.length > 0) ||
        (data.retrieved_tables && data.retrieved_tables.length > 0) ||
        data.generated_sql)
  );

  return (
    <div className="msg-row msg-row-assistant">
      <div className={`msg-bubble msg-assistant ${isSelected ? "msg-selected" : ""}`}>
        <div className="msg-header">
          <div className="msg-role-group">
            <span className="msg-role">Assistant</span>
            {data.persona_name && (
              <span className="persona-badge" title={`Active role: ${data.persona_name}`}>
                <User size={11} />
                {data.persona_name}
              </span>
            )}
            {Array.isArray(data.loaded_skills) &&
              data.loaded_skills.map((skillName) => (
                <span
                  key={skillName}
                  className="skill-badge"
                  title="Skill loaded dynamically via tool call"
                >
                  <Sparkles size={10} />
                  {skillName}
                </span>
              ))}
          </div>
          <div className="msg-actions-row">
            {typeof data.execution_duration_ms === "number" && (
              <span className="meta-pill">
                <Clock size={12} />
                {data.execution_duration_ms.toFixed(0)} ms
                {typeof data.sql_duration_ms === "number" && data.sql_duration_ms > 0
                  ? ` · SQL ${data.sql_duration_ms.toFixed(1)} ms`
                  : ""}
              </span>
            )}
            {hasInspectableEvidence && (
              <button
                type="button"
                className="btn-citation-link"
                onClick={() => onViewCitations(message.id, null)}
              >
                <BookOpen size={13} />
                View Citations
              </button>
            )}
          </div>
        </div>

        <p className="msg-text">{message.content}</p>

        {!message.error &&
          Array.isArray(data.execution_timeline) &&
          data.execution_timeline.length > 0 && (
            <ExecutionTimeline events={data.execution_timeline} isStreaming={false} />
          )}

        {!message.error && citations && (
          <div className="chat-citations-box" aria-label="Sources used">
            {(citations.hasVerifiedSources && citations.inlineCitations.length > 0) ||
            (Array.isArray(data.pdf_citations) && data.pdf_citations.length > 0) ? (
              <>
                <div className="chat-citations-label">Sources Used:</div>
                <div className="chat-citations-list">
                  {citations.inlineCitations.map((item) => (
                    <button
                      key={item.citationId}
                      type="button"
                      className="chat-citation-chip"
                      onClick={() => onViewCitations(message.id, item.citationId)}
                      title="Click to inspect this source in Citations"
                    >
                      <span className="citation-num">[{item.index}]</span>
                      {item.kind === "table" ? (
                        <>
                          <Table2 size={12} />
                          <span className="citation-chip-name">{item.table_name}</span>
                          {item.columns.length > 0 && (
                            <span className="citation-chip-cols">
                              {formatColumnPreview(item.columns)}
                            </span>
                          )}
                        </>
                      ) : (
                        <>
                          <GitBranch size={12} />
                          <span className="citation-chip-name">
                            {item.source_table}.{item.source_column} → {item.referenced_table}.
                            {item.referenced_column}
                          </span>
                        </>
                      )}
                    </button>
                  ))}
                  {Array.isArray(data.pdf_citations) &&
                    data.pdf_citations.map((pdfCite, idx) => (
                      <span
                        key={`pdf-${pdfCite.document_id || pdfCite.filename}-${pdfCite.page_number}-${idx}`}
                        className="chat-citation-chip chat-citation-chip-pdf"
                        title={pdfCite.excerpt || "Retrieved PDF excerpt"}
                      >
                        <FileText size={12} />
                        <span className="citation-chip-name">{pdfCite.filename}</span>
                        <span className="citation-chip-cols">p. {pdfCite.page_number}</span>
                      </span>
                    ))}
                </div>
              </>
            ) : (
              <div className="chat-citations-empty">
                <Info size={13} />
                <span>
                  {data.answerable === false
                    ? "No database or PDF sources were used for this response."
                    : "No verified database or PDF sources were executed for this response."}
                </span>
              </div>
            )}
          </div>
        )}

        {hasError && (
          <div className="error-banner">
            <AlertCircle size={15} />
            <span>{errorText}</span>
          </div>
        )}

        <div className="details-stack">
          {data.generated_sql && (
            <details className="detail-panel">
              <summary>
                <Terminal size={14} />
                <span>Generated SQL</span>
              </summary>
              <div className="detail-body">
                {data.sql_explanation && <p className="detail-note">{data.sql_explanation}</p>}
                <pre className="sql-code">{data.generated_sql}</pre>
              </div>
            </details>
          )}

          {results && results.columns && results.columns.length > 0 && (
            <details className="detail-panel" open>
              <summary>
                <Database size={14} />
                <span>
                  Query Results ({results.row_count} row{results.row_count === 1 ? "" : "s"})
                </span>
              </summary>
              <div className="detail-body">
                {results.truncated && (
                  <p className="detail-note">Results capped at configured maximum row limit.</p>
                )}
                {results.rows.length === 0 ? (
                  <p className="detail-note">No matching rows returned.</p>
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
                )}
              </div>
            </details>
          )}
        </div>
      </div>
    </div>
  );
}
