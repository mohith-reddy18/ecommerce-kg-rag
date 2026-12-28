import React, { useMemo, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Compass,
  Cpu,
  Database,
  Loader2,
  MessageSquare,
  Network,
  Sparkles,
  Wrench,
} from "lucide-react";

const EVENT_LABELS = {
  "request.started": "Understanding your question",
  "request.accepted": "Session and thread verified",
  "persona.selected": "Persona selected",
  "retrieval.started": "Searching database schema",
  "vector_retrieval.started": "Searching Neo4j vector indexes",
  "vector_retrieval.completed": "Vector search completed",
  "neo4j_retrieval.completed": "Knowledge Graph expanded",
  "retrieval.completed": "Schema context ready",
  "skill.discovery_started": "Discovering available skills",
  "skill.discovery_completed": "Skill index inspected",
  "skill.selected": "Skill selected",
  "skill.loading_started": "Loading skill playbook",
  "skill.loaded": "Skill loaded",
  "skill.loading_failed": "Skill load failed",
  "model.started": "Model reasoning",
  "model.completed": "Model step completed",
  "model.failed": "Model step failed",
  "tool.available": "Authorized tools unlocked",
  "tool.requested": "Tool requested",
  "tool.started": "Running tool",
  "tool.completed": "Tool completed",
  "tool.failed": "Tool failed",
  "sql_validation.started": "Validating SQL safety & RBAC",
  "sql_validation.completed": "SQL validation check",
  "sql_execution.started": "Running read-only PostgreSQL query",
  "sql_execution.completed": "PostgreSQL query finished",
  "pdf.retrieval_started": "Searching uploaded PDFs",
  "pdf.reranking_started": "Reranking PDF matches",
  "pdf.reranking_completed": "PDF reranking completed",
  "pdf.retrieval_completed": "PDF search completed",
  "result_processing.started": "Building grounded citations",
  "result_processing.completed": "Citations prepared",
  "answer.started": "Drafting final answer",
  "answer.completed": "Final answer ready",
  "request.cancelled": "Request cancelled",
  "request.failed": "Request failed",
};

const PURPOSE_LABELS = {
  skill_selection: "Model selecting skills",
  tool_selection: "Model selecting tools",
  sql_generation: "Model generating SQL",
  answer_generation: "Model composing answer",
};

function getStageIcon(event) {
  const stage = event.stage;
  const type = event.event_type || "";
  if (stage === "persona") return Compass;
  if (stage === "model") return Cpu;
  if (stage === "skill") return Sparkles;
  if (stage === "tool") return Wrench;
  if (type.startsWith("vector_") || type.startsWith("neo4j_")) return Network;
  if (stage === "retrieval" || stage === "database") return Database;
  if (stage === "answer" || stage === "processing") return MessageSquare;
  return Compass;
}

function formatEventLabel(event) {
  const data = event.data || {};
  if (event.event_type === "persona.selected" && data.persona_name) {
    return `Selected ${data.persona_name}`;
  }
  if (event.event_type === "skill.loaded" && data.skill) {
    return `Loaded skill: ${data.skill}`;
  }
  if (event.event_type === "skill.selected" && data.skill) {
    return `Selecting skill: ${data.skill}`;
  }
  if (event.event_type === "model.started" && PURPOSE_LABELS[data.purpose]) {
    return `${PURPOSE_LABELS[data.purpose]}${data.round ? ` (round ${data.round})` : ""}`;
  }
  if (event.event_type === "model.completed" && PURPOSE_LABELS[data.purpose]) {
    return `${PURPOSE_LABELS[data.purpose]} done`;
  }
  if ((event.event_type === "tool.started" || event.event_type === "tool.completed" || event.event_type === "tool.failed") && data.tool) {
    const verb =
      event.event_type === "tool.started"
        ? "Running"
        : event.event_type === "tool.completed"
          ? "Completed"
          : "Failed";
    return `${verb} tool: ${data.tool}`;
  }
  if (event.event_type === "sql_execution.completed" && typeof data.row_count === "number") {
    return `Query returned ${data.row_count} row${data.row_count === 1 ? "" : "s"}`;
  }
  if (event.event_type === "sql_validation.completed") {
    return event.status === "failed" ? "SQL validation rejected query" : "SQL validated safely";
  }
  if (event.event_type === "pdf.retrieval_completed" && typeof data.hits === "number") {
    return `PDF search returned ${data.hits} chunk${data.hits === 1 ? "" : "s"}${data.reranked ? " (reranked)" : ""}`;
  }
  return EVENT_LABELS[event.event_type] || event.event_type;
}

export default function ExecutionTimeline({ events, isStreaming = false }) {
  const visibleEvents = useMemo(
    () =>
      (events || []).filter(
        (ev) =>
          ev &&
          ev.event_type !== "answer.token" &&
          ev.event_type !== "model.token" &&
          ev.event_type !== "request.completed"
      ),
    [events]
  );

  const [open, setOpen] = useState(isStreaming);
  const [expandedEventId, setExpandedEventId] = useState(null);

  if (visibleEvents.length === 0 && !isStreaming) {
    return null;
  }

  const latest = visibleEvents[visibleEvents.length - 1];
  const hasFailure = visibleEvents.some((ev) => ev.status === "failed");

  return (
    <div className="exec-timeline" aria-label="Agent execution timeline">
      <button
        type="button"
        className="exec-timeline-toggle"
        onClick={() => setOpen((prev) => !prev)}
        aria-expanded={open}
      >
        <span className="exec-timeline-summary">
          {isStreaming ? (
            <Loader2 size={13} className="exec-spin" />
          ) : hasFailure ? (
            <AlertCircle size={13} className="exec-status-fail" />
          ) : (
            <CheckCircle2 size={13} className="exec-status-ok" />
          )}
          <span className="exec-timeline-title">
            {isStreaming
              ? latest
                ? formatEventLabel(latest)
                : "Starting execution..."
              : `Activity (${visibleEvents.length} steps)`}
          </span>
        </span>
        {open ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
      </button>

      {open && (
        <ol className="exec-timeline-list">
          {visibleEvents.map((ev, idx) => {
            const Icon = getStageIcon(ev);
            const data = ev.data || {};
            const hasDetails = Boolean(
              data.summary ||
                data.purpose ||
                data.skill ||
                data.reason ||
                data.error ||
                (data.args && Object.keys(data.args).length > 0) ||
                (Array.isArray(data.unlocked_tools) && data.unlocked_tools.length > 0) ||
                (Array.isArray(data.tools) && data.tools.length > 0)
            );
            const key = ev.event_id || idx;
            const isExpanded = expandedEventId === key;
            const isRunning = ev.status === "running" && isStreaming && idx === visibleEvents.length - 1;
            return (
              <li key={key} className={`exec-step exec-step-${ev.status || "completed"}`}>
                <div className="exec-step-row">
                  <span className="exec-step-icon">
                    {isRunning ? <Loader2 size={12} className="exec-spin" /> : <Icon size={12} />}
                  </span>
                  <span className="exec-step-label">{formatEventLabel(ev)}</span>
                  {typeof data.duration_ms === "number" && (
                    <span className="exec-step-ms">{data.duration_ms.toFixed(0)} ms</span>
                  )}
                  {hasDetails && (
                    <button
                      type="button"
                      className="exec-detail-btn"
                      onClick={() => setExpandedEventId(isExpanded ? null : key)}
                      aria-expanded={isExpanded}
                    >
                      {isExpanded ? "Hide" : "Details"}
                    </button>
                  )}
                </div>

                {isExpanded && hasDetails && (
                  <div className="exec-step-details">
                    {data.skill && <div><strong>Skill:</strong> {data.skill}</div>}
                    {data.purpose && <div><strong>Purpose:</strong> {data.purpose}</div>}
                    {data.summary && <div><strong>Result:</strong> {data.summary}</div>}
                    {Array.isArray(data.unlocked_tools) && data.unlocked_tools.length > 0 && (
                      <div><strong>Unlocked tools:</strong> {data.unlocked_tools.join(", ")}</div>
                    )}
                    {Array.isArray(data.tools) && data.tools.length > 0 && (
                      <div><strong>Available tools:</strong> {data.tools.join(", ")}</div>
                    )}
                    {data.args && Object.keys(data.args).length > 0 && (
                      <div><strong>Args:</strong> <code>{JSON.stringify(data.args)}</code></div>
                    )}
                    {(data.reason || data.error) && (
                      <div className="exec-detail-err">
                        <strong>Note:</strong> {data.reason || data.error}
                      </div>
                    )}
                  </div>
                )}
              </li>
            );
          })}
        </ol>
      )}
    </div>
  );
}

