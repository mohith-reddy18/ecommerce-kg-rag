import React, { useMemo, useState } from "react";
import {
  AlertCircle,
  ArrowLeft,
  Columns3,
  Eye,
  GitBranch,
  Key,
  Layers,
  Link2,
  MessageSquare,
  Network,
  RefreshCw,
  Search,
  Table2,
} from "lucide-react";
import { buildQuerySubgraph } from "../utils/querySubgraph.js";

const CATEGORY_META = {
  sql: {
    label: "Used in SQL",
    badgeClass: "badge-sql",
    cardClass: "kg-cat-sql",
    chipClass: "kg-chip-sql",
    svgFill: "#ecfdf5",
    svgStroke: "#059669",
    svgText: "#065f46",
    svgSelectedFill: "#059669",
  },
  semantic: {
    label: "Semantic Match",
    badgeClass: "badge-seed",
    cardClass: "kg-cat-semantic",
    chipClass: "kg-chip-semantic",
    svgFill: "#eff6ff",
    svgStroke: "#2563eb",
    svgText: "#1e3a8a",
    svgSelectedFill: "#2563eb",
  },
  expanded: {
    label: "Neo4j Expanded",
    badgeClass: "badge-bridge",
    cardClass: "kg-cat-expanded",
    chipClass: "kg-chip-expanded",
    svgFill: "#f5f3ff",
    svgStroke: "#7c3aed",
    svgText: "#4c1d95",
    svgSelectedFill: "#7c3aed",
  },
};

function CategoryBadges({ categories }) {
  if (!categories || categories.length === 0) return null;
  return (
    <div className="badge-group">
      {categories.map((cat) => {
        const meta = CATEGORY_META[cat];
        if (!meta) return null;
        return (
          <span key={cat} className={`badge ${meta.badgeClass}`}>
            {meta.label}
          </span>
        );
      })}
    </div>
  );
}

export default function KnowledgeGraphView({
  assistantMessages = [],
  selectedMessage = null,
  onSelectMessage,
  graphMode = "query",
  onChangeGraphMode,
  graphData,
  loading,
  error,
  selectedNodeId,
  onSelectNode,
  onReload,
  onGoToChat,
}) {
  const [search, setSearch] = useState("");
  const [relFilter, setRelFilter] = useState("ALL");

  const isQueryMode = graphMode !== "full";

  const querySubgraph = useMemo(() => {
    if (!isQueryMode || !selectedMessage?.data) {
      return null;
    }
    return buildQuerySubgraph(selectedMessage.data, selectedNodeId);
  }, [isQueryMode, selectedMessage, selectedNodeId]);

  const activeGraph = isQueryMode ? querySubgraph : graphData;

  const nodesById = useMemo(() => {
    const map = {};
    for (const node of activeGraph?.nodes || []) {
      map[node.id] = node;
    }
    return map;
  }, [activeGraph]);

  const tableNodes = useMemo(() => {
    return (activeGraph?.nodes || []).filter((n) => n.node_type === "table");
  }, [activeGraph]);

  const columnsByTable = useMemo(() => {
    const map = {};
    for (const node of activeGraph?.nodes || []) {
      if (node.node_type === "column") {
        if (!map[node.table_name]) {
          map[node.table_name] = [];
        }
        map[node.table_name].push(node);
      }
    }
    return map;
  }, [activeGraph]);

  const filteredTables = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) {
      return tableNodes;
    }
    return tableNodes.filter((tbl) => {
      if (tbl.table_name.toLowerCase().includes(q)) {
        return true;
      }
      const cols = columnsByTable[tbl.table_name] || [];
      return cols.some((c) => (c.column_name || "").toLowerCase().includes(q));
    });
  }, [tableNodes, columnsByTable, search]);

  const activeNode =
    (selectedNodeId && nodesById[selectedNodeId]) || filteredTables[0] || tableNodes[0] || null;

  const activeTableName = activeNode ? activeNode.table_name : null;

  const visibleEdges = useMemo(() => {
    const allEdges = activeGraph?.edges || [];
    return allEdges.filter((edge) => {
      if (relFilter !== "ALL" && edge.edge_type !== relFilter) {
        return false;
      }
      if (!activeNode) {
        return true;
      }
      if (activeNode.node_type === "table") {
        return (
          edge.source_table === activeNode.table_name ||
          edge.referenced_table === activeNode.table_name
        );
      }
      return edge.source === activeNode.id || edge.target === activeNode.id;
    });
  }, [activeGraph, relFilter, activeNode]);

  // Query-mode multi-table layout positions for all subgraph tables.
  const queryDiagram = useMemo(() => {
    if (!isQueryMode || !activeGraph) {
      return { positions: {}, references: [] };
    }
    const tables = tableNodes;
    const positions = {};
    const count = tables.length;
    const cx = 360;
    const cy = 175;
    if (count === 1) {
      positions[tables[0].table_name] = { x: cx, y: cy };
    } else if (count === 2) {
      positions[tables[0].table_name] = { x: 210, y: cy };
      positions[tables[1].table_name] = { x: 510, y: cy };
    } else {
      const rx = 240;
      const ry = 115;
      tables.forEach((tbl, idx) => {
        const angle = -Math.PI / 2 + (idx * 2 * Math.PI) / count;
        positions[tbl.table_name] = {
          x: cx + rx * Math.cos(angle),
          y: cy + ry * Math.sin(angle),
        };
      });
    }
    const references = (activeGraph.edges || []).filter((e) => e.edge_type === "REFERENCES");
    return { positions, references };
  }, [isQueryMode, activeGraph, tableNodes]);

  // Full-graph mode neighborhood centered on activeTableName.
  const neighborTables = useMemo(() => {
    if (isQueryMode || !activeTableName || !activeGraph?.edges) {
      return [];
    }
    const set = new Set();
    for (const edge of activeGraph.edges) {
      if (edge.edge_type !== "REFERENCES") continue;
      if (edge.source_table === activeTableName && edge.referenced_table) {
        set.add(edge.referenced_table);
      }
      if (edge.referenced_table === activeTableName && edge.source_table) {
        set.add(edge.source_table);
      }
    }
    return Array.from(set).sort();
  }, [isQueryMode, activeTableName, activeGraph]);

  const activeTableReferences = useMemo(() => {
    if (isQueryMode || !activeTableName || !activeGraph?.edges) {
      return [];
    }
    return activeGraph.edges.filter(
      (e) =>
        e.edge_type === "REFERENCES" &&
        (e.source_table === activeTableName || e.referenced_table === activeTableName)
    );
  }, [isQueryMode, activeTableName, activeGraph]);

  // 1. Empty state when no question has been asked yet (Requirement 9).
  if (isQueryMode && !selectedMessage) {
    return (
      <div className="panel-card empty-panel">
        <Network size={34} className="empty-icon" />
        <h2>Ask a question to explore its Knowledge Graph.</h2>
        <p className="muted-text">
          Each chat answer builds a dynamic subgraph showing semantically matched schema elements,
          Neo4j foreign-key expansions, and the exact tables and columns used in the SQL query.
        </p>
        <div className="empty-actions-row">
          {onGoToChat && (
            <button type="button" className="btn-primary" onClick={onGoToChat}>
              <MessageSquare size={15} />
              Go to Chat
            </button>
          )}
          {onChangeGraphMode && (
            <button
              type="button"
              className="btn-secondary"
              onClick={() => onChangeGraphMode("full")}
            >
              <Eye size={15} />
              View Full Graph
            </button>
          )}
        </div>
      </div>
    );
  }

  // 2. Empty/unavailable state if the selected response has no retrieved graph data (Requirement 10).
  if (isQueryMode && selectedMessage && !querySubgraph) {
    const respError = selectedMessage.error || selectedMessage.data?.error;
    return (
      <div className="panel-card empty-panel">
        <AlertCircle size={30} color="#b45309" />
        <h2>No Query Subgraph Available</h2>
        <p className="muted-text">
          {respError ||
            "No retrieved tables or Neo4j relationships were attached to this chat response."}
        </p>
        <div className="empty-actions-row">
          {onGoToChat && (
            <button type="button" className="btn-primary" onClick={onGoToChat}>
              <MessageSquare size={15} />
              Go to Chat
            </button>
          )}
          {onChangeGraphMode && (
            <button
              type="button"
              className="btn-secondary"
              onClick={() => onChangeGraphMode("full")}
            >
              <Eye size={15} />
              View Full Graph
            </button>
          )}
        </div>
      </div>
    );
  }

  // 3. Full-graph loading / error states (Requirement 10).
  if (!isQueryMode && loading && !graphData) {
    return (
      <div className="panel-card empty-panel">
        <div className="spinner" />
        <p>Loading complete Knowledge Graph from Neo4j AuraDB...</p>
      </div>
    );
  }

  if (!isQueryMode && error && !graphData) {
    return (
      <div className="panel-card empty-panel">
        <AlertCircle size={30} color="#b91c1c" />
        <h2>Unable to Load Neo4j Knowledge Graph</h2>
        <p className="muted-text">{error}</p>
        <div className="empty-actions-row">
          <button type="button" className="btn-primary" onClick={onReload}>
            <RefreshCw size={15} />
            Retry
          </button>
          {selectedMessage && onChangeGraphMode && (
            <button
              type="button"
              className="btn-secondary"
              onClick={() => onChangeGraphMode("query")}
            >
              <ArrowLeft size={15} />
              Back to Query Graph
            </button>
          )}
        </div>
      </div>
    );
  }

  const activeTableCols = activeTableName ? columnsByTable[activeTableName] || [] : [];
  const summary = activeGraph?.summary;
  const totalNodesCount = summary
    ? summary.totalNodes
    : (activeGraph?.table_count || 0) + (activeGraph?.column_count || 0);
  const totalEdgesCount = summary
    ? summary.totalEdges
    : (activeGraph?.has_column_count || 0) + (activeGraph?.references_count || 0);
  const relationshipsUsedCount = summary
    ? summary.relationshipsUsedCount
    : (activeGraph?.has_column_count || 0) + (activeGraph?.references_count || 0);

  return (
    <div className="tab-scroll-area">
      {isQueryMode && selectedMessage && (
        <div className="panel-card kg-query-header">
          <div className="section-head">
            <div>
              <h2>Query-Specific Knowledge Graph</h2>
              <p className="muted-text">
                Showing only schema nodes and Neo4j relationships relevant to the selected response.
              </p>
            </div>
            {assistantMessages.length > 1 && onSelectMessage && (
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
            <div className="banner-label">Active Question</div>
            <div className="banner-value">
              {selectedMessage.data?.question || "Assistant Response"}
            </div>
          </div>

          <div className="kg-legend-row" aria-label="Node categories legend">
            <span className="kg-legend-item">
              <span className="kg-dot kg-dot-sql" />
              Used in SQL ({summary?.sqlTableCount || 0} tables, {summary?.sqlColumnCount || 0} cols)
            </span>
            <span className="kg-legend-item">
              <span className="kg-dot kg-dot-semantic" />
              Semantic Match ({summary?.semanticTableCount || 0} tables,{" "}
              {summary?.semanticColumnCount || 0} cols)
            </span>
            <span className="kg-legend-item">
              <span className="kg-dot kg-dot-expanded" />
              Neo4j Expanded ({summary?.expandedTableCount || 0} tables,{" "}
              {summary?.expandedColumnCount || 0} cols)
            </span>
          </div>
        </div>
      )}

      <div className="panel-card kg-toolbar">
        <div className="kg-stats">
          <span className="stat-pill">
            <Table2 size={14} />
            {activeGraph?.table_count || 0} Relevant Tables
          </span>
          <span className="stat-pill">
            <Columns3 size={14} />
            {activeGraph?.column_count || 0} Relevant Columns
          </span>
          <span className="stat-pill">
            <Link2 size={14} />
            {relationshipsUsedCount} Relationships Used ({activeGraph?.references_count || 0} FK ·{" "}
            {activeGraph?.has_column_count || 0} HAS_COLUMN)
          </span>
          <span className="stat-pill stat-pill-db">
            <Layers size={14} />
            {totalNodesCount} Nodes · {totalEdgesCount} Edges
          </span>
        </div>

        <div className="kg-controls">
          <div className="search-box">
            <Search size={15} />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search tables or columns..."
              aria-label="Search tables or columns"
            />
          </div>
          <select
            value={relFilter}
            onChange={(e) => setRelFilter(e.target.value)}
            aria-label="Filter relationship type"
          >
            <option value="ALL">All Relationships ({totalEdgesCount})</option>
            <option value="REFERENCES">REFERENCES ({activeGraph?.references_count || 0})</option>
            <option value="HAS_COLUMN">HAS_COLUMN ({activeGraph?.has_column_count || 0})</option>
          </select>

          {onChangeGraphMode &&
            (isQueryMode ? (
              <button
                type="button"
                className="btn-secondary"
                onClick={() => onChangeGraphMode("full")}
              >
                <Eye size={14} />
                View Full Graph
              </button>
            ) : (
              <>
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={onReload}
                  disabled={loading}
                >
                  <RefreshCw size={14} />
                  Refresh
                </button>
                {selectedMessage && (
                  <button
                    type="button"
                    className="btn-primary"
                    onClick={() => onChangeGraphMode("query")}
                  >
                    <ArrowLeft size={14} />
                    Back to Query Graph
                  </button>
                )}
              </>
            ))}
        </div>
      </div>

      {!isQueryMode && error && (
        <div className="error-banner">
          <AlertCircle size={15} />
          <span>{error}</span>
        </div>
      )}

      <div className="kg-layout">
        <div className="kg-main-col">
          {isQueryMode ? (
            <section className="panel-card">
              <div className="section-head">
                <h3>
                  <GitBranch size={16} /> Dynamic Subgraph ({tableNodes.length} tables,{" "}
                  {queryDiagram.references.length} FK links)
                </h3>
                <span className="muted-small">Click any table node to inspect columns &amp; joins</span>
              </div>

              <svg
                className="kg-svg"
                viewBox="0 0 720 350"
                role="img"
                aria-label="Query-specific Knowledge Graph subgraph"
              >
                <defs>
                  <marker
                    id="arrow-sql"
                    viewBox="0 0 10 10"
                    refX="9"
                    refY="5"
                    markerWidth="6"
                    markerHeight="6"
                    orient="auto-start-reverse"
                  >
                    <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669" />
                  </marker>
                  <marker
                    id="arrow-fk"
                    viewBox="0 0 10 10"
                    refX="9"
                    refY="5"
                    markerWidth="6"
                    markerHeight="6"
                    orient="auto-start-reverse"
                  >
                    <path d="M 0 1 L 10 5 L 0 9 z" fill="#60a5fa" />
                  </marker>
                </defs>

                {queryDiagram.references.map((edge) => {
                  const srcPos = queryDiagram.positions[edge.source_table];
                  const tgtPos = queryDiagram.positions[edge.referenced_table];
                  if (!srcPos || !tgtPos) return null;

                  const isSqlJoin = Boolean(edge.used_in_sql);
                  const stroke = isSqlJoin ? "#059669" : "#93c5fd";
                  const marker = isSqlJoin ? "url(#arrow-sql)" : "url(#arrow-fk)";

                  if (edge.source_table === edge.referenced_table) {
                    return (
                      <g key={edge.id}>
                        <path
                          d={`M ${srcPos.x + 48} ${srcPos.y - 16} C ${srcPos.x + 110} ${
                            srcPos.y - 52
                          }, ${srcPos.x + 110} ${srcPos.y + 52}, ${srcPos.x + 48} ${
                            srcPos.y + 16
                          }`}
                          fill="none"
                          stroke={stroke}
                          strokeWidth={isSqlJoin ? 2.4 : 1.7}
                          markerEnd={marker}
                        >
                          <title>
                            {edge.source_table}.{edge.source_column} → {edge.referenced_table}.
                            {edge.referenced_column}
                          </title>
                        </path>
                      </g>
                    );
                  }

                  const dx = tgtPos.x - srcPos.x;
                  const dy = tgtPos.y - srcPos.y;
                  const dist = Math.hypot(dx, dy) || 1;
                  const padStart = 42;
                  const padEnd = 52;
                  const x1 = srcPos.x + (dx / dist) * padStart;
                  const y1 = srcPos.y + (dy / dist) * (padStart * 0.55);
                  const x2 = tgtPos.x - (dx / dist) * padEnd;
                  const y2 = tgtPos.y - (dy / dist) * (padEnd * 0.55);

                  return (
                    <line
                      key={edge.id}
                      x1={x1}
                      y1={y1}
                      x2={x2}
                      y2={y2}
                      stroke={stroke}
                      strokeWidth={isSqlJoin ? 2.5 : 1.6}
                      strokeDasharray={isSqlJoin ? undefined : "4 3"}
                      markerEnd={marker}
                    >
                      <title>
                        {edge.source_table}.{edge.source_column} → {edge.referenced_table}.
                        {edge.referenced_column}
                      </title>
                    </line>
                  );
                })}

                {tableNodes.map((tbl) => {
                  const pos = queryDiagram.positions[tbl.table_name];
                  if (!pos) return null;
                  const cat = CATEGORY_META[tbl.primaryCategory] || CATEGORY_META.expanded;
                  const isSelected = activeTableName === tbl.table_name;
                  return (
                    <g
                      key={tbl.id}
                      className="svg-node"
                      onClick={() => onSelectNode(tbl.id)}
                      style={{ cursor: "pointer" }}
                    >
                      <rect
                        x={pos.x - 66}
                        y={pos.y - 20}
                        width="132"
                        height="40"
                        rx="10"
                        fill={isSelected ? cat.svgSelectedFill : cat.svgFill}
                        stroke={cat.svgStroke}
                        strokeWidth={isSelected ? 2.5 : 1.7}
                      />
                      <text
                        x={pos.x}
                        y={pos.y + 4}
                        textAnchor="middle"
                        fontSize="12"
                        fontWeight="700"
                        fill={isSelected ? "#ffffff" : cat.svgText}
                      >
                        {tbl.table_name}
                      </text>
                      <title>{`${tbl.table_name} (${cat.label})`}</title>
                    </g>
                  );
                })}
              </svg>
            </section>
          ) : (
            activeTableName && (
              <section className="panel-card">
                <div className="section-head">
                  <h3>
                    Neighborhood Diagram: <code>{activeTableName}</code>
                  </h3>
                  <span className="muted-small">Click any connected node to inspect it</span>
                </div>

                <svg
                  className="kg-svg"
                  viewBox="0 0 640 250"
                  role="img"
                  aria-label={`Foreign-key neighborhood for ${activeTableName}`}
                >
                  <defs>
                    <marker
                      id="arrow-blue"
                      viewBox="0 0 10 10"
                      refX="9"
                      refY="5"
                      markerWidth="6"
                      markerHeight="6"
                      orient="auto-start-reverse"
                    >
                      <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb" />
                    </marker>
                  </defs>

                  {neighborTables.map((nbr, idx) => {
                    const angle =
                      neighborTables.length === 1
                        ? 0
                        : -Math.PI / 2 + (idx * (2 * Math.PI)) / neighborTables.length;
                    const rx = 215;
                    const ry = 88;
                    const nx = 320 + rx * Math.cos(angle);
                    const ny = 125 + ry * Math.sin(angle);
                    const isSelf = nbr === activeTableName;
                    const isOutgoing = activeTableReferences.some(
                      (e) => e.source_table === activeTableName && e.referenced_table === nbr
                    );

                    if (isSelf) {
                      return (
                        <path
                          key={`self-${nbr}`}
                          d="M 365 100 C 425 55, 425 195, 365 150"
                          fill="none"
                          stroke="#2563eb"
                          strokeWidth="2"
                          markerEnd="url(#arrow-blue)"
                        />
                      );
                    }

                    return (
                      <g key={nbr}>
                        <line
                          x1={isOutgoing ? 320 : nx}
                          y1={isOutgoing ? 125 : ny}
                          x2={isOutgoing ? nx : 320}
                          y2={isOutgoing ? ny : 125}
                          stroke="#60a5fa"
                          strokeWidth="2"
                          markerEnd="url(#arrow-blue)"
                        />
                        <g
                          className="svg-node"
                          onClick={() => onSelectNode(`table:${nbr}`)}
                          style={{ cursor: "pointer" }}
                        >
                          <rect
                            x={nx - 66}
                            y={ny - 18}
                            width="132"
                            height="36"
                            rx="10"
                            fill="#ffffff"
                            stroke="#93c5fd"
                            strokeWidth="1.5"
                          />
                          <text
                            x={nx}
                            y={ny + 4}
                            textAnchor="middle"
                            fontSize="12"
                            fontWeight="600"
                            fill="#1e3a8a"
                          >
                            {nbr}
                          </text>
                        </g>
                      </g>
                    );
                  })}

                  <g
                    onClick={() => onSelectNode(`table:${activeTableName}`)}
                    style={{ cursor: "pointer" }}
                  >
                    <rect
                      x={320 - 76}
                      y={125 - 22}
                      width="152"
                      height="44"
                      rx="12"
                      fill="#1d4ed8"
                      stroke="#1e40af"
                      strokeWidth="2"
                    />
                    <text
                      x="320"
                      y="129"
                      textAnchor="middle"
                      fontSize="13"
                      fontWeight="700"
                      fill="#ffffff"
                    >
                      {activeTableName}
                    </text>
                  </g>
                </svg>
              </section>
            )
          )}

          <section className="panel-card">
            <h3>
              {isQueryMode ? "Relevant Tables & Columns" : "Tables & Columns"} ({filteredTables.length}{" "}
              of {tableNodes.length})
            </h3>
            <div className="kg-table-grid">
              {filteredTables.map((tbl) => {
                const cols = columnsByTable[tbl.table_name] || [];
                const isTableHighlighted = activeNode?.id === tbl.id;
                const isTableActive = activeTableName === tbl.table_name;
                const catMeta = isQueryMode ? CATEGORY_META[tbl.primaryCategory] : null;
                return (
                  <div
                    key={tbl.id}
                    className={`kg-table-card ${catMeta ? catMeta.cardClass : ""} ${
                      isTableActive ? "kg-table-active" : ""
                    } ${isTableHighlighted ? "kg-node-highlighted" : ""}`}
                  >
                    <button
                      type="button"
                      className="kg-table-btn"
                      onClick={() => onSelectNode(tbl.id)}
                    >
                      <span className="kg-table-title">
                        <Table2 size={14} />
                        {tbl.table_name}
                      </span>
                      <span className="badge badge-neutral">{cols.length} cols</span>
                    </button>

                    {isQueryMode && (
                      <div className="kg-card-badges">
                        <CategoryBadges categories={tbl.categories} />
                      </div>
                    )}

                    <div className="kg-col-chips">
                      {cols.map((col) => {
                        const isColActive = activeNode?.id === col.id;
                        const colCatMeta = isQueryMode ? CATEGORY_META[col.primaryCategory] : null;
                        return (
                          <button
                            key={col.id}
                            type="button"
                            className={`kg-col-chip ${colCatMeta ? colCatMeta.chipClass : ""} ${
                              isColActive ? "kg-col-chip-active" : ""
                            }`}
                            onClick={() => onSelectNode(col.id)}
                            title={`${col.column_name} (${col.data_type})${
                              colCatMeta ? ` · ${colCatMeta.label}` : ""
                            }`}
                          >
                            {col.is_primary_key && <Key size={10} />}
                            {col.is_foreign_key && <Link2 size={10} />}
                            <span>{col.column_name}</span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        </div>

        <aside className="kg-inspector-col">
          <section className="panel-card">
            <h3>Selected Node Details</h3>
            {activeNode ? (
              <div className="inspector-body">
                <div className="inspector-head">
                  <span className="badge badge-seed">{activeNode.node_type.toUpperCase()}</span>
                  {isQueryMode && <CategoryBadges categories={activeNode.categories} />}
                  <code>{activeNode.id}</code>
                </div>
                <h4 className="inspector-title">{activeNode.label}</h4>
                <p className="citation-desc">{activeNode.description || "No description available."}</p>
                {activeNode.selection_reason && (
                  <p className="citation-reason">{activeNode.selection_reason}</p>
                )}

                {activeNode.node_type === "table" ? (
                  <div className="inspector-meta">
                    <div>
                      <strong>Primary Keys:</strong> {activeNode.primary_keys || "None"}
                    </div>
                    <div>
                      <strong>{isQueryMode ? "Relevant Columns" : "Columns"}:</strong>{" "}
                      {activeTableCols.length}
                    </div>
                  </div>
                ) : (
                  <div className="inspector-meta">
                    <div>
                      <strong>Parent Table:</strong>{" "}
                      <button
                        type="button"
                        className="col-jump-btn"
                        onClick={() => onSelectNode(`table:${activeNode.table_name}`)}
                      >
                        <code>{activeNode.table_name}</code>
                      </button>
                    </div>
                    <div>
                      <strong>Data Type:</strong> <code>{activeNode.data_type}</code>
                    </div>
                    <div className="badge-group" style={{ marginTop: 6 }}>
                      {activeNode.is_primary_key && <span className="badge badge-pk">Primary Key</span>}
                      {activeNode.is_foreign_key && <span className="badge badge-fk">Foreign Key</span>}
                      {activeNode.not_null && <span className="badge badge-neutral">NOT NULL</span>}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <p className="muted-text">Select a table or column node to inspect its properties.</p>
            )}
          </section>

          <section className="panel-card">
            <h3>Matching Relationships ({visibleEdges.length})</h3>
            <div className="inspector-edges-list">
              {visibleEdges.length === 0 ? (
                <p className="muted-text">No relationships match the current filter.</p>
              ) : (
                visibleEdges.map((edge) => (
                  <div key={edge.id} className="inspector-edge-item">
                    <div className="inspector-edge-head">
                      <div className="badge-group">
                        <span
                          className={`badge ${
                            edge.edge_type === "REFERENCES" ? "badge-fk" : "badge-bridge"
                          }`}
                        >
                          {edge.edge_type}
                        </span>
                        {isQueryMode && edge.used_in_sql && (
                          <span className="badge badge-sql">Used in SQL</span>
                        )}
                      </div>
                      {edge.on_delete && <span className="muted-small">ON DELETE {edge.on_delete}</span>}
                    </div>
                    <div className="inspector-edge-nodes">
                      <button
                        type="button"
                        className="col-jump-btn"
                        onClick={() => onSelectNode(edge.source)}
                      >
                        <code>{edge.source}</code>
                      </button>
                      <span>→</span>
                      <button
                        type="button"
                        className="col-jump-btn"
                        onClick={() => onSelectNode(edge.target)}
                      >
                        <code>{edge.target}</code>
                      </button>
                    </div>
                    {edge.description && <p className="citation-col-desc">{edge.description}</p>}
                  </div>
                ))
              )}
            </div>
          </section>
        </aside>
      </div>
    </div>
  );
}
