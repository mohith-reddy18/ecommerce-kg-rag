const SQL_KEYWORDS = new Set([
  "SELECT", "FROM", "WHERE", "JOIN", "INNER", "LEFT", "RIGHT", "FULL", "OUTER", "CROSS",
  "ON", "USING", "AS", "AND", "OR", "NOT", "IN", "IS", "NULL", "LIKE", "BETWEEN",
  "GROUP", "BY", "HAVING", "ORDER", "ASC", "DESC", "LIMIT", "OFFSET", "UNION", "ALL",
  "DISTINCT", "CASE", "WHEN", "THEN", "ELSE", "END", "EXISTS", "WITH", "COUNT", "SUM",
  "AVG", "MIN", "MAX", "COALESCE", "CAST", "ROUND", "LOWER", "UPPER", "SUBSTR", "TRUE",
  "FALSE", "OVER", "PARTITION", "ROW_NUMBER", "RANK", "DENSE_RANK"
]);

function stripSqlCommentsAndStrings(sql) {
  return String(sql || "")
    .replace(/\/\*[\s\S]*?\*\//g, " ")
    .replace(/--[^\r\n]*/g, " ")
    .replace(/'(?:''|[^'])*'/g, " '' ");
}

function canonicalJoinPairKey(t1, c1, t2, c2) {
  const left = `${t1.toLowerCase()}.${c1.toLowerCase()}`;
  const right = `${t2.toLowerCase()}.${c2.toLowerCase()}`;
  return left <= right ? `${left}<->${right}` : `${right}<->${left}`;
}

/**
 * Parse generated SQLite SQL against the retrieved schema to identify which
 * tables, columns, and JOIN conditions are actually referenced in the query.
 */
export function extractSqlUsage(sql, tableColumnsMap) {
  const sqlTables = new Set();
  const sqlColumns = new Set();
  const sqlJoinPairs = new Set();
  if (!sql || !tableColumnsMap || Object.keys(tableColumnsMap).length === 0) {
    return { sqlTables, sqlColumns, sqlJoinPairs };
  }

  const cleaned = stripSqlCommentsAndStrings(sql);
  const aliasToTable = {};

  // Match CTE names so they are not treated as physical tables or aliases.
  const cteNames = new Set();
  const cteRegex = /\b(?:WITH|,)\s*([a-zA-Z_][a-zA-Z0-9_]*)\s+AS\s*\(/gi;
  let cteMatch;
  while ((cteMatch = cteRegex.exec(cleaned)) !== null) {
    cteNames.add(cteMatch[1].toLowerCase());
  }

  // Match FROM/JOIN <table> [AS <alias> | <alias>]
  const tableRefRegex = /\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)(?:\s+(?:AS\s+)?([a-zA-Z_][a-zA-Z0-9_]*))?/gi;
  let match;
  while ((match = tableRefRegex.exec(cleaned)) !== null) {
    const rawTable = match[1].toLowerCase();
    const rawAlias = match[2] ? match[2].toLowerCase() : null;
    if (cteNames.has(rawTable)) {
      continue;
    }
    if (Object.prototype.hasOwnProperty.call(tableColumnsMap, rawTable)) {
      sqlTables.add(rawTable);
      aliasToTable[rawTable] = rawTable;
      if (rawAlias && !SQL_KEYWORDS.has(rawAlias.toUpperCase())) {
        aliasToTable[rawAlias] = rawTable;
      }
    }
  }

  // Fallback for comma-separated tables or uncaptured real table names used with a dot.
  const qualifiedRegex = /\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\.\s*([a-zA-Z_][a-zA-Z0-9_]*)\b/g;
  while ((match = qualifiedRegex.exec(cleaned)) !== null) {
    const qualifier = match[1].toLowerCase();
    const colName = match[2].toLowerCase();
    const resolvedTable =
      aliasToTable[qualifier] ||
      (Object.prototype.hasOwnProperty.call(tableColumnsMap, qualifier) ? qualifier : null);
    if (!resolvedTable) {
      continue;
    }
    sqlTables.add(resolvedTable);
    if (tableColumnsMap[resolvedTable]?.has(colName)) {
      sqlColumns.add(`${resolvedTable}.${colName}`);
    }
  }

  // Extract explicit JOIN ON / WHERE table1.col1 = table2.col2 pairs.
  const eqPairRegex =
    /\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\.\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\.\s*([a-zA-Z_][a-zA-Z0-9_]*)\b/g;
  while ((match = eqPairRegex.exec(cleaned)) !== null) {
    const t1 = aliasToTable[match[1].toLowerCase()] || match[1].toLowerCase();
    const c1 = match[2].toLowerCase();
    const t2 = aliasToTable[match[3].toLowerCase()] || match[3].toLowerCase();
    const c2 = match[4].toLowerCase();
    if (tableColumnsMap[t1]?.has(c1) && tableColumnsMap[t2]?.has(c2)) {
      sqlJoinPairs.add(canonicalJoinPairKey(t1, c1, t2, c2));
    }
  }

  // Extract JOIN ... USING (col1, col2) columns.
  const usingRegex = /\bJOIN\s+([a-zA-Z_][a-zA-Z0-9_]*)(?:\s+(?:AS\s+)?[a-zA-Z_][a-zA-Z0-9_]*)?\s+USING\s*\(([^)]+)\)/gi;
  while ((match = usingRegex.exec(cleaned)) !== null) {
    const joinedTbl = match[1].toLowerCase();
    const cols = match[2].split(",").map((s) => s.trim().toLowerCase()).filter(Boolean);
    for (const col of cols) {
      if (tableColumnsMap[joinedTbl]?.has(col)) {
        sqlColumns.add(`${joinedTbl}.${col}`);
      }
      for (const tbl of sqlTables) {
        if (tbl !== joinedTbl && tableColumnsMap[tbl]?.has(col)) {
          sqlColumns.add(`${tbl}.${col}`);
          sqlJoinPairs.add(canonicalJoinPairKey(joinedTbl, col, tbl, col));
        }
      }
    }
  }

  // Scan unqualified column identifiers (ignoring "AS <output_alias>" and SQL keywords).
  const withoutOutputAliases = cleaned.replace(/\bAS\s+[a-zA-Z_][a-zA-Z0-9_]*/gi, " ");
  const identRegex = /(?<!\.)\b([a-zA-Z_][a-zA-Z0-9_]*)\b/g;
  while ((match = identRegex.exec(withoutOutputAliases)) !== null) {
    const token = match[1].toLowerCase();
    if (SQL_KEYWORDS.has(token.toUpperCase()) || sqlTables.has(token) || aliasToTable[token]) {
      continue;
    }
    const matchingTables = [];
    for (const tbl of sqlTables) {
      if (tableColumnsMap[tbl]?.has(token)) {
        matchingTables.push(tbl);
      }
    }
    if (matchingTables.length === 1) {
      sqlColumns.add(`${matchingTables[0]}.${token}`);
    }
  }

  return { sqlTables, sqlColumns, sqlJoinPairs };
}

function isRelationshipUsedInSql(rel, sqlTables, sqlColumns, sqlJoinPairs) {
  const srcT = (rel.source_table || "").toLowerCase();
  const srcC = (rel.source_column || "").toLowerCase();
  const refT = (rel.referenced_table || "").toLowerCase();
  const refC = (rel.referenced_column || "").toLowerCase();
  if (!sqlTables.has(srcT) || !sqlTables.has(refT)) {
    return false;
  }
  if (sqlJoinPairs.has(canonicalJoinPairKey(srcT, srcC, refT, refC))) {
    return true;
  }
  return sqlColumns.has(`${srcT}.${srcC}`) && sqlColumns.has(`${refT}.${refC}`);
}

function getPrimaryCategory(categories) {
  if (categories.includes("sql")) return "sql";
  if (categories.includes("semantic")) return "semantic";
  return "expanded";
}

/**
 * Build a query-specific subgraph from a ChatResponse without inventing nodes or edges.
 */
export function buildQuerySubgraph(chatData, selectedNodeId = null) {
  if (!chatData) {
    return null;
  }

  const retrievedTables = chatData.retrieved_tables || [];
  const relevantRelationships = chatData.relevant_relationships || [];

  if (retrievedTables.length === 0 && relevantRelationships.length === 0) {
    return null;
  }

  const tableColumnsMap = {};
  for (const tbl of retrievedTables) {
    tableColumnsMap[tbl.table_name.toLowerCase()] = new Set(
      (tbl.columns || []).map((c) => c.column_name.toLowerCase())
    );
  }

  const { sqlTables, sqlColumns, sqlJoinPairs } = extractSqlUsage(
    chatData.generated_sql,
    tableColumnsMap
  );

  // Track columns directly participating in Neo4j REFERENCES relationships.
  const relColumnKeys = new Set();
  for (const rel of relevantRelationships) {
    if (rel.source_table && rel.source_column) {
      relColumnKeys.add(`${rel.source_table}.${rel.source_column}`);
    }
    if (rel.referenced_table && rel.referenced_column) {
      relColumnKeys.add(`${rel.referenced_table}.${rel.referenced_column}`);
    }
  }

  const nodes = [];
  const edges = [];
  const includedTableNames = new Set();

  let sqlTableCount = 0;
  let semanticTableCount = 0;
  let expandedTableCount = 0;
  let sqlColumnCount = 0;
  let semanticColumnCount = 0;
  let expandedColumnCount = 0;

  for (const tbl of retrievedTables) {
    const tName = tbl.table_name;
    includedTableNames.add(tName);

    const usedInSql = sqlTables.has(tName.toLowerCase());
    const isSemantic = Boolean(tbl.is_seed);
    const isExpanded = !isSemantic;

    const categories = [];
    if (usedInSql) categories.push("sql");
    if (isSemantic) categories.push("semantic");
    if (isExpanded) categories.push("expanded");

    if (usedInSql) sqlTableCount += 1;
    if (isSemantic) semanticTableCount += 1;
    if (isExpanded) expandedTableCount += 1;

    nodes.push({
      id: `table:${tName}`,
      node_type: "table",
      label: tName,
      table_name: tName,
      column_name: null,
      data_type: null,
      description: tbl.description || "",
      primary_keys: (tbl.primary_keys || []).join(", "),
      is_primary_key: false,
      is_foreign_key: false,
      not_null: false,
      score: tbl.score ?? 0,
      selection_reason: tbl.selection_reason || "",
      is_seed: isSemantic,
      is_join_bridge: Boolean(tbl.is_join_bridge),
      used_in_sql: usedInSql,
      categories,
      primaryCategory: getPrimaryCategory(categories),
    });

    for (const col of tbl.columns || []) {
      const cName = col.column_name;
      const colId = `column:${tName}.${cName}`;
      const colKey = `${tName}.${cName}`;

      const colUsedInSql = sqlColumns.has(colKey.toLowerCase());
      const colIsSemantic = (col.similarity_score || 0) > 0;
      const colIsRelEndpoint = relColumnKeys.has(colKey);
      const colIsSelected = selectedNodeId === colId;
      // Keep columns that were semantically matched, used in SQL, or connect relationships/PKs.
      const colIsRelevant =
        colUsedInSql ||
        colIsSemantic ||
        colIsRelEndpoint ||
        Boolean(col.is_primary_key) ||
        colIsSelected;

      if (!colIsRelevant) {
        continue;
      }

      const colCategories = [];
      if (colUsedInSql) colCategories.push("sql");
      if (colIsSemantic) colCategories.push("semantic");
      if (!colUsedInSql && !colIsSemantic) {
        colCategories.push("expanded");
      } else if (colIsRelEndpoint && !colIsSemantic) {
        colCategories.push("expanded");
      }

      if (colUsedInSql) sqlColumnCount += 1;
      if (colIsSemantic) semanticColumnCount += 1;
      if (colCategories.includes("expanded")) expandedColumnCount += 1;

      nodes.push({
        id: colId,
        node_type: "column",
        label: colKey,
        table_name: tName,
        column_name: cName,
        data_type: col.data_type || "TEXT",
        description: col.description || "",
        primary_keys: null,
        is_primary_key: Boolean(col.is_primary_key),
        is_foreign_key: Boolean(col.is_foreign_key),
        not_null: Boolean(col.not_null),
        similarity_score: col.similarity_score ?? 0,
        selection_reason: col.selection_reason || "",
        used_in_sql: colUsedInSql,
        categories: colCategories,
        primaryCategory: getPrimaryCategory(colCategories),
      });

      edges.push({
        id: `has_col:${tName}->${cName}`,
        edge_type: "HAS_COLUMN",
        source: `table:${tName}`,
        target: colId,
        source_table: tName,
        source_column: cName,
        referenced_table: null,
        referenced_column: null,
        on_delete: null,
        description: `${tName} contains relevant column ${cName}`,
        used_in_sql: usedInSql && colUsedInSql,
      });
    }
  }

  let referencesCount = 0;
  for (const rel of relevantRelationships) {
    if (
      !includedTableNames.has(rel.source_table) ||
      !includedTableNames.has(rel.referenced_table)
    ) {
      continue;
    }
    referencesCount += 1;
    const relUsedInSql = isRelationshipUsedInSql(rel, sqlTables, sqlColumns, sqlJoinPairs);

    edges.push({
      id: rel.id || `ref:${rel.source_table}.${rel.source_column}->${rel.referenced_table}.${rel.referenced_column}`,
      edge_type: "REFERENCES",
      source: `column:${rel.source_table}.${rel.source_column}`,
      target: `column:${rel.referenced_table}.${rel.referenced_column}`,
      source_table: rel.source_table,
      source_column: rel.source_column,
      referenced_table: rel.referenced_table,
      referenced_column: rel.referenced_column,
      on_delete: rel.on_delete || null,
      description: rel.description || "",
      selection_reason: rel.selection_reason || "",
      used_in_sql: relUsedInSql,
    });
  }

  const tableCount = includedTableNames.size;
  const columnCount = nodes.length - tableCount;
  const hasColumnCount = edges.filter((e) => e.edge_type === "HAS_COLUMN").length;

  return {
    mode: "query",
    question: chatData.question || "",
    generated_sql: chatData.generated_sql || null,
    answerable: chatData.answerable !== false,
    database: "Query Subgraph",
    table_count: tableCount,
    column_count: columnCount,
    has_column_count: hasColumnCount,
    references_count: referencesCount,
    nodes,
    edges,
    summary: {
      tableCount,
      columnCount,
      hasColumnCount,
      referencesCount,
      relationshipsUsedCount: referencesCount + hasColumnCount,
      totalNodes: nodes.length,
      totalEdges: edges.length,
      sqlTableCount,
      semanticTableCount,
      expandedTableCount,
      sqlColumnCount,
      semanticColumnCount,
      expandedColumnCount,
    },
  };
}

/**
 * Derive numbered, response-specific citations from executed SQL and retrieved schema metadata.
 * Strictly separates SQL-used evidence from additional Neo4j vector/graph retrieval context.
 */
export function buildResponseCitations(chatData) {
  if (!chatData) {
    return null;
  }

  const retrievedTables = chatData.retrieved_tables || [];
  const relevantRelationships = chatData.relevant_relationships || [];

  const tableColumnsMap = {};
  for (const tbl of retrievedTables) {
    tableColumnsMap[tbl.table_name.toLowerCase()] = new Set(
      (tbl.columns || []).map((c) => c.column_name.toLowerCase())
    );
  }

  const { sqlTables, sqlColumns, sqlJoinPairs } = extractSqlUsage(
    chatData.generated_sql,
    tableColumnsMap
  );

  const hasVerifiedSources = Boolean(
    chatData.answerable !== false &&
      chatData.generated_sql &&
      !chatData.error &&
      sqlTables.size > 0
  );

  const sqlTableCitations = [];
  const contextTables = [];
  let citationNumber = 1;

  for (const tbl of retrievedTables) {
    const tLower = tbl.table_name.toLowerCase();
    const usedInSql = hasVerifiedSources && sqlTables.has(tLower);

    if (usedInSql) {
      const referencedCols = (tbl.columns || []).filter((col) =>
        sqlColumns.has(`${tLower}.${col.column_name.toLowerCase()}`)
      );
      sqlTableCitations.push({
        index: citationNumber++,
        citationId: `table:${tbl.table_name}`,
        kind: "table",
        table_name: tbl.table_name,
        description: tbl.description || "",
        primary_keys: tbl.primary_keys || [],
        score: tbl.score ?? 0,
        is_seed: Boolean(tbl.is_seed),
        is_join_bridge: Boolean(tbl.is_join_bridge),
        selection_reason: tbl.selection_reason || "",
        columns: referencedCols,
        all_columns_count: (tbl.columns || []).length,
      });
    } else {
      const notableCols = (tbl.columns || []).filter(
        (col) => (col.similarity_score || 0) > 0 || col.is_primary_key || col.is_foreign_key
      );
      contextTables.push({
        table_name: tbl.table_name,
        description: tbl.description || "",
        primary_keys: tbl.primary_keys || [],
        score: tbl.score ?? 0,
        is_seed: Boolean(tbl.is_seed),
        is_join_bridge: Boolean(tbl.is_join_bridge),
        selection_reason: tbl.selection_reason || "",
        columns: notableCols,
      });
    }
  }

  const sqlRelationshipCitations = [];
  const contextRelationships = [];

  for (const rel of relevantRelationships) {
    const usedInJoin =
      hasVerifiedSources &&
      isRelationshipUsedInSql(rel, sqlTables, sqlColumns, sqlJoinPairs);

    if (usedInJoin) {
      sqlRelationshipCitations.push({
        index: citationNumber++,
        citationId: `rel:${rel.id}`,
        kind: "relationship",
        id: rel.id,
        source_table: rel.source_table,
        source_column: rel.source_column,
        referenced_table: rel.referenced_table,
        referenced_column: rel.referenced_column,
        on_update: rel.on_update || "NO ACTION",
        on_delete: rel.on_delete || "NO ACTION",
        description: rel.description || "",
        selection_reason: rel.selection_reason || "",
      });
    } else {
      contextRelationships.push(rel);
    }
  }

  const inlineCitations = [...sqlTableCitations, ...sqlRelationshipCitations];
  const totalSqlColumnsCount = sqlTableCitations.reduce(
    (sum, item) => sum + item.columns.length,
    0
  );

  return {
    hasVerifiedSources,
    answerable: chatData.answerable !== false,
    sqlTableCitations,
    sqlRelationshipCitations,
    inlineCitations,
    contextTables,
    contextRelationships,
    totalSqlColumnsCount,
  };
}

