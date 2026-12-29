# Phase 2: PostgreSQL MCP Server & FastAPI MCP Client (Streamable HTTP)

This package provides an independently runnable, hardened **PostgreSQL MCP Server** (`pg_mcp_server/`) built with the official Python MCP SDK (`mcp==2.4.1`) over **Streamable HTTP**. It is paired with the FastAPI MCP Client in `mcp_client/`.

**Transport:** Streamable HTTP only (`stateless_http=True`). STDIO is never used.

## Architecture

```text
User Question
  -> Existing Groq / LangGraph Agent (persona + skill selection)
  -> ToolExecutionContext -> SQLValidator (local pre-check)
  -> MCPBackedSQLExecutor (mcp_client/pg_mcp_client.py)
  -> Streamable HTTP POST /mcp (Bearer token + HMAC-signed RBAC context + X-Request-Id)
  -> pg_mcp_server/server.py (independent service)
  -> SQLValidator (authoritative server-side AST + RBAC ceiling intersection)
  -> ReadOnlyPostgresExecutor (BEGIN READ ONLY + statement_timeout + READONLY_DATABASE_URL)
  -> Existing Render PostgreSQL Database
  -> Results returned via MCP -> Existing citations & Groq answer generation
```

### Exposed MCP Tools (`tools/list`)
- `execute_validated_select(sql, parameters=None, explanation="")` — AST-validated, read-only, table/column RBAC-enforced, row-capped, timeout-bounded `SELECT` execution. Never exposes unrestricted SQL or write operations.
- `describe_authorized_tables()` — Lists only tables and columns permitted for the caller's verified RBAC context (excludes private app/checkpoint tables and blocked columns).
- `pg_health_check()` — Lightweight read-only `SELECT 1` connectivity check.

### Security Controls
- **Fail-closed Bearer auth:** `/mcp` returns `503` if `PG_MCP_SERVICE_TOKEN` is missing/placeholder, and `401` on invalid/missing `Authorization: Bearer <token>` (constant-time `hmac.compare_digest`).
- **Signed RBAC envelope:** `X-MCP-Auth-Context` is signed with a domain-separated HMAC-SHA256 key derived from `PG_MCP_SERVICE_TOKEN` (60s TTL). Server **always intersects** signed bounds with its own hard ceiling (`PG_MCP_CEILING_TABLES` / `PG_MCP_CEILING_BLOCKED_COLUMNS`); callers cannot widen privileges or spoof persona claims.
- **No client-supplied RBAC tool args:** Tool schemas do not accept `persona`, `allowed_tables`, or `blocked_columns`.
- **Transport security:** `TransportSecuritySettings` validates `Host` and `Origin` headers (DNS-rebinding protection) and middleware enforces a streaming body-size cap (`256 KB` default).
- **Least-privilege DB:** Uses `READONLY_DATABASE_URL` exclusively, with `pool_min_size=0`, `pool_max_size=2` (safe for Render's 50-connection free/entry cap alongside the main API).
- **Controlled fallback:** `MCPBackedSQLExecutor` falls back to direct `ReadOnlyPostgresExecutor` **only** on transport/auth/timeout unavailability when `PG_MCP_FALLBACK_DIRECT=true`. Validation, RBAC, and SQL execution errors returned by the MCP server never trigger duplicate execution.
- **Secret-redacting logs:** Self-contained `pg_mcp_server/logging_utils.py` avoids importing `api/` (zero FastAPI/ML/Groq/Neo4j imports).

## Environment Variables

Configure via `.env` (never commit real secrets):

| Variable | Side | Default | Purpose |
|---|---|---|---|
| `READONLY_DATABASE_URL` | Server | *(required)* | Least-privilege PostgreSQL read-only DSN (`ecommerce_readonly`) |
| `POSTGRES_SCHEMA` | Server | `public` | Target PostgreSQL schema |
| `PG_MCP_SERVICE_TOKEN` | Both | *(required)* | Shared random secret (min 16 chars) for Bearer + HMAC context signing |
| `PG_MCP_HOST` | Server | `127.0.0.1` | Bind host (`0.0.0.0` on Render) |
| `PG_MCP_PORT` | Server | `8002` | Bind port (Render injects `$PORT`) |
| `PG_MCP_PATH` | Server | `/mcp` | Streamable HTTP endpoint path |
| `PG_MCP_ALLOWED_HOSTS` | Server | `127.0.0.1:*,localhost:*,[::1]:*` | Allowed Host headers (`<service>.onrender.com,<service>.onrender.com:*` on Render) |
| `PG_MCP_ALLOWED_ORIGINS` | Server | `http://127.0.0.1:*,http://localhost:*` | Allowed Origin headers |
| `PG_MCP_POOL_MIN_SIZE` / `MAX_SIZE` | Server | `0` / `2` | Read-only pool limits |
| `PG_MCP_CEILING_TABLES` | Server | `categories,products,reviews,coupons` | Hard server-side allowed table ceiling (set to the 15 business tables only for private service-to-service FastAPI access) |
| `PG_MCP_CEILING_BLOCKED_COLUMNS` | Server | PII cols | Hard server-side blocked column union |
| `PG_MCP_ENABLED` | Client (FastAPI) | `false` | Feature flag enabling MCP DB execution |
| `PG_MCP_SERVER_URL` | Client (FastAPI) | `""` | Target Streamable HTTP URL (e.g. `http://127.0.0.1:8002/mcp`) |
| `PG_MCP_TIMEOUT_SECONDS` | Client (FastAPI) | `8.0` | Client request timeout |
| `PG_MCP_FALLBACK_DIRECT` | Client (FastAPI) | `true` | Controlled fallback to `ReadOnlyPostgresExecutor` when MCP is unreachable |

## Local Startup Commands (Separate Processes)

1. **Terminal 1 — Start standalone PostgreSQL MCP Server:**
   ```powershell
   $env:PG_MCP_SERVICE_TOKEN = "<same-random-token>"
   .\.venv\Scripts\uvicorn.exe pg_mcp_server.server:app --host 127.0.0.1 --port 8002
   ```
   Health check: `http://127.0.0.1:8002/healthz`

2. **Terminal 2 — Start existing FastAPI backend pointing at MCP:**
   ```powershell
   $env:PG_MCP_ENABLED = "true"
   $env:PG_MCP_SERVER_URL = "http://127.0.0.1:8002/mcp"
   $env:PG_MCP_SERVICE_TOKEN = "<same-random-token>"
   .\.venv\Scripts\uvicorn.exe api.app:app --host 127.0.0.1 --port 8000
   ```

## Running Tests

```powershell
.\.venv\Scripts\pytest.exe tests/test_pg_mcp_integration.py -v
```

## Future Render Deployment (Do Not Deploy Yet)

- **Build command:** `pip install -r requirements-mcp.txt`
- **Start command:** `uvicorn pg_mcp_server.server:app --host 0.0.0.0 --port $PORT`
- **Health check path:** `/healthz`
- **Required env vars:** `READONLY_DATABASE_URL`, `POSTGRES_SSLMODE=require`, `PG_MCP_SERVICE_TOKEN`, `PG_MCP_ALLOWED_HOSTS=<service>.onrender.com,<service>.onrender.com:*`, `PG_MCP_CEILING_TABLES` (set explicitly to the 15 business tables only if serving the private FastAPI backend).
- **Important:** Do NOT use `DATABASE_URL` (admin role) on `pg_mcp_server`.

