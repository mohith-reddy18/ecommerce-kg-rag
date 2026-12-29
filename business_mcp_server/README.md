# Phase 3: Business Tools MCP Server for Claude.ai (Unauthenticated, Streamable HTTP)

A separate, standalone Python MCP Server (`mcp==2.4.1`) exposing **exactly five** existing e-commerce business tools over **Streamable HTTP** (`stateless_http=True`, no STDIO) **without authentication**.

- Does **not** integrate MCP into the existing Groq/LangGraph chatbot.
- Does **not** modify `personas_core/tool_registry.py`, `orchestration/`, `nl2sql/`, `api/`, or the frontend.
- Reuses the exact unmodified `personas_core.tool_registry.build_skill_business_tools(...)` implementations (zero duplicate SQL or business logic).
- Excludes all ML, embedding, PDF, and OCR libraries (`torch`, `sentence-transformers`, `onnxruntime`, `chromadb`, `pymupdf`, `pytesseract`, `google-genai`).

## Architecture & Request Flow

```text
Claude.ai Custom Connector (no auth)
  -> POST https://<service>.onrender.com/mcp
  -> _RequestGuardMiddleware (request ID, 256 KB streaming body cap)
  -> TransportSecuritySettings (Host / Origin DNS-rebinding check)
  -> business_mcp_server/tool_adapters.py (strict 5-tool allowlist + input validation)
  -> personas_core.tool_registry.build_skill_business_tools(...)  [UNMODIFIED]
  -> SQLValidator (AST + 5-table allowlist + blocked columns)
  -> ReadOnlyPostgresExecutor (READONLY_DATABASE_URL, BEGIN READ ONLY, statement_timeout)
  -> Existing Render PostgreSQL -> Sanitized JSON response -> Claude.ai
```

## Exact Five Exposed Tools

| Tool | Tables Accessed | Parameters |
|---|---|---|
| `browse_active_catalog` | `products`, `categories` | `category_name`, `max_price >= 0`, `active_only`, `limit (1-50)` |
| `analyze_product_performance` | `products`, `categories`, `order_items`, `reviews` | `sort_by ('revenue' \| 'units_sold' \| 'avg_rating')`, `limit (1-50)` |
| `rollup_category_hierarchy` | `categories`, `products`, `order_items` | `include_empty` |
| `summarize_product_reviews` | `products`, `reviews` | `product_name`, `limit (1-50)` |
| `list_active_offers` | `coupons` | `active_only` |

No PII tables (`customers`, `addresses`, `orders`, `payments`, `suppliers`, `shipments`, `carts`) and no unrestricted SQL execution tools are exposed.

## Security Notice (Unauthenticated Endpoint)

Authentication has been intentionally removed per project configuration. When deployed publicly on Render, **anyone who knows or discovers the URL can call these five read-only tools**, including aggregated product/category revenue and units-sold totals derived from `order_items`.

Retained safeguards:
- Dedicated least-privilege `READONLY_DATABASE_URL` (`ecommerce_readonly`, `BEGIN READ ONLY`, `statement_timeout = 5s`).
- `SQLValidator` AST checks and hard 5-table ceiling (`categories`, `products`, `reviews`, `coupons`, `order_items`).
- Zero PII tables/columns exposed; zero unrestricted SQL execution.
- `TransportSecuritySettings` DNS-rebinding `Host`/`Origin` checks (`421` on mismatch).
- Streaming `256 KB` request body limit (`413` on oversized requests) and sanitized error responses.

*(Transitive dependency note: reusing unmodified `personas_core/tool_registry.py` pulls in the small pure-Python packages `fastapi`, `neo4j`, `groq`, and `langgraph`. Zero ML/embedding/PDF/OCR packages are included.)*

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `READONLY_DATABASE_URL` | *(required)* | Least-privilege PostgreSQL read-only DSN (`ecommerce_readonly`) |
| `POSTGRES_SCHEMA` | `public` | PostgreSQL schema name |
| `POSTGRES_SSLMODE` | `require` (prod) | TLS mode for PostgreSQL |
| `BUSINESS_MCP_HOST` | `127.0.0.1` | Bind host (`0.0.0.0` on Render) |
| `BUSINESS_MCP_PORT` | `8003` | Bind port (falls back to `$PORT` on Render) |
| `BUSINESS_MCP_PATH` | `/mcp` | Streamable HTTP endpoint path |
| `BUSINESS_MCP_ALLOWED_HOSTS` | `127.0.0.1:*,localhost:*,[::1]:*` | Allowed Host headers (`<service>.onrender.com,<service>.onrender.com:*` on Render) |
| `BUSINESS_MCP_ALLOWED_ORIGINS` | `https://claude.ai,http://127.0.0.1:*,http://localhost:*` | Allowed Origin headers |
| `BUSINESS_MCP_POOL_MIN_SIZE` / `MAX_SIZE` | `0` / `2` | Read-only connection pool limits |
| `BUSINESS_MCP_ALLOWED_TABLES` | 5 required tables | Optional narrower subset (intersected with the 5-table ceiling) |
| `BUSINESS_MCP_BLOCKED_COLUMNS` | PII columns | Additional blocked columns (unioned onto defaults) |
| `SQL_MAX_ROWS` | `100` | Maximum returned rows |
| `SQL_TIMEOUT_SECONDS` | `5.0` | Per-query timeout in seconds |

## Local Startup & Testing

```powershell
# Start standalone (no auth env vars required)
.\.venv\Scripts\uvicorn.exe business_mcp_server.server:app --host 127.0.0.1 --port 8003

# Health check
curl http://127.0.0.1:8003/healthz

# Automated tests
.\.venv\Scripts\python.exe -m pytest tests/test_business_mcp_server.py -v
```

## Render Deployment (Prepared — Do Not Deploy Yet)

Use [render-business-mcp.yaml](file:///c:/college/projects/ecommerce-rag/render-business-mcp.yaml) (does not touch existing `render.yaml` or Vercel):
- Build command: `pip install -r requirements-business-mcp.txt`
- Start command: `uvicorn business_mcp_server.server:app --host 0.0.0.0 --port $PORT`
- Health check path: `/healthz`
- Required env vars: `READONLY_DATABASE_URL`, `POSTGRES_SSLMODE=require`, `BUSINESS_MCP_ALLOWED_HOSTS=<service>.onrender.com,<service>.onrender.com:*`

## Connecting Claude.ai (Manual Steps After Deployment)

1. In **Claude.ai** → **Connectors** → **+ Add** → **Add custom connector**.
2. Enter your deployed HTTPS URL: `https://<your-render-service>.onrender.com/mcp`.
3. Leave authentication as **None / unauthenticated** (no OAuth client or token required).
4. Verify Claude discovers **exactly** the 5 tools.
*(Note: Claude.ai Free plan allows at most 1 custom connector.)*
