# External E-commerce Business Tools MCP Server (Unauthenticated, Streamable HTTP)

A separate, independently deployed Python MCP Server (`mcp==2.4.1`) exposing **exactly five** read-only e-commerce business tools over **Streamable HTTP** (`stateless_http=True`, no STDIO) **without authentication**, connected to **Claude.ai** as a Custom Connector.

- **Completely separate from the chatbot:** The existing E-commerce Hybrid Graph RAG chatbot (React/Vite + FastAPI + LangGraph + Groq) does **not** route its business-tool execution through this external MCP server.
- **Reuses existing business logic:** Calls the unmodified `personas_core.tool_registry.build_skill_business_tools(...)` implementations directly (zero duplicate SQL or business logic).
- **Same PostgreSQL database (read-only):** Uses the existing Render PostgreSQL database through `READONLY_DATABASE_URL` — no separate database required.
- **No ML/PDF/OCR dependencies:** Excludes `torch`, `sentence-transformers`, `onnxruntime`, `chromadb`, `pymupdf`, `pytesseract`, `Pillow`, and `google-genai`.

## Architecture & Request Flow

```text
Claude.ai Custom Connector ("E-commerce Business MCP", no auth)
  -> POST https://ecommerce-business-mcp.onrender.com/mcp
  -> _RequestGuardMiddleware (X-Request-Id, 256 KB streaming body cap)
  -> TransportSecuritySettings (Host / Origin DNS-rebinding check)
  -> business_mcp_server/tool_adapters.py (fixed 5-tool allowlist + input validation)
  -> personas_core.tool_registry.build_skill_business_tools(...)  [UNMODIFIED]
  -> SQLValidator (AST + 5-table ceiling + blocked columns)
  -> ReadOnlyPostgresExecutor (READONLY_DATABASE_URL, BEGIN READ ONLY, statement_timeout)
  -> Existing Render PostgreSQL -> Sanitized JSON response -> Claude.ai
```

## Exact Five Exposed Tools & Verified Schemas

| Tool | Responsibility | Tables Accessed | Parameters (Type, Default, Constraints) |
|---|---|---|---|
| `browse_active_catalog` | Browse active public catalog products, categories, unit prices, and descriptions. | `products`, `categories` | `category_name` (`str`, default `""`, max length `80`); `max_price` (`float \| None`, default `None`, `>= 0`); `active_only` (`bool`, default `True`); `limit` (`int`, default `25`, `1–50`) |
| `analyze_product_performance` | Rank products by units sold, revenue, review count, and average rating. | `products`, `categories`, `order_items`, `reviews` | `sort_by` (`Literal["revenue", "units_sold", "avg_rating"]`, default `"revenue"`); `limit` (`int`, default `20`, `1–50`) |
| `rollup_category_hierarchy` | Roll up subcategories into top-level parent categories with units sold and total revenue. | `categories`, `products`, `order_items` | `include_empty` (`bool`, default `True`) |
| `summarize_product_reviews` | Summarize public product ratings, review counts, and feedback highlights without customer PII. | `products`, `reviews` | `product_name` (`str`, default `""`, max length `120`); `limit` (`int`, default `20`, `1–50`) |
| `list_active_offers` | List active public coupon codes, discount terms, minimum order amounts, and validity dates. | `coupons` | `active_only` (`bool`, default `True`) |

No PII tables (`customers`, `addresses`, `orders`, `payments`, `suppliers`, `shipments`, `carts`) and no unrestricted SQL execution tools are exposed.

## Security Notice (Public Unauthenticated Endpoint)

Authentication (OAuth, JWT, login flows) was **intentionally removed** as decided for this project. Because the endpoint is public and unauthenticated, **anyone who knows or discovers `https://ecommerce-business-mcp.onrender.com/mcp` can call all five read-only tools**, including aggregated product and category sales/revenue totals derived from `order_items`.

Retained safeguards:
- Dedicated least-privilege `READONLY_DATABASE_URL` (`BEGIN READ ONLY`, `SET LOCAL statement_timeout`, `pool_min_size=0`, `pool_max_size=2`).
- `SQLValidator` AST checks and hard five-table ceiling (`categories`, `products`, `reviews`, `coupons`, `order_items`). Operator `BUSINESS_MCP_ALLOWED_TABLES` can only narrow, never widen.
- Zero PII tables/columns exposed; zero unrestricted SQL execution.
- `TransportSecuritySettings` DNS-rebinding `Host`/`Origin` validation (`421` on mismatch).
- Streaming `256 KB` request body limit (`413` on oversized requests) and sanitized error responses (no credentials, DSNs, raw SQL, or stack traces).
- Secret- and SQL-redacting JSON logs in `business_mcp_server/logging_utils.py`.

## Dependency & Runtime Notes

- `requirements-business-mcp.txt` installs `mcp==2.4.1`, database/SQL packages (`psycopg[binary]`, `psycopg_pool`, `sqlglot`, `sqlparse`, `PyYAML`, `python-dotenv`, `starlette`, `uvicorn`, `pydantic`, `langchain-core`), plus the pure-Python packages pulled in transitively by importing the unmodified `personas_core/tool_registry.py` (`neo4j`, `groq`, `langchain-groq`, `langgraph`, `langgraph-checkpoint-postgres`, `numpy`, `networkx`, and currently listed `fastapi`/`python-multipart`).
- `api/__init__.py` uses lazy `__getattr__` exports so importing `api.events` inside `personas_core/tool_registry.py` does **not** initialize `api.app`, FastAPI, or `COOKIE_SECRET` at runtime.
- Verified with `APP_ENV=production` and no `COOKIE_SECRET`, `GROQ_API_KEY`, `NEO4J_URI`, or `DATABASE_URL` set.

## Render Deployment Configuration

Blueprint file: [`../render-business-mcp.yaml`](../render-business-mcp.yaml) (separate from `render.yaml` and Vercel).

- **Render Service:** `ecommerce-business-mcp`
- **Runtime:** Python (`PYTHON_VERSION=3.14.3`)
- **Build Command:** `pip install -r requirements-business-mcp.txt`
- **Start Command:** `uvicorn business_mcp_server.server:app --host 0.0.0.0 --port $PORT`
- **Health Check Path:** `/healthz`
- **MCP Endpoint:** `https://ecommerce-business-mcp.onrender.com/mcp`
- **Health Endpoint:** `https://ecommerce-business-mcp.onrender.com/healthz`

### Environment Variables

| Variable | Default / Configured | Purpose |
|---|---|---|
| `PYTHON_VERSION` | `3.14.3` | Fully qualified Python version on Render |
| `APP_ENV` | `production` | Runtime environment |
| `READONLY_DATABASE_URL` | *(required secret, set in Render)* | Least-privilege read-only PostgreSQL DSN (never admin `DATABASE_URL`) |
| `POSTGRES_SCHEMA` | `public` | PostgreSQL schema name |
| `POSTGRES_SSLMODE` | `require` | TLS mode for PostgreSQL |
| `BUSINESS_MCP_HOST` | `127.0.0.1` | Bind host (`0.0.0.0` on Render) |
| `BUSINESS_MCP_PORT` | `8003` | Bind port (falls back to `$PORT` on Render) |
| `BUSINESS_MCP_PATH` | `/mcp` | Streamable HTTP endpoint path |
| `BUSINESS_MCP_ALLOWED_HOSTS` | `127.0.0.1:*,localhost:*,[::1]:*` | Allowed `Host` headers (`<service>.onrender.com,<service>.onrender.com:*` on Render) |
| `BUSINESS_MCP_ALLOWED_ORIGINS` | `https://claude.ai,http://127.0.0.1:*,http://localhost:*` | Allowed `Origin` headers (`https://claude.ai` on Render) |
| `BUSINESS_MCP_POOL_MIN_SIZE` / `MAX_SIZE` | `0` / `2` | Read-only connection pool limits |
| `BUSINESS_MCP_ALLOWED_TABLES` | 5 required tables | Optional narrower subset (intersected with the 5-table ceiling) |
| `BUSINESS_MCP_BLOCKED_COLUMNS` | PII columns | Additional blocked columns (unioned onto defaults) |
| `SQL_MAX_ROWS` | `100` | Maximum returned rows |
| `SQL_TIMEOUT_SECONDS` | `5.0` | Per-query timeout in seconds |

Never commit credentials, connection strings, tokens, or secret values.

## Deployment & Verification Record

- **Render service:** `ecommerce-business-mcp`
- **MCP endpoint:** `https://ecommerce-business-mcp.onrender.com/mcp`
- **Health endpoint:** `https://ecommerce-business-mcp.onrender.com/healthz`
- **Transport:** Streamable HTTP (`stateless_http=True`, unauthenticated)
- **Claude.ai Custom Connector:** `E-commerce Business MCP` — **Connected**

### Direct Remote SDK Verification (`mcp==2.4.1`, unauthenticated Streamable HTTP)
- `GET /healthz` returned HTTP `200` (`status: "healthy"`, `authentication: "none"`, `postgresql.status: "ok"`).
- MCP initialization succeeded and `tools/list` returned **exact 5 approved tools**.
- All five tools executed against the deployed PostgreSQL database with `STATUS: ok`, `MCP_IS_ERROR: False`, and `TRUNCATED: False`:
  - `browse_active_catalog` (`limit=5, active_only=True`) — `5` rows (`439.22 ms`)
  - `analyze_product_performance` (`sort_by="revenue", limit=5`) — `5` rows (`94.93 ms`)
  - `rollup_category_hierarchy` (`include_empty=True`) — `3` rows (`156.44 ms`)
  - `summarize_product_reviews` (`limit=5`) — `5` rows (`24.87 ms`)
  - `list_active_offers` (`active_only=True`) — `4` rows (`21.37 ms`)

### Manual Claude.ai Verification
- Claude.ai connected successfully to the custom connector **E-commerce Business MCP**.
- Verified manually through Claude.ai:
  1. Active product catalog retrieval (`browse_active_catalog`).
  2. Product performance analysis with sales and revenue information (`analyze_product_performance`).
- The other three tools (`rollup_category_hierarchy`, `summarize_product_reviews`, `list_active_offers`) were verified directly via the remote Python MCP SDK (`mcp==2.4.1`) above, not individually re-tested inside Claude.ai.

## Local Startup & Testing

```powershell
# Start standalone (no auth env vars required)
.\.venv\Scripts\uvicorn.exe business_mcp_server.server:app --host 127.0.0.1 --port 8003

# Health check
curl http://127.0.0.1:8003/healthz

# Automated tests
.\.venv\Scripts\python.exe -m pytest tests/test_business_mcp_server.py -v
```

*(Note: On Render's free tier, services spin down after 15 minutes of inactivity; the first request after idle may take ~30–60 seconds.)*
