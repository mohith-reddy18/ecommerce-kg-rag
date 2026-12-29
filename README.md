# E-commerce Hybrid Graph RAG Chatbot

An AI-powered conversational system that allows users to interact with e-commerce business data using natural language. It combines **Retrieval-Augmented Generation (RAG), Graph-based retrieval, Hybrid Search, and Natural Language to SQL (NL2SQL)** to generate context-aware and data-grounded responses.

The application uses LangChain for LLM integration, LangGraph for stateful workflow orchestration, Groq for language model inference, Neo4j AuraDB for graph-based knowledge representation, and PostgreSQL for business data and persistent application storage.

## Key Features

### 1. Hybrid Graph RAG
- Combines semantic/vector retrieval and graph-based retrieval.
- Uses Neo4j AuraDB to represent business entities and their relationships.
- Retrieves relevant contextual information to improve response accuracy.
- Combines structured business data with graph relationships.

### 2. Natural Language to SQL (NL2SQL)
- Converts natural-language questions into PostgreSQL queries.
- Allows users to ask questions about customers, products, orders, payments, inventory, and other e-commerce entities.
- Validates generated SQL before execution.
- Uses a dedicated read-only PostgreSQL role for query execution.
- Supports joins and relationship-aware queries.
- Prevents unauthorized database modifications and unsafe SQL operations.

### 3. LangChain Integration
- Uses reusable prompt templates.
- Integrates Groq through ChatGroq.
- Supports structured LLM outputs using Pydantic schemas.
- Organizes prompt construction and model interaction.

### 4. LangGraph Workflow Orchestration
- Implements a stateful RAG workflow using LangGraph.
- Organizes retrieval, SQL generation, query validation, execution, and answer generation into separate workflow nodes.
- Supports conditional routing and bounded retries.
- Uses PostgreSQL checkpointing to persist workflow state across application restarts.

### 5. Persistent Conversational Memory
- Maintains multiple independent conversations.
- Stores conversation history and assistant response metadata in PostgreSQL.
- Restores previous conversations after browser refresh.
- Supports creating, switching, and deleting conversations.
- Preserves conversation context across follow-up questions.
- Uses request identifiers for duplicate-request protection.

### 6. Session Management and Security
- Uses signed HttpOnly browser session cookies.
- Enforces server-side conversation ownership.
- Prevents cross-session access to conversations.
- Implements CSRF origin validation.
- Uses credentialed frontend API requests.
- Keeps database credentials and API secrets outside frontend code.

## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React, Vite, JavaScript, CSS |
| Backend | Python, FastAPI |
| LLM Provider | Groq |
| LLM Integration | LangChain, ChatGroq |
| Workflow Orchestration | LangGraph |
| Structured Outputs | Pydantic |
| Graph Database | Neo4j AuraDB |
| Business Database | PostgreSQL |
| Vector Retrieval | Neo4j vector retrieval and existing embedding infrastructure |
| SQL Generation | NL2SQL |
| Deployment Preparation | Vercel, Render |

## System Architecture

```text
                  USER
                   |
                   v
           React + Vite Frontend
                   |
             HTTP API Requests
          (Credentialed Cookies)
                   |
                   v
             FastAPI Backend
                   |
                   v
          LangGraph RAG Workflow
                   |
       +-----------+------------+
       |           |            |
       v           v            v
  Hybrid RAG    NL2SQL       Conversation
  Retrieval     Generation   Management
       |           |            |
       v           v            v
    Neo4j       SQL Guard    PostgreSQL
  AuraDB           |        Application
       |           v         Persistence
       |       PostgreSQL
       |       Read-only DB
       |           |
       +-----------+
             |
             v
      Context Assembly
             |
             v
       Groq LLM via
         LangChain
             |
             v
      Grounded Response
             |
             v
       React Frontend
```

## Database Design

### PostgreSQL

PostgreSQL stores the e-commerce business data and application persistence.

The business database contains 15 tables:

- Customers
- Addresses
- Categories
- Suppliers
- Products
- Inventory
- Orders
- Order Items
- Payments
- Shipments
- Reviews
- Carts
- Cart Items
- Coupons
- Order Coupons

Additional application storage uses a separate `app` schema for sessions, conversation threads, and chat messages. LangGraph checkpoint storage is maintained separately.

### Neo4j AuraDB

Neo4j is used for graph-based knowledge representation and retrieval.

It stores business entities and their relationships, supporting relationship-aware context retrieval and graph-based question answering.

## Application Workflow

1. The user submits a natural-language question through the React frontend.
2. FastAPI receives the request and validates the session and conversation ownership.
3. LangGraph starts or resumes the corresponding conversation workflow.
4. The retrieval stage gathers relevant context from the existing graph and hybrid retrieval infrastructure.
5. The NL2SQL stage generates a PostgreSQL query when structured business data is required.
6. The SQL guard validates the query before read-only execution.
7. Retrieved graph context and database results are passed to the answer-generation stage.
8. Groq generates a context-aware response using LangChain.
9. The response, conversation history, and relevant metadata are persisted in PostgreSQL.
10. The frontend displays the answer and preserves the conversation for future interactions.

## Project Structure

```text
ecommerce-rag/
│
├── api/                    # FastAPI application, auth, SSE events, and services
├── business_mcp_server/    # Standalone external Business Tools MCP Server (Render)
├── db/                     # PostgreSQL connections and schema handling
├── embeddings/             # Embedding generation and Neo4j vector store
├── knowledge_graph/        # Knowledge graph construction and validation
├── mcp_client/             # Phase 2 Streamable HTTP PostgreSQL MCP Client (feature-flagged)
├── mcp_learning/           # Standalone Phase 1 MCP learning example (Streamable HTTP)
├── migrations/             # SQL migrations (session lifecycle, read-only timeout)
├── nl2sql/                 # Natural-language SQL generation and answer synthesis
├── orchestration/          # Stateful LangGraph workflow and checkpointer
├── pdf_rag/                # PDF ingestion, OCR, ChromaDB, and hybrid retrieval
├── persistence/            # Conversation, session, and cookie persistence
├── personas/               # Domain-based persona YAML definitions
├── personas_core/          # Persona/skill registry, skill selector, internal tool registry
├── pg_mcp_server/          # Phase 2 standalone PostgreSQL MCP Server (Streamable HTTP)
├── retrieval/              # Hybrid vector and graph retrieval
├── semantic/               # Semantic schema definitions
├── semantic_gen/           # Semantic YAML generation and validation
├── skills/                 # Reusable YAML skills mapped to tools
├── sql_guard/              # SQLGlot AST validation and safe read-only execution
├── tests/                  # Unit and integration tests
├── data/                   # Local schema and source data
├── frontend/               # React + Vite application
├── migrate_sqlite_to_postgres.py
├── extract_schema.py
├── render.yaml             # Existing FastAPI backend Blueprint
├── render-business-mcp.yaml # Separate Business Tools MCP Server Blueprint
├── requirements.txt
├── requirements-business-mcp.txt
├── requirements-mcp.txt
└── README.md
```

*Directory names above reflect the current repository structure.*

## Running Locally

### Prerequisites

- Python
- Node.js and npm
- PostgreSQL
- Neo4j AuraDB account or configured Neo4j instance
- Groq API key

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd ecommerce-rag
```

### 2. Configure backend environment

Create your local `.env` using the provided `.env.example`.

Configure the required PostgreSQL, Neo4j, Groq, session, and application settings.

Never commit actual credentials or API keys.

### 3. Install backend dependencies

```bash
python -m venv .venv
```

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

### 4. Start the backend

```bash
python run_backend.py
```

The API documentation is available through FastAPI Swagger UI at:

```text
http://127.0.0.1:8000/docs
```

Use the configured backend port if it differs from the development default.

### 5. Configure and start frontend

```bash
cd frontend
npm install
```

Create the frontend environment file using `frontend/.env.example` and configure the backend API URL.

Start the development server:

```bash
npm run dev
```

## Testing

Run backend tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Build the frontend:

```bash
cd frontend
npm run build
```

Integration tests may require configured PostgreSQL, Neo4j, and Groq credentials.

## Deployment

The project includes deployment configuration for:

- **Frontend:** Vercel (`frontend/vercel.json`)
- **Existing Chatbot Backend:** Render (`render.yaml` — `ecommerce-rag-api`)
- **External Business Tools MCP Server:** Render (`render-business-mcp.yaml` — `ecommerce-business-mcp`, separate service)
- **Graph Database:** Neo4j AuraDB
- **Business and Application Database:** PostgreSQL (shared read-only role for the external MCP server; no separate database required)

Production deployment requires configuring environment variables, database connections, allowed CORS origins, and secure cookie settings.

## External Business Tools MCP Server (Separate Integration)

This repository also contains a **separate, independently deployed** Python MCP Server (`business_mcp_server/`) built with the official Python MCP SDK (`mcp==2.4.1`) over **Streamable HTTP**.

> **Important separation:** The existing E-commerce Hybrid Graph RAG chatbot (React/Vite + FastAPI + LangGraph + Groq + internal `personas_core/tool_registry.py`) does **not** route its business-tool execution through this external MCP server. Existing personas, RBAC, SQL validation, Neo4j retrieval, PDF RAG, and RAG workflows remain separate and unchanged.

### Five Exposed Read-Only Tools

The server reuses the unmodified `personas_core.tool_registry.build_skill_business_tools(...)` functions and exposes exactly five tools:

| Tool | Responsibility |
|---|---|
| `browse_active_catalog` | Browse active public catalog products, categories, unit prices, and descriptions. |
| `analyze_product_performance` | Analyze product sales velocity, revenue, review count, and average rating. |
| `rollup_category_hierarchy` | Aggregate units sold and revenue across parent-child category hierarchies. |
| `summarize_product_reviews` | Retrieve product review counts, average ratings, and feedback highlights (no customer PII). |
| `list_active_offers` | Retrieve active public coupon codes, discount terms, and validity dates. |

See [`business_mcp_server/README.md`](business_mcp_server/README.md) for exact parameter schemas, constraints, environment variable names, and local run/test commands.

### Security & Deployment Summary

- **Unauthenticated by design:** As explicitly decided, the external Business MCP server has no authentication, OAuth, or JWT. **Anyone who knows its public URL can call these five read-only tools**, including aggregated product/category sales and revenue totals derived from `order_items`.
- **Retained safeguards:** Reuses the existing least-privilege `READONLY_DATABASE_URL` (no separate database), `SQLValidator` AST checks, fixed five-table allowlist (`categories`, `products`, `reviews`, `coupons`, `order_items`), zero PII tables, row limits (`SQL_MAX_ROWS=100`), statement timeouts (`SQL_TIMEOUT_SECONDS=5.0`), `Host`/`Origin` DNS-rebinding protection, `256 KB` body cap, and sanitized error responses.
- **Render service:** `ecommerce-business-mcp` (`render-business-mcp.yaml`)
  - Build: `pip install -r requirements-business-mcp.txt`
  - Start: `uvicorn business_mcp_server.server:app --host 0.0.0.0 --port $PORT`
  - Health endpoint: `https://ecommerce-business-mcp.onrender.com/healthz`
  - MCP endpoint: `https://ecommerce-business-mcp.onrender.com/mcp`
  - Transport: Streamable HTTP (`stateless_http=True`)
  - Claude.ai Custom Connector: **`E-commerce Business MCP`** (**Connected**)

### Verification Summary

- **Direct remote Python MCP SDK (`mcp==2.4.1`, unauthenticated Streamable HTTP):**
  - `GET /healthz` returned HTTP `200` (`healthy`, `postgresql.status: "ok"`).
  - MCP initialization succeeded and `tools/list` returned **exact 5 approved tools**.
  - All five tools (`browse_active_catalog`, `analyze_product_performance`, `rollup_category_hierarchy`, `summarize_product_reviews`, `list_active_offers`) executed against the deployed PostgreSQL database with `STATUS: ok`, `MCP_IS_ERROR: False`, and `TRUNCATED: False`.
- **Manual Claude.ai verification:**
  - Claude.ai connected successfully to **E-commerce Business MCP**.
  - Manually confirmed through Claude.ai: active product catalog retrieval (`browse_active_catalog`) and product performance sales/revenue analysis (`analyze_product_performance`).
  - The remaining three tools were verified via the remote Python MCP SDK above rather than individually re-tested inside Claude.ai.

## Security Considerations

- Read-only database permissions for NL2SQL execution.
- SQL validation before query execution.
- Signed HttpOnly session cookies.
- Server-side conversation ownership validation.
- CSRF origin checks.
- Environment-based secret management.
- Persistent conversation isolation.

## Project Goal

The goal of this project is to build an intelligent e-commerce assistant that understands natural-language questions, retrieves relevant business knowledge, reasons over graph relationships, queries structured databases safely, and maintains persistent conversational context.

It demonstrates the integration of modern LLM applications, Graph RAG, hybrid retrieval, database querying, workflow orchestration, and secure full-stack development.


