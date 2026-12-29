# MCP Learning Example (Phase 1 — Streamable HTTP)

A small, standalone **Model Context Protocol (MCP)** example using the official Python MCP SDK (`mcp==2.4.1`) over **Streamable HTTP** transport.

**Streamable HTTP** is the finalized transport for every MCP implementation in this project (local learning, PostgreSQL MCP, and the custom Render MCP server).

This folder is completely independent of the main E-commerce Hybrid Graph RAG application (no imports from `api/`, `db/`, `orchestration/`, `personas_core/`, or `pdf_rag/`, and no database/API credentials required).

## Files

- **`server.py`** — Defines an `MCPServer` named `mcp-learning-server` and serves it over **Streamable HTTP** (`mcp.run_streamable_http_async(...)`, `stateless_http=True`) at `http://127.0.0.1:8001/mcp` (port `8001` avoids conflicting with the FastAPI backend on port `8000`).
  - Exposes two tools via `@mcp.tool()`:
    - `add_numbers(a: float, b: float) -> float`: returns `a + b`.
    - `get_greeting(name: str) -> str`: validates that `name` is non-empty and returns a greeting string.
  - Configures `TransportSecuritySettings` with DNS-rebinding protection enabled for local loopback hosts/origins.
- **`client.py`** — Connects to `http://127.0.0.1:8001/mcp` using `mcp.Client(..., read_timeout_seconds=10.0)` over Streamable HTTP:
  1. Sends `tools/list` (`await client.list_tools()`) and prints tool names, descriptions, and JSON `inputSchema`s.
  2. Sends `tools/call` (`await client.call_tool(...)`) for both `add_numbers` and `get_greeting` and prints results.
  3. Handles connection errors, timeouts, task-group exceptions, and interrupts cleanly.

## Prerequisites

Python 3.11+ with `mcp==2.4.1` installed in `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pip show mcp
```

*(Note: `requirements.txt` and existing deployment configurations remain untouched.)*

## Communication Flow (Streamable HTTP)

1. `server.py` starts a local HTTP server listening on `http://127.0.0.1:8001/mcp` in stateless Streamable HTTP mode.
2. `client.py` opens an `async with Client("http://127.0.0.1:8001/mcp")` session, sending MCP JSON-RPC requests as HTTP `POST` requests to `/mcp` (with optional streaming responses).
3. Client initializes the session, calls `tools/list` to dynamically discover tool metadata and schemas, then calls `tools/call` for each tool.
4. Exiting the `async with` block closes the HTTP client cleanly; stopping `server.py` with `Ctrl+C` shuts down the ASGI server.

## How to Run

Open **two terminals** at `C:\college\projects\ecommerce-rag`:

### Terminal 1 — Start the MCP server

```powershell
.\.venv\Scripts\python.exe mcp_learning\server.py
```

Expected startup message:

```text
Starting MCP learning server on http://127.0.0.1:8001/mcp (Streamable HTTP, stateless)
Press Ctrl+C to stop.
```

### Terminal 2 — Run the MCP client

```powershell
.\.venv\Scripts\python.exe mcp_learning\client.py
```

Stop the server in Terminal 1 with `Ctrl+C` when finished.

## Optional Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `MCP_LEARNING_HOST` | `127.0.0.1` | Server bind host |
| `MCP_LEARNING_PORT` | `8001` | Server bind port |
| `MCP_LEARNING_URL` | `http://127.0.0.1:8001/mcp` | Target URL used by `client.py` |
