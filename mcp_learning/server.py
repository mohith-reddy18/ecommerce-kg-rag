"""Minimal standalone MCP server learning example (Streamable HTTP transport).

Built with the official Model Context Protocol Python SDK (mcp==2.4.1).
Completely independent of the main E-commerce Hybrid Graph RAG application.

Uses port 8001 by default so it does not conflict with the FastAPI backend (8000).
"""

from __future__ import annotations

import asyncio
import os

from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8001
MCP_PATH = "/mcp"

HOST = os.environ.get("MCP_LEARNING_HOST", DEFAULT_HOST).strip() or DEFAULT_HOST
PORT = int(os.environ.get("MCP_LEARNING_PORT", str(DEFAULT_PORT)))

mcp = MCPServer(
    name="mcp-learning-server",
    description="Standalone learning MCP server exposing add_numbers and get_greeting over Streamable HTTP.",
)


@mcp.tool()
def add_numbers(a: float, b: float) -> float:
    """Add two numbers together and return their sum."""
    return a + b


@mcp.tool()
def get_greeting(name: str) -> str:
    """Return a friendly greeting for the provided name."""
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("name must not be empty.")
    return f"Hello, {cleaned}! Welcome to MCP over Streamable HTTP."


def _build_transport_security() -> TransportSecuritySettings:
    """Allow local loopback hosts/origins with DNS-rebinding protection enabled."""
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=["127.0.0.1:*", "localhost:*", "[::1]:*"],
        allowed_origins=["http://127.0.0.1:*", "http://localhost:*"],
        validate_host=True,
        validate_origin=True,
    )


async def main() -> None:
    print(f"Starting MCP learning server on http://{HOST}:{PORT}{MCP_PATH} (Streamable HTTP, stateless)")
    print("Press Ctrl+C to stop.")
    await mcp.run_streamable_http_async(
        host=HOST,
        port=PORT,
        streamable_http_path=MCP_PATH,
        stateless_http=True,
        transport_security=_build_transport_security(),
    )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nMCP learning server stopped.")
