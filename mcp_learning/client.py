"""Minimal standalone MCP client learning example (Streamable HTTP transport).

Built with the official Model Context Protocol Python SDK (mcp==2.4.1).
Connects to a running server.py over Streamable HTTP, discovers tools via
tools/list, executes both tools via tools/call, and prints the results.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Any
from urllib.parse import urlparse

from mcp import Client

DEFAULT_SERVER_URL = "http://127.0.0.1:8001/mcp"
READ_TIMEOUT_SECONDS = 10.0


def _resolve_server_url() -> str:
    url = os.environ.get("MCP_LEARNING_URL", DEFAULT_SERVER_URL).strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid MCP_LEARNING_URL '{url}': must be an http:// or https:// URL.")
    return url


def _format_tool_result(result: Any) -> str:
    """Extract readable text or structured content from a CallToolResult."""
    parts: list[str] = []
    for item in getattr(result, "content", None) or []:
        text = getattr(item, "text", None)
        if text is not None:
            parts.append(str(text))
        else:
            parts.append(str(item))
    if parts:
        return " | ".join(parts)
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        return json.dumps(structured, ensure_ascii=False)
    return str(result)


def _flatten_error(exc: BaseException) -> str:
    """Extract a concise error message even when wrapped in an ExceptionGroup."""
    if isinstance(exc, BaseExceptionGroup):
        messages: list[str] = []
        for sub in exc.exceptions:
            msg = _flatten_error(sub)
            if msg and msg not in messages:
                messages.append(msg)
        return "; ".join(messages) or type(exc).__name__
    detail = str(exc).strip()
    return f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__


async def run_demo(server_url: str) -> int:
    """Connect over Streamable HTTP, discover tools, and invoke both tools."""
    print(f"Connecting to MCP server at {server_url} (Streamable HTTP)...")
    try:
        async with Client(server_url, read_timeout_seconds=READ_TIMEOUT_SECONDS) as client:
            # 1. Discover available tools (MCP tools/list)
            tools_response = await client.list_tools()
            tools = list(getattr(tools_response, "tools", None) or [])
            print("\n=== Discovered Tools (tools/list) ===")
            for tool in tools:
                schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None)
                print(f"- {tool.name}: {tool.description}")
                if schema is not None:
                    print(f"  inputSchema: {json.dumps(schema)}")

            tool_names = {tool.name for tool in tools}
            expected = {"add_numbers", "get_greeting"}
            missing = expected - tool_names
            if missing:
                print(f"ERROR: Missing expected tools: {sorted(missing)}", file=sys.stderr)
                return 1

            # 2. Execute both tools (MCP tools/call)
            print("\n=== Tool Execution Results (tools/call) ===")

            add_args = {"a": 12.5, "b": 7.5}
            add_result = await client.call_tool("add_numbers", add_args)
            print(f"add_numbers({add_args}) -> {_format_tool_result(add_result)}")
            if getattr(add_result, "is_error", False):
                print("ERROR: add_numbers returned an error.", file=sys.stderr)
                return 1

            greeting_args = {"name": "Mohit"}
            greeting_result = await client.call_tool("get_greeting", greeting_args)
            print(f"get_greeting({greeting_args}) -> {_format_tool_result(greeting_result)}")
            if getattr(greeting_result, "is_error", False):
                print("ERROR: get_greeting returned an error.", file=sys.stderr)
                return 1

    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt):
            raise
        reason = _flatten_error(exc)
        print(
            f"ERROR: Could not complete MCP request against {server_url}.\n"
            f"Details: {reason}\n"
            "Make sure the server is running: .\\.venv\\Scripts\\python.exe mcp_learning\\server.py",
            file=sys.stderr,
        )
        return 1

    print("\nStreamable HTTP MCP demo completed successfully.")
    return 0


def main() -> int:
    try:
        server_url = _resolve_server_url()
        return asyncio.run(run_demo(server_url))
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nClient interrupted.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
