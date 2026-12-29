"""FastAPI backend package for E-commerce Hybrid Knowledge Graph RAG (Part 9)."""

from __future__ import annotations

from typing import Any

__all__ = [
    "AppSettings",
    "EcommerceRAGService",
    "app",
    "create_app",
    "load_settings",
]


def __getattr__(name: str) -> Any:
    """Lazy re-exports so importing api.events or api.observability never boots api.app."""
    if name in {"app", "create_app"}:
        from api import app as app_module

        return getattr(app_module, name)
    if name in {"AppSettings", "load_settings"}:
        from api import config as config_module

        return getattr(config_module, name)
    if name == "EcommerceRAGService":
        from api import service as service_module

        return getattr(service_module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

