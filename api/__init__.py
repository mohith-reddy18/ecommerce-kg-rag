"""FastAPI backend package for E-commerce Hybrid Knowledge Graph RAG (Part 9)."""

from api.app import app, create_app
from api.config import AppSettings, load_settings
from api.service import EcommerceRAGService

__all__ = [
    "AppSettings",
    "EcommerceRAGService",
    "app",
    "create_app",
    "load_settings",
]

