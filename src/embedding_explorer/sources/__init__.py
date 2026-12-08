"""Embedding sources. Built-in sources are imported here so they register themselves."""

from .base import EmbeddingSource, available_sources, get_source, register

__all__ = ["EmbeddingSource", "available_sources", "get_source", "register"]
