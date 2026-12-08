"""Embedding sources. Built-in sources are imported here so they register themselves."""

from .base import EmbeddingSource, available_sources, get_source, register
from . import alphaearth  # noqa: E402,F401  (registers "alphaearth")

__all__ = ["EmbeddingSource", "available_sources", "get_source", "register"]
