"""The plug-in interface every embedding source implements, plus the source registry.

A source turns "an area + a year at a resolution" into a stored raster on the target grid
(see store.py). Everything downstream only uses this interface, so adding a new GeoFM
(e.g. Tessera) means writing one new module in this package.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np

if TYPE_CHECKING:
    from ..areas import Area


class EmbeddingSource(ABC):
    """Base class for embedding sources. Subclasses set the class attributes and implement the methods."""

    name: ClassVar[str]                     # short id, e.g. "alphaearth"
    n_bands: ClassVar[int]                  # embedding dimensions
    band_names: ClassVar[list[str]]
    native_resolution: ClassVar[float]      # metres
    available_years: ClassVar[tuple[int, ...]]
    attribution: ClassVar[str]              # shown in notebooks and on maps
    stored_dtype: ClassVar[str]             # dtype of the stored raster, e.g. "int8"
    nodata: ClassVar[int | float]           # nodata value of the stored raster (may be NaN)

    @abstractmethod
    def decode(self, stored: np.ndarray) -> np.ndarray:
        """Convert stored values (any shape) to real-valued float32 embeddings, elementwise."""

    def valid_mask(self, stored: np.ndarray, axis: int = 0) -> np.ndarray:
        """True where every band along `axis` holds data (not nodata)."""
        stored = np.asarray(stored)
        if isinstance(self.nodata, float) and math.isnan(self.nodata):
            return ~np.isnan(stored).any(axis=axis)
        return (stored != self.nodata).all(axis=axis)

    def check_year(self, year: int) -> None:
        if year not in self.available_years:
            years = ", ".join(str(y) for y in self.available_years)
            raise ValueError(f"{self.name} has no data for {year}; available years: {years}")

    @abstractmethod
    def download(
        self, area: Area, year: int, resolution: float, *, overwrite: bool = False,
        workers: int = 8, progress: bool = True, out_path: Path | None = None,
    ) -> Path:
        """Write the stored raster for `area` on its target grid; skip if already complete."""

    @abstractmethod
    def estimate_download_bytes(self, area: Area, year: int, resolution: float) -> int:
        """Rough number of bytes `download` will fetch."""


_REGISTRY: dict[str, type[EmbeddingSource]] = {}
_INSTANCES: dict[str, EmbeddingSource] = {}


def register(cls: type[EmbeddingSource]) -> type[EmbeddingSource]:
    """Class decorator: make a source available through get_source(cls.name)."""
    _REGISTRY[cls.name] = cls
    _INSTANCES.pop(cls.name, None)
    return cls


def get_source(name: str) -> EmbeddingSource:
    """The (single, cached) instance of a registered source."""
    if name not in _REGISTRY:
        raise KeyError(f"Unknown source '{name}'. Available sources: {', '.join(available_sources())}")
    if name not in _INSTANCES:
        _INSTANCES[name] = _REGISTRY[name]()
    return _INSTANCES[name]


def available_sources() -> list[str]:
    return sorted(_REGISTRY)
