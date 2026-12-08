"""Stored embedding rasters: where they live, how they are written, and how they are read back.

A stored raster is a GeoTIFF on the target grid (stored values in the source's own encoding,
e.g. int8 for AlphaEarth) plus a JSON metadata file beside it. The JSON is written last, so a
raster only counts as present once both exist.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from .config import data_dir
from .grid import Grid

if TYPE_CHECKING:
    from .sources.base import EmbeddingSource


def embedding_path(source: str, year: int, area: str, resolution: float) -> Path:
    return data_dir() / "embeddings" / source / str(year) / f"{area}_{resolution:g}m.tif"


def metadata_path(tif: Path) -> Path:
    return Path(tif).with_suffix(".json")


def is_complete(tif: Path) -> bool:
    """True once both the raster and its metadata exist (metadata is written last)."""
    return Path(tif).exists() and metadata_path(tif).exists()


def downloaded_areas(source: str, year: int, areas) -> list[tuple[str, float]]:
    """The (area, resolution) pairs from `areas` whose embeddings are completely on disk, in order."""
    return [(a, r) for a, r in areas if is_complete(embedding_path(source, year, a, r))]


def _is_nan(value) -> bool:
    return isinstance(value, float) and math.isnan(value)


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


class EmbeddingWriter:
    """Context manager that writes a stored raster block by block.

    Data goes to `<name>.tif.partial`; only on a clean exit is it renamed and the metadata
    written. On any exception the partial file is deleted, so an interrupted download never
    looks complete. Blocks that are never written read back as nodata.
    """

    def __init__(self, path, grid: Grid, *, band_names, dtype, nodata, metadata: dict):
        self.path = Path(path)
        self.partial = self.path.with_name(self.path.name + ".partial")
        self.grid = grid
        self.band_names = list(band_names)
        self.dtype = dtype
        self.nodata = nodata
        self.metadata = dict(metadata)
        self.n_valid = 0
        self._ds = None

    def __enter__(self) -> EmbeddingWriter:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._cleanup()
        self._ds = rasterio.open(
            self.partial, "w", driver="GTiff",
            width=self.grid.width, height=self.grid.height, count=len(self.band_names),
            dtype=self.dtype, crs=self.grid.crs, transform=self.grid.transform, nodata=self.nodata,
            tiled=True, blockxsize=512, blockysize=512, compress="ZSTD", interleave="pixel",
            BIGTIFF="IF_SAFER", SPARSE_OK=True,
        )
        for i, band in enumerate(self.band_names, start=1):
            self._ds.set_band_description(i, band)
        return self

    def write(self, window: Window, data: np.ndarray) -> None:
        """Write `data` (bands, h, w) into `window`. Each window should be written once."""
        self._ds.write(data, window=window)
        if _is_nan(self.nodata):
            self.n_valid += int((~np.isnan(data).any(axis=0)).sum())
        else:
            self.n_valid += int((data != self.nodata).all(axis=0).sum())

    def _cleanup(self) -> None:
        for p in self.path.parent.glob(self.partial.name + "*"):
            p.unlink(missing_ok=True)

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            self._ds.close()
        finally:
            if exc_type is not None:
                self._cleanup()
        if exc_type is not None:
            return False  # re-raise
        os.replace(self.partial, self.path)
        aux = self.partial.with_name(self.partial.name + ".aux.xml")
        if aux.exists():
            os.replace(aux, self.path.with_name(self.path.name + ".aux.xml"))
        meta = dict(self.metadata)
        meta.update(
            grid=self.grid.to_dict(), band_names=self.band_names, dtype=self.dtype,
            nodata=self.nodata, n_valid=self.n_valid,
            created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        _write_json(metadata_path(self.path), meta)
        return False


@dataclass
class LoadedEmbeddings:
    """All valid pixels of a stored raster held in memory (stored dtype, row-major order)."""

    vectors: np.ndarray          # (n_valid, bands)
    valid: np.ndarray            # (h, w) bool
    grid: Grid
    source: EmbeddingSource
    _row_offsets: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        counts = self.valid.sum(axis=1, dtype=np.int64)
        self._row_offsets = np.concatenate([[0], np.cumsum(counts)])

    def decode_rows(self, start: int, stop: int) -> np.ndarray:
        return self.source.decode(self.vectors[start:stop])

    def positions(self, rows, cols) -> np.ndarray:
        """Index into `vectors` for each (row, col); -1 if outside the grid or not valid."""
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        out = np.full(rows.shape, -1, dtype=np.int64)
        h, w = self.valid.shape
        inside = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        for r in np.unique(rows[inside]):
            sel = np.flatnonzero(inside & (rows == r))
            row_valid = self.valid[r]
            cums = np.cumsum(row_valid)
            c = cols[sel]
            ok = row_valid[c]
            out[sel[ok]] = self._row_offsets[r] + cums[c[ok]] - 1
        return out


class EmbeddingRaster:
    """A complete stored raster plus its metadata."""

    DECIMATE_STRIP_ROWS = 256  # rows per full-resolution read when decimating (~130 MB for England 80 m)

    def __init__(self, path: Path, meta: dict):
        from .sources import get_source

        self.path = Path(path)
        self.meta = meta
        self.grid = Grid.from_dict(meta["grid"])
        self.source = get_source(meta["source"])
        self.area = meta.get("area")
        self.year = meta.get("year")
        self.resolution = meta.get("resolution", self.grid.resolution)
        self.n_bands = len(meta["band_names"])

    @classmethod
    def from_path(cls, path) -> EmbeddingRaster:
        path = Path(path)
        if not is_complete(path):
            raise FileNotFoundError(f"{path} is missing or incomplete (no metadata file).")
        return cls(path, json.loads(metadata_path(path).read_text()))

    @classmethod
    def open(cls, source: str, year: int, area: str, resolution: float) -> EmbeddingRaster:
        path = embedding_path(source, year, area, resolution)
        if not is_complete(path):
            raise FileNotFoundError(
                f"No {source} {year} embeddings for '{area}' at {resolution:g} m (expected {path}). "
                "Run notebook 01 or copy the data folder from another machine."
            )
        return cls.from_path(path)

    def read_stored(self, window: Window | None = None, out_shape: tuple[int, int] | None = None) -> np.ndarray:
        """Stored values (bands, h, w); with `out_shape` (h, w) the read is decimated (nearest)."""
        with rasterio.open(self.path) as ds:
            if out_shape is None:
                return ds.read(window=window)
            # Not ds.read(out_shape=...): GDAL's resampled reads take ~100 s on large 64-band pixel-interleaved
            # files (London 10 m) against ~2 s for a full read. Read full-resolution strips and pick the pixel
            # nearest each output pixel centre instead (what GDAL's nearest resampling picks).
            win = window or Window(0, 0, ds.width, ds.height)
            row_off, col_off, h, w = int(win.row_off), int(win.col_off), int(win.height), int(win.width)
            oh, ow = out_shape
            rows = ((np.arange(oh) + 0.5) * h / oh).astype(int)
            cols = ((np.arange(ow) + 0.5) * w / ow).astype(int)
            out = np.empty((ds.count, oh, ow), dtype=ds.dtypes[0])
            for r0 in range(0, h, self.DECIMATE_STRIP_ROWS):
                r1 = min(r0 + self.DECIMATE_STRIP_ROWS, h)
                sel = (rows >= r0) & (rows < r1)
                if sel.any():
                    strip = ds.read(window=Window(col_off, row_off + r0, w, r1 - r0))
                    out[:, sel] = strip[:, rows[sel] - r0][:, :, cols]
            return out

    def _iter_stored_strips(self, rows: int) -> Iterator[tuple[Window, np.ndarray, np.ndarray]]:
        with rasterio.open(self.path) as ds:
            for r0 in range(0, self.grid.height, rows):
                win = Window(0, r0, self.grid.width, min(rows, self.grid.height - r0))
                a = ds.read(window=win)
                valid = self.source.valid_mask(a, axis=0)
                yield win, a[:, valid].T, valid

    def iter_strips(self, rows: int = 128) -> Iterator[tuple[Window, np.ndarray, np.ndarray]]:
        """Full-width row strips: (window, decoded float32 vectors of valid pixels, valid mask)."""
        for win, stored, valid in self._iter_stored_strips(rows):
            yield win, self.source.decode(stored), valid

    def load_valid(self, rows: int = 128) -> LoadedEmbeddings:
        """Load every valid pixel's stored vector; peak memory is about the size of the result."""
        valid = np.zeros(self.grid.shape, dtype=bool)
        n = self.meta.get("n_valid")
        if n is not None:
            vectors = np.empty((n, self.n_bands), dtype=self.meta["dtype"])
            i = 0
            for win, stored, v in self._iter_stored_strips(rows):
                vectors[i : i + len(stored)] = stored
                i += len(stored)
                valid[win.row_off : win.row_off + win.height] = v
            if i != n:
                raise RuntimeError(f"{self.path}: metadata says {n} valid pixels but found {i}")
        else:
            chunks = []
            for win, stored, v in self._iter_stored_strips(rows):
                chunks.append(stored)
                valid[win.row_off : win.row_off + win.height] = v
            vectors = np.concatenate(chunks)
        return LoadedEmbeddings(vectors=vectors, valid=valid, grid=self.grid, source=self.source)

    def sample(self, n: int, seed: int = 0) -> np.ndarray:
        """Decoded float32 vectors of up to `n` random valid pixels (deterministic for a seed)."""
        emb = self.load_valid()
        n_valid = len(emb.vectors)
        idx = np.random.default_rng(seed).choice(n_valid, size=min(n, n_valid), replace=False)
        return self.source.decode(emb.vectors[np.sort(idx)])


def list_downloaded() -> pd.DataFrame:
    """One row per complete stored raster in the data folder."""
    rows = []
    for meta_file in sorted((data_dir() / "embeddings").glob("*/*/*.json")):
        tif = meta_file.with_suffix(".tif")
        if not tif.exists():
            continue
        meta = json.loads(meta_file.read_text())
        rows.append({
            "source": meta.get("source"), "year": meta.get("year"), "area": meta.get("area"),
            "resolution": meta.get("resolution"), "size_mb": round(tif.stat().st_size / 1e6, 1),
            "path": str(tif),
        })
    return pd.DataFrame(rows, columns=["source", "year", "area", "resolution", "size_mb", "path"])
