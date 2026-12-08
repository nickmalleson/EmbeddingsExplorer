"""How similar is every pixel to a chosen place? Cosine similarity of embedding vectors."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling

from .config import data_dir
from .grid import Grid
from .store import LoadedEmbeddings

SIMILARITY_OVERVIEWS = [2, 4, 8, 16, 32]


def query_vector(emb: LoadedEmbeddings, x: float, y: float, radius_m: float = 0.0) -> np.ndarray | None:
    """Unit-length embedding at point (x, y) in the grid's CRS.

    With radius 0 it is the pixel containing the point; otherwise the mean of the valid pixels whose
    centres are within `radius_m` of that pixel's centre (re-normalised), which smooths out noise.
    Returns None outside the grid or where there is no data.
    """
    row, col = emb.grid.rowcol(x, y)
    if not emb.grid.contains(row, col):
        return None
    if radius_m <= 0:
        rows, cols = np.array([row]), np.array([col])
    else:
        k = int(radius_m // emb.grid.resolution)
        dr, dc = np.mgrid[-k : k + 1, -k : k + 1]
        inside = np.hypot(dr, dc) * emb.grid.resolution <= radius_m + 1e-9
        rows, cols = row + dr[inside], col + dc[inside]
    pos = emb.positions(rows, cols)
    pos = pos[pos >= 0]
    if len(pos) == 0:
        return None
    v = emb.source.decode(emb.vectors[pos]).astype(np.float64).mean(axis=0)
    norm = np.linalg.norm(v)
    return None if norm == 0 else (v / norm).astype(np.float32)


def cosine_similarity_map(emb: LoadedEmbeddings, query: np.ndarray, chunk_rows: int = 1_000_000) -> np.ndarray:
    """Cosine similarity of every valid pixel to `query`, as a (h, w) float32 array (NaN = no data)."""
    q = np.asarray(query, dtype=np.float32)
    q = q / np.linalg.norm(q)
    n = len(emb.vectors)
    sims = np.empty(n, dtype=np.float32)
    for start in range(0, n, chunk_rows):
        X = emb.decode_rows(start, start + chunk_rows)
        norms = np.sqrt(np.einsum("ij,ij->i", X, X))
        sims[start : start + len(X)] = (X @ q) / np.maximum(norms, 1e-12)
    out = np.full(emb.valid.shape, np.nan, dtype=np.float32)
    out[emb.valid] = sims
    return out


def similarity_path(source: str, year: int, area: str, resolution: float, tag: str) -> Path:
    return data_dir() / "derived" / source / str(year) / "similarity" / f"{area}_{resolution:g}m_{tag}.tif"


def write_similarity_raster(sim: np.ndarray, grid: Grid, path: Path) -> Path:
    """Write a similarity map as a float32 GeoTIFF (NaN nodata) with overviews, for tile serving."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with rasterio.open(
        partial, "w", driver="GTiff", width=grid.width, height=grid.height, count=1, dtype="float32",
        crs=grid.crs, transform=grid.transform, nodata=np.nan, tiled=True, blockxsize=512, blockysize=512,
        compress="ZSTD", ZSTD_LEVEL=1, BIGTIFF="IF_SAFER",
    ) as dst:
        dst.write(sim.astype(np.float32, copy=False), 1)
        factors = [f for f in SIMILARITY_OVERVIEWS if min(grid.width, grid.height) // f >= 1]
        if factors:
            dst.build_overviews(factors, Resampling.average)
    os.replace(partial, path)
    return path
