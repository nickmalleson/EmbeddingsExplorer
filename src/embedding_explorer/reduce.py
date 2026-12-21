"""Reduce N-D embeddings to 3 components and turn them into RGB colours / RGB rasters.

Colours are "shared" by default: one reducer is fitted on a pooled sample from a fixed reference
set of areas, saved in `<data>/reducers/`, and reused for every area (including areas added later),
so the same colour means the same thing on every map. "self" mode fits one area on its own
(more contrast, but colours are not comparable across areas).
"""

from __future__ import annotations

import math
import os
import warnings
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import ClassVar, Sequence

import joblib
import numpy as np
import rasterio
from rasterio.enums import Resampling
from tqdm.auto import tqdm

from .config import data_dir
from .grid import Grid
from .store import EmbeddingRaster, embedding_path, is_complete

DEFAULT_REFERENCE: tuple[tuple[str, float], ...] = (("england", 80), ("leeds", 10), ("london", 10))
DEFAULT_N_PER_AREA = {"pca": 70_000, "umap": 15_000}
RGB_OVERVIEWS = [2, 4, 8, 16, 32, 64]


class Reducer(ABC):
    """Fit on sample vectors; map vectors to 3 components and to 0-255 RGB (2nd-98th percentile stretch)."""

    method: ClassVar[str]

    def __init__(self, n_components: int = 3, seed: int = 42):
        self.n_components = n_components
        self.seed = seed
        self.lo: np.ndarray | None = None
        self.hi: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> Reducer:
        X = np.asarray(X, dtype=np.float32)
        t = self._fit(X)
        self.lo, self.hi = np.percentile(t, [2, 98], axis=0).astype(np.float32)
        return self

    @abstractmethod
    def _fit(self, X: np.ndarray) -> np.ndarray:
        """Fit the model and return the transformed training data."""

    @abstractmethod
    def transform(self, X: np.ndarray) -> np.ndarray:
        """(n, bands) -> (n, 3) float32."""

    def to_rgb(self, X: np.ndarray) -> np.ndarray:
        t = self.transform(X)
        scaled = (t - self.lo) / np.maximum(self.hi - self.lo, 1e-12)
        return np.round(np.clip(scaled, 0, 1) * 255).astype(np.uint8)


class PCAReducer(Reducer):
    method = "pca"

    def _fit(self, X):
        from sklearn.decomposition import PCA

        self.model = PCA(n_components=self.n_components, random_state=self.seed).fit(X)
        # Deterministic signs: make each component's largest-magnitude loading positive,
        # so refitting on the same data always gives the same colours.
        comps = self.model.components_
        flip = comps[np.arange(len(comps)), np.abs(comps).argmax(axis=1)] < 0
        comps[flip] *= -1
        return self.transform(X)

    def transform(self, X):
        return self.model.transform(np.asarray(X, dtype=np.float32)).astype(np.float32)


class UMAPReducer(Reducer):
    method = "umap"

    def _fit(self, X):
        import umap

        # compatibility_layout=True keeps UMAP's long-standing (0.5.x) behaviour; n_jobs=1 because
        # a fixed random_state forces single-threaded mode anyway (and says so in a warning).
        self.model = umap.UMAP(n_components=self.n_components, n_neighbors=15, min_dist=0.1,
                               random_state=self.seed, n_jobs=1, compatibility_layout=True)
        return self.model.fit_transform(X).astype(np.float32)

    def transform(self, X):
        return self.model.transform(np.asarray(X, dtype=np.float32)).astype(np.float32)


REDUCERS: dict[str, type[Reducer]] = {"pca": PCAReducer, "umap": UMAPReducer}


def shared_reducer_name(method: str, reference: Sequence[tuple[str, float]] = DEFAULT_REFERENCE) -> str:
    return f"{method}3_ref-" + "+".join(f"{a}{r:g}m" for a, r in reference)


def self_reducer_name(method: str, area: str, resolution: float) -> str:
    return f"{method}3_self-{area}{resolution:g}m"


def reducer_path(source: str, year: int, name: str) -> Path:
    return data_dir() / "reducers" / source / str(year) / f"{name}.joblib"


def get_reducer(source: str, year: int, method: str = "pca", *, mode: str = "shared",
                area: str | None = None, resolution: float | None = None,
                reference: Sequence[tuple[str, float]] = DEFAULT_REFERENCE,
                n_per_area: int | None = None, seed: int = 42, refit: bool = False) -> tuple[str, Reducer]:
    """Load a saved reducer, or fit and save it. Returns (name, reducer)."""
    if method not in REDUCERS:
        raise ValueError(f"Unknown method '{method}'; choose from {', '.join(REDUCERS)}")
    if mode == "shared":
        name, areas = shared_reducer_name(method, reference), list(reference)
    elif mode == "self":
        if area is None or resolution is None:
            raise ValueError("mode='self' needs area and resolution")
        name, areas = self_reducer_name(method, area, resolution), [(area, resolution)]
    else:
        raise ValueError(f"mode must be 'shared' or 'self', not '{mode}'")

    path = reducer_path(source, year, name)
    unloadable = ""
    if path.exists() and not refit:
        try:
            return name, joblib.load(path)["reducer"]
        except Exception as e:  # e.g. saved under another Python version (UMAP's numba code is tied to it)
            unloadable = f"The saved '{name}' colours could not be loaded ({type(e).__name__}: {e}). "

    missing = [f"{a} {r:g}m" for a, r in areas if not is_complete(embedding_path(source, year, a, r))]
    if missing:
        raise FileNotFoundError(
            f"{unloadable}Cannot fit the '{name}' colours: no {source} {year} embeddings for {', '.join(missing)}. "
            "Copy data/embeddings/ and data/reducers/ from a machine that has them, "
            "or run notebook 01 to download them."
        )
    if unloadable:
        warnings.warn(unloadable + "Fitting them again with the same seed and data, so they should come out the same.",
                      stacklevel=2)
    n = n_per_area or DEFAULT_N_PER_AREA[method]
    samples = [EmbeddingRaster.open(source, year, a, r).sample(n, seed=seed) for a, r in areas]
    reducer = REDUCERS[method](seed=seed).fit(np.concatenate(samples))

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    joblib.dump({
        "reducer": reducer, "name": name, "method": method, "mode": mode, "areas": areas,
        "n_per_area": n, "seed": seed, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, tmp)
    os.replace(tmp, path)
    return name, reducer


def rgb_path(source: str, year: int, area: str, resolution: float, reducer_name: str) -> Path:
    return data_dir() / "derived" / source / str(year) / f"{area}_{resolution:g}m__{reducer_name}_rgb.tif"


def _rgba_profile(grid: Grid) -> dict:
    """GeoTIFF creation options for an RGBA raster ready for tile serving (alpha 0 = no data)."""
    return dict(driver="GTiff", width=grid.width, height=grid.height, count=4, dtype="uint8",
                crs=grid.crs, transform=grid.transform, tiled=True, blockxsize=512, blockysize=512,
                compress="ZSTD", photometric="RGB", alpha="YES", BIGTIFF="IF_SAFER")


def _add_rgba_overviews(dst, grid: Grid) -> None:
    factors = [f for f in RGB_OVERVIEWS if min(grid.width, grid.height) // f >= 1]
    if factors:
        dst.build_overviews(factors, Resampling.average)
        dst.update_tags(ns="rio_overview", resampling="average")


def write_rgb_raster(raster: EmbeddingRaster, reducer: Reducer, reducer_name: str, *,
                     overwrite: bool = False, progress: bool = True) -> Path:
    """Write an RGBA GeoTIFF (alpha 0 = no data) with overviews, ready for tile serving."""
    path = rgb_path(raster.source.name, raster.year, raster.area, raster.resolution, reducer_name)
    if path.exists() and not overwrite:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    g = raster.grid
    rows = 256
    with rasterio.open(partial, "w", **_rgba_profile(g)) as dst:
        strips = raster.iter_strips(rows=rows)
        for win, vecs, valid in tqdm(strips, total=math.ceil(g.height / rows), disable=not progress,
                                     desc=f"colours {raster.area}", unit="strip"):
            rgba = np.zeros((4, int(win.height), int(win.width)), dtype=np.uint8)
            if len(vecs):
                rgba[:3, valid] = reducer.to_rgb(vecs).T
                rgba[3, valid] = 255
            dst.write(rgba, window=win)
        _add_rgba_overviews(dst, g)
    os.replace(partial, path)
    return path


def write_rgba_raster(rgba: np.ndarray, grid: Grid, path: Path) -> Path:
    """Write a (4, h, w) uint8 RGBA image on `grid` as a GeoTIFF with overviews (same format as write_rgb_raster)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with rasterio.open(partial, "w", **_rgba_profile(grid)) as dst:
        dst.write(np.asarray(rgba, dtype=np.uint8))
        _add_rgba_overviews(dst, grid)
    os.replace(partial, path)
    return path


def plot_rgb_raster(path, ax=None, boundary=None, title: str | None = None, max_size: int = 1500):
    """Static map of an RGB(A) GeoTIFF, read at reduced resolution (from its overviews)."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 8))
    with rasterio.open(path) as src:
        f = max(1, math.ceil(max(src.width, src.height) / max_size))
        img = src.read(out_shape=(src.count, max(1, src.height // f), max(1, src.width // f)))  # uses the overviews
        b = src.bounds
    ax.imshow(img.transpose(1, 2, 0), extent=(b.left, b.right, b.bottom, b.top), interpolation="nearest")
    if boundary is not None:
        boundary.boundary.plot(ax=ax, color="black", linewidth=0.5)
    if title:
        ax.set_title(title)
    ax.set_axis_off()
    return ax


def quicklook(raster: EmbeddingRaster, reducer: Reducer | None = None, *, max_pixels: int = 1_500_000,
              boundary=None, ax=None, title: str | None = None):
    """Static false-colour preview from a decimated read. Fits a throwaway PCA if no reducer is given."""
    import matplotlib.pyplot as plt

    h, w = raster.grid.shape
    f = max(1, math.ceil(math.sqrt(h * w / max_pixels)))
    oh, ow = math.ceil(h / f), math.ceil(w / f)
    a = raster.read_stored(out_shape=(oh, ow))
    valid = raster.source.valid_mask(a, axis=0)
    vecs = raster.source.decode(a[:, valid].T)
    if reducer is None:
        reducer = PCAReducer().fit(vecs[:: max(1, len(vecs) // 200_000)])
    img = np.ones((oh, ow, 3), dtype=np.float32)  # white = no data
    if len(vecs):
        img[valid] = reducer.to_rgb(vecs) / 255
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 8))
    xmin, ymin, xmax, ymax = raster.grid.bounds
    ax.imshow(img, extent=(xmin, xmax, ymin, ymax), interpolation="nearest")
    if boundary is not None:
        boundary.boundary.plot(ax=ax, color="black", linewidth=0.6)
    ax.set_title(title or f"{raster.source.name} {raster.year}: {raster.area} ({raster.resolution:g} m)")
    ax.set_axis_off()
    return ax
