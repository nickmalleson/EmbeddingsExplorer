"""Embeddings averaged into BEAHIV hexagons (equal-area hexes on the British National Grid).

BEAHIV (https://github.com/safer-streets/beahiv) gives every hexagon an integer id. Each valid pixel is put in
the hex that contains its centre, and a hex's embedding is the mean of its pixels' decoded vectors,
re-normalised to unit length (the same convention as `similarity.query_vector`). A pixel -> hex index is kept,
so per-hex values (colours, similarities, outlines) can be painted back onto the area's pixel grid and
shown with the same tools as pixel maps.

Aggregation takes a few seconds even for Greater London at 10 m, so nothing here is cached.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import beahiv
import geopandas as gpd
import numpy as np
import scipy.sparse as sp
from beahiv import Measure, Orientation
from beahiv.cell_id import SIZE_MIN

from .config import data_dir
from .grid import BNG, Grid
from .store import LoadedEmbeddings

SIZE_MAX = 65_472  # the largest size BEAHIV can encode
SQRT3 = math.sqrt(3)


def nearest_valid_size(size: float, measure: Measure = Measure.EDGE_LENGTH) -> int:
    """The nearest hex size BEAHIV accepts.

    Sizes are whole metres from 3 m (6 m when measured edge to edge) to 65,472 m. Up to 1,023 m every whole
    metre is allowed; above that sizes have 10 significant binary digits (steps of 2 m up to 2,046 m, 4 m up to
    4,092 m, and so on).
    """
    s = int(round(float(size)))
    if s <= 1023:
        return max(s, SIZE_MIN[int(measure)])
    step = 1 << (s.bit_length() - 10)
    return min(round(s / step) * step, SIZE_MAX)


def _across(size: float, measure: Measure) -> float:
    """Width of a hex between two parallel edges."""
    return float(size) if measure == Measure.EDGE_TO_EDGE else float(size) * SQRT3


def min_size(resolution: float, measure: Measure) -> int:
    """The smallest valid size whose hexes are at least 3 pixels across (smaller ones are mostly edge)."""
    needed = math.ceil(round(3 * resolution / _across(1, measure), 9))
    size = nearest_valid_size(needed, measure)
    while size < needed:
        size = nearest_valid_size(size + (1 << max(0, size.bit_length() - 10)), measure)
    return size


@dataclass(frozen=True)
class HexGrid:
    """One BEAHIV hex grid. The default is the Safer Streets grid `bh350eef`: 350 m edge to edge, flat-topped."""

    size: int = 350
    measure: Measure = Measure.EDGE_TO_EDGE
    orientation: Orientation = Orientation.FLAT

    def __post_init__(self):
        valid = nearest_valid_size(self.size, self.measure)
        if self.size != valid:
            raise ValueError(f"BEAHIV has no {self.size} m hexes; the nearest size it allows is {valid} m.")
        object.__setattr__(self, "size", int(self.size))
        beahiv.encode(0, 0, size=self.size, measure=self.measure, orientation=self.orientation)  # BEAHIV agrees

    @property
    def across_m(self) -> float:
        """Width between two parallel edges, in metres."""
        return _across(self.size, self.measure)

    @property
    def area_km2(self) -> float:
        return SQRT3 / 2 * self.across_m**2 / 1e6

    @property
    def key(self) -> str:
        """Short name in the Safer Streets style, e.g. 'bh350eef' (350 m, edge to edge, flat)."""
        m = "ee" if self.measure == Measure.EDGE_TO_EDGE else "el"
        o = "f" if self.orientation == Orientation.FLAT else "p"
        return f"bh{self.size}{m}{o}"

    @property
    def label(self) -> str:
        top = "flat-topped" if self.orientation == Orientation.FLAT else "pointy-topped"
        if self.measure == Measure.EDGE_TO_EDGE:
            return f"{self.size} m hexes (edge to edge, {top})"
        return f"hexes with {self.size} m sides ({self.across_m:.0f} m across, {top})"

    def cells(self, x, y):
        """BEAHIV cell id(s) of British National Grid point(s): scalar in, scalar out; arrays in, array out."""
        return beahiv.bng_to_cell(x, y, size=self.size, measure=self.measure, orientation=self.orientation)


@dataclass
class HexEmbeddings:
    """An area's embeddings averaged into hexes, plus the pixel -> hex index to paint per-hex values back."""

    hexgrid: HexGrid
    ids: np.ndarray        # (n,) int64 BEAHIV cell ids, sorted
    vectors: np.ndarray    # (n, bands) float32, unit length
    counts: np.ndarray     # (n,) int64 pixels per hex
    pixel_hex: np.ndarray  # (n_valid,) int32 hex index of each valid pixel, row-major (as LoadedEmbeddings)
    valid: np.ndarray      # (h, w) bool
    grid: Grid

    def __len__(self) -> int:
        return len(self.ids)

    def to_pixels(self, values, fill=np.nan) -> np.ndarray:
        """Per-hex values, shape (n,) or (n, k), painted onto the pixel grid: (h, w) or (h, w, k).

        The result has the dtype of `values`; pixels without data get `fill`, which must fit that dtype.
        """
        values = np.asarray(values)
        out = np.full(self.valid.shape + values.shape[1:], fill, dtype=values.dtype)
        out[self.valid] = values[self.pixel_hex]
        return out

    def index_at(self, x: float, y: float) -> int | None:
        """Index of the hex shown at point (x, y): the hex of the pixel there. None outside the grid or on no data."""
        r, c = self.grid.rowcol(x, y)
        if not self.grid.contains(r, c) or not self.valid[r, c]:
            return None
        cell = self.hexgrid.cells(*self.grid.xy(r, c))  # the pixel's centre decides its hex
        i = int(np.searchsorted(self.ids, cell))
        return i if i < len(self.ids) and self.ids[i] == cell else None

    def similarity(self, i: int) -> np.ndarray:
        """Cosine similarity of every hex to hex `i` (the vectors are unit length, so a dot product)."""
        return (self.vectors @ self.vectors[i]).astype(np.float32)

    def rgba(self, rgb: np.ndarray) -> np.ndarray:
        """Per-hex colours, (n, 3) uint8, as a (4, h, w) uint8 RGBA image; alpha 0 where there is no data."""
        out = np.zeros((4, *self.valid.shape), dtype=np.uint8)
        out[:3, self.valid] = np.asarray(rgb, dtype=np.uint8)[self.pixel_hex].T
        out[3, self.valid] = 255
        return out

    def outline_rgba(self, colour=(255, 255, 255)) -> np.ndarray:
        """Hex outlines as a (4, h, w) uint8 RGBA image: one-pixel lines where neighbouring pixels are in different hexes."""
        idx = self.to_pixels(np.arange(len(self), dtype=np.int32), fill=-1)
        edge = np.zeros(idx.shape, dtype=bool)
        edge[:, :-1] |= (idx[:, :-1] != idx[:, 1:]) & (idx[:, :-1] >= 0) & (idx[:, 1:] >= 0)
        edge[:-1, :] |= (idx[:-1, :] != idx[1:, :]) & (idx[:-1, :] >= 0) & (idx[1:, :] >= 0)
        out = np.zeros((4, *idx.shape), dtype=np.uint8)
        out[:3, edge] = np.asarray(colour, dtype=np.uint8)[:, None]
        out[3, edge] = 255
        return out

    def geodataframe(self) -> gpd.GeoDataFrame:
        """One row per hex (id, number of pixels) with its hexagon, in British National Grid."""
        return gpd.GeoDataFrame({"hex_id": self.ids, "n_pixels": self.counts},
                                geometry=beahiv.cell_polygons(self.ids), crs=BNG)

    def summary(self) -> str:
        hg = self.hexgrid
        mean = self.counts.mean() if len(self) else 0
        return (f"{len(self):,} hexes, {hg.across_m:,.0f} m across ({hg.area_km2:.3f} km² each), "
                f"{mean:,.0f} pixels each on average")


def aggregate(emb: LoadedEmbeddings, hexgrid: HexGrid, chunk: int = 2_000_000) -> HexEmbeddings:
    """Average every valid pixel's embedding into the hex containing the pixel's centre.

    Works through `chunk` pixels at a time, so it never decodes the whole area at once.
    """
    g = emb.grid
    h, w = emb.valid.shape
    n = len(emb.vectors)

    # BEAHIV cell of every valid pixel's centre, in row-major order (the order of emb.vectors)
    cell_ids = np.empty(n, dtype=np.int64)
    rows_per_block = max(1, chunk // max(w, 1))
    pos = 0
    for r0 in range(0, h, rows_per_block):
        rr, cc = np.nonzero(emb.valid[r0 : r0 + rows_per_block])
        x = g.xmin + (cc + 0.5) * g.resolution
        y = g.ymax - (rr + r0 + 0.5) * g.resolution
        cell_ids[pos : pos + len(rr)] = hexgrid.cells(x, y)
        pos += len(rr)

    ids, inverse = np.unique(cell_ids, return_inverse=True)
    del cell_ids
    pixel_hex = inverse.astype(np.int32)
    m = len(ids)

    # Sum the decoded vectors per hex: a sparse (hexes x pixels) matrix of ones times each chunk of vectors
    sums = np.zeros((m, emb.vectors.shape[1]), dtype=np.float64)
    for a in range(0, n, chunk):
        X = emb.decode_rows(a, a + chunk)
        i = pixel_hex[a : a + len(X)]
        A = sp.csr_matrix((np.ones(len(i), dtype=np.float32), (i, np.arange(len(i)))), shape=(m, len(i)))
        sums += A @ X
    counts = np.bincount(pixel_hex, minlength=m).astype(np.int64)
    means = sums / np.maximum(counts, 1)[:, None]
    vectors = means / np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12)
    return HexEmbeddings(hexgrid, ids, vectors.astype(np.float32), counts, pixel_hex, emb.valid, g)


def hex_raster_path(source: str, year: int, area: str, resolution: float, tag: str) -> Path:
    """Where display rasters of hexes go (colours, outlines); they are deleted again when replaced."""
    return data_dir() / "derived" / source / str(year) / "hexes" / f"{area}_{resolution:g}m_{tag}.tif"


def plot_hexes(hexes: HexEmbeddings, rgb: np.ndarray, ax=None, boundary=None, title: str | None = None,
               max_polygons: int = 100_000):
    """Static map of whole hexes coloured with per-hex RGB (n, 3) uint8.

    With more than `max_polygons` hexes (small sizes), drawing each hexagon would take minutes and many GB,
    so the hexes are painted onto the pixel grid and shown as an image instead.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 8))
    if len(hexes) > max_polygons:
        rgba = np.moveaxis(hexes.rgba(rgb), 0, -1)  # (h, w, 4), transparent where there is no data
        xmin, ymin, xmax, ymax = hexes.grid.bounds
        ax.imshow(rgba, extent=(xmin, xmax, ymin, ymax), interpolation="nearest")
    else:
        colours = np.asarray(rgb) / 255
        # Edges drawn in each hex's own colour, or anti-aliasing leaves pale seams between neighbouring hexes
        hexes.geodataframe().plot(ax=ax, color=colours, edgecolor=colours, linewidth=0.3)
    if boundary is not None:
        boundary.boundary.plot(ax=ax, color="black", linewidth=0.5)
    ax.set_title(title or hexes.hexgrid.label)
    ax.set_axis_off()
    return ax
