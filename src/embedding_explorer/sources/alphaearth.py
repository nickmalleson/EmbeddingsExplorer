"""AlphaEarth Foundations annual satellite embeddings, read from the public Cloud-Optimised GeoTIFF mirror.

The mirror (Source Cooperative, https://source.coop/tge-labs/aef) needs no login. Each tile is
8192x8192 px at 10 m, 64 int8 bands (A00..A63, nodata -128), in its UTM zone's CRS, with internal
overviews (already averaged and re-normalised by Google). Tiles are stored **bottom-up** (positive
y pixel size); warping them with GDAL onto our north-up British National Grid target grid fixes
the orientation and merges UTM zones in one step. We read the raw .tiff files over HTTPS and do NOT
use the .vrt files shipped beside them (they point at /vsis3/ paths that need AWS settings).
"""

from __future__ import annotations

import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.errors import RasterioIOError
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from rasterio.windows import Window
from shapely.geometry import box
from tqdm.auto import tqdm

from ..config import data_dir
from ..grid import Grid
from ..store import EmbeddingWriter, embedding_path, is_complete
from .base import EmbeddingSource, register

INDEX_URL = "https://data.source.coop/tge-labs/aef/v1/annual/aef_index.parquet"
S3_PREFIX = "s3://us-west-2.opendata.source.coop/"
HTTPS_PREFIX = "https://data.source.coop/"
ATTRIBUTION = "The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind."

# GDAL settings for efficient anonymous reads of remote COGs.
# The tiles are band-interleaved (each of the 64 bands is a separate 1024x1024 ZSTD block), so a
# window read needs 64 byte ranges. GDAL_NUM_THREADS lets the GeoTIFF driver fetch them in
# parallel/merged requests: ~3 s instead of ~50 s per block (each HTTP request has ~0.7 s latency).
GDAL_ENV = {
    "GDAL_NUM_THREADS": "ALL_CPUS",
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_MULTIPLEX": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MAX_RETRY": "5",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tiff",
    "VSI_CACHE": "TRUE",
}

BLOCK_SIZE = 1024  # target-grid pixels per download block side

# Parallel download threads. Each thread already makes several parallel range requests
# (GDAL_NUM_THREADS); with ~8 threads the mirror drops connections (response_code=0).
DEFAULT_WORKERS = 3
# Seconds to wait before re-trying a block after a transient read failure (then give up).
RETRY_DELAYS = (2, 5, 15)

# Lookup table for de-quantisation, indexed by the int8 value viewed as uint8
_q = np.arange(256, dtype=np.uint8).view(np.int8).astype(np.float64)
_DECODE_LUT = (np.sign(_q) * (_q / 127.5) ** 2).astype(np.float32)


def to_https(s3_path: str) -> str:
    """Rewrite an s3:// mirror path (as in the index) to its public HTTPS URL."""
    return HTTPS_PREFIX + s3_path[len(S3_PREFIX):] if s3_path.startswith(S3_PREFIX) else s3_path


def overview_level(resolution: float) -> int | None:
    """Overview level to read for a target resolution: 10 m -> None (full res), 20 m -> 0, 40 m -> 1, 80 m -> 2..."""
    factor = resolution / 10
    k = round(math.log2(factor)) if factor >= 1 else -1
    if k < 0 or not math.isclose(factor, 2**k):
        raise ValueError(
            f"AlphaEarth resolution must be 10 m times a power of two "
            f"(10, 20, 40, 80, 160, 320 ...), not {resolution} m"
        )
    return None if k == 0 else k - 1


def decode_int8(q: np.ndarray) -> np.ndarray:
    """De-quantise: sign(q) * (q / 127.5)^2, giving unit-length 64-D vectors."""
    return _DECODE_LUT[np.asarray(q, dtype=np.int8).view(np.uint8)]


def _gdal_path(url: str) -> str:
    return "/vsicurl/" + url if url.startswith(("http://", "https://")) else url


def warp_block(urls: list[str], grid: Grid, window: Window, overview_level: int | None = None,
               nodata: int = -128) -> np.ndarray:
    """Read `window` of the target grid from the given tiles (nearest neighbour), merging them.

    Pixels are taken from the first tile that has data there; later tiles only fill gaps.
    """
    if not urls:
        raise ValueError("warp_block needs at least one tile")
    out = None
    for url in urls:
        kwargs = {} if overview_level is None else {"overview_level": overview_level}
        with rasterio.open(_gdal_path(url), **kwargs) as src, WarpedVRT(
            src, crs=grid.crs, transform=grid.transform, width=grid.width, height=grid.height,
            resampling=Resampling.nearest, nodata=nodata,
        ) as vrt:
            a = vrt.read(window=window)
        if out is None:
            out = a
        else:
            fill = (out == nodata).all(axis=0) & (a != nodata).all(axis=0)
            out[:, fill] = a[:, fill]
    return out


def _with_retries(read):
    """Call `read()`, retrying after RETRY_DELAYS on read errors (e.g. a dropped HTTP range request)."""
    for delay in RETRY_DELAYS:
        try:
            return read()
        except RasterioIOError:
            time.sleep(delay)
    return read()  # last attempt: let the error propagate


@register
class AlphaEarthSource(EmbeddingSource):
    name = "alphaearth"
    n_bands = 64
    band_names = [f"A{i:02d}" for i in range(64)]
    native_resolution = 10
    available_years = tuple(range(2017, 2026))
    attribution = ATTRIBUTION
    stored_dtype = "int8"
    nodata = -128

    def __init__(self):
        self._index = None
        self._by_year: dict[int, gpd.GeoDataFrame] = {}
        self._lock = threading.Lock()  # download threads share the lazily loaded index

    # ---- tile index -------------------------------------------------------------------------
    @property
    def index_path(self) -> Path:
        return data_dir() / "sources" / "alphaearth" / "aef_index.parquet"

    def index(self) -> gpd.GeoDataFrame:
        """The mirror's tile index (one row per tile), downloaded once (~78 MB) and cached."""
        if self._index is None:
            path = self.index_path
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.name + ".partial")
                with requests.get(INDEX_URL, stream=True, timeout=60) as r:
                    r.raise_for_status()
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(chunk_size=1 << 20):
                            f.write(chunk)
                os.replace(tmp, path)
            self._index = gpd.read_parquet(path)
        return self._index

    def tiles_for(self, bounds_wgs84, year: int) -> list[str]:
        """HTTPS URLs of the tiles whose footprint intersects a (west, south, east, north) box."""
        with self._lock:
            if year not in self._by_year:
                idx = self.index()
                tiles = idx[idx["year"] == year].reset_index(drop=True)
                tiles.sindex  # build the spatial index while holding the lock
                self._by_year[year] = tiles
            tiles = self._by_year[year]
        hits = tiles.sindex.query(box(*bounds_wgs84), predicate="intersects")
        return [to_https(p) for p in tiles.iloc[sorted(hits)]["path"]]

    # ---- encoding -----------------------------------------------------------------------------
    def decode(self, stored: np.ndarray) -> np.ndarray:
        return decode_int8(stored)

    # ---- download -----------------------------------------------------------------------------
    def _blocks(self, area, grid: Grid) -> list[Window]:
        return [w for w in grid.blocks(BLOCK_SIZE) if area.intersects_window(grid, w)]

    def estimate_download_bytes(self, area, year: int, resolution: float) -> int:
        grid = area.grid(resolution)
        return sum(int(w.width * w.height) for w in self._blocks(area, grid)) * self.n_bands

    def download(self, area, year: int, resolution: float, *, overwrite: bool = False,
                 workers: int = DEFAULT_WORKERS, progress: bool = True, out_path: Path | None = None) -> Path:
        self.check_year(year)
        ol = overview_level(resolution)
        path = Path(out_path) if out_path else embedding_path(self.name, year, area.name, resolution)
        if is_complete(path) and not overwrite:
            return path

        grid = area.grid(resolution)
        blocks = self._blocks(area, grid)
        tiles_used: set[str] = set()

        def work(win: Window):
            # Each worker thread sets its own GDAL options and opens its own datasets.
            with rasterio.Env(**GDAL_ENV):
                bounds = transform_bounds(grid.crs, "EPSG:4326", *grid.window_bounds(win), densify_pts=21)
                urls = self.tiles_for(bounds, year)
                if not urls:
                    return win, None, urls
                data = _with_retries(lambda: warp_block(urls, grid, win, overview_level=ol, nodata=self.nodata))
                data[:, ~area.mask(grid, win)] = self.nodata  # clip to the boundary
                return win, data, urls

        metadata = {
            "source": self.name, "year": year, "area": area.name, "resolution": resolution,
            "index_url": INDEX_URL,
            "encoding": "int8, nodata -128; decode: sign(q) * (q / 127.5) ** 2",
        }
        with EmbeddingWriter(path, grid, band_names=self.band_names, dtype=self.stored_dtype,
                             nodata=self.nodata, metadata=metadata) as writer:
            pool = ThreadPoolExecutor(max_workers=workers)
            try:
                # A set, not a list: each finished future is dropped once written, so its block is freed
                # and peak memory stays at a few blocks rather than the whole area.
                pending = {pool.submit(work, w) for w in blocks}
                bar = tqdm(total=len(pending), desc=f"{area.name} {resolution:g} m", unit="block",
                           disable=not progress)
                for fut in as_completed(pending):
                    pending.discard(fut)
                    win, data, urls = fut.result()
                    tiles_used.update(urls)
                    if data is not None:
                        writer.write(win, data)
                    del fut, data
                    bar.update(1)
                bar.close()
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
            writer.metadata["n_tiles"] = len(tiles_used)
        return path
