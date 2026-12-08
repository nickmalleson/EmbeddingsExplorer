import numpy as np
import pytest
import rasterio
from affine import Affine
from pyproj import Transformer
from rasterio.warp import transform_bounds
from rasterio.windows import Window

from embedding_explorer.areas import area_from_bbox
from embedding_explorer.grid import Grid
from embedding_explorer.sources import get_source
from embedding_explorer.sources.alphaearth import (
    AlphaEarthSource,
    decode_int8,
    overview_level,
    to_https,
    warp_block,
)
from embedding_explorer.store import EmbeddingRaster, embedding_path, is_complete
from helpers import make_raster


def make_bottom_up_tile(path, epsg, x0, y0, n=200, res=10, band1=7, overviews=None):
    """Bottom-up tile like AlphaEarth: positive y pixel size, row 0 = southern edge. Band 0 = row index."""
    data = np.full((64, n, n), band1, np.int8)
    data[0] = np.clip(np.arange(n)[:, None] * 127 // (n - 1), 0, 127)
    with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=64, dtype="int8", nodata=-128,
                       crs=f"EPSG:{epsg}", transform=Affine(res, 0, x0, 0, res, y0)) as dst:
        dst.write(data)
        if overviews:
            dst.build_overviews(overviews)
    return path


def test_decode_matches_formula():
    q = np.array([-127, -1, 0, 1, 64, 127], np.int8)
    assert np.allclose(decode_int8(q), np.sign(q) * (q / 127.5) ** 2) and decode_int8(q).dtype == np.float32


def test_overview_level():
    assert [overview_level(r) for r in (10, 20, 40, 80, 160)] == [None, 0, 1, 2, 3]
    with pytest.raises(ValueError, match="10, 20, 40, 80"):
        overview_level(100)


def test_to_https():
    assert to_https("s3://us-west-2.opendata.source.coop/tge-labs/aef/v1/annual/2025/30N/x.tiff") == \
        "https://data.source.coop/tge-labs/aef/v1/annual/2025/30N/x.tiff"


def _grid_inside(epsg, x0, y0, n, res, shrink=100):
    b = transform_bounds(f"EPSG:{epsg}", "EPSG:27700", x0, y0, x0 + n * 10, y0 + n * 10)
    return Grid.from_bounds((b[0] + shrink, b[1] + shrink, b[2] - shrink, b[3] - shrink), res)


def test_warp_block_is_north_up(tmp_path):
    x0, y0 = Transformer.from_crs(4326, 32630, always_xy=True).transform(-1.55, 53.80)
    tile = make_bottom_up_tile(tmp_path / "t.tif", 32630, x0, y0)
    g = _grid_inside(32630, x0, y0, 200, 10)
    out = warp_block([str(tile)], g, Window(0, 0, g.width, g.height))
    assert (out[0] != -128).all()
    rows = out[0].astype(float).mean(axis=1)
    assert rows[0] > rows[-1] + 100  # top of output = north = high row index in the bottom-up tile
    assert (np.diff(rows) <= 0.5).all()


def test_warp_block_mosaics_two_zones(tmp_path):
    to30 = Transformer.from_crs(4326, 32630, always_xy=True)
    to31 = Transformer.from_crs(4326, 32631, always_xy=True)
    xa, ya = to30.transform(-0.025, 51.49)  # tile A: 2 km wide, ends ~0.004 deg east of 0 deg
    xb, yb = to31.transform(-0.004, 51.49)  # tile B: starts just west of 0 deg, so they overlap
    a = make_bottom_up_tile(tmp_path / "a.tif", 32630, xa, ya, band1=10)
    b = make_bottom_up_tile(tmp_path / "b.tif", 32631, xb, yb, band1=20)
    bounds = transform_bounds("EPSG:4326", "EPSG:27700", -0.02, 51.495, 0.02, 51.50)
    g = Grid.from_bounds(bounds, 10)
    out = warp_block([str(a), str(b)], g, Window(0, 0, g.width, g.height))
    assert set(np.unique(out[1])) == {10, 20}
    assert (out[1] != -128).all()  # no seam


def test_warp_block_uses_overview(tmp_path):
    x0, y0 = Transformer.from_crs(4326, 32630, always_xy=True).transform(-1.55, 53.80)
    tile = make_bottom_up_tile(tmp_path / "t.tif", 32630, x0, y0, overviews=[2])
    g = _grid_inside(32630, x0, y0, 200, 20)
    out = warp_block([str(tile)], g, Window(0, 0, g.width, g.height), overview_level=0)
    assert out.shape == (64, g.height, g.width) and (out[0] != -128).all()


def test_download_rejects_bad_year_and_resolution(tmp_data_dir):
    s, a = get_source("alphaearth"), area_from_bbox("t", (-1.56, 53.79, -1.54, 53.81))
    with pytest.raises(ValueError):
        s.download(a, 2016, 10)
    with pytest.raises(ValueError):
        s.download(a, 2025, 100)


def test_download_skips_when_complete(tmp_data_dir, monkeypatch):
    a = area_from_bbox("t", (-1.56, 53.79, -1.54, 53.81))
    g = a.grid(10)
    make_raster("t", np.zeros((64, g.height, g.width), np.int8), g, source="alphaearth", resolution=10)
    monkeypatch.setattr(AlphaEarthSource, "index", lambda self: (_ for _ in ()).throw(AssertionError("network")))
    assert get_source("alphaearth").download(a, 2025, 10) == embedding_path("alphaearth", 2025, "t", 10)


def test_download_end_to_end_with_local_tiles(tmp_data_dir, monkeypatch, tmp_path):
    x0, y0 = Transformer.from_crs(4326, 32630, always_xy=True).transform(-1.56, 53.79)
    tile = make_bottom_up_tile(tmp_path / "t.tif", 32630, x0, y0, n=300)
    monkeypatch.setattr(AlphaEarthSource, "tiles_for", lambda self, b, y: [str(tile)])
    a = area_from_bbox("e2e", (-1.555, 53.792, -1.545, 53.798))
    p = get_source("alphaearth").download(a, 2025, 10, progress=False)
    r = EmbeddingRaster.from_path(p)
    stored = r.read_stored()
    inside = a.mask(r.grid)
    assert is_complete(p) and (stored[:, inside] != -128).all() and (stored[:, ~inside] == -128).all()
    assert not get_source("alphaearth").index_path.exists()  # offline: the tile index was never fetched


def _flaky_setup(monkeypatch, tmp_path):
    from embedding_explorer.sources import alphaearth as ae

    x0, y0 = Transformer.from_crs(4326, 32630, always_xy=True).transform(-1.56, 53.79)
    tile = make_bottom_up_tile(tmp_path / "t.tif", 32630, x0, y0, n=300)
    monkeypatch.setattr(AlphaEarthSource, "tiles_for", lambda self, b, y: [str(tile)])
    monkeypatch.setattr(ae, "RETRY_DELAYS", (0, 0, 0))
    return ae, area_from_bbox("r", (-1.555, 53.792, -1.545, 53.798))


def test_download_retries_transient_read_errors(tmp_data_dir, monkeypatch, tmp_path):
    ae, area = _flaky_setup(monkeypatch, tmp_path)
    real, calls = ae.warp_block, {"n": 0}

    def flaky(*args, **kwargs):  # first read fails like a dropped HTTP range request
        calls["n"] += 1
        if calls["n"] == 1:
            raise rasterio.errors.RasterioIOError("Read failed")
        return real(*args, **kwargs)

    monkeypatch.setattr(ae, "warp_block", flaky)
    p = get_source("alphaearth").download(area, 2025, 10, progress=False)
    assert is_complete(p) and calls["n"] >= 2


def test_download_gives_up_after_retries_and_leaves_nothing(tmp_data_dir, monkeypatch, tmp_path):
    ae, area = _flaky_setup(monkeypatch, tmp_path)

    def broken(*args, **kwargs):
        raise rasterio.errors.RasterioIOError("Read failed")

    monkeypatch.setattr(ae, "warp_block", broken)
    with pytest.raises(rasterio.errors.RasterioIOError):
        get_source("alphaearth").download(area, 2025, 10, progress=False)
    assert not embedding_path("alphaearth", 2025, "r", 10).exists()


def test_default_workers_is_modest():
    # Root cause of failed downloads: ~8 workers x GDAL's parallel range requests overwhelm the
    # mirror (connections fail with response_code=0). 3 workers: no failures, Leeds 10 m in ~35 s.
    import inspect

    assert inspect.signature(AlphaEarthSource.download).parameters["workers"].default <= 4


def test_download_does_not_keep_finished_blocks(tmp_data_dir, monkeypatch, tmp_path):
    # Review: finished blocks stayed referenced by the futures list until the end, so peak memory was the
    # whole area; a large 10 m area would not fit in 16 GB.
    import gc
    import weakref

    ae, area = _flaky_setup(monkeypatch, tmp_path)
    monkeypatch.setattr(ae, "BLOCK_SIZE", 16)
    refs, peak, real = [], [0], ae.warp_block

    def tracked(*args, **kwargs):
        out = real(*args, **kwargs)
        refs.append(weakref.ref(out))
        return out

    real_write = ae.EmbeddingWriter.write

    def write(self, win, data):
        gc.collect()
        peak[0] = max(peak[0], sum(r() is not None for r in refs))
        return real_write(self, win, data)

    monkeypatch.setattr(ae, "warp_block", tracked)
    monkeypatch.setattr(ae.EmbeddingWriter, "write", write)
    get_source("alphaearth").download(area, 2025, 10, progress=False, workers=1)
    n_blocks = len(get_source("alphaearth")._blocks(area, area.grid(10)))
    assert n_blocks > 10 and peak[0] <= 3
