import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import rasterio

from embedding_explorer import reduce as R
from embedding_explorer.grid import BNG, Grid
from embedding_explorer.store import EmbeddingRaster
from helpers import make_raster

rng = np.random.default_rng(0)
X = rng.normal(size=(2000, 8)).astype(np.float32) * np.arange(1, 9)
G = Grid(BNG, 10, 400000, 431000, 30, 20)


def test_pca_signs_deterministic():
    r1, r2 = R.PCAReducer().fit(X), R.PCAReducer().fit(X[::-1].copy())
    assert np.allclose(r1.transform(X), r2.transform(X), atol=1e-4)
    comps = r1.model.components_
    assert (comps[np.arange(3), np.abs(comps).argmax(1)] > 0).all()


def test_to_rgb_stretch():
    r = R.PCAReducer().fit(X)
    rgb = r.to_rgb(X)
    assert rgb.dtype == np.uint8 and rgb.shape == (2000, 3)
    assert 0.01 < (rgb == 0).mean(0).min() and (rgb == 255).mean(0).max() < 0.05


def test_names():
    assert R.shared_reducer_name("pca") == "pca3_ref-england80m+leeds10m+london10m"
    assert R.self_reducer_name("umap", "london", 10) == "umap3_self-london10m"


def _two_areas():
    for i, name in enumerate(["a", "b"]):
        make_raster(name, (rng.integers(-100, 100, (4, 20, 30)) + i * 5).astype(np.int8), G)
    return (("a", 10), ("b", 10))


def test_get_reducer_fits_saves_and_reloads_without_reference_data(tmp_data_dir, monkeypatch):
    ref = _two_areas()
    name, r = R.get_reducer("fake", 2025, reference=ref, n_per_area=200)
    assert name == "pca3_ref-a10m+b10m" and R.reducer_path("fake", 2025, name).exists()
    monkeypatch.setattr(EmbeddingRaster, "open", classmethod(lambda *a, **k: (_ for _ in ()).throw(AssertionError)))
    name2, r2 = R.get_reducer("fake", 2025, reference=ref, n_per_area=200)
    assert name2 == name and np.allclose(r2.lo, r.lo)


def test_get_reducer_missing_reference_is_clear(tmp_data_dir):
    _two_areas()
    with pytest.raises(FileNotFoundError, match=r"c 10m.*data/reducers"):
        R.get_reducer("fake", 2025, reference=(("a", 10), ("c", 10)))


def test_write_rgb_raster(tmp_data_dir):
    d = rng.integers(-100, 100, (4, 20, 30)).astype(np.int8)
    d[:, :3, :] = -128
    raster = make_raster("a", d, G)
    name, r = R.get_reducer("fake", 2025, mode="self", area="a", resolution=10, n_per_area=200)
    p = R.write_rgb_raster(raster, r, name, progress=False)
    with rasterio.open(p) as src:
        a = src.read()
        assert src.count == 4 and src.dtypes[0] == "uint8" and src.crs.to_epsg() == 27700 and src.overviews(1)
    assert (a[3, :3] == 0).all() and (a[3, 3:] == 255).all()


def test_quicklook_returns_axes(tmp_data_dir):
    ax = R.quicklook(make_raster("a", rng.integers(-100, 100, (4, 20, 30)).astype(np.int8), G))
    assert ax.images


def test_umap_reducer_smoke():
    r = R.UMAPReducer().fit(X[:500])
    assert r.transform(X[:50]).shape == (50, 3)


def test_write_rgba_raster_round_trips(tmp_data_dir):
    g = Grid(BNG, 10, 0, 640, 64, 64)
    rgba = np.random.default_rng(0).integers(0, 256, (4, 64, 64)).astype(np.uint8)
    p = R.write_rgba_raster(rgba, g, tmp_data_dir / "x.tif")
    with rasterio.open(p) as src:
        assert np.array_equal(src.read(), rgba) and src.overviews(1) and src.transform == g.transform
        assert src.crs.to_epsg() == 27700
    assert not list(tmp_data_dir.glob("*.partial"))


def test_plot_rgb_raster_returns_axes(tmp_data_dir):
    g = Grid(BNG, 10, 0, 640, 64, 64)
    p = R.write_rgba_raster(np.full((4, 64, 64), 255, np.uint8), g, tmp_data_dir / "y.tif")
    assert R.plot_rgb_raster(p).images


def test_get_reducer_refits_a_saved_file_that_cannot_be_loaded(tmp_data_dir):
    ref = _two_areas()
    name, r = R.get_reducer("fake", 2025, reference=ref, n_per_area=200)
    path = R.reducer_path("fake", 2025, name)
    path.write_bytes(b"saved by another Python version")
    with pytest.warns(UserWarning, match="could not be loaded"):
        name2, r2 = R.get_reducer("fake", 2025, reference=ref, n_per_area=200)
    assert np.allclose(r2.transform(X[:5, :4]), r.transform(X[:5, :4]))  # the same colours (same seed)
    R.get_reducer("fake", 2025, reference=ref, n_per_area=200)  # re-saved: loads without a warning


def test_unloadable_reducer_without_reference_data_is_clear(tmp_data_dir):
    path = R.reducer_path("fake", 2025, "pca3_ref-a10m+c10m")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"garbage")
    with pytest.raises(FileNotFoundError, match="could not be loaded"):
        R.get_reducer("fake", 2025, reference=(("a", 10), ("c", 10)))
