import time

import numpy as np
import rasterio

from embedding_explorer.grid import BNG, Grid
from embedding_explorer.similarity import cosine_similarity_map, query_vector, write_similarity_raster
from embedding_explorer.sources import get_source
from embedding_explorer.store import LoadedEmbeddings
from helpers import make_raster

G = Grid(BNG, 10, 400000, 431000, 6, 5)
rng = np.random.default_rng(1)
D = rng.integers(-100, 100, (4, 5, 6)).astype(np.int8)
D[:, 0, 0] = -128


def _emb():
    return make_raster("t", D, G).load_valid()


def test_matches_brute_force(tmp_data_dir):
    e = _emb()
    q = np.array([0.5, -0.5, 0.5, 0.5], np.float32)
    sim = cosine_similarity_map(e, q, chunk_rows=7)
    X = D.reshape(4, -1).T / 100
    expect = (X @ q) / (np.linalg.norm(X, axis=1) * np.linalg.norm(q))
    expect[0] = np.nan
    assert np.allclose(sim.ravel(), expect, equal_nan=True) and sim.dtype == np.float32


def test_query_vector_pixel_and_radius(tmp_data_dir):
    e = _emb()
    x, y = 400000 + 35, 431000 - 25  # pixel row 2, col 3
    v = query_vector(e, x, y)
    expect = D[:, 2, 3] / 100
    assert np.allclose(v, expect / np.linalg.norm(expect), atol=1e-6)
    v2 = query_vector(e, x, y, radius_m=10)  # centre + 4 neighbours
    m = sum(D[:, r, c] / 100 for r, c in [(2, 3), (1, 3), (3, 3), (2, 2), (2, 4)])
    assert np.allclose(v2, m / np.linalg.norm(m), atol=1e-6)


def test_query_vector_none_outside_or_nodata(tmp_data_dir):
    e = _emb()
    assert query_vector(e, 0, 0) is None
    assert query_vector(e, 400005, 430995) is None  # the nodata pixel (0, 0)


def test_write_similarity_raster(tmp_data_dir, tmp_path):
    e = _emb()
    sim = cosine_similarity_map(e, np.ones(4, np.float32))
    p = write_similarity_raster(sim, G, tmp_path / "s.tif")
    with rasterio.open(p) as src:
        assert src.dtypes[0] == "float32" and np.isnan(src.read(1)[0, 0]) and src.crs.to_epsg() == 27700


def test_speed_two_million_pixels():
    n = 2_000_000
    e = LoadedEmbeddings(vectors=rng.integers(-127, 127, (n, 64)).astype(np.int8),
                         valid=np.ones((1000, 2000), bool), grid=Grid(BNG, 10, 0, 10000, 2000, 1000),
                         source=get_source("alphaearth"))
    t = time.perf_counter()
    cosine_similarity_map(e, np.ones(64, np.float32))
    dt = time.perf_counter() - t
    assert dt < 4.0  # London (~16 M valid px) must then fit the ~10 s per click target
