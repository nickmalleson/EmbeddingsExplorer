import time

import numpy as np
import pytest

from embedding_explorer.areas import area_from_bbox
from embedding_explorer.sources import get_source
from embedding_explorer.store import EmbeddingRaster


@pytest.mark.network
def test_real_leeds_1km(tmp_path):
    a = area_from_bbox("leeds_1km", (-1.5541, 53.7977, -1.5391, 53.8067), save=False)  # around Leeds Town Hall
    t0 = time.perf_counter()
    p = get_source("alphaearth").download(a, 2025, 10, out_path=tmp_path / "leeds_1km_10m.tif", progress=False)
    elapsed = time.perf_counter() - t0
    # The tiles are band-interleaved: without parallel range reads (GDAL_NUM_THREADS) one block
    # costs 64 sequential HTTP requests (~50 s). With them it is a few seconds.
    assert elapsed < 20, f"1 km2 download took {elapsed:.0f} s"
    r = EmbeddingRaster.from_path(p)
    v = r.sample(1000)
    assert r.grid.crs == "EPSG:27700" and r.n_bands == 64
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=0.02)
