import numpy as np
import pytest
from rasterio.windows import Window

from embedding_explorer.grid import BNG, Grid
from embedding_explorer.store import (
    EmbeddingRaster,
    EmbeddingWriter,
    embedding_path,
    is_complete,
    list_downloaded,
    metadata_path,
)
from helpers import make_raster

G = Grid(BNG, 10, 400000, 431000, 6, 5)
DATA = np.arange(4 * 5 * 6, dtype=np.int8).reshape(4, 5, 6)
DATA[:, 0, 0] = -128
DATA[:, 4, 5] = -128  # two nodata pixels
BANDS = ["F0", "F1", "F2", "F3"]


def test_writer_roundtrip(tmp_data_dir):
    r = make_raster("t", DATA, G)
    assert is_complete(r.path) and r.grid == G and r.n_bands == 4
    assert np.array_equal(r.read_stored(), DATA)
    assert r.meta["band_names"] == BANDS and r.meta["source"] == "fake"


def test_unwritten_blocks_read_as_nodata(tmp_data_dir):
    p = embedding_path("fake", 2025, "u", 10)
    with EmbeddingWriter(p, G, band_names=BANDS, dtype="int8", nodata=-128,
                         metadata={"source": "fake", "year": 2025, "area": "u", "resolution": 10}) as w:
        w.write(Window(0, 0, 2, 2), DATA[:, :2, :2])
    out = EmbeddingRaster.from_path(p).read_stored()
    assert (out[:, 3:, 3:] == -128).all()


def test_writer_failure_leaves_nothing(tmp_data_dir):
    p = embedding_path("fake", 2025, "v", 10)
    with pytest.raises(RuntimeError):
        with EmbeddingWriter(p, G, band_names=BANDS, dtype="int8", nodata=-128,
                             metadata={"source": "fake"}) as w:
            w.write(Window(0, 0, 6, 5), DATA)
            raise RuntimeError("network died")
    assert not p.exists() and not metadata_path(p).exists() and not list(p.parent.glob("*.partial*"))


def test_iter_strips_row_major(tmp_data_dir):
    r = make_raster("t", DATA, G)
    vecs = np.concatenate([v for _, v, _ in r.iter_strips(rows=2)])
    valid = (DATA != -128).all(0)
    assert np.allclose(vecs, DATA[:, valid].T / 100)


def test_load_valid_positions(tmp_data_dir):
    e = make_raster("t", DATA, G).load_valid()
    assert e.vectors.shape == (28, 4)
    assert e.positions(np.array([0, 0, 4, 9]), np.array([0, 1, 5, 0])).tolist() == [-1, 0, -1, -1]
    assert np.allclose(e.decode_rows(0, 1)[0], DATA[:, 0, 1] / 100)


def test_sample_deterministic_valid_only(tmp_data_dir):
    r = make_raster("t", DATA, G)
    a, b = r.sample(5, seed=1), r.sample(5, seed=1)
    assert np.array_equal(a, b) and a.shape == (5, 4) and (a > -1.28).all()
    assert r.sample(1000).shape == (28, 4)


def test_open_missing_is_helpful(tmp_data_dir):
    with pytest.raises(FileNotFoundError, match="Run notebook 01 or copy the data folder"):
        EmbeddingRaster.open("fake", 2025, "nowhere", 10)


def test_list_downloaded(tmp_data_dir):
    make_raster("t", DATA, G)
    df = list_downloaded()
    assert df[["source", "year", "area", "resolution"]].values.tolist() == [["fake", 2025, "t", 10]]


def test_decimated_read_picks_nearest_pixels_without_gdal_resampling(tmp_data_dir, monkeypatch):
    # GDAL's resampled reads take ~100 s on large 64-band pixel-interleaved files (London 10 m) versus
    # ~2 s for a full read, so decimated reads must be built from full-resolution reads.
    import rasterio.io

    data = np.random.default_rng(0).integers(-100, 100, (4, 300, 70)).astype(np.int8)
    r = make_raster("big", data, Grid(BNG, 10, 400000, 433000, 70, 300))
    calls = []
    real_read = rasterio.io.DatasetReader.read
    monkeypatch.setattr(rasterio.io.DatasetReader, "read",
                        lambda self, *a, **k: calls.append(k) or real_read(self, *a, **k))
    out = r.read_stored(out_shape=(100, 20))
    rows = ((np.arange(100) + 0.5) * 300 / 100).astype(int)
    cols = ((np.arange(20) + 0.5) * 70 / 20).astype(int)
    assert np.array_equal(out, data[:, rows][:, :, cols])
    assert calls and not any("out_shape" in k for k in calls)


def test_downloaded_areas_lists_only_complete(tmp_data_dir):
    from embedding_explorer.store import downloaded_areas

    make_raster("t", DATA, G)
    assert downloaded_areas("fake", 2025, [("t", 10), ("missing", 10)]) == [("t", 10)]


def test_committed_notebook_outputs_hide_home_folder():
    # The repo goes to GitHub: committed outputs must not show the owner's account name in paths.
    from pathlib import Path

    text = (Path(__file__).parents[1] / "notebooks" / "01_download_embeddings.ipynb").read_text()
    assert "/Users/" not in text and "/home/" not in text
