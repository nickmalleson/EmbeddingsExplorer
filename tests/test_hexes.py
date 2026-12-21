import matplotlib

matplotlib.use("Agg")

import beahiv
import numpy as np
import pandas as pd
import pytest
from beahiv import Measure, Orientation

from embedding_explorer.grid import BNG, Grid
from embedding_explorer.hexes import HexGrid, aggregate, hex_raster_path, min_size, nearest_valid_size, plot_hexes
from helpers import make_raster

G = Grid(BNG, 10, 430000, 434000, 40, 40)  # 400 m square
HG = HexGrid(100)  # 100 m across, edge to edge, flat


@pytest.fixture
def emb(tmp_data_dir):
    data = np.random.default_rng(0).integers(-100, 100, (4, 40, 40)).astype(np.int8)
    data[:, :5, :5] = -128  # nodata corner
    return make_raster("a", data, G).load_valid()


def test_hexgrid_default_is_safer_streets_grid():
    hg = HexGrid()
    assert (hg.size, hg.measure, hg.orientation) == (350, Measure.EDGE_TO_EDGE, Orientation.FLAT)
    assert hg.key == "bh350eef" and hg.area_km2 == pytest.approx(0.1061, abs=1e-4) and hg.across_m == 350
    assert hg.label == "350 m hexes (edge to edge, flat-topped)"


def test_hexgrid_edge_length_measure():
    hg = HexGrid(200, Measure.EDGE_LENGTH, Orientation.POINTY)
    assert hg.key == "bh200elp" and hg.across_m == pytest.approx(200 * 3**0.5)


def test_hexgrid_rejects_invalid_size():
    with pytest.raises(ValueError, match="1024"):
        HexGrid(1025)


@pytest.mark.parametrize("size, expected", [(350, 350), (2.4, 6), (1025, 1024), (1027, 1028), (14500, 14496),
                                            (10**6, 65472)])
def test_nearest_valid_size(size, expected):
    assert nearest_valid_size(size, Measure.EDGE_TO_EDGE) == expected
    beahiv.encode(0, 0, size=expected, measure=Measure.EDGE_TO_EDGE)  # BEAHIV accepts it
    assert nearest_valid_size(1, Measure.EDGE_LENGTH) == 3


def test_min_size_is_three_pixels_across():
    assert min_size(10, Measure.EDGE_TO_EDGE) == 30 and min_size(80, Measure.EDGE_TO_EDGE) == 240
    assert min_size(10, Measure.EDGE_LENGTH) == 18  # 18·√3 ≈ 31 m across


def test_hexgrid_cells_are_beahiv_ids():
    hg = HexGrid()
    assert hg.cells(530034.0, 180381.0) == beahiv.bng_to_cell(530034, 180381, size=350,
                                                              measure=Measure.EDGE_TO_EDGE)


def test_aggregate_matches_direct_calculation(emb):
    hexes = aggregate(emb, HG)
    rows, cols = np.nonzero(emb.valid)
    ids = beahiv.bng_to_cell(G.xmin + (cols + .5) * 10, G.ymax - (rows + .5) * 10, size=100,
                             measure=Measure.EDGE_TO_EDGE, orientation=Orientation.FLAT)
    means = pd.DataFrame(emb.source.decode(emb.vectors)).groupby(ids).mean()
    expected = means.to_numpy() / np.linalg.norm(means.to_numpy(), axis=1, keepdims=True)
    assert np.array_equal(hexes.ids, means.index.to_numpy())
    np.testing.assert_allclose(hexes.vectors, expected, atol=1e-5)
    assert hexes.vectors.dtype == np.float32
    assert np.array_equal(hexes.ids[hexes.pixel_hex], ids)
    assert hexes.counts.sum() == emb.valid.sum() == len(hexes.pixel_hex)


def test_aggregate_chunk_size_does_not_matter(emb):
    a, b = aggregate(emb, HG), aggregate(emb, HG, chunk=37)
    assert np.array_equal(a.pixel_hex, b.pixel_hex)
    np.testing.assert_allclose(a.vectors, b.vectors, atol=1e-6)


def test_to_pixels_and_index_at(emb):
    hexes = aggregate(emb, HG)
    img = hexes.to_pixels(np.arange(len(hexes), dtype=np.float32))
    assert np.isnan(img[0, 0]) and img[20, 20] == hexes.index_at(*G.xy(20, 20))
    assert hexes.index_at(*G.xy(0, 0)) is None and hexes.index_at(G.xmin - 50, G.ymax + 50) is None
    rgb = hexes.to_pixels(np.zeros((len(hexes), 3), np.uint8), fill=0)
    assert rgb.shape == (40, 40, 3) and rgb.dtype == np.uint8


def test_similarity_to_itself_is_one(emb):
    s = aggregate(emb, HG).similarity(3)
    assert s[3] == pytest.approx(1, abs=1e-5) and s.max() <= 1 + 1e-5 and s.dtype == np.float32


def test_rgba_and_outlines(emb):
    hexes = aggregate(emb, HG)
    rgba = hexes.rgba(np.full((len(hexes), 3), 7, np.uint8))
    assert rgba.shape == (4, 40, 40) and np.array_equal(rgba[3] == 255, emb.valid)
    edge = hexes.outline_rgba()[3] == 255
    idx = hexes.to_pixels(np.arange(len(hexes)), fill=-1)
    assert edge.any() and not edge[~emb.valid].any()
    for r, c in zip(*np.nonzero(edge)):
        assert ((c + 1 < 40 and idx[r, c + 1] not in (-1, idx[r, c]))
                or (r + 1 < 40 and idx[r + 1, c] not in (-1, idx[r, c])))


def test_geodataframe_and_plot(emb):
    hexes = aggregate(emb, HG)
    gdf = hexes.geodataframe()
    assert list(gdf.columns) == ["hex_id", "n_pixels", "geometry"] and gdf.crs.to_epsg() == 27700
    assert gdf.area.round(3).nunique() == 1  # equal area
    assert plot_hexes(hexes, np.zeros((len(hexes), 3), np.uint8)).collections


def test_summary_mentions_count_and_size(emb):
    s = aggregate(emb, HG).summary()
    assert "hexes" in s and "100 m across" in s


def test_hex_raster_path(tmp_data_dir):
    p = hex_raster_path("fake", 2025, "a", 10, "bh100eef_x_1")
    assert p == tmp_data_dir / "derived" / "fake" / "2025" / "hexes" / "a_10m_bh100eef_x_1.tif"


def test_plot_hexes_draws_an_image_when_there_are_too_many_hexes(emb):
    hexes = aggregate(emb, HG)
    ax = plot_hexes(hexes, np.zeros((len(hexes), 3), np.uint8), max_polygons=len(hexes) - 1)
    assert ax.images and not ax.collections
