import geopandas as gpd
import numpy as np
import pytest
from pyproj import Transformer
from shapely.geometry import box

from embedding_explorer.explore import Explorer, colourbar_html, overlay_from_raster
from embedding_explorer.grid import BNG, Grid
from helpers import make_raster

G = Grid(BNG, 10, 430000, 434000, 40, 40)
REF = (("a", 10),)


@pytest.fixture
def ex(tmp_data_dir):
    rng = np.random.default_rng(2)
    make_raster("a", rng.integers(-100, 100, (4, 40, 40)).astype(np.int8), G)
    (tmp_data_dir / "boundaries").mkdir(exist_ok=True)
    gpd.GeoDataFrame(geometry=[box(*G.bounds)], crs=27700).to_file(tmp_data_dir / "boundaries" / "a.gpkg")
    return Explorer("fake", 2025, areas=(("a", 10), ("b", 10)), reference=REF, use_tile_server=False)


def _latlon(x, y):
    lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(x, y)
    return lat, lon


def test_only_present_areas_offered(ex):
    assert [v for _, v in ex.controls["area"].options] == ["a"]


def test_click_inside_adds_similarity_layer(ex):
    ex.handle_click(*_latlon(430205, 433795))
    assert ex.similarity_layer in ex.map.layers
    assert np.nanmax(ex.similarity) == pytest.approx(1.0, abs=1e-5)


def test_click_outside_keeps_previous_layer_and_says_why(ex):
    ex.handle_click(*_latlon(430205, 433795))
    layer = ex.similarity_layer
    ex.handle_click(*_latlon(300000, 300000))
    assert ex.similarity_layer is layer and layer in ex.map.layers
    assert "No embedding data here" in ex.readout.value


def test_no_areas_raises(tmp_data_dir):
    with pytest.raises(FileNotFoundError, match="notebook 01"):
        Explorer("fake", 2025, areas=(("zz", 10),), reference=REF, use_tile_server=False)


def test_colour_mode_label(ex):
    ex.set_colours("pca", "self")
    assert "not comparable" in ex.controls["colour_label"].value


def test_colourbar_html():
    h = colourbar_html("magma", 0.2, 0.9, "similarity")
    assert "linear-gradient" in h and "0.2" in h and "0.9" in h


def test_overlay_bounds_cover_raster(ex):
    o = overlay_from_raster(ex.rgb_path)
    (s, w), (n, e) = o.bounds
    lat_c, lon_c = _latlon((G.bounds[0] + G.bounds[2]) / 2, (G.bounds[1] + G.bounds[3]) / 2)
    assert s < lat_c < n and w < lon_c < e and o.url.startswith("data:image/png;base64,")


def test_view_for_bounds_fits_area():
    from embedding_explorer.explore import view_for_bounds

    (lat, lon), z = view_for_bounds(-6.4, 49.9, 1.8, 55.8)  # England
    assert z == 6 and 49.9 < lat < 55.8 and -6.4 < lon < 1.8
    assert view_for_bounds(-1.80, 53.70, -1.29, 53.95)[1] == 11  # Leeds


def test_switching_area_drops_old_similarity(ex, tmp_data_dir):
    # Review I2: after switching area, moving the Sim. range slider brought back the old area's layer.
    g2 = Grid(BNG, 10, 440000, 434000, 30, 30)
    make_raster("b", np.random.default_rng(3).integers(-100, 100, (4, 30, 30)).astype(np.int8), g2)
    gpd.GeoDataFrame(geometry=[box(*g2.bounds)], crs=27700).to_file(tmp_data_dir / "boundaries" / "b.gpkg")
    ex2 = Explorer("fake", 2025, areas=(("a", 10), ("b", 10)), reference=REF, use_tile_server=False)
    ex2.handle_click(*_latlon(430205, 433795))
    old_file = ex2._sim_file
    ex2.select_area("b")
    ex2.controls["sim_range"].value = (0.1, 0.9)
    assert ex2.similarity_layer is None and ex2.marker not in ex2.map.layers
    assert not old_file.exists()


def test_notebook_02_keeps_shared_colours_fixed():
    # Review I1: adding an area to AREAS must not refit the shared colours (spec 13.1), and a machine
    # with only some areas must still use the copied reducer.
    import json
    from pathlib import Path

    nb = json.loads((Path(__file__).parents[1] / "notebooks" / "02_explore_embeddings.ipynb").read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "REFERENCE = " in src and "reference=AREAS" not in src
    assert src.count("reference=REFERENCE") >= 2  # get_reducer and Explorer
    assert "downloaded_areas(" in src  # only areas on disk are processed


G2 = Grid(BNG, 10, 431000, 434000, 30, 30)


def _write_area(tmp_data_dir, name, grid, seed):
    rng = np.random.default_rng(seed)
    make_raster(name, rng.integers(-100, 100, (4, grid.height, grid.width)).astype(np.int8), grid)
    (tmp_data_dir / "boundaries").mkdir(exist_ok=True)
    gpd.GeoDataFrame(geometry=[box(*grid.bounds)], crs=27700).to_file(tmp_data_dir / "boundaries" / f"{name}.gpkg")


def test_start_area_option(tmp_data_dir):
    _write_area(tmp_data_dir, "a", G, 2)
    _write_area(tmp_data_dir, "b", G2, 3)
    ex2 = Explorer("fake", 2025, areas=(("a", 10), ("b", 10)), reference=REF, use_tile_server=False, area="b")
    assert ex2.current_area == "b" and ex2.controls["area"].value == "b"


def test_missing_start_area_falls_back_with_notice(tmp_data_dir):
    _write_area(tmp_data_dir, "a", G, 2)
    ex = Explorer("fake", 2025, areas=(("a", 10),), reference=REF, use_tile_server=False, area="zz")
    assert ex.current_area == "a" and "not on this computer" in ex.readout.value
