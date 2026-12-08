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
