import geopandas as gpd
import numpy as np
import pytest
from pyproj import Transformer
from shapely.geometry import box

from embedding_explorer.grid import BNG, Grid
from embedding_explorer.hex_explorer import HexExplorer
from embedding_explorer.hexes import HexGrid
from helpers import make_raster

G = Grid(BNG, 10, 430000, 434000, 40, 40)
G2 = Grid(BNG, 10, 431000, 434000, 30, 30)
REF = (("a", 10),)
CLICK = (430205, 433795)  # inside a, away from the nodata corner
NODATA = (430010, 433990)  # in a's nodata corner


def _latlon(x, y):
    lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(x, y)
    return lat, lon


def _write_area(tmp_data_dir, name, grid, seed, nodata_corner=False):
    data = np.random.default_rng(seed).integers(-100, 100, (4, grid.height, grid.width)).astype(np.int8)
    if nodata_corner:
        data[:, :5, :5] = -128
    make_raster(name, data, grid)
    (tmp_data_dir / "boundaries").mkdir(exist_ok=True)
    gpd.GeoDataFrame(geometry=[box(*grid.bounds)], crs=27700).to_file(tmp_data_dir / "boundaries" / f"{name}.gpkg")


@pytest.fixture
def hx(tmp_data_dir):
    _write_area(tmp_data_dir, "a", G, 0, nodata_corner=True)
    _write_area(tmp_data_dir, "b", G2, 1)
    return HexExplorer("fake", 2025, areas=(("a", 10), ("b", 10)), area="a", reference=REF,
                       hexgrid=HexGrid(100), use_tile_server=False)


def hex_values(hx, i):
    """Similarity over every pixel of hex i."""
    return hx.similarity[hx.hexes.to_pixels(np.arange(len(hx.hexes)), fill=-1) == i]


def test_opens_with_hex_colours(hx):
    assert hx.current_area == "a" and len(hx.hexes) > 4
    assert hx.rgb_layer in hx.map.layers and "hexes" in hx.controls["hex_info"].value
    assert hx.map.layers[-1] is hx.outline_layer  # outlines drawn on top


def test_click_colours_every_hex(hx):
    hx.handle_click(*_latlon(*CLICK))
    i = hx.hexes.index_at(*CLICK)
    np.testing.assert_allclose(hex_values(hx, i), 1, atol=1e-5)
    assert hx.similarity_layer in hx.map.layers and hx.map.layers[-1] is hx.outline_layer
    assert f"hex {hx.hexes.ids[i]}" in hx.readout.value


def test_click_without_data_keeps_layer(hx):
    hx.handle_click(*_latlon(*CLICK))
    layer = hx.similarity_layer
    hx.handle_click(*_latlon(*NODATA))
    assert hx.similarity_layer is layer and "No embedding data here" in hx.readout.value


def test_set_hex_size_recomputes_and_keeps_click(hx):
    hx.handle_click(*_latlon(*CLICK))
    n = len(hx.hexes)
    hx.handle_click(*_latlon(*NODATA))  # an unsuccessful click is not remembered
    hx.set_hex_size(200)
    assert hx.hexgrid.size == 200 and len(hx.hexes) < n and hx.controls["hex_size"].value == 200
    np.testing.assert_allclose(hex_values(hx, hx.hexes.index_at(*CLICK)), 1, atol=1e-5)


@pytest.mark.parametrize("typed, used", [(1025, 1024), (0, 30), (-5, 30), (100000, 65472)])
def test_widget_snaps_invalid_sizes(hx, typed, used):
    hx.controls["hex_size"].value = typed
    assert hx.hexgrid.size == used and hx.controls["hex_size"].value == used
    assert f"using {used} m" in hx.controls["hex_info"].value


def test_valid_size_has_no_note(hx):
    hx.controls["hex_size"].value = 1025
    hx.controls["hex_size"].value = 200
    assert hx.hexgrid.size == 200 and "using" not in hx.controls["hex_info"].value


def test_switch_area_rebuilds_hexes_and_forgets_click(hx):
    hx.handle_click(*_latlon(*CLICK))
    hx.select_area("b")
    assert hx.hexes.grid == hx.loaded.grid == G2 and hx.similarity is None and hx._last_click is None


def test_outlines_toggle(hx):
    hx.controls["show_outlines"].value = True
    assert hx.outline_layer.opacity == hx.controls["outline_opacity"].value
    hx.controls["show_outlines"].value = False
    assert hx.outline_layer.opacity == 0


def test_old_hex_files_are_deleted(hx, tmp_data_dir):
    for size in (200, 150, 300):
        hx.set_hex_size(size)
    hx.set_colours("pca", "self")
    assert len(list((tmp_data_dir / "derived" / "fake" / "2025" / "hexes").glob("*.tif"))) == 2  # colours + outlines


def test_colour_label_explains_hexes(hx):
    hx.set_colours("pca", "self")
    label = hx.controls["colour_label"].value
    assert "not comparable" in label and "mean embedding of its pixels" in label


def test_show_has_hex_controls_not_radius(hx):
    def widgets(w):
        yield w
        for child in getattr(w, "children", ()):
            yield from widgets(child)

    shown = list(widgets(hx.show()))
    assert hx.controls["hex_size"] in shown and hx.controls["show_outlines"] in shown
    assert hx.controls["radius"] not in shown
