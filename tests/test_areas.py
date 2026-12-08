import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from embedding_explorer import areas
from embedding_explorer.areas import area_from_bbox, get_area


def test_area_from_bbox_mask(tmp_data_dir):
    a = area_from_bbox("t", (-1.56, 53.79, -1.54, 53.81))
    g = a.grid(10)
    m = a.mask(g)
    assert m.shape == g.shape and m.dtype == bool and 0.9 < m.mean() <= 1.0
    assert get_area("t").label == "t"  # saved to the cache


def test_mask_window_matches_full(tmp_data_dir):
    a = area_from_bbox("t", (-1.56, 53.79, -1.54, 53.81))
    g = a.grid(10)
    w = g.blocks(64)[3]
    full = a.mask(g)
    assert np.array_equal(
        a.mask(g, w), full[w.row_off : w.row_off + w.height, w.col_off : w.col_off + w.width]
    )


def test_get_area_uses_cache(tmp_data_dir, monkeypatch):
    (tmp_data_dir / "boundaries").mkdir(parents=True)
    gpd.GeoDataFrame(geometry=[box(420000, 430000, 430000, 440000)], crs=27700).to_file(
        tmp_data_dir / "boundaries" / "leeds.gpkg"
    )
    monkeypatch.setattr(areas, "_fetch_ons", lambda spec: pytest.fail("should use the cache"))
    a = get_area("leeds")
    assert a.label == "Leeds" and a.boundary.crs.to_epsg() == 27700


def test_unknown_area_raises(tmp_data_dir):
    with pytest.raises(KeyError, match="england"):
        get_area("narnia")


@pytest.mark.network
def test_get_area_leeds_from_ons(tmp_data_dir):
    a = get_area("leeds")
    assert abs(a.boundary.area.sum() / 1e6 - 552) < 5
    assert (tmp_data_dir / "boundaries" / "leeds.gpkg").exists()
