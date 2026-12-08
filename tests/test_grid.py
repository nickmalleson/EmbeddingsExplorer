from rasterio.windows import Window

from embedding_explorer.grid import BNG, Grid


def test_from_bounds_snaps_outward():
    g = Grid.from_bounds((413216.4, 422595.2, 446875.9, 450177.7), 10)
    assert g.bounds == (413210.0, 422590.0, 446880.0, 450180.0)
    assert (g.width, g.height) == (3367, 2759) and g.crs == BNG


def test_transform_is_north_up():
    g = Grid(BNG, 10, 0, 1000, 5, 5)
    assert g.transform.e == -10 and g.transform.c == 0 and g.transform.f == 1000


def test_blocks_cover_grid_once():
    g = Grid(BNG, 10, 0, 1300, 250, 130)
    blocks = g.blocks(100)
    assert len(blocks) == 6
    assert sum(w.width * w.height for w in blocks) == 250 * 130
    assert blocks[-1] == Window(200, 100, 50, 30)


def test_rowcol_and_contains():
    g = Grid(BNG, 10, 0, 100, 10, 10)
    assert g.rowcol(5, 95) == (0, 0)
    assert g.rowcol(99.9, 0.1) == (9, 9)
    assert not g.contains(*g.rowcol(-1, 50))


def test_dict_roundtrip():
    g = Grid(BNG, 80, 82640, 657600, 7163, 8153)
    assert Grid.from_dict(g.to_dict()) == g
