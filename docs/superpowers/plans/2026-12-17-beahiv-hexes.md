# BEAHIV Hexes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A "Hexes (BEAHIV)" section in notebook 02: embeddings averaged into BEAHIV hexes for an area of choice
(default London), shown as a static pixels-vs-hexes map and in a hex version of the interactive explorer whose hex
size can be changed on the fly.

**Architecture:** A new `hexes.py` aggregates the in-memory pixel embeddings (`LoadedEmbeddings`) into hexes with
`beahiv.bng_to_cell` on pixel centres, and keeps a pixel→hex index so per-hex values (colours, similarities, outlines)
can be painted back onto the area's pixel grid. `HexExplorer` subclasses the existing `Explorer` through a few new
hooks, so tile serving, layers, controls and the hover readout are reused unchanged.

**Tech Stack:** Python 3.13, beahiv (git, pinned), numpy, scipy.sparse, geopandas, rasterio, ipyleaflet/ipywidgets,
localtileserver, matplotlib, pytest.

**Spec:** `docs/superpowers/specs/2026-12-17-beahiv-hexes-design.md`

## Global Constraints

- Develop and test in the temporary env **`ee-hexes-tmp`** (Python 3.13, already created with beahiv and this repo
  `-e` installed): `PY=/opt/anaconda3/envs/ee-hexes-tmp/bin/python`, run from `/Users/geonsm/gp/EmbeddingExplorer`.
  The user's env `embedding-explorer` is recreated only in Task 7.
- beahiv requirement, verbatim: `beahiv @ git+https://github.com/safer-streets/beahiv@766808b4f83a951dc5ddd38fce341e9a1316aaa9`.
- Default grid = Safer Streets `bh350eef`: `size=350`, `Measure.EDGE_TO_EDGE`, `Orientation.FLAT`.
- Cell ids come only from `beahiv` functions; never re-implement its maths.
- A hex's vector = mean of its pixels' **decoded** vectors, re-normalised to unit length.
- No caching of aggregation. Display GeoTIFFs go under `derived/<source>/<year>/hexes/` and are deleted when replaced.
- The pixel `Explorer` must behave exactly as before: every existing test passes unmodified.
- Must run on a 16 GB Mac: never decode a whole 10 m area to float32 at once (chunked).
- Git: branch `beahiv-hexes`; commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
  (second `-m`); **no push**.
- Notebook 02 is committed with outputs cleared; a markdown cell explains each step; code is commented.

## Review Focus

1. **Typed hex size BEAHIV rejects or that is too small** (1025, 0, −5, 100000): snapped to a valid size of at least
   3 pixels across, the widget shows the size used, a notice says why, no traceback. → Task 5
   `test_widget_snaps_invalid_sizes` (backed by Task 2 `test_nearest_valid_size`).
2. **Changing size after a click**: the similarity is recomputed for the same spot at the new size. After a later
   click with no data, the last *successful* click is used. → Task 5 `test_set_hex_size_recomputes_and_keeps_click`.
3. **Switching area in the hex explorer**: hexes are rebuilt for the new area, and there's no stale similarity or remembered click.
   → Task 5 `test_switch_area_rebuilds_hexes_and_forgets_click`.
4. **`HEX_AREA` not downloaded on this computer**: the explorer opens the first downloaded area with a notice, and the static cell
   prints a message instead of raising `KeyError`. → Task 4 `test_missing_start_area_falls_back_with_notice`; Task 6 guard.
5. **Repeated size/colour changes**: old hex GeoTIFFs don't pile up in `derived/`. → Task 5 `test_old_hex_files_are_deleted`.

---

## File structure

```
environment.yml, pyproject.toml            # Python 3.13 + beahiv (Task 1)
src/embedding_explorer/hexes.py            # NEW: HexGrid, sizes, aggregate, HexEmbeddings, plot_hexes (Task 2)
src/embedding_explorer/reduce.py           # + write_rgba_raster, plot_rgb_raster (Task 3)
src/embedding_explorer/explore.py          # Explorer hooks, area= start option (Task 4)
src/embedding_explorer/hex_explorer.py     # NEW: HexExplorer(Explorer) (Task 5)
notebooks/02_explore_embeddings.ipynb, README.md                     (Task 6)
tests/test_hexes.py (new), tests/test_reduce.py, tests/test_explore.py, tests/test_hex_explorer.py (new)
```

---

### Task 1: Python 3.13 and beahiv

**Files:** Modify `environment.yml`, `pyproject.toml`

**Interfaces:** Produces: `import beahiv` works in `ee-hexes-tmp` and (after Task 7) `embedding-explorer`.

- [ ] **Step 1:** In `environment.yml` set `python=3.13`, update the header comment (only Python is pinned; beahiv is
  pinned to a commit because its id layout has changed between versions), and add the beahiv requirement line above
  after `- -e .` in the `pip:` list, with a comment: BEAHIV hex grid, not on PyPI.
- [ ] **Step 2:** In `pyproject.toml` set `requires-python = ">=3.13"`.
- [ ] **Step 3: Verify the temp env has the pinned beahiv, and the existing suite passes on 3.13**

Run: `$PY -c "import sys, beahiv; print(sys.version_info[:2], beahiv.bng_to_cell(530034, 180381, size=350, measure=beahiv.Measure.EDGE_TO_EDGE))" && $PY -m pytest -q`
Expected: `(3, 13)` and an integer id; all tests pass (same count as on 3.12).

- [ ] **Step 4: Commit** `git add environment.yml pyproject.toml docs/superpowers && git commit -m "Move to Python 3.13 and add BEAHIV (hex grid)" -m "Co-Authored-By: ..."`
  (includes the spec and this plan).

---

### Task 2: `hexes.py`, aggregating pixels into hexes

**Files:** Create `src/embedding_explorer/hexes.py`, `tests/test_hexes.py`

**Interfaces:**
- Consumes: `store.LoadedEmbeddings` (`vectors`, `valid`, `grid`, `source`, `decode_rows(start, stop)`), `grid.Grid`, `config.data_dir`.
- Produces:
  - `nearest_valid_size(size: float, measure: Measure = Measure.EDGE_LENGTH) -> int`
  - `min_size(resolution: float, measure: Measure) -> int`: the smallest valid size at least 3 pixels across.
  - `@dataclass(frozen=True) HexGrid(size: int = 350, measure: Measure = Measure.EDGE_TO_EDGE, orientation: Orientation = Orientation.FLAT)`
    with `across_m: float`, `area_km2: float`, `key: str` (`"bh350eef"`, Safer Streets naming `bh{size}{el|ee}{f|p}`),
    `label: str` (e.g. `"350 m hexes (edge to edge, flat-topped)"`), `cells(x, y)` (→ `beahiv.bng_to_cell`, scalar or array).
    `__post_init__` raises `ValueError` naming the nearest valid size if `size` is not valid.
  - `aggregate(emb: LoadedEmbeddings, hexgrid: HexGrid, chunk: int = 2_000_000) -> HexEmbeddings`
  - `@dataclass HexEmbeddings(hexgrid, ids, vectors, counts, pixel_hex, valid, grid)`: `ids` (n,) int64, sorted;
    `vectors` (n, bands) float32, unit length; `counts` (n,) int64; `pixel_hex` (n_valid,) int32, a hex index per
    valid pixel in `LoadedEmbeddings` (row-major) order; `valid` (h, w) bool; `grid` Grid. Methods:
    `__len__`, `to_pixels(values, fill=np.nan) -> ndarray` ((n,) or (n, k) → (h, w) or (h, w, k), dtype of `values`),
    `index_at(x, y) -> int | None` (hex of the pixel containing the point; None outside the grid or on a nodata pixel),
    `similarity(i) -> (n,) float32`, `rgba(rgb: (n, 3) uint8) -> (4, h, w) uint8` (alpha 255 on valid pixels),
    `outline_rgba(colour=(255, 255, 255)) -> (4, h, w) uint8` (alpha 255 on valid pixels whose right or lower valid
    neighbour is in another hex), `geodataframe() -> GeoDataFrame` (columns `hex_id, n_pixels, geometry`, EPSG:27700,
    polygons from `beahiv.cell_polygons`), `summary() -> str` (e.g. `"15,395 hexes, 350 m across (0.106 km² each), 1,022 pixels each on average"`).
  - `hex_raster_path(source: str, year: int, area: str, resolution: float, tag: str) -> Path` = `data_dir()/"derived"/source/str(year)/"hexes"/f"{area}_{resolution:g}m_{tag}.tif"`
  - `plot_hexes(hexes, rgb, ax=None, boundary=None, title=None) -> Axes`: `geodataframe().plot(color=rgb/255, linewidth=0)`, with the boundary outlined and the axes off.

- [ ] **Step 1: Write the failing tests** (`matplotlib.use("Agg")` at the top, as in `test_reduce.py`)

```python
G = Grid(BNG, 10, 430000, 434000, 40, 40)   # 400 m square
HG = HexGrid(100)                           # 100 m across, edge to edge, flat

@pytest.fixture
def emb(tmp_data_dir):
    data = np.random.default_rng(0).integers(-100, 100, (4, 40, 40)).astype(np.int8)
    data[:, :5, :5] = -128                  # nodata corner
    return make_raster("a", data, G).load_valid()

def test_hexgrid_default_is_safer_streets_grid():
    hg = HexGrid()
    assert (hg.size, hg.measure, hg.orientation) == (350, Measure.EDGE_TO_EDGE, Orientation.FLAT)
    assert hg.key == "bh350eef" and hg.area_km2 == pytest.approx(0.1061, abs=1e-4) and hg.across_m == 350

def test_hexgrid_rejects_invalid_size():
    with pytest.raises(ValueError, match="1024"):
        HexGrid(1025)

@pytest.mark.parametrize("size, expected", [(350, 350), (2.4, 6), (1025, 1024), (1027, 1028), (14500, 14496), (10**6, 65472)])
def test_nearest_valid_size(size, expected):
    assert nearest_valid_size(size, Measure.EDGE_TO_EDGE) == expected
    beahiv.encode(0, 0, size=expected, measure=Measure.EDGE_TO_EDGE)       # BEAHIV accepts it
    assert nearest_valid_size(1, Measure.EDGE_LENGTH) == 3

def test_min_size_is_three_pixels_across():
    assert min_size(10, Measure.EDGE_TO_EDGE) == 30 and min_size(80, Measure.EDGE_TO_EDGE) == 240
    assert min_size(10, Measure.EDGE_LENGTH) == 18                          # 18·√3 ≈ 31 m across

def test_aggregate_matches_direct_calculation(emb):
    hexes = aggregate(emb, HG)
    rows, cols = np.nonzero(emb.valid)
    ids = beahiv.bng_to_cell(G.xmin + (cols + .5) * 10, G.ymax - (rows + .5) * 10, size=100,
                             measure=Measure.EDGE_TO_EDGE, orientation=Orientation.FLAT)
    means = pd.DataFrame(emb.source.decode(emb.vectors)).groupby(ids).mean()
    expected = means.to_numpy() / np.linalg.norm(means.to_numpy(), axis=1, keepdims=True)
    assert np.array_equal(hexes.ids, means.index.to_numpy())
    np.testing.assert_allclose(hexes.vectors, expected, atol=1e-5)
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
    assert s[3] == pytest.approx(1, abs=1e-5) and s.max() <= 1 + 1e-5

def test_rgba_and_outlines(emb):
    hexes = aggregate(emb, HG)
    rgba = hexes.rgba(np.full((len(hexes), 3), 7, np.uint8))
    assert rgba.shape == (4, 40, 40) and np.array_equal(rgba[3] == 255, emb.valid)
    edge = hexes.outline_rgba()[3] == 255
    idx = hexes.to_pixels(np.arange(len(hexes)), fill=-1)
    assert edge.any() and not edge[~emb.valid].any()
    for r, c in zip(*np.nonzero(edge)):
        assert (c + 1 < 40 and idx[r, c + 1] not in (-1, idx[r, c])) or (r + 1 < 40 and idx[r + 1, c] not in (-1, idx[r, c]))

def test_geodataframe_and_plot(emb):
    hexes = aggregate(emb, HG)
    gdf = hexes.geodataframe()
    assert list(gdf.columns) == ["hex_id", "n_pixels", "geometry"] and gdf.crs.to_epsg() == 27700
    assert gdf.area.round(3).nunique() == 1                                 # equal area
    assert plot_hexes(hexes, np.zeros((len(hexes), 3), np.uint8)).collections

def test_summary_mentions_count_and_size(emb):
    s = aggregate(emb, HG).summary()
    assert "hexes" in s and "100 m across" in s
```

- [ ] **Step 2: Run** `$PY -m pytest tests/test_hexes.py -q`. Expected: FAIL (`ModuleNotFoundError: embedding_explorer.hexes`).
- [ ] **Step 3: Implement `hexes.py`.** Sizes: up to 1,023 m, any whole metre ≥ 3 (EDGE_LENGTH) or ≥ 6 (EDGE_TO_EDGE).
  Above that, round to a multiple of `2 ** (bit_length − 10)`, capped at 65,472. `min_size` = the nearest valid size
  ≥ `ceil(3·res / (1 if EDGE_TO_EDGE else √3))`. `aggregate`:

```python
# per chunk of valid pixels (row-major, matching emb.vectors): pixel centres from np.nonzero(emb.valid)
#   x = grid.xmin + (col + 0.5) * res,  y = grid.ymax - (row + 0.5) * res  ->  hexgrid.cells(x, y)
# ids, inverse = np.unique(cell_ids, return_inverse=True); pixel_hex = inverse.astype(int32)
# sums (n_hex, bands) float64 += scipy.sparse.csr_matrix((ones, (inv_chunk, arange)), (n_hex, len)) @ emb.decode_rows(a, b)
# counts = bincount(pixel_hex); vectors = sums / counts; vectors /= max(norm, 1e-12)  -> float32
```
  Compute the centres per chunk rather than for the whole mask, so London needs at most a few hundred MB extra.

- [ ] **Step 4: Run** `$PY -m pytest tests/test_hexes.py -q`. Expected: all pass.
- [ ] **Step 5: Commit** `git add src/embedding_explorer/hexes.py tests/test_hexes.py && git commit -m "Aggregate pixel embeddings into BEAHIV hexes" -m "Co-Authored-By: ..."`

---

### Task 3: RGBA writer and static RGB plot in `reduce.py`

**Files:** Modify `src/embedding_explorer/reduce.py`, `tests/test_reduce.py`, and notebook 02 cell 8 (static previews)

**Interfaces:**
- Produces: `write_rgba_raster(rgba: np.ndarray, grid: Grid, path: Path) -> Path`: (4, h, w) uint8, the same GeoTIFF
  profile and overviews as `write_rgb_raster` (shared through a private `_rgba_profile(grid)` and an overview helper),
  written to `.partial` then renamed. `plot_rgb_raster(path, ax=None, boundary=None, title=None, max_size=1500) -> Axes`:
  the notebook's current preview code (decimated read using the overviews, `imshow` with the extent, boundary, axes off).

- [ ] **Step 1: Write failing tests** in `tests/test_reduce.py`:

```python
def test_write_rgba_raster_round_trips(tmp_data_dir):
    g = Grid(BNG, 10, 0, 640, 64, 64)
    rgba = np.random.default_rng(0).integers(0, 256, (4, 64, 64)).astype(np.uint8)
    p = write_rgba_raster(rgba, g, tmp_data_dir / "x.tif")
    with rasterio.open(p) as src:
        assert np.array_equal(src.read(), rgba) and src.overviews(1) and src.transform == g.transform
    assert not list(tmp_data_dir.glob("*.partial"))

def test_plot_rgb_raster_returns_axes(tmp_data_dir):
    g = Grid(BNG, 10, 0, 640, 64, 64)
    p = write_rgba_raster(np.full((4, 64, 64), 255, np.uint8), g, tmp_data_dir / "y.tif")
    assert plot_rgb_raster(p).images
```

- [ ] **Step 2: Run** `$PY -m pytest tests/test_reduce.py -q`. Expected: the 2 new tests FAIL (ImportError).
- [ ] **Step 3: Implement** both functions, and refactor `write_rgb_raster` to share the profile and overview helpers.
  Replace notebook 02 cell 8's loop body with `plot_rgb_raster(rgb_files[name], ax=ax, boundary=get_area(name).boundary, title=...)`
  (edit the cell's source with a short `nbformat` script; keep cell ids; outputs stay empty).
- [ ] **Step 4: Run** `$PY -m pytest -q`. Expected: all pass, including the existing `test_write_rgb_raster`.
- [ ] **Step 5: Commit** `git commit -am "Add RGBA raster writer and static RGB plot helper" -m "Co-Authored-By: ..."`

---

### Task 4: Hooks in `Explorer` (no behaviour change)

**Files:** Modify `src/embedding_explorer/explore.py`, `tests/test_explore.py`

**Interfaces:**
- Produces (for Task 5):
  - `Explorer.__init__(..., colormap="magma", area: str | None = None)`: start on `area` if downloaded. If it isn't,
    start on the first downloaded area with the notice `"<i>{label} is not on this computer; showing {first label} instead.</i>"`.
  - `CLICK_PROMPT: ClassVar[str] = "click the map to see how similar every place is to the clicked spot."` (used in the `select_area` status).
  - `_after_load(self) -> None`: no-op. Called in `select_area` right after `self.loaded` is set, before `_show_rgb()`.
  - `_colour_file(self, reducer_name: str, reducer: Reducer) -> Path`: the current "rgb_path, write if missing" body of `_show_rgb`.
  - `_click_similarity(self, x: float, y: float) -> tuple[np.ndarray, str] | None`: (per-pixel similarity (h, w)
    float32, readout suffix such as `" (mean of 50 m radius)"` or `""`). None where there's no data. `handle_click` uses it.

- [ ] **Step 1: Write failing tests** (a fixture variant that also writes area `"b"` on
  `Grid(BNG, 10, 431000, 434000, 30, 30)` with its boundary gpkg):

```python
def test_start_area_option(ex2):            # ex2 = Explorer(..., areas=(("a",10),("b",10)), area="b", ...)
    assert ex2.current_area == "b" and ex2.controls["area"].value == "b"

def test_missing_start_area_falls_back_with_notice(tmp_data_dir):   # only "a" written
    ex = Explorer("fake", 2025, areas=(("a", 10),), reference=REF, use_tile_server=False, area="zz")
    assert ex.current_area == "a" and "not on this computer" in ex.readout.value
```

- [ ] **Step 2: Run** `$PY -m pytest tests/test_explore.py -q`. Expected: the 2 new tests FAIL (unexpected keyword `area`).
- [ ] **Step 3: Implement** the hooks by moving the existing code into them. Don't change any behaviour.
- [ ] **Step 4: Run** `$PY -m pytest -q`. Expected: all pass (every old explorer test unmodified).
- [ ] **Step 5: Commit** `git commit -am "Explorer: start-area option and hooks for subclasses" -m "Co-Authored-By: ..."`

---

### Task 5: `HexExplorer`

**Files:** Create `src/embedding_explorer/hex_explorer.py`, `tests/test_hex_explorer.py`

**Interfaces:**
- Consumes: Task 2 (`HexGrid`, `aggregate`, `HexEmbeddings`, `nearest_valid_size`, `min_size`, `hex_raster_path`),
  Task 3 (`write_rgba_raster`), Task 4 hooks, `similarity_path`, `write_similarity_raster`.
- Produces: `HexExplorer(source="alphaearth", year=2025, areas=DEFAULT_REFERENCE, *, area="london", hexgrid=HexGrid(), **explorer_kwargs)`,
  with attributes `hexgrid`, `hexes: HexEmbeddings`, `outline_layer` and `_last_click: tuple[float, float] | None`, and
  the method `set_hex_size(size: float) -> None`. Sizes in notices are written without thousands separators (`1024 m`),
  so the tests can find them.

Behaviour:
- **Controls.** These are added to `controls`: `hex_size` (`W.IntText`, `continuous_update=False`, description `"Hex size (m)"`),
  `hex_info` (`W.HTML`, shows `hexes.summary()`), `show_outlines` (`Checkbox`, default False, `"Hex outlines"`) and
  `outline_opacity` (`FloatSlider`, 0.6). `show()` uses the same layout as `Explorer`, with Radius replaced by
  `hex_size` + `hex_info` and an extra row for the outline controls.
- **`_after_load`.** Raises the size to `min_size(res, measure)` if needed, with a notice. Then builds the hexes with
  `aggregate`, fills `hex_info`, writes the outline RGBA (`hex_raster_path` tag `f"{key}_outlines_{n}"`), swaps in
  the "Hex outlines" layer, and deletes the previous outline file.
- **`_colour_file`.** Writes `hexes.rgba(reducer.to_rgb(hexes.vectors))` (tag `f"{key}_{reducer_name}_{n}"`).
  `_show_rgb` calls `super()` and then deletes the previous colour file.
- **`_click_similarity`.** Uses `hexes.index_at`, then returns `hexes.to_pixels(hexes.similarity(i))`. The suffix is
  `f" · hex {id} ({count:,} pixels)"`. `handle_click` remembers the last *successful* `(lat, lon)`, and
  `select_area` forgets it.
- **`set_hex_size(size)`.** Snaps to `max(nearest_valid_size, min_size)`, with a notice if the value changed, and sets
  the widget to match (guarded). If the size is unchanged it returns. Otherwise it rebuilds the hexes and colours, and
  re-runs the last successful click if there was one. The status then shows `CLICK_PROMPT`.
- **Layering and labels.** `_show_similarity_layer` keeps the outline layer on top (remove, then add).
  `_apply_opacity` also sets the outline opacity. `_colour_label` appends `" · each hex shows the mean embedding of its pixels"`.
  `CLICK_PROMPT = "click a hex to see how similar every other hex is to it."`

- [ ] **Step 1: Write failing tests** (fixture `hx`: areas `a` (as in Task 2, with the nodata corner) and `b`
  (Task 4's grid), `HexExplorer("fake", 2025, areas=(("a",10),("b",10)), area="a", reference=REF, hexgrid=HexGrid(100), use_tile_server=False)`):

```python
CLICK = (430205, 433795)                    # inside a, away from the nodata corner

def hex_values(hx, i):                      # similarity over every pixel of hex i
    return hx.similarity[hx.hexes.to_pixels(np.arange(len(hx.hexes)), fill=-1) == i]

def test_opens_with_hex_colours(hx):
    assert len(hx.hexes) > 4 and hx.rgb_layer in hx.map.layers and "hexes" in hx.controls["hex_info"].value

def test_click_colours_every_hex(hx):
    hx.handle_click(*_latlon(*CLICK))
    i = hx.hexes.index_at(*CLICK)
    np.testing.assert_allclose(hex_values(hx, i), 1, atol=1e-5)
    assert f"hex {hx.hexes.ids[i]}" in hx.readout.value

def test_click_without_data_keeps_layer(hx):
    hx.handle_click(*_latlon(*CLICK)); layer = hx.similarity_layer
    hx.handle_click(*_latlon(430010, 433990))                   # nodata corner
    assert hx.similarity_layer is layer and "No embedding data here" in hx.readout.value

def test_set_hex_size_recomputes_and_keeps_click(hx):
    hx.handle_click(*_latlon(*CLICK)); n = len(hx.hexes)
    hx.handle_click(*_latlon(430010, 433990))                   # unsuccessful click is not remembered
    hx.set_hex_size(200)
    assert hx.hexgrid.size == 200 and len(hx.hexes) < n and hx.controls["hex_size"].value == 200
    np.testing.assert_allclose(hex_values(hx, hx.hexes.index_at(*CLICK)), 1, atol=1e-5)

@pytest.mark.parametrize("typed, used", [(1025, 1024), (0, 30), (-5, 30), (100000, 65472)])
def test_widget_snaps_invalid_sizes(hx, typed, used):
    hx.controls["hex_size"].value = typed
    assert hx.hexgrid.size == used and hx.controls["hex_size"].value == used and str(used) in hx.readout.value

def test_switch_area_rebuilds_hexes_and_forgets_click(hx):
    hx.handle_click(*_latlon(*CLICK)); hx.select_area("b")
    assert hx.hexes.grid == hx.loaded.grid and hx.similarity is None and hx._last_click is None

def test_outlines_toggle(hx):
    hx.controls["show_outlines"].value = True
    assert hx.outline_layer.opacity == hx.controls["outline_opacity"].value
    hx.controls["show_outlines"].value = False
    assert hx.outline_layer.opacity == 0

def test_old_hex_files_are_deleted(hx, tmp_data_dir):
    for size in (200, 150, 300): hx.set_hex_size(size)
    hx.set_colours("pca", "self")
    assert len(list((tmp_data_dir / "derived" / "fake" / "2025" / "hexes").glob("*.tif"))) == 2   # colours + outlines

def test_colour_label_explains_hexes(hx):
    hx.set_colours("pca", "self")
    label = hx.controls["colour_label"].value
    assert "not comparable" in label and "mean embedding of its pixels" in label
```

- [ ] **Step 2: Run** `$PY -m pytest tests/test_hex_explorer.py -q`. Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement `hex_explorer.py`** as described. Set the subclass attributes (`hexgrid`, file paths,
  `_last_click`) before `super().__init__`, because the base constructor calls `select_area`.
- [ ] **Step 4: Run** `$PY -m pytest -q`. Expected: all pass.
- [ ] **Step 5: Real-data check** (scratch script, not committed): on London 10 m, `HexExplorer(..., area="london")`
  with the tile server enabled. Click Trafalgar Square (`lonlat_to_xy(-0.1278, 51.5080)`) and time it, then
  `set_hex_size(100)` and time that. Expected: click < 3 s, resize < 10 s, no errors.
- [ ] **Step 6: Commit** `git add src/embedding_explorer/hex_explorer.py tests/test_hex_explorer.py && git commit -m "Add the hex explorer" -m "Co-Authored-By: ..."`

---

### Task 6: Notebook section and README

**Files:** Modify `notebooks/02_explore_embeddings.ipynb`, `README.md`

- [ ] **Step 1: Notebook 02** (edit with an `nbformat` script; new cells get fresh ids; outputs empty). Changes:
  - Imports cell: add `from beahiv import Measure, Orientation`, `from embedding_explorer.hexes import HexGrid, aggregate, plot_hexes`
    and `from embedding_explorer.hex_explorer import HexExplorer`.
  - Intro cell: one sentence pointing to the new hex section.
  - Insert before "### Optional: UMAP colours":
    1. Markdown `## Hexes (BEAHIV)`: what BEAHIV is (equal-area hexagons on the British National Grid, by the Safer Streets
       project). The default grid is theirs: 350 m across, flat-topped, ≈ 0.106 km², about 1,000 London pixels per hex.
       A hex's colour is the mean embedding of its pixels, shown with the same shared colours. Settings are explained.
    2. Code settings: `HEX_AREA = "london"`, `HEX_SIZE = 350`, `HEX_MEASURE = Measure.EDGE_TO_EDGE`,
       `HEX_ORIENTATION = Orientation.FLAT`, `hexgrid = HexGrid(HEX_SIZE, HEX_MEASURE, HEX_ORIENTATION)`, `print(hexgrid.label)`.
    3. Markdown `### Static map: pixels and hexes`. Code: if `HEX_AREA` is not in `dict(present)`, print a message
       naming the downloaded areas. Otherwise time `load_valid` + `aggregate`, print `hexes.summary()` and the
       seconds taken, and draw a 1×2 figure: `plot_rgb_raster(rgb_files[HEX_AREA], ...)` | `plot_hexes(hexes, reducer.to_rgb(hexes.vectors), ...)`
       with matching extents. Then `del loaded`.
    4. Markdown `### The hex explorer`: things to try (click a hex; change **Hex size (m)** and press Enter, about
       3 s for London; outlines; sizes are snapped to ones BEAHIV allows; memory: about 1 GB for London per explorer).
       Code: `hex_ex = HexExplorer(SOURCE, YEAR, AREAS, area=HEX_AREA, hexgrid=hexgrid, reference=REFERENCE, method=METHOD)` then `hex_ex.show()`.
- [ ] **Step 2: Execute the notebook headless** in `ee-hexes-tmp` to a scratch copy
  (`$PY -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 --output-dir <scratch> notebooks/02_explore_embeddings.ipynb`).
  Expected: no errors. Save the static hex figure to a PNG in the scratch dir and look at it. Hexes should be visible
  and their colours should match the pixel panel. The committed notebook stays without outputs.
- [ ] **Step 3: README:**
  - Setup: say the env is now Python 3.13 (for BEAHIV), and give the one-off upgrade
    (`conda env remove -n embedding-explorer` then `conda env create -f environment.yml`).
  - The notebook 02 row: mention the hex section.
  - Data folder: `derived/...` also holds hex maps.
  - Attribution: "Hex grid: [BEAHIV](https://github.com/safer-streets/beahiv), © The Safer Streets Researchers (MIT licence)."
- [ ] **Step 4: Run** `$PY -m pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit** `git commit -am "Notebook 02: BEAHIV hex section; README" -m "Co-Authored-By: ..."`

---

### Task 7: Recreate the user's environment

- [ ] **Step 1:** `pgrep -fl "envs/embedding-explorer/"`. If Jupyter is running from that env, stop and ask the user
  to close it first.
- [ ] **Step 2:** `conda env remove -n embedding-explorer -y && conda env create -f environment.yml`
  Expected: completes; `/opt/anaconda3/envs/embedding-explorer/bin/python -c "import beahiv, embedding_explorer.hex_explorer"` succeeds.
- [ ] **Step 3:** `/opt/anaconda3/envs/embedding-explorer/bin/python -m pytest -q`. Expected: all pass.
- [ ] **Step 4:** `conda env remove -n ee-hexes-tmp -y`.
