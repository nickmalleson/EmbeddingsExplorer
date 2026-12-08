# EmbeddingExplorer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A local git repo with an importable `embedding_explorer` package and two notebooks: one downloads AlphaEarth 2025 embeddings (England 80 m, Leeds LAD 10 m, Greater London 10 m) from the public COG mirror; the other shows them as an RGB map with a click-to-compare similarity layer on an interactive web map.

**Architecture:** Each GeoFM source is a plug-in (`EmbeddingSource`) that writes a stored raster on a British-National-Grid target grid; everything downstream (store, reducers, similarity, explorer) talks only to that interface and the store, so Tessera can be added later as one module. AlphaEarth tiles are read anonymously over HTTPS and warped block-by-block with `WarpedVRT` (fixes the bottom-up storage and merges UTM zones 30N/31N). The explorer is a leafmap/ipyleaflet map with layers served by localtileserver from local GeoTIFFs, with a static-overlay fallback.

**Tech Stack:** Python 3.12, conda-forge: numpy, pandas, geopandas, pyarrow, rasterio 1.5 / GDAL 3.13, shapely, pyproj, scikit-learn, umap-learn, joblib, matplotlib, requests, tqdm, jupyterlab, ipywidgets, ipyleaflet 0.20, leafmap 0.64, localtileserver 0.11, pytest, nbconvert/nbformat.

**Spec:** `docs/superpowers/specs/2026-12-08-embedding-explorer-design.md` (approved; owner chose **year 2025 only**).

## Global Constraints

- Python **3.12**; conda env **`embedding-explorer`** (already exists with all packages above). In commands below, `PY=/opt/anaconda3/envs/embedding-explorer/bin/python`; run from the repo root `/Users/geonsm/gp/EmbeddingExplorer`.
- `environment.yml` must work on macOS (Apple silicon or Intel): no build strings, no platform pins; only `python=3.12` is versioned.
- All stored rasters use **EPSG:27700**, grids snapped outward to multiples of the resolution, north-up.
- Default year **2025**; AlphaEarth years available **2017–2025**.
- Areas: `england` @ **80 m** (`Countries_December_2024_Boundaries_UK_BGC`, `CTRY24CD='E92000001'`), `leeds` @ **10 m** (`Local_Authority_Districts_December_2024_Boundaries_UK_BGC`, `LAD24CD='E08000035'`), `london` @ **10 m** (`Regions_December_2024_Boundaries_EN_BGC`, `RGN24CD='E12000007'`). Verified live 2026-12-08: areas 130,461 / 552 / 1,573 km².
- Attribution, verbatim, in README, notebooks and map: **"The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind."**
- Only `sources/<name>.py` may know a source's band count, dtype or decode rule. Analysis code uses `EmbeddingSource` attributes and `decode()`.
- Never materialise a whole 10 m area as float32; everything must run on a **16 GB** Mac.
- Pixels outside the area boundary are nodata.
- Data lives in the data folder (`config.data_dir()`), never in git.
- Git: branch `main`, frequent commits, **no remote, no push**. Every commit message ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` (use a second `-m`).
- Notebooks: markdown cell before each step explaining what and why; code commented. Notebook 1 committed **with** outputs; notebook 2 committed **with outputs cleared**.

## Review Focus

1. **Click where there is no data** (sea, outside the boundary, a nodata pixel): explorer says "No embedding data here…" and keeps the previous similarity layer; no exception. → test in Task 8 (`test_click_outside_keeps_previous_layer_and_says_why`), backed by Task 7 (`test_query_vector_none_outside_or_nodata`).
2. **Download interrupted** (network error, Ctrl-C): no `.tif`/`.json`/`.partial` left behind, so the next run redownloads instead of trusting a half file. → Task 3 (`test_writer_failure_leaves_nothing`).
3. **Second machine missing a reference area** (e.g. only London copied): with the saved reducer file colours still work; without it, a clear error naming the missing areas and telling the owner to copy `data/reducers/`. → Task 5 (`test_get_reducer_reloads_without_reference_data`, `test_get_reducer_missing_reference_is_clear`).
4. **Area straddling UTM zones** (London at 0° longitude): seamless mosaic, no nodata seam. → Task 4 (`test_warp_block_mosaics_two_zones`).
5. **Re-running notebook 1** when data is already there: returns immediately, touches no network. → Task 4 (`test_download_skips_when_complete`).

---

## File structure

```
environment.yml, pyproject.toml, .gitignore, README.md
src/embedding_explorer/
  __init__.py        package version only
  config.py          data_dir()
  grid.py            Grid (BNG target grid maths)
  areas.py           AreaSpec/AREA_SPECS, Area, get_area, area_from_bbox, area_from_file
  store.py           paths, EmbeddingWriter, EmbeddingRaster, LoadedEmbeddings, list_downloaded
  sources/__init__.py   re-exports registry; imports built-in sources so they register
  sources/base.py    EmbeddingSource ABC + register/get_source/available_sources
  sources/alphaearth.py AlphaEarth COG source
  reduce.py          reducers, get_reducer, write_rgb_raster, quicklook
  similarity.py      query_vector, cosine_similarity_map, write_similarity_raster
  explore.py         Explorer widget + raster→layer helpers
notebooks/01_download_embeddings.ipynb, notebooks/02_explore_embeddings.ipynb
tests/conftest.py, tests/helpers.py (FakeSource + synthetic data), tests/test_*.py
```

---

### Task 1: Project skeleton, environment file and data-folder config

**Files:**
- Create: `environment.yml`, `pyproject.toml`, `.gitignore`, `README.md`, `src/embedding_explorer/__init__.py`, `src/embedding_explorer/config.py`, `tests/conftest.py`, `tests/test_config.py`

**Interfaces:**
- Produces: `config.REPO_ROOT: Path`; `config.DATA_ENV_VAR = "EMBEDDING_EXPLORER_DATA"`; `config.LOCAL_SETTINGS: Path = REPO_ROOT / "settings.local.toml"`; `config.data_dir() -> Path` (precedence: env var > `data_dir` key in `LOCAL_SETTINGS` > `REPO_ROOT / "data"`; `~` expanded; directory created if missing). Fixture `tmp_data_dir(monkeypatch, tmp_path) -> Path` in `tests/conftest.py` (sets the env var to `tmp_path / "data"`).

- [ ] **Step 1: Write the files that carry decisions**

`environment.yml`:
```yaml
name: embedding-explorer
channels: [conda-forge]
dependencies:
  - python=3.12
  - numpy
  - pandas
  - geopandas
  - pyarrow
  - rasterio
  - shapely
  - pyproj
  - scikit-learn
  - umap-learn
  - joblib
  - matplotlib
  - requests
  - tqdm
  - jupyterlab
  - ipykernel
  - ipywidgets
  - ipyleaflet
  - leafmap
  - localtileserver
  - pytest
  - nbconvert
  - nbformat
  - nbclient
  - pip
  - pip:
      - -e .
```
`pyproject.toml`: setuptools backend, src layout, project name `embedding-explorer`, version `0.1.0`, `requires-python = ">=3.12"`, no runtime dependencies (conda manages them). `[tool.pytest.ini_options]`: `testpaths = ["tests"]`, `markers = ["network: needs internet access"]`, `addopts = "-m 'not network'"`.
`.gitignore`: `data/`, `settings.local.toml`, `.ipynb_checkpoints/`, `__pycache__/`, `*.pyc`, `*.egg-info/`, `.pytest_cache/`, `.DS_Store`, `.idea/`.
`README.md`: one-paragraph purpose, setup (`conda env create -f environment.yml` or `conda env update -n embedding-explorer -f environment.yml`), the attribution sentence. (Expanded in Task 9.)

- [ ] **Step 2: Write the failing tests** in `tests/test_config.py`

```python
from embedding_explorer import config

def test_default_is_repo_data(monkeypatch, tmp_path):
    monkeypatch.delenv(config.DATA_ENV_VAR, raising=False)
    monkeypatch.setattr(config, "LOCAL_SETTINGS", tmp_path / "missing.toml")
    assert config.data_dir() == config.REPO_ROOT / "data"

def test_local_settings_file(monkeypatch, tmp_path):
    monkeypatch.delenv(config.DATA_ENV_VAR, raising=False)
    s = tmp_path / "settings.local.toml"
    s.write_text(f'data_dir = "{tmp_path / "from_file"}"\n')
    monkeypatch.setattr(config, "LOCAL_SETTINGS", s)
    assert config.data_dir() == tmp_path / "from_file"

def test_env_var_wins(monkeypatch, tmp_path):
    s = tmp_path / "settings.local.toml"
    s.write_text('data_dir = "/nonexistent/elsewhere"\n')
    monkeypatch.setattr(config, "LOCAL_SETTINGS", s)
    monkeypatch.setenv(config.DATA_ENV_VAR, str(tmp_path / "from_env"))
    assert config.data_dir() == tmp_path / "from_env"

def test_missing_dir_is_created(monkeypatch, tmp_path):
    target = tmp_path / "new" / "drive"
    monkeypatch.setenv(config.DATA_ENV_VAR, str(target))
    assert config.data_dir().is_dir()
```

- [ ] **Step 3: Install the package and run tests to verify they fail**

Run: `conda env update -n embedding-explorer -f environment.yml && $PY -m pytest tests/test_config.py -v`
Expected: FAIL (`config` has no `data_dir`) — the import of the package itself must succeed.

- [ ] **Step 4: Implement `config.py`** (`REPO_ROOT = Path(__file__).resolve().parents[2]`; read TOML with `tomllib`).

- [ ] **Step 5: Run tests** — `$PY -m pytest tests/test_config.py -v` → 4 passed.

- [ ] **Step 6: Commit**

```bash
git add environment.yml pyproject.toml .gitignore README.md src tests
git commit -m "Add package skeleton, environment and data-folder config" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Target grid and named areas

**Files:**
- Create: `src/embedding_explorer/grid.py`, `src/embedding_explorer/areas.py`, `tests/test_grid.py`, `tests/test_areas.py`

**Interfaces:**
- Consumes: `config.data_dir()`.
- Produces (`grid.py`): `BNG = "EPSG:27700"`; `@dataclass(frozen=True) class Grid(crs: str, resolution: float, xmin: float, ymax: float, width: int, height: int)` with properties `transform -> Affine` (north-up, `e = -resolution`), `bounds -> (xmin, ymin, xmax, ymax)`, `shape -> (height, width)`; `Grid.from_bounds(bounds, resolution, crs=BNG) -> Grid` (snap outward); `blocks(size=1024) -> list[Window]` (row-major, non-overlapping, edge blocks truncated); `window_bounds(window) -> tuple`; `rowcol(x, y) -> (row, col)` (floor, may be outside); `contains(row, col) -> bool`; `to_dict() -> dict`; `Grid.from_dict(d) -> Grid`.
- Produces (`areas.py`): `ONS_QUERY_URL = "https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/{service}/FeatureServer/0/query"`; `@dataclass(frozen=True) class AreaSpec(name, label, service, where)`; `AREA_SPECS: dict[str, AreaSpec]` with exactly `england` ("England"), `leeds` ("Leeds"), `london` ("Greater London") using the services/where clauses in Global Constraints; `@dataclass class Area(name: str, label: str, boundary: GeoDataFrame)` (EPSG:27700, one dissolved row) with `geometry` (shapely), `grid(resolution) -> Grid`, `mask(grid, window=None) -> np.ndarray[bool]` (True inside; `rasterio.features.geometry_mask(..., invert=True, all_touched=False)`), `intersects_window(grid, window) -> bool`, `bounds_wgs84() -> tuple`; `get_area(name) -> Area` (1. if `data_dir()/boundaries/{name}.gpkg` exists, load it — label from `AREA_SPECS[name].label` if known, else `name`; 2. elif `name in AREA_SPECS`, fetch via `_fetch_ons(spec)`, dissolve, save, return; 3. else KeyError listing known names); `_fetch_ons(spec: AreaSpec) -> GeoDataFrame` (query ONS with `outFields=*`, `outSR=4326`, `f=geojson` → `to_crs(27700)`); `area_from_bbox(name, bbox_lonlat, label=None, save=True) -> Area` and `area_from_file(name, path, label=None, save=True) -> Area` (when `save`, write to the boundaries cache so `get_area(name)` finds them later, e.g. from the explorer).

- [ ] **Step 1: Write the failing tests**

`tests/test_grid.py`:
```python
from rasterio.windows import Window
from embedding_explorer.grid import Grid, BNG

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
```
`tests/test_areas.py`:
```python
import geopandas as gpd, numpy as np, pytest
from shapely.geometry import box
from embedding_explorer import areas
from embedding_explorer.areas import area_from_bbox, get_area

def test_area_from_bbox_mask(tmp_data_dir):
    a = area_from_bbox("t", (-1.56, 53.79, -1.54, 53.81))
    g = a.grid(10)
    m = a.mask(g)
    assert m.shape == g.shape and m.dtype == bool and 0.9 < m.mean() <= 1.0
    assert get_area("t").label == "t"                 # saved to the cache

def test_mask_window_matches_full(tmp_data_dir):
    a = area_from_bbox("t", (-1.56, 53.79, -1.54, 53.81))
    g = a.grid(10)
    w = g.blocks(64)[3]
    full = a.mask(g)
    assert np.array_equal(a.mask(g, w), full[w.row_off:w.row_off + w.height, w.col_off:w.col_off + w.width])

def test_get_area_uses_cache(tmp_data_dir, monkeypatch):
    (tmp_data_dir / "boundaries").mkdir(parents=True)
    gpd.GeoDataFrame(geometry=[box(420000, 430000, 430000, 440000)], crs=27700).to_file(tmp_data_dir / "boundaries" / "leeds.gpkg")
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
```
- [ ] **Step 2: Run tests to verify they fail** — `$PY -m pytest tests/test_grid.py tests/test_areas.py -v` → FAIL (modules missing).
- [ ] **Step 3: Implement `grid.py` then `areas.py`** per the Interfaces block.
- [ ] **Step 4: Run tests** — offline set passes; then `$PY -m pytest tests/test_areas.py -m network -v` → 1 passed.
- [ ] **Step 5: Commit** — `git add src tests && git commit -m "Add BNG target grid and named areas from ONS boundaries" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"`

---

### Task 3: Source interface, registry and embedding store

**Files:**
- Create: `src/embedding_explorer/sources/__init__.py`, `src/embedding_explorer/sources/base.py`, `src/embedding_explorer/store.py`, `tests/helpers.py`, `tests/test_sources_base.py`, `tests/test_store.py`

**Interfaces:**
- Consumes: `Grid`, `Area`, `data_dir()`.
- Produces (`sources/base.py`, re-exported by `sources/__init__.py`):
  - `class EmbeddingSource(ABC)` with ClassVars `name: str`, `n_bands: int`, `band_names: list[str]`, `native_resolution: float`, `available_years: tuple[int, ...]`, `attribution: str`, `stored_dtype: str`, `nodata: int | float`; abstract `decode(stored: np.ndarray) -> np.ndarray` (elementwise, returns float32, any shape); `valid_mask(stored, axis=0) -> np.ndarray[bool]` (all bands ≠ nodata; NaN-aware when nodata is NaN); `check_year(year) -> None` (ValueError listing available years); abstract `download(area: Area, year: int, resolution: float, *, overwrite: bool = False, workers: int = 8, progress: bool = True, out_path: Path | None = None) -> Path`; abstract `estimate_download_bytes(area, year, resolution) -> int`.
  - `register(cls) -> cls` (decorator), `get_source(name) -> EmbeddingSource` (one cached instance per name; KeyError listing known names), `available_sources() -> list[str]`.
- Produces (`store.py`):
  - `embedding_path(source, year, area, resolution) -> Path` = `data_dir()/"embeddings"/source/str(year)/f"{area}_{resolution:g}m.tif"`; `metadata_path(tif) -> Path` (`.json` beside it); `is_complete(tif) -> bool` (tif and json both exist).
  - `class EmbeddingWriter(path, grid, *, band_names, dtype, nodata, metadata: dict)` — context manager; writes `<name>.tif.partial` (GTiff, tiled 512×512, `compress="ZSTD"`, `interleave="pixel"`, `BIGTIFF="IF_SAFER"`, `sparse_ok=True`, nodata set, band descriptions); `write(window, data[bands, h, w])`; on clean exit `os.replace` partial → tif, then writes JSON = metadata + `grid.to_dict()` + `band_names`, `dtype`, `nodata`, `created` (ISO); on exception deletes the partial and re-raises.
  - `@dataclass class LoadedEmbeddings(vectors: np.ndarray[n_valid, bands] (stored dtype, row-major order of valid pixels), valid: np.ndarray[h, w] bool, grid: Grid, source: EmbeddingSource)` with `decode_rows(start, stop) -> float32[n, bands]` and `positions(rows, cols) -> np.ndarray[int64]` (index into `vectors`; −1 if outside grid or invalid; use per-row cumulative counts, not an O(N) scan per pixel).
  - `class EmbeddingRaster` — `open(source, year, area, resolution)` (classmethod; FileNotFoundError whose message contains "Run notebook 01 or copy the data folder"), `from_path(path)`; attributes `path, meta, grid, source (EmbeddingSource via get_source(meta["source"])), area, year, resolution, n_bands`; `read_stored(window=None, out_shape=None) -> np.ndarray[bands, h, w]` (nearest when `out_shape` given); `iter_strips(rows=128) -> Iterator[(Window, float32[n_valid, bands], bool[h, w])]` (full-width row strips, decoded vectors in row-major order); `load_valid() -> LoadedEmbeddings` (built strip by strip; peak memory ≈ result size); `sample(n, seed=0) -> float32[m, bands]` (`m = min(n, n_valid)`, `np.random.default_rng(seed).choice(..., replace=False)`).
  - `list_downloaded() -> pd.DataFrame` columns `source, year, area, resolution, size_mb, path` (from JSON files under `data_dir()/embeddings`).
- Produces (`tests/helpers.py`): registered `FakeSource` (`name="fake"`, 4 bands `F0..F3`, `stored_dtype="int8"`, `nodata=-128`, `decode = q / 100` as float32, years `(2025,)`; `download`/`estimate` raise NotImplementedError); `make_raster(area: str, data: np.ndarray, grid: Grid, *, source="fake", year=2025, resolution=None) -> EmbeddingRaster` writing through `EmbeddingWriter` into the active data dir.

- [ ] **Step 1: Write the failing tests**

`tests/test_sources_base.py`:
```python
import numpy as np, pytest
from embedding_explorer.sources import get_source, available_sources
import helpers  # registers "fake"

def test_registry_returns_cached_instance():
    assert get_source("fake") is get_source("fake")
    assert "fake" in available_sources()

def test_unknown_source():
    with pytest.raises(KeyError, match="fake"):
        get_source("nope")

def test_valid_mask_int_and_nan():
    s = get_source("fake")
    q = np.array([[1, -128], [2, 3]], np.int8)        # bands x pixels
    assert s.valid_mask(q, axis=0).tolist() == [True, False]
    f = np.array([[0.1, np.nan], [0.2, 0.3]], np.float32)
    assert helpers.FloatFake().valid_mask(f, axis=0).tolist() == [True, False]

def test_check_year():
    with pytest.raises(ValueError, match="2025"):
        get_source("fake").check_year(2016)
```
(`helpers.FloatFake` is an unregistered subclass with `nodata = np.nan`, `stored_dtype="float32"`.)

`tests/test_store.py`:
```python
import numpy as np, pytest
from rasterio.windows import Window
from embedding_explorer.grid import Grid, BNG
from embedding_explorer.store import (EmbeddingRaster, EmbeddingWriter, embedding_path,
                                      metadata_path, is_complete, list_downloaded)
from helpers import make_raster

G = Grid(BNG, 10, 400000, 431000, 6, 5)
DATA = np.arange(4 * 5 * 6, dtype=np.int8).reshape(4, 5, 6)
DATA[:, 0, 0] = -128; DATA[:, 4, 5] = -128            # two nodata pixels

def test_writer_roundtrip(tmp_data_dir):
    r = make_raster("t", DATA, G)
    assert is_complete(r.path) and r.grid == G and r.n_bands == 4
    assert np.array_equal(r.read_stored(), DATA)
    assert r.meta["band_names"] == ["F0", "F1", "F2", "F3"] and r.meta["source"] == "fake"

def test_unwritten_blocks_read_as_nodata(tmp_data_dir):
    p = embedding_path("fake", 2025, "u", 10)
    with EmbeddingWriter(p, G, band_names=["F0","F1","F2","F3"], dtype="int8", nodata=-128,
                         metadata={"source": "fake", "year": 2025, "area": "u", "resolution": 10}) as w:
        w.write(Window(0, 0, 2, 2), DATA[:, :2, :2])
    out = EmbeddingRaster.from_path(p).read_stored()
    assert (out[:, 3:, 3:] == -128).all()

def test_writer_failure_leaves_nothing(tmp_data_dir):
    p = embedding_path("fake", 2025, "v", 10)
    with pytest.raises(RuntimeError):
        with EmbeddingWriter(p, G, band_names=["F0","F1","F2","F3"], dtype="int8", nodata=-128,
                             metadata={"source": "fake"}) as w:
            w.write(Window(0, 0, 6, 5), DATA)
            raise RuntimeError("network died")
    assert not p.exists() and not metadata_path(p).exists() and not list(p.parent.glob("*.partial"))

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
```
`tests/conftest.py` additionally puts `tests/` on `sys.path` so `import helpers` works.

- [ ] **Step 2: Run to verify failure** — `$PY -m pytest tests/test_sources_base.py tests/test_store.py -v` → FAIL (imports).
- [ ] **Step 3: Implement `sources/base.py`, `sources/__init__.py` (re-export `EmbeddingSource, register, get_source, available_sources`), `store.py`, `tests/helpers.py`.** `store` imports `get_source` inside functions to avoid an import cycle with `sources.alphaearth`.
- [ ] **Step 4: Run tests** → all pass.
- [ ] **Step 5: Commit** — `git commit -m "Add source plug-in interface and embedding store" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"`

---

### Task 4: AlphaEarth source (public COG mirror)

**Files:**
- Create: `src/embedding_explorer/sources/alphaearth.py`, `tests/test_alphaearth.py`, `tests/test_alphaearth_network.py`
- Modify: `src/embedding_explorer/sources/__init__.py` (add `from . import alphaearth  # registers "alphaearth"`)

**Interfaces:**
- Consumes: `EmbeddingSource`, `register`, `EmbeddingWriter`, `embedding_path`, `is_complete`, `Grid`, `Area`, `data_dir()`.
- Produces:
  - Constants: `INDEX_URL = "https://data.source.coop/tge-labs/aef/v1/annual/aef_index.parquet"`, `S3_PREFIX = "s3://us-west-2.opendata.source.coop/"`, `HTTPS_PREFIX = "https://data.source.coop/"`, `ATTRIBUTION` (verbatim sentence), `GDAL_ENV = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MULTIPLEX": "YES", "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES", "GDAL_HTTP_MAX_RETRY": "5", "GDAL_HTTP_RETRY_DELAY": "2", "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tiff", "VSI_CACHE": "TRUE"}`.
  - `to_https(s3_path) -> str`; `overview_level(resolution) -> int | None` (10→None, 20→0, 40→1, 80→2, 160→3, …; otherwise ValueError listing "10, 20, 40, 80, 160, 320"); `decode_int8(q) -> float32` = `sign(q)·(q/127.5)²` (use a 256-entry lookup table).
  - `warp_block(urls: list[str], grid: Grid, window: Window, overview_level: int | None = None, nodata: int = -128) -> np.ndarray[bands, h, w] int8` — for each url (local path or https; prefix `/vsicurl/` for http(s)), `rasterio.open(url, overview_level=...)`, `WarpedVRT(src, crs=grid.crs, transform=grid.transform, width=grid.width, height=grid.height, resampling=Resampling.nearest, nodata=nodata)`, `read(window=window)`; fill only pixels still nodata in the output with pixels valid in the new read.
  - `@register class AlphaEarthSource(EmbeddingSource)`: `name="alphaearth"`, `n_bands=64`, `band_names=[f"A{i:02d}" for i in range(64)]`, `native_resolution=10`, `available_years=tuple(range(2017, 2026))`, `stored_dtype="int8"`, `nodata=-128`, `attribution=ATTRIBUTION`; `index_path` (`data_dir()/sources/alphaearth/aef_index.parquet`); `index() -> GeoDataFrame` (stream-download to `.partial` then rename; memoised; geometry column is `geom`, tile URL column is `path`); `tiles_for(bounds_wgs84, year) -> list[str]` (https URLs of tiles whose footprint intersects); `decode = decode_int8`; `estimate_download_bytes` (sum of kept block pixel counts × 64); `download(...)`.
- `download` algorithm (the part the signature doesn't determine):
  1. `check_year`; `ol = overview_level(resolution)`; `path = out_path or embedding_path("alphaearth", year, area.name, resolution)`; if `is_complete(path)` and not `overwrite` → return `path` immediately (no network, no index).
  2. `grid = area.grid(resolution)`; keep `grid.blocks(1024)` where `area.intersects_window(grid, w)`; blocks not kept stay unwritten (read back as nodata).
  3. Inside `rasterio.Env(**GDAL_ENV)`, a `ThreadPoolExecutor(workers)` processes blocks: block bounds → WGS84 (`transform_bounds`) → `tiles_for` → `warp_block` → set pixels where `~area.mask(grid, w)` to −128. Each worker opens its own datasets.
  4. The main thread writes finished blocks through one `EmbeddingWriter` (metadata: `source, year, area, resolution, index_url, n_tiles`, and `encoding = "int8, nodata -128; decode: sign(q) * (q / 127.5) ** 2"`), with a `tqdm` progress bar over blocks when `progress`.

- [ ] **Step 1: Write the failing offline tests** in `tests/test_alphaearth.py`

```python
import numpy as np, pytest, rasterio
from affine import Affine
from pyproj import Transformer
from rasterio.warp import transform_bounds
from rasterio.windows import Window
from embedding_explorer.grid import Grid
from embedding_explorer.areas import area_from_bbox
from embedding_explorer.sources import get_source
from embedding_explorer.sources.alphaearth import decode_int8, overview_level, to_https, warp_block, AlphaEarthSource
from embedding_explorer.store import EmbeddingRaster, embedding_path, is_complete
from helpers import make_raster

def make_bottom_up_tile(path, epsg, x0, y0, n=200, res=10, band1=7, overviews=None):
    """Bottom-up tile like AlphaEarth: positive y pixel size, row 0 = southern edge. Band 0 = row index."""
    data = np.full((64, n, n), band1, np.int8)
    data[0] = np.clip(np.arange(n)[:, None] * 127 // (n - 1), 0, 127)
    with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=64, dtype="int8", nodata=-128,
                       crs=f"EPSG:{epsg}", transform=Affine(res, 0, x0, 0, res, y0)) as dst:
        dst.write(data)
        if overviews:
            dst.build_overviews(overviews)
    return path

def test_decode_matches_formula():
    q = np.array([-127, -1, 0, 1, 64, 127], np.int8)
    assert np.allclose(decode_int8(q), np.sign(q) * (q / 127.5) ** 2) and decode_int8(q).dtype == np.float32

def test_overview_level():
    assert [overview_level(r) for r in (10, 20, 40, 80, 160)] == [None, 0, 1, 2, 3]
    with pytest.raises(ValueError, match="10, 20, 40, 80"):
        overview_level(100)

def test_to_https():
    assert to_https("s3://us-west-2.opendata.source.coop/tge-labs/aef/v1/annual/2025/30N/x.tiff") == \
        "https://data.source.coop/tge-labs/aef/v1/annual/2025/30N/x.tiff"

def _grid_inside(epsg, x0, y0, n, res, shrink=100):
    b = transform_bounds(f"EPSG:{epsg}", "EPSG:27700", x0, y0, x0 + n * 10, y0 + n * 10)
    return Grid.from_bounds((b[0] + shrink, b[1] + shrink, b[2] - shrink, b[3] - shrink), res)

def test_warp_block_is_north_up(tmp_path):
    x0, y0 = Transformer.from_crs(4326, 32630, always_xy=True).transform(-1.55, 53.80)
    tile = make_bottom_up_tile(tmp_path / "t.tif", 32630, x0, y0)
    g = _grid_inside(32630, x0, y0, 200, 10)
    out = warp_block([str(tile)], g, Window(0, 0, g.width, g.height))
    assert (out[0] != -128).all()
    rows = out[0].astype(float).mean(axis=1)
    assert rows[0] > rows[-1] + 100              # top of output = north = high row index in the bottom-up tile
    assert (np.diff(rows) <= 0.5).all()

def test_warp_block_mosaics_two_zones(tmp_path):
    to30 = Transformer.from_crs(4326, 32630, always_xy=True)
    to31 = Transformer.from_crs(4326, 32631, always_xy=True)
    xa, ya = to30.transform(-0.025, 51.49)     # tile A: 2 km wide, ends ~0.004° east of 0°
    xb, yb = to31.transform(-0.004, 51.49)     # tile B: starts just west of 0°, so they overlap
    a = make_bottom_up_tile(tmp_path / "a.tif", 32630, xa, ya, band1=10)
    b = make_bottom_up_tile(tmp_path / "b.tif", 32631, xb, yb, band1=20)
    bounds = transform_bounds("EPSG:4326", "EPSG:27700", -0.02, 51.495, 0.02, 51.50)
    g = Grid.from_bounds(bounds, 10)
    out = warp_block([str(a), str(b)], g, Window(0, 0, g.width, g.height))
    assert set(np.unique(out[1])) == {10, 20}
    assert (out[1] != -128).all()                # no seam

def test_warp_block_uses_overview(tmp_path):
    x0, y0 = Transformer.from_crs(4326, 32630, always_xy=True).transform(-1.55, 53.80)
    tile = make_bottom_up_tile(tmp_path / "t.tif", 32630, x0, y0, overviews=[2])
    g = _grid_inside(32630, x0, y0, 200, 20)
    out = warp_block([str(tile)], g, Window(0, 0, g.width, g.height), overview_level=0)
    assert out.shape == (64, g.height, g.width) and (out[0] != -128).all()

def test_download_rejects_bad_year_and_resolution(tmp_data_dir):
    s, a = get_source("alphaearth"), area_from_bbox("t", (-1.56, 53.79, -1.54, 53.81))
    with pytest.raises(ValueError):
        s.download(a, 2016, 10)
    with pytest.raises(ValueError):
        s.download(a, 2025, 100)

def test_download_skips_when_complete(tmp_data_dir, monkeypatch):
    a = area_from_bbox("t", (-1.56, 53.79, -1.54, 53.81))
    g = a.grid(10)
    make_raster("t", np.zeros((64, g.height, g.width), np.int8), g, source="alphaearth", resolution=10)
    monkeypatch.setattr(AlphaEarthSource, "index", lambda self: (_ for _ in ()).throw(AssertionError("network")))
    assert get_source("alphaearth").download(a, 2025, 10) == embedding_path("alphaearth", 2025, "t", 10)

def test_download_end_to_end_with_local_tiles(tmp_data_dir, monkeypatch, tmp_path):
    x0, y0 = Transformer.from_crs(4326, 32630, always_xy=True).transform(-1.56, 53.79)
    tile = make_bottom_up_tile(tmp_path / "t.tif", 32630, x0, y0, n=300)
    monkeypatch.setattr(AlphaEarthSource, "tiles_for", lambda self, b, y: [str(tile)])
    a = area_from_bbox("e2e", (-1.555, 53.792, -1.545, 53.798))
    p = get_source("alphaearth").download(a, 2025, 10, progress=False)
    r = EmbeddingRaster.from_path(p)
    stored = r.read_stored()
    inside = a.mask(r.grid)
    assert is_complete(p) and (stored[:, inside] != -128).all() and (stored[:, ~inside] == -128).all()
```
(`make_raster` must accept `source="alphaearth"`; it uses `get_source(source)` for band names/dtype/nodata.)

- [ ] **Step 2: Run to verify failure** — `$PY -m pytest tests/test_alphaearth.py -v` → FAIL (module missing).
- [ ] **Step 3: Implement `sources/alphaearth.py`** and register it in `sources/__init__.py`.
- [ ] **Step 4: Run offline tests** — all pass. If `test_warp_block_is_north_up` fails, the orientation handling is wrong: do not adjust the test.
- [ ] **Step 5: Write the network test** `tests/test_alphaearth_network.py`

```python
import numpy as np, pytest
from embedding_explorer.areas import area_from_bbox
from embedding_explorer.sources import get_source
from embedding_explorer.store import EmbeddingRaster

@pytest.mark.network
def test_real_leeds_1km(tmp_path):
    a = area_from_bbox("leeds_1km", (-1.5541, 53.7977, -1.5391, 53.8067), save=False)   # around Leeds Town Hall
    p = get_source("alphaearth").download(a, 2025, 10, out_path=tmp_path / "leeds_1km_10m.tif", progress=False)
    r = EmbeddingRaster.from_path(p)
    v = r.sample(1000)
    assert r.grid.crs == "EPSG:27700" and r.n_bands == 64
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=0.02)
```
- [ ] **Step 6: Run it** — `$PY -m pytest tests/test_alphaearth_network.py -m network -v` → 1 passed (downloads the 78 MB index into the real data dir once; that is intended).
- [ ] **Step 7: Commit** — `git commit -m "Add AlphaEarth source reading the public COG mirror" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"`

---

### Task 5: Reducers (64-D → RGB) and RGB rasters

**Files:**
- Create: `src/embedding_explorer/reduce.py`, `tests/test_reduce.py`

**Interfaces:**
- Consumes: `EmbeddingRaster` (`open`, `sample`, `iter_strips`, `read_stored`, `grid`, `source`), `data_dir()`.
- Produces:
  - `class Reducer(ABC)`: `method: ClassVar[str]`; `__init__(self, n_components=3, seed=42)`; `fit(X: float32[n, bands]) -> Reducer` (also stores `lo, hi` = 2nd/98th percentiles of `transform(X)` per component); abstract `transform(X) -> float32[n, 3]`; `to_rgb(X) -> uint8[n, 3]` (`clip((t - lo) / (hi - lo), 0, 1) * 255`, rounded).
  - `PCAReducer` (`method="pca"`, sklearn PCA; after fit flip each component so its largest-|value| loading is positive). `UMAPReducer` (`method="umap"`, `umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.1, random_state=seed)`). `REDUCERS = {"pca": PCAReducer, "umap": UMAPReducer}`.
  - `DEFAULT_REFERENCE = (("england", 80), ("leeds", 10), ("london", 10))`; `DEFAULT_N_PER_AREA = {"pca": 70_000, "umap": 15_000}`.
  - `shared_reducer_name(method, reference=DEFAULT_REFERENCE) -> str` → `"pca3_ref-england80m+leeds10m+london10m"`; `self_reducer_name(method, area, resolution) -> str` → `"pca3_self-london10m"`.
  - `reducer_path(source, year, name) -> Path` = `data_dir()/"reducers"/source/str(year)/f"{name}.joblib"`.
  - `get_reducer(source, year, method="pca", *, mode="shared", area=None, resolution=None, reference=DEFAULT_REFERENCE, n_per_area=None, seed=42, refit=False) -> tuple[str, Reducer]` — load if saved (and not `refit`); else fit on `sample(n_per_area, seed)` from each reference area (`mode="shared"`) or the one area (`mode="self"`), save with joblib (dict with reducer + method, reference, n_per_area, seed, created). Missing reference rasters → `FileNotFoundError` naming every missing `"<area> <res>m"` and saying to copy `data/embeddings/` and `data/reducers/` from the other machine or run notebook 01.
  - `rgb_path(source, year, area, resolution, reducer_name) -> Path` = `data_dir()/"derived"/source/str(year)/f"{area}_{resolution:g}m__{reducer_name}_rgb.tif"`.
  - `write_rgb_raster(raster: EmbeddingRaster, reducer: Reducer, reducer_name: str, *, overwrite=False, progress=True) -> Path` — 4-band uint8 RGBA (alpha 255 valid / 0 nodata), tiled 512, ZSTD, `photometric="RGB"`, `alpha="YES"`, overviews `[2, 4, 8, 16, 32, 64]` with `Resampling.average`; built from `iter_strips`; written via `.partial` + rename; skipped if present and not `overwrite`.
  - `quicklook(raster, reducer=None, *, max_pixels=1_500_000, boundary=None, ax=None, title=None) -> matplotlib.axes.Axes` — decimated `read_stored(out_shape=...)`, decode, `to_rgb` (fits a throwaway `PCAReducer` on the decimated pixels when `reducer` is None), nodata white, `imshow` with BNG extent, boundary outline if given.

- [ ] **Step 1: Write the failing tests** in `tests/test_reduce.py`

```python
import matplotlib; matplotlib.use("Agg")
import numpy as np, pytest, rasterio
from embedding_explorer.grid import Grid, BNG
from embedding_explorer import reduce as R
from embedding_explorer.store import EmbeddingRaster
from helpers import make_raster

rng = np.random.default_rng(0)
X = rng.normal(size=(2000, 8)).astype(np.float32) * np.arange(1, 9)

def test_pca_signs_deterministic():
    r1, r2 = R.PCAReducer().fit(X), R.PCAReducer().fit(X[::-1].copy())
    assert np.allclose(r1.transform(X), r2.transform(X), atol=1e-4)
    comps = r1.model.components_
    assert (comps[np.arange(3), np.abs(comps).argmax(1)] > 0).all()

def test_to_rgb_stretch():
    r = R.PCAReducer().fit(X)
    rgb = r.to_rgb(X)
    assert rgb.dtype == np.uint8 and rgb.shape == (2000, 3)
    assert 0.01 < (rgb == 0).mean(0).min() and (rgb == 255).mean(0).max() < 0.05

def test_names():
    assert R.shared_reducer_name("pca") == "pca3_ref-england80m+leeds10m+london10m"
    assert R.self_reducer_name("umap", "london", 10) == "umap3_self-london10m"

def _two_areas():
    g = Grid(BNG, 10, 400000, 431000, 30, 20)
    for i, name in enumerate(["a", "b"]):
        make_raster(name, (rng.integers(-100, 100, (4, 20, 30)) + i * 5).astype(np.int8), g)
    return (("a", 10), ("b", 10))

def test_get_reducer_fits_saves_and_reloads_without_reference_data(tmp_data_dir, monkeypatch):
    ref = _two_areas()
    name, r = R.get_reducer("fake", 2025, reference=ref, n_per_area=200)
    assert name == "pca3_ref-a10m+b10m" and R.reducer_path("fake", 2025, name).exists()
    monkeypatch.setattr(EmbeddingRaster, "open", classmethod(lambda *a, **k: (_ for _ in ()).throw(AssertionError)))
    name2, r2 = R.get_reducer("fake", 2025, reference=ref, n_per_area=200)
    assert name2 == name and np.allclose(r2.lo, r.lo)

def test_get_reducer_missing_reference_is_clear(tmp_data_dir):
    _two_areas()
    with pytest.raises(FileNotFoundError, match=r"c 10m.*data/reducers"):
        R.get_reducer("fake", 2025, reference=(("a", 10), ("c", 10)))

def test_write_rgb_raster(tmp_data_dir):
    g = Grid(BNG, 10, 400000, 431000, 30, 20)
    d = rng.integers(-100, 100, (4, 20, 30)).astype(np.int8); d[:, :3, :] = -128
    raster = make_raster("a", d, g)
    name, r = R.get_reducer("fake", 2025, mode="self", area="a", resolution=10, n_per_area=200)
    p = R.write_rgb_raster(raster, r, name, progress=False)
    with rasterio.open(p) as src:
        a = src.read()
        assert src.count == 4 and src.dtypes[0] == "uint8" and src.crs.to_epsg() == 27700 and src.overviews(1)
    assert (a[3, :3] == 0).all() and (a[3, 3:] == 255).all()

def test_quicklook_returns_axes(tmp_data_dir):
    g = Grid(BNG, 10, 400000, 431000, 30, 20)
    ax = R.quicklook(make_raster("a", rng.integers(-100, 100, (4, 20, 30)).astype(np.int8), g))
    assert ax.images

def test_umap_reducer_smoke():
    r = R.UMAPReducer().fit(X[:500])
    assert r.transform(X[:50]).shape == (50, 3)
```
(`PCAReducer.model` exposes the fitted sklearn PCA.)

- [ ] **Step 2: Run to verify failure** — `$PY -m pytest tests/test_reduce.py -v` → FAIL.
- [ ] **Step 3: Implement `reduce.py`.**
- [ ] **Step 4: Run tests** → all pass.
- [ ] **Step 5: Commit** — `git commit -m "Add PCA/UMAP reducers, shared colour fitting and RGB rasters" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"`

---

### Task 6: Notebook 1 and the real downloads

**Files:**
- Create: `notebooks/01_download_embeddings.ipynb`

**Interfaces:**
- Consumes: `get_area`, `get_source(...).download/estimate_download_bytes`, `list_downloaded`, `EmbeddingRaster.open`, `quicklook`, `config.data_dir`.

- [ ] **Step 1: Write the notebook** (create it with `nbformat` from a throwaway script or by hand), cells in this order, each code cell preceded by a short markdown cell:
  1. Title + what the notebook does, the data source (public COG mirror on Source Cooperative, no login), the attribution sentence, and "copy `data/embeddings/` and `data/reducers/` between machines to avoid re-downloading".
  2. Imports.
  3. Settings: `SOURCE = "alphaearth"`, `YEAR = 2025`, `AREAS = [("england", 80), ("leeds", 10), ("london", 10)]`.
  4. Data folder in use (`data_dir()`) and `list_downloaded()`.
  5. Load the three areas with `get_area`; table of label + km²; matplotlib plot of the three boundaries.
  6. For each area: estimated size (MB), `download(...)` (skips if present), elapsed time and file size.
  7. Quick-look: one `quicklook` per area with its boundary (three subplots).
  8. Final `list_downloaded()` summary.
- [ ] **Step 2: Execute it for real** — `$PY -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 notebooks/01_download_embeddings.ipynb`
  Expected: completes; three files listed. Rough sizes: england_80m ≈ 1.3–3 GB, leeds_10m ≈ 0.4–0.7 GB, london_10m ≈ 1–2 GB.
- [ ] **Step 3: Check the quick-looks by eye** — export the quick-look figure to a PNG in the scratchpad and view it: London shows the Thames (with the Isle of Dogs loop) running west→east across the middle; Leeds shows its boundary filled and nothing outside; England has no Wales/Scotland/sea pixels and no seam at 0° longitude. If anything is flipped or shifted, stop and fix Task 4.
- [ ] **Step 4: Commit (with outputs)** — `git add notebooks/01_download_embeddings.ipynb && git commit -m "Add download notebook and run it for England, Leeds and London" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"`

---

### Task 7: Similarity

**Files:**
- Create: `src/embedding_explorer/similarity.py`, `tests/test_similarity.py`

**Interfaces:**
- Consumes: `LoadedEmbeddings` (`vectors`, `valid`, `grid`, `source`, `decode_rows`, `positions`), `Grid`.
- Produces:
  - `query_vector(emb: LoadedEmbeddings, x: float, y: float, radius_m: float = 0.0) -> np.ndarray | None` — decoded float32 `[bands]`: radius 0 → the pixel containing (x, y); otherwise mean of valid pixels whose centres are ≤ `radius_m` from the centre of the pixel containing (x, y); re-normalised to unit length; `None` if outside the grid or no valid pixel.
  - `cosine_similarity_map(emb: LoadedEmbeddings, query: np.ndarray, chunk_rows: int = 1_000_000) -> np.ndarray` — float32 `[h, w]`, true cosine (divide by both norms), NaN where invalid; decodes `chunk_rows` vectors at a time.
  - `similarity_path(source, year, area, resolution, tag: str) -> Path` = `data_dir()/"derived"/source/str(year)/"similarity"/f"{area}_{resolution:g}m_{tag}.tif"`.
  - `write_similarity_raster(sim: np.ndarray, grid: Grid, path: Path) -> Path` — float32 GeoTIFF, nodata NaN, tiled 512, no or fast compression, overviews `[2, 4, 8, 16, 32]` average.

- [ ] **Step 1: Write the failing tests** in `tests/test_similarity.py`

```python
import time, numpy as np, rasterio
from embedding_explorer.grid import Grid, BNG
from embedding_explorer.similarity import query_vector, cosine_similarity_map, write_similarity_raster
from embedding_explorer.store import LoadedEmbeddings
from embedding_explorer.sources import get_source
from helpers import make_raster

G = Grid(BNG, 10, 400000, 431000, 6, 5)
rng = np.random.default_rng(1)
D = rng.integers(-100, 100, (4, 5, 6)).astype(np.int8); D[:, 0, 0] = -128

def _emb(tmp):
    return make_raster("t", D, G).load_valid()

def test_matches_brute_force(tmp_data_dir):
    e = _emb(tmp_data_dir)
    q = np.array([0.5, -0.5, 0.5, 0.5], np.float32)
    sim = cosine_similarity_map(e, q, chunk_rows=7)
    X = D.reshape(4, -1).T / 100
    expect = (X @ q) / (np.linalg.norm(X, axis=1) * np.linalg.norm(q))
    expect[0] = np.nan
    assert np.allclose(sim.ravel(), expect, equal_nan=True) and sim.dtype == np.float32

def test_query_vector_pixel_and_radius(tmp_data_dir):
    e = _emb(tmp_data_dir)
    x, y = 400000 + 35, 431000 - 25                   # pixel row 2, col 3
    v = query_vector(e, x, y)
    expect = D[:, 2, 3] / 100
    assert np.allclose(v, expect / np.linalg.norm(expect), atol=1e-6)
    v2 = query_vector(e, x, y, radius_m=10)           # centre + 4 neighbours
    m = sum(D[:, r, c] / 100 for r, c in [(2, 3), (1, 3), (3, 3), (2, 2), (2, 4)])
    assert np.allclose(v2, m / np.linalg.norm(m), atol=1e-6)

def test_query_vector_none_outside_or_nodata(tmp_data_dir):
    e = _emb(tmp_data_dir)
    assert query_vector(e, 0, 0) is None
    assert query_vector(e, 400005, 430995) is None     # the nodata pixel (0, 0)

def test_write_similarity_raster(tmp_data_dir, tmp_path):
    e = _emb(tmp_data_dir)
    sim = cosine_similarity_map(e, np.ones(4, np.float32))
    p = write_similarity_raster(sim, G, tmp_path / "s.tif")
    with rasterio.open(p) as src:
        assert src.dtypes[0] == "float32" and np.isnan(src.read(1)[0, 0]) and src.crs.to_epsg() == 27700

def test_speed_two_million_pixels():
    n = 2_000_000
    e = LoadedEmbeddings(vectors=rng.integers(-127, 127, (n, 64)).astype(np.int8),
                         valid=np.ones((1000, 2000), bool), grid=Grid(BNG, 10, 0, 10000, 2000, 1000),
                         source=get_source("alphaearth"))
    t = time.perf_counter(); cosine_similarity_map(e, np.ones(64, np.float32)); dt = time.perf_counter() - t
    assert dt < 4.0     # London (~16 M valid px) must then fit the ~10 s per click target
```

- [ ] **Step 2: Run to verify failure** — `$PY -m pytest tests/test_similarity.py -v` → FAIL.
- [ ] **Step 3: Implement `similarity.py`.**
- [ ] **Step 4: Run tests** → all pass. Then a real-data timing check: load `EmbeddingRaster.open("alphaearth", 2025, "london", 10).load_valid()`, time `query_vector` + `cosine_similarity_map` + `write_similarity_raster` for one Thames-side point; expected total ≤ 10 s.
- [ ] **Step 5: Commit** — `git commit -m "Add cosine similarity maps" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"`

---

### Task 8: Explorer widget

**Files:**
- Create: `src/embedding_explorer/explore.py`, `tests/test_explore.py`

**Interfaces:**
- Consumes: `EmbeddingRaster`, `store.is_complete/embedding_path`, `get_area`, `get_reducer`, `write_rgb_raster`, `rgb_path`, `shared_reducer_name`, `self_reducer_name`, `DEFAULT_REFERENCE`, `query_vector`, `cosine_similarity_map`, `write_similarity_raster`, `similarity_path`, `get_source(...).attribution`.
- Produces:
  - `lonlat_to_xy(lon, lat, crs=BNG) -> tuple[float, float]`.
  - `colourbar_html(cmap: str, vmin: float, vmax: float, label: str) -> str` (CSS `linear-gradient` sampled from the matplotlib colormap, with min/max labels).
  - `tile_layer_from_raster(path, *, colormap=None, vmin=None, vmax=None, name="", opacity=1.0, attribution="") -> ipyleaflet.TileLayer` (localtileserver `TileClient` + `get_leaflet_tile_layer`).
  - `overlay_from_raster(path, *, colormap=None, vmin=None, vmax=None, max_size=2048, name="", opacity=1.0) -> ipyleaflet.ImageOverlay` (fallback: `WarpedVRT` to EPSG:3857 at ≤ `max_size` px, colour-map single-band rasters, keep RGBA as is, PNG as base64 data URL, bounds `((south, west), (north, east))` in lat/lon).
  - `class Explorer(source="alphaearth", year=2025, areas=DEFAULT_REFERENCE, *, reference=DEFAULT_REFERENCE, method="pca", colour_mode="shared", use_tile_server: bool | None = None, colormap="magma")` with attributes `map` (leafmap `Map`), `controls: dict[str, Widget]` (keys at least `area`, `colours`, `colour_label`, `rgb_opacity`, `sim_opacity`, `show_rgb`, `show_sim`, `sim_range`, `radius`; `controls["area"].options` is a list of `(label, name)` tuples), `readout: ipywidgets.HTML`, `current_area: str`, `loaded: LoadedEmbeddings`, `similarity: np.ndarray | None`, `rgb_path: Path` (RGB raster currently shown), `rgb_layer`, `similarity_layer`, `marker`; methods `show() -> ipywidgets.VBox`, `select_area(name) -> None`, `set_colours(method, mode) -> None`, `handle_click(lat, lon) -> None`.
- Behaviour (decisions the implementer cannot infer):
  - Only areas whose embedding file is complete are offered; none → `FileNotFoundError` mentioning notebook 01.
  - Base layers: Esri World Imagery (default) and OpenStreetMap, switchable via `LayersControl`.
  - Controls: area dropdown; colours dropdown with `"PCA – shared colours"`, `"PCA – this area only"`, `"UMAP – shared colours (slow first time)"`; RGB opacity and similarity opacity sliders (0–1); RGB/similarity visibility checkboxes; similarity range slider (defaults to the 2nd–98th percentile of the latest map); click radius slider 0–200 m, step 10, default 0.
  - A label always states the colour mode, e.g. "Colours: PCA, shared across England / Leeds / London" or "Colours: PCA fitted to Greater London only — not comparable with other areas".
  - `select_area`: release the previous `LoadedEmbeddings` (`del` + `gc.collect()`), load the new one, make the RGB raster if missing (readout says "Computing colours for <label> (first time only)…"), replace the RGB layer, remove any similarity layer, fit the map to the area.
  - `handle_click`: move the marker; `query_vector` with the radius; `None` → readout "No embedding data here (outside <label> or no data)" and **leave the existing similarity layer untouched**; else compute the map, write it with a new incrementing tag (delete the previous similarity file), swap the layer, update the colour bar and readout (clicked lat/lon and similarity at click).
  - Mouse move over the map updates "similarity here: 0.83" from the in-memory array (no disk I/O).
  - `use_tile_server=None`: try tiles; on any exception creating a tile layer switch permanently to overlays and say so once in the readout. `False`: overlays only (used by tests).
  - Map attribution includes the source's `attribution`.

- [ ] **Step 1: Write the failing tests** in `tests/test_explore.py` (headless; `use_tile_server=False`)

```python
import numpy as np, pytest, geopandas as gpd
from shapely.geometry import box
from pyproj import Transformer
from embedding_explorer.grid import Grid, BNG
from embedding_explorer.explore import Explorer, colourbar_html, overlay_from_raster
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
    lat_c, lon_c = _latlon(*((G.bounds[0] + G.bounds[2]) / 2, (G.bounds[1] + G.bounds[3]) / 2))
    assert s < lat_c < n and w < lon_c < e and o.url.startswith("data:image/png;base64,")
```
(The fixture writes `boundaries/a.gpkg` so `get_area("a")` resolves; area `b` has no embeddings and must not be offered.)

- [ ] **Step 2: Run to verify failure** — `$PY -m pytest tests/test_explore.py -v` → FAIL.
- [ ] **Step 3: Implement `explore.py`.**
- [ ] **Step 4: Run tests** → all pass; then the full suite `$PY -m pytest -v` → all pass.
- [ ] **Step 5: Commit** — `git commit -m "Add interactive explorer with RGB and similarity layers" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"`

---

### Task 9: Notebook 2, README and end-to-end check

**Files:**
- Create: `notebooks/02_explore_embeddings.ipynb`
- Modify: `README.md`

**Interfaces:**
- Consumes: everything above.

- [ ] **Step 1: Write notebook 2**, markdown before each code cell:
  1. Title; what the RGB colours mean (the three main directions of variation in the 64-D embeddings: similar colour ⇒ similar embedding, but different colours don't say *how* different — that's what the similarity layer is for); shared vs per-area colours; attribution sentence.
  2. Settings: `SOURCE = "alphaearth"`, `YEAR = 2025`, `AREAS = [("england", 80), ("leeds", 10), ("london", 10)]`, `METHOD = "pca"`.
  3. Fit (or load) the shared reducer with `get_reducer`, then `write_rgb_raster` for every area (progress bars; skipped when present).
  4. Static previews of the three RGB rasters side by side (matplotlib, decimated).
  5. The explorer: `ex = Explorer(SOURCE, YEAR, AREAS); ex.show()` plus a markdown list of what to try (switch to satellite, click a park, change radius, switch colour mode).
  6. Similarity from code: Leeds Town Hall (`lon=-1.5491, lat=53.8002`, radius 50 m) from `leeds` 10 m, compared against all of `england` 80 m; static matplotlib map of the result with a colour bar. Note in markdown that this compares a 10 m detail with 80 m averages.
  7. Optional UMAP section: an active cell fits/loads the shared UMAP reducer, times `transform` on 50,000 sampled pixels and prints the extrapolated time for each area; the cell that writes the UMAP RGB rasters is left commented out, with a markdown warning that it can take tens of minutes for 10 m areas.
- [ ] **Step 2: Execute headless** — `$PY -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=3600 --output /tmp/02_check.ipynb notebooks/02_explore_embeddings.ipynb` → completes without errors (creates the reducer and the three RGB rasters).
- [ ] **Step 3: Interactive check in a browser** — start `$PY -m jupyter lab --no-browser` and open notebook 2. If browser tools are available, drive it; otherwise ask the owner to run it. Check: (a) Leeds RGB layer lines up with the satellite basemap (River Aire, Roundhay Park, city centre); (b) clicking Roundhay Park highlights other green spaces; (c) clicking the North Sea off England says "No embedding data here"; (d) London similarity click returns in about 10 s or less; (e) switching areas works. Fix any issue in Task 8 code (with a test) before continuing.
- [ ] **Step 4: Finish `README.md`** — purpose; setup (`conda env create -f environment.yml`, `jupyter lab`); what each notebook does; data folder (default `data/`, `EMBEDDING_EXPLORER_DATA` or `settings.local.toml` with `data_dir = "/path"`); moving between machines (copy `data/embeddings/` and `data/reducers/`; everything else regenerates); adding an area (one line in `AREA_SPECS`, or `area_from_file` / `area_from_bbox`); adding a source (subclass `EmbeddingSource`, decorate with `@register`, implement `decode`, `download`, `estimate_download_bytes`, import it in `sources/__init__.py`; Tessera notes from spec §11); tests (`pytest`, `pytest -m network`); attribution (CC-BY 4.0, the verbatim sentence); a short "Use of AI" note in the style of the owner's INTEGRATE repo.
- [ ] **Step 5: Clear notebook 2 outputs** — `$PY -m jupyter nbconvert --clear-output --inplace notebooks/02_explore_embeddings.ipynb`
- [ ] **Step 6: Final checks** — `$PY -m pytest -v` (all pass) and `git status` shows no files under `data/`.
- [ ] **Step 7: Commit** — `git add notebooks README.md && git commit -m "Add exploration notebook and finish README" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"`
