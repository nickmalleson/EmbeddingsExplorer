# EmbeddingExplorer — design

*Date: 2026-12-08 · Status: draft for approval*

## 1. Intent

The owner wants a personal toolkit for looking at **geospatial foundation-model (GeoFM) embeddings** — starting with
Google DeepMind's **AlphaEarth** annual satellite embeddings — so they can see **how similar or different places are**
according to the embeddings. The first use is visual exploration of pixels over England; other analyses will follow
later, so the code must be reusable beyond the two notebooks built now.

It is for the owner only (nobody else needs to be able to run it), but it lives in a GitHub repo and is run from **more than
one computer**. Downloaded data is not stored in git; the owner will copy the data folder between machines by hand to avoid
re-downloading.

## 2. Goals

1. **Notebook 1 — download.** Download AlphaEarth embeddings for chosen areas:
   - **England at a coarse resolution (80 m)** — one country-wide map.
   - **Leeds Local Authority District at 10 m** (full resolution).
   - **Greater London at 10 m**.
2. **Notebook 2 — explore.** Reduce the 64 embedding dimensions to 3 and show them as an **RGB map** on an interactive
   web map, plus a **similarity layer**: click a place and every pixel is shaded by how similar its embedding is to the
   clicked place.
3. **Pluggable sources.** Adding another GeoFM source later (e.g. **Tessera**) means writing one new source module —
   not rewriting the notebooks or the analysis code.
4. **Reusable analysis code** in an importable Python package (`embedding_explorer`), so future notebooks (clustering,
   zonal statistics, change over time, …) can build on the same loaders and helpers.
5. **Multi-machine friendly.** One `environment.yml` recreates the environment; notebooks skip anything already
   downloaded, so copying `data/` to another machine just works.

## 3. Non-goals (for now)

- Implementing Tessera (only make sure the design can take it — see §11).
- An Earth Engine download route (can be added later as a second AlphaEarth backend behind the same interface).
- Aggregation to LSOAs / zonal statistics, clustering, modelling, multi-year change analysis.
- Making the repo usable by other people (Colab support, packaging for PyPI, polished docs).
- A standalone web app outside Jupyter.

## 4. Anti-goals (would make it a failure even if it "works")

- **Mis-oriented or misaligned rasters.** The AlphaEarth files are stored bottom-up; a silently flipped or shifted
  map would invalidate everything. Orientation must be checked by a test, not by eye only.
- **Re-downloading data that is already on disk**, or a half-finished download that looks complete.
- **Notebooks hard-wired to AlphaEarth** (64 bands, int8, etc.) so that adding Tessera means rewriting them.
- **Large data files committed to git.**
- **Colours that mean different things in different maps without saying so** (see §9 on shared vs per-area colour
  fitting).

## 5. Constraints

- Runs on **several Macs, all with ≥16 GB RAM**; the main one is an Apple-silicon Mac with 24 GB RAM, 10 cores,
  ~175 GB free disk. **Jupyter always runs locally** on the machine itself (so localtileserver on `localhost` needs no
  proxy setup). `environment.yml` only needs to work on macOS and should not be pinned to one chip architecture.
- Design for **16 GB**: 10 m London must be processed in blocks — never as one big float32 array (that would be
  ~7.5 GB). Holding the *currently selected* area's int8 raster in memory for fast similarity clicks is fine (London
  ~2 GB, England ~3–4 GB); the explorer should not keep every area in memory at once.
- **Python 3.12** (required by the `geotessera` package, so Tessera can be added later without changing Python).
- Conda environment **`embedding-explorer`** (already created with core packages: numpy, pandas, geopandas, pyarrow,
  rasterio 1.5 / GDAL 3.13, shapely, pyproj, scikit-learn, matplotlib, jupyterlab, ipykernel, ipywidgets, tqdm,
  requests). The builder adds the rest and writes it all into `environment.yml`.
- Local git repo only; **The owner will create the GitHub remote and push** themselves. The builder must not create remotes or
  push.
- AlphaEarth licence is **CC-BY 4.0**; the attribution sentence *"The AlphaEarth Foundations Satellite Embedding
  dataset is produced by Google and Google DeepMind."* must appear in the README and on the map's attribution.

## 6. Approaches considered

### 6.1 How AlphaEarth is downloaded — **picked: public Cloud-Optimised GeoTIFFs**

| | Public COG mirror (picked) | Earth Engine (adapt `9a-DownloadAlphaEarthEmbeddings.ipynb`) |
|---|---|---|
| Login | None (anonymous HTTPS) | Earth Engine auth + Cloud project on every machine |
| Steps | Fully automatic | Export to Drive → manual tile download → merge; or many tiled direct requests (rate-limited, fiddly) |
| Coarse England | Uses the files' built-in overviews (already averaged + re-normalised) | EE computes it, using quota |

Picked by the owner. Reason: no login, no manual Drive step, coarse levels for free. The Earth Engine route stays possible
as a later second backend.

### 6.2 How the map is explored — **picked: interactive web map (leafmap / ipyleaflet + localtileserver)**

| Option | Trade-off |
|---|---|
| **(a) leafmap/ipyleaflet + localtileserver** (picked) | Satellite/OSM basemap under the colours, smooth zoom to 10 m even for all of London (tiles served from local GeoTIFFs), click-to-query in Python. Needs a live Jupyter kernel; the tile server is an extra moving part. |
| (b) HoloViews + Datashader | Great for huge rasters and linked plots; less map-like, heavier dependencies. |
| (c) matplotlib + widgets | Simplest; clumsy zoom, no basemap to check what's on the ground. |

Picked by the owner. Reason: seeing the real landscape under the colours is what makes "how similar are these places"
checkable.

## 7. Repository layout and environment *(builder's call on details; this is the intended shape)*

```
EmbeddingExplorer/
├── README.md                  # what it is, setup, data-folder instructions, attribution
├── environment.yml            # conda env "embedding-explorer"; installs this package with `pip install -e .`
├── pyproject.toml             # makes `embedding_explorer` importable from any notebook
├── .gitignore                 # data/, .ipynb_checkpoints, __pycache__, .DS_Store, local settings
├── src/embedding_explorer/
│   ├── config.py              # where the data folder is (see §8)
│   ├── areas.py               # named areas: boundary + target grid
│   ├── grid.py                # target-grid maths (BNG grid snapped to resolution)
│   ├── store.py               # write/read stored embedding rasters + metadata; "already downloaded?" checks
│   ├── sources/
│   │   ├── base.py            # EmbeddingSource interface (§10)
│   │   ├── __init__.py        # registry: get_source("alphaearth")
│   │   └── alphaearth.py      # AlphaEarth COG implementation
│   ├── reduce.py              # 64-D → 3-D (PCA default; UMAP optional) → RGB GeoTIFF
│   ├── similarity.py          # cosine similarity of every pixel to a query vector
│   └── explore.py             # the leafmap explorer widget
├── notebooks/
│   ├── 01_download_embeddings.ipynb
│   └── 02_explore_embeddings.ipynb
├── tests/                     # pytest; network tests marked and skippable
└── docs/superpowers/specs/    # this document
```

- **Git:** `git init` on branch `main`, sensible commits; no remote, no push.
- **Notebook outputs:** notebook 1 is committed *with* its small outputs (tables, quick-look PNG). Notebook 2 is
  committed with **outputs cleared**, because ipyleaflet widget state is large and doesn't render on GitHub anyway.
  *(Builder's call, flagged for the owner.)*

## 8. Data folder and multiple machines

- Default location: `<repo>/data/` (git-ignored).
- Override, for an external drive or a synced folder: environment variable `EMBEDDING_EXPLORER_DATA`, or an optional
  git-ignored file at the repo root (e.g. `settings.local.toml` with `data_dir = "..."`). Env var wins. *(Exact
  mechanism is the builder's call; it must be a one-line change per machine.)*
- Layout (paths depend only on source, year, area and resolution — never on the machine):

```
data/
├── boundaries/                         # cached boundary files (England, Leeds LAD, Greater London)
├── sources/alphaearth/aef_index.parquet # cached tile index (78 MB, re-used)
├── embeddings/alphaearth/2025/
│   ├── england_80m.tif  (+ .json metadata)
│   ├── leeds_10m.tif    (+ .json)
│   └── london_10m.tif   (+ .json)
├── reducers/alphaearth/2025/           # fitted colour reducers (small; copy these with embeddings/ — see §13.1)
└── derived/alphaearth/2025/            # RGB rasters, similarity rasters (all re-creatable from the above)
```

- A file only counts as present once it is complete: write to a temporary name, then rename. A metadata JSON
  alongside each raster records source, year, resolution, area, CRS, band names, how to decode the stored values,
  and download date.
- Copying `data/` (or at least `data/embeddings/` **and** `data/reducers/`) to another machine is the supported way to
  avoid re-downloading and to keep colours identical; `derived/` can always be regenerated. The README says this.

## 9. Areas and the target grid

| Area | Boundary | Resolution | Approx. size on disk (int8) |
|---|---|---|---|
| `england` | England country boundary (ONS) | 80 m | ~1.5–3 GB |
| `leeds` | Leeds LAD, code **E08000035** (ONS) | 10 m | ~0.6 GB |
| `london` | Greater London = ONS region **E12000007** (the 32 boroughs + City) | 10 m | ~1.9 GB |

- **CRS: British National Grid (EPSG:27700)** for everything — England spans UTM zones 30N and 31N and London straddles
  the zone boundary, so a single national CRS is needed for seamless mosaics, and BNG is what UK data uses.
- Grid origin snapped to multiples of the resolution so grids line up across areas and runs.
- **Pixels outside the area boundary are set to nodata** (sea, Wales, Scotland, neighbouring districts).
- Boundaries come from the **ONS Open Geography Portal** (generalised, clipped versions are fine) and are cached in
  `data/boundaries/`. Which service/vintage to query is the builder's call; areas should be defined in one place so
  that adding a new area (another LAD, a bounding box, or a user-supplied file) is a one-line addition.
- **Default year: 2025** (latest available; mirror covers 2017–2025). Year is a parameter everywhere.

## 10. Source plug-in interface

The core abstraction is: **"give me an area and a year at a resolution → a georeferenced N-band raster on the target
grid"**. Each source owns how it gets there.

An `EmbeddingSource` (abstract base class) exposes at least:

- `name` (e.g. `"alphaearth"`), `n_bands`, `band_names`, `native_resolution`, `available_years`, `attribution`.
- `download(area, year, resolution) -> path` — produce the stored raster for that area on the target grid
  (skips if already present unless `overwrite=True`).
- **Stored encoding + decode:** each source chooses its on-disk dtype (AlphaEarth: native int8, nodata −128) and
  provides `decode(stored_block) -> float32` so analysis code always sees real-valued embeddings. Nothing outside the
  source module may assume 64 bands or int8.
- A block-wise reader shared by all sources (in `store.py`): iterate over windows of a stored raster, yielding decoded
  float32 vectors + a valid mask, so 10 m London never has to sit in memory as float32.

Analysis code (`reduce.py`, `similarity.py`, `explore.py`) and both notebooks only talk to this interface and the
store; the notebooks pick the source by name (`SOURCE = "alphaearth"`).

### 10.1 AlphaEarth source (verified by a probe on 2026-12-08)

- **Index:** `https://data.source.coop/tge-labs/aef/v1/annual/aef_index.parquet` (GeoParquet, ~78 MB, anonymous).
  Columns include `path` (an `s3://us-west-2.opendata.source.coop/...tiff` URL), `year`, `utm_zone`, `crs`, `geom`
  (WGS84 tile footprint), UTM and WGS84 bounds. Download once and cache.
- **Tiles:** 8192×8192 px, 10 m, 64 bands `A00…A63`, **int8, nodata −128**, one CRS per UTM zone (England uses 30N and
  31N). Internal overviews at factors 2…8192 (averaged and re-normalised by Google, safe to use directly).
- **Reading:** rewrite `s3://us-west-2.opendata.source.coop/` → `https://data.source.coop/` and read with
  `/vsicurl/`. **Do not use the `.vrt` files** shipped next to each tile: they reference `/vsis3/` paths and fail
  without extra AWS settings.
- **Orientation:** tiles are stored **bottom-up** (positive y pixel size). Warping each tile with
  `rasterio.vrt.WarpedVRT` onto the north-up BNG target grid (nearest-neighbour, nodata −128) handles the flip,
  reprojection and the 30N/31N mosaic in one step. Probe result: London at 80 m (2 tiles, 763×605 px) read and warped
  in ~16 s; Thames, Isle of Dogs and Heathrow correctly placed; no seam at the zone boundary; all valid pixels have
  unit norm after decoding.
- **Coarse areas:** open each tile at the matching overview (`overview_level=2` → 80 m) before warping.
- **Decode:** `x = sign(q) · (q / 127.5)²`, giving unit-length 64-D vectors.
- **Downloads should be parallel across tiles** and show progress; London at 10 m is ~2 GB of reads.

## 11. Adding Tessera later (design check, not built now)

Tessera (`geotessera` package) gives **128 bands** at 10 m on its own **0.1° tile grid** (each tile in a local UTM
CRS), stored quantised with scales. A `TesseraSource` would fetch tiles with `geotessera`, dequantise, warp onto the
same BNG target grid, and store them in an encoding it chooses (e.g. Float16 GeoTIFF — GDAL 3.13 supports it — or
int8 + scale). It has no built-in coarse overviews, so the base class should offer a **generic coarsening fallback**
(average 10 m vectors into coarse cells, then re-normalise). Nothing else should need to change.

## 12. Notebook 1 — `01_download_embeddings.ipynb`

1. Settings cell: `SOURCE = "alphaearth"`, `YEAR = 2025`, `AREAS = [("england", 80), ("leeds", 10), ("london", 10)]`.
2. Show the data folder being used and what's already there.
3. Load/caches boundaries; plot the three areas on a small map.
4. For each area: estimate download size, download (skipped if present), report time and file size.
5. Quick-look check per area: a static PCA false-colour thumbnail (matplotlib) with the boundary overlaid — the same
   kind of sanity check as the old 9a notebook.
6. Summary table of what is on disk.

Markdown cells explain each step and the data source, in the style of the existing INTEGRATE notebooks.

## 13. Notebook 2 — `02_explore_embeddings.ipynb`

### 13.1 Reducing 64-D → RGB

- **Default: PCA to 3 components**, fitted on a random sample of valid pixels (e.g. ~200k) and then applied block-wise
  to every pixel. Each component is stretched to 0–255 using the 2nd–98th percentiles of the fit sample.
- **Shared colours by default:** fit **one** reducer on a pooled sample from a fixed, named **reference set** of areas
  (default reference set: `england`, `leeds`, `london` for the chosen source and year; fixed random seed; equal
  sample per area), so the same colour means the same thing in England, Leeds and London. *(Builder-check answer;
  the owner's call to change.)*
  - **Fit once, then reuse.** The fitted reducer is saved under a name that records source, year, method and
    reference set (e.g. `pca3_ref-england+leeds+london`). Areas added later (e.g. Manchester) are **coloured with the
    existing fit**, not refitted, so existing maps never change colour. Refitting is an explicit action with a new
    name.
  - **Deterministic signs:** after fitting PCA, flip each component so that its largest-magnitude loading is
    positive, so a refit on the same data gives the same colours.
  - Fitted reducers live in `data/reducers/` (§8) and are copied between machines with the embeddings; if a reducer
    file is missing and a reference area is not on disk, notebook 2 says so clearly instead of silently fitting on a
    different set.
- A setting switches to **per-area** fitting (more contrast within one area, but colours are then not comparable — the
  map must say which mode is on).
- **UMAP** available as an alternative reducer (fit on a sample, then transform). Applying it to all 10 m London
  pixels may be slow; the notebook should warn and estimate time. More reducers should be easy to add.
- Output: 3-band uint8 GeoTIFF with overviews (COG) per source/year/area/reducer-name, cached in `derived/`.

### 13.2 Similarity layer

- Click on the map → convert to BNG → read the embedding at that pixel (optionally the mean over a small radius,
  re-normalised, to reduce noise; radius is a control).
- Compute **cosine similarity** of every pixel in the current area to that vector, block-wise; write a float32 (or
  scaled uint8) GeoTIFF; show it as a layer with a sequential colour map and a legend.
- Target: about **10 s or less** per click for 10 m London on a 16 GB Mac (keeping the selected area's int8 raster
  in memory is fine: ~2 GB for London).
- `similarity.py` must also work from code with any query vector and any area (e.g. a Leeds pixel compared with all of
  England), for later analyses.

### 13.3 The explorer widget

```
[Area: London ▾]  [Colours: PCA ▾]  [Layer opacity ──●──]  [Click radius ─●──]
┌──────────────────────────────────────────────────────┐
│  basemap: satellite (default) / OpenStreetMap         │
│  + embedding RGB layer (toggle on/off)                │
│  + similarity layer, after you click ✕                │
└──────────────────────────────────────────────────────┘
Clicked 51.505N 0.023W · similarity key: low ▮▮▮▮▮ high
```

- Built with **leafmap (ipyleaflet backend) + localtileserver**; layers served from the local GeoTIFFs.
- Controls: area, reducer, opacity per layer, layer toggles, similarity colour stretch, click radius.
- A readout of the clicked coordinates and the similarity value under the cursor/click.
- Map attribution includes the AlphaEarth credit.
- The widget lives in `explore.py`; the notebook only configures and displays it, so later notebooks can reuse it.

## 14. Verification

- **Unit tests (pytest, offline):** AlphaEarth decode; target-grid snapping; **orientation** — a small synthetic
  bottom-up int8 GeoTIFF warped through the same code path must come out north-up with known pixels in the right
  place; block reader correctness; cosine similarity against a brute-force check; reducer fit/apply shapes and
  nodata handling; source registry.
- **Network tests (marked, skippable):** read a tiny window (e.g. 1 km² of Leeds at 10 m) and check shape, CRS,
  unit norms.
- **End-to-end check by the builder:** run notebook 1 for all three areas and notebook 2 for each area, confirm the
  RGB maps line up with the satellite basemap (e.g. the Thames, Leeds city centre, Roundhay Park) and that clicking a
  park highlights other green spaces.

## 15. Left to the builder

- Exact ONS boundary services/vintages and how boundaries are fetched and cached.
- Exact file formats for metadata and saved reducers; COG/compression settings; block sizes; parallelism.
- Exact data-folder override mechanism (§8) as long as it's one line per machine.
- UI details of the explorer (layout, colour maps, how the legend is drawn) within §13.3.
- Any extra dependencies (expected: `leafmap`, `localtileserver`, `ipyleaflet`, `umap-learn`, `joblib`, `pytest`).

## 16. Calls made on the owner's behalf (please check)

- England at **80 m** (rather than 160 m) — sharp enough to see towns and large parks; ~1.5–3 GB.
- **Year 2025** as default.
- **British National Grid** as the common CRS; **nearest-neighbour** resampling (keeps each vector a real embedding).
- **Clip to boundaries** (nodata outside).
- **Shared PCA colours** across areas by default, fitted once on England + Leeds + London and reused for any area
  added later (existing maps never change colour).
- Notebook 2 committed **without outputs**.
- Package name **`embedding_explorer`**, notebooks numbered `01_`, `02_`.
