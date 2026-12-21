# EmbeddingExplorer

Tools and notebooks for downloading and exploring **geospatial foundation-model (GeoFM) embeddings**. It
starts with Google DeepMind's **AlphaEarth Foundations** annual satellite embeddings: every 10 m pixel on Earth
has a 64-number vector summarising what satellites saw there during the year. The notebooks map these vectors
as RGB colours and let you click anywhere to see which other places the model thinks are similar.

![AlphaEarth 2025 embeddings for England (80 m), Leeds (10 m) and Greater London (10 m), shown as RGB colours](docs/images/embedding_colours.jpg)

*AlphaEarth 2025 embeddings reduced to three colours with one PCA shared by all three maps, so a colour means
the same thing everywhere (built-up areas, for example, come out orange). Made with notebook 02.*

The code is a small Python package (`embedding_explorer`) so that later analyses (clustering, zonal statistics,
change over time, ...) can reuse the same loaders, and so that other embedding sources (e.g. Tessera) can be
added without changing the notebooks.

## Setup

macOS with conda. The environment is called `embedding-explorer`:

```bash
conda env create -f environment.yml                       # first time
conda env update -n embedding-explorer -f environment.yml  # after changes to environment.yml
conda activate embedding-explorer
jupyter lab
```

The environment installs this repo as an editable package (`pip install -e .`), so `import embedding_explorer`
works from any notebook. It also installs [BEAHIV](https://github.com/safer-streets/beahiv) (the hex grid) from GitHub,
which needs Python 3.13. No logins or API keys are needed.

**Upgrading from the Python 3.12 environment** (made before the hex section was added): recreate it once.

```bash
conda env remove -n embedding-explorer
conda env create -f environment.yml
```

Saved colours (`data/reducers/`) from the old environment still work. UMAP colours saved under Python 3.12 can't be
loaded under 3.13, so they are fitted again automatically the first time (about 30 s; the colours come out the same).

## Notebooks

| Notebook | What it does |
|---|---|
| `notebooks/01_download_embeddings.ipynb` | Downloads AlphaEarth 2025 embeddings for **England at 80 m**, **Leeds** (local authority district) at **10 m** and **Greater London** at **10 m**. Reads Google's Cloud-Optimised GeoTIFFs from the public [Source Cooperative mirror](https://source.coop/tge-labs/aef), fetching only the parts that cover each area. Everything is reprojected to the British National Grid (EPSG:27700) and clipped to the ONS boundaries. Shows a quick-look map of each area. Downloads already on disk are skipped. |
| `notebooks/02_explore_embeddings.ipynb` | Reduces the 64 dimensions to RGB with PCA, fitted once on all three areas so that colours mean the same everywhere. Opens an **interactive map** (satellite / OpenStreetMap basemap, embedding colours, and a **click-to-compare similarity layer**). Includes a worked example (how similar is every 80 m square of England to the area around Leeds Town Hall?), a **hex section** that averages the embeddings into equal-area [BEAHIV](https://github.com/safer-streets/beahiv) hexagons (by default the Safer Streets grid: 350 m across, for Greater London) with a static map and a hex version of the explorer whose hex size can be changed on the fly, and an optional UMAP section. |

Approximate sizes and times on a fast home connection: Leeds 300 MB (1 min), Greater London 880 MB (2 min),
England 80 m 1.1 GB (6 min). Notebook 01 is committed with its outputs. Notebook 02 is committed without outputs
(the interactive map only works in a live session).

## Data folder

Data are not stored in git. By default everything goes in `data/` at the top of the repo:

```
data/
  embeddings/<source>/<year>/<area>_<res>m.tif + .json   # downloaded embeddings (int8, 64 bands)  <- copy
  reducers/<source>/<year>/*.joblib                      # fitted PCA/UMAP colour models          <- copy
  boundaries/<area>.gpkg                                 # area boundaries (re-downloaded if missing)
  sources/alphaearth/aef_index.parquet                   # AlphaEarth tile index (re-downloaded if missing)
  derived/...                                            # RGB rasters, similarity and hex maps (regenerated)
```

To keep the data somewhere else (e.g. an external disk), either set an environment variable

```bash
export EMBEDDING_EXPLORER_DATA=/Volumes/Data/embedding-explorer
```

or create `settings.local.toml` at the top of the repo (it is git-ignored):

```toml
data_dir = "/Volumes/Data/embedding-explorer"
```

**Moving between computers.** Copy `data/embeddings/` and `data/reducers/` to the other machine. Everything else
is regenerated or re-downloaded automatically. A download only counts as complete once its `.json` file exists
(it is written last), so an interrupted copy or download is never mistaken for a finished one.

## Adding things

**An area.** Named areas live in `AREA_SPECS` in `src/embedding_explorer/areas.py`. Each is one line naming an
[ONS Open Geography](https://geoportal.statistics.gov.uk/) ArcGIS service and a filter, e.g.

```python
"bradford": AreaSpec("bradford", "Bradford", "Local_Authority_Districts_December_2024_Boundaries_UK_BGC", "LAD24CD='E08000032'"),
```

Then add `("bradford", 10)` to `AREAS` in both notebooks. Leave `REFERENCE` in notebook 02 alone: the new area is
coloured with the existing shared colours, so maps you have already made keep their colours. For any other shape, use
`area_from_file("myarea", "boundary.gpkg")` or `area_from_bbox("myarea", (west, south, east, north))`. Both save
the boundary under `data/boundaries/`, so after that `"myarea"` works like a named area.

**An embedding source** (e.g. Tessera). Write a module in `src/embedding_explorer/sources/` that subclasses
`EmbeddingSource`, is decorated with `@register`, sets the class attributes (`name`, `n_bands`, `band_names`,
`native_resolution`, `available_years`, `attribution`, `stored_dtype`, `nodata`), and implements:

- `decode(stored)`: stored values to float32 embeddings;
- `download(area, year, resolution, ...)`: write the area to the shared British National Grid with
  `store.EmbeddingWriter`, which handles the GeoTIFF, metadata and partial-file safety;
- `estimate_download_bytes(area, year, resolution)`.

Then import it in `sources/__init__.py`. The notebooks only need `SOURCE = "tessera"`. Everything downstream
(storage, colours, explorer, similarity) works from the stored raster and the source's `decode`. Notes for
Tessera:

- `geotessera` provides 128 bands at 10 m on a 0.1° tile grid (local UTM per tile), quantised with scales.
  Dequantise, warp onto the BNG grid, and store as int8 + scale or Float16.
- Tessera has no coarse overviews, so England at 80 m needs coarsening: average the 10 m vectors into each
  80 m cell and re-normalise. That is not built yet and would be the one addition to the shared code.

## Tests

```bash
pytest              # fast offline tests (synthetic data)
pytest -m network   # also tests real reads from the AlphaEarth mirror and the ONS boundary service
```

## Attribution

The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind. (CC-BY 4.0)

Hex grid: [BEAHIV](https://github.com/safer-streets/beahiv), © The Safer Streets Researchers (MIT licence).

Boundaries: Office for National Statistics, licensed under the Open Government Licence v3.0. Contains OS data
© Crown copyright and database right.

## Use of AI

This repository was largely written by AI (Claude Opus, via Claude Code). Nick has checked and used the notebooks,
but barely read the underlying code. The design and plan are in `docs/superpowers/` for anyone who wants to see how 
it was put together.
