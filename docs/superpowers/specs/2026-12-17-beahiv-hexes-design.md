# BEAHIV hexes: design

Date: 2026-12-17. Short design (a small change built on existing parts).

## Intent

Nick wants a feel for **how similar different hexes are** when the AlphaEarth embeddings are averaged into
[BEAHIV](https://github.com/safer-streets/beahiv) hexagons, for an area of choice (default Greater London). Not
for further analysis yet: nothing is exported. Reuse as much existing code as possible.

## Goals

- A new section in notebook 02 with settings `HEX_AREA = ("london", 10)` and `HEX_SIZE = 350`.
- **Static map:** two panels side by side for the chosen area: pixel colours (as now) and hex colours. Both use the same
  shared PCA, so a colour means the same in both.
- **Hex explorer:** a hex version of the interactive map. Clicking a hex colours every hex by its cosine similarity to the
  clicked one. A **Hex size (m)** box changes the size and recalculates on the spot (about 3 s for London). If a hex
  was clicked, its similarity is recomputed at the new size for the same spot. A **Hex outlines** layer can be
  switched on and off.
- No caching: aggregation takes about 3 s for London and 5 s for England (measured on the real data).

## Non-goals and anti-goals

- No saved hex tables or exports. No disk cache.
- England is not optimised. It works, but at 80 m pixels a 350 m hex is only about 4 pixels across, so it looks
  blocky.
- Anti-goals: hex ids that differ from real BEAHIV ids (so use the library, never a re-implementation), and any
  change in how the existing pixel explorer behaves.

## Constraints

- **The grid is Safer Streets' `bh350eef`:** `size=350`, `measure=Measure.EDGE_TO_EDGE` (350 m across, sides ≈ 202 m,
  ≈ 0.106 km² each), `orientation=Orientation.FLAT`. BEAHIV has no default size. The measure and orientation are
  settings in the notebook, and only the size is in the widget.
- BEAHIV needs **Python ≥ 3.13** (it imports `warnings.deprecated`). `environment.yml` goes to `python=3.13`, and
  `pyproject.toml` to `requires-python >= 3.13`. A dry-run solve on osx-arm64 gives the same numpy 2.5.5, numba
  0.68.1 and umap 0.6.0 as now. The existing environment must be recreated once.
- BEAHIV is not on PyPI. Install it with pip from GitHub, pinned to commit `766808b4f83a951dc5ddd38fce341e9a1316aaa9`
  (v0.1.0's id layout plus a vectorised polyfill).
- The embeddings are already on the British National Grid, so cells come from `bng_to_cell` on pixel centres. There
  is no WGS84 step, so the OSTN15 caveat in the BEAHIV README does not apply.
- Valid sizes: any whole metre up to 1,023, then 10 significant binary digits (steps of 2 m up to 2,046 m, and so
  on). The widget snaps to the nearest valid size, with a minimum of 3 pixels across.

## Approaches considered (for drawing hexes on the interactive map)

1. **Paint hexes onto the area's pixel grid and reuse the existing explorer** *(chosen)*. Hex colours and
   hex similarity become ordinary GeoTIFFs, so the tile server, layers, controls and hover readout are all reused. It is fast at
   any hex size, and the edges are drawn in pixel steps (crisp at 10 m).
2. Vector hexes in ipyleaflet (GeoJSON): crisp edges, but each click re-sends every shape (15k hexes is about 3 MB),
   so it is sluggish at 350 m and unusable at 100 m. Little reuse.
3. GPU map widget (lonboard): scales to millions of hexes, but it is a new map stack with different basemaps and controls.
   Almost no reuse.

Chosen: 1 (Claude's call; Nick delegated the how).

## Design

**`src/embedding_explorer/hexes.py` (new)**

- `HexGrid(size=350, measure=EDGE_TO_EDGE, orientation=FLAT)`: frozen dataclass with a readable label, plus
  `nearest_valid_size(size)`.
- `aggregate(loaded: LoadedEmbeddings, hexgrid) -> HexEmbeddings`: pixel centres → `beahiv.bng_to_cell` →
  `np.unique(..., return_inverse=True)`, then chunked decode and a sparse-matrix sum per hex, giving the mean, re-normalised
  to unit length (the same convention as `query_vector` and the README's coarsening note). Peak extra memory is
  bounded by the chunk size.
- `HexEmbeddings`: `ids`, `vectors` (unit length), `counts`, `pixel_hex` (hex index per valid pixel), `valid`,
  `grid`, `hexgrid`. Helpers: `to_pixels(values)` → (h, w) array with NaN outside, `index_at(x, y)`,
  `similarity(i)` (dot product with every hex), `geodataframe()` (via `beahiv.cell_polygons`), and `outline_mask()`
  (pixels on a hex boundary).

**Reuse and light refactoring**

- `write_similarity_raster`: reused as is, for hex similarity broadcast to pixels.
- `reduce.py`: hex colours come from the same reducers (`get_reducer`, shared or per-area). A small
  `write_rgba_raster(rgba, grid, path)` sits beside `write_rgb_raster` and shares its GeoTIFF profile. It is used
  for hex colours and outlines.
- `Explorer` gets a few overridable hooks, with no change in its behaviour: an `area=` start option, a post-load
  hook, "which colour file to show", and "similarity for a click". `HexExplorer(Explorer)` overrides them, swaps
  the Radius slider for Hex size, and adds the outlines toggle. The readout shows the clicked hex's id and pixel count.
- The pixel panel of the static map reuses the notebook's current preview code, moved into a small plotting helper
  so that both places use it.

**Notebook 02:** a new "Hexes (BEAHIV)" section before the optional UMAP section, with settings, the static two-panel map,
and the hex explorer. The markdown explains the grid (350 m across, flat-topped), what a hex colour means (the mean
embedding of its pixels) and the memory used (each explorer holds its area's pixels: about 1 GB for London).

**Tests (offline, synthetic data as in `tests/helpers.py`):** hex ids match `beahiv.bng_to_cell` for pixel centres;
counts add up to the number of valid pixels; means match a direct calculation; the pixel broadcast and `index_at` work;
sizes snap to ones BEAHIV accepts; HexExplorer smoke tests (click inside and outside, change size, outlines).

**Docs:** the README setup section covers recreating the environment for Python 3.13, the notebook table mentions
the hex section, and BEAHIV is added to attribution.

## Left to the builder

Widget layout details, the outline colour, the chunk size, the exact wording of the notebook text, and whether the static
map shows whole hexes or clips them to the boundary.
