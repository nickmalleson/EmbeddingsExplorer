"""Interactive map for exploring embeddings in Jupyter: RGB colours plus click-to-compare similarity.

Layers are served from local GeoTIFFs by localtileserver (smooth zoom to full resolution). If the tile
server cannot start, the explorer falls back to lower-resolution image overlays.
"""

from __future__ import annotations

import base64
import gc
import io
import itertools
import math
from functools import lru_cache
from pathlib import Path
from typing import ClassVar

import ipyleaflet
import ipywidgets as W
import matplotlib
import numpy as np
import rasterio
from affine import Affine
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform

from .areas import AREA_SPECS, get_area
from .grid import BNG
from .reduce import DEFAULT_REFERENCE, Reducer, get_reducer, rgb_path, write_rgb_raster
from .similarity import cosine_similarity_map, query_vector, similarity_path, write_similarity_raster
from .sources import get_source
from .store import EmbeddingRaster, downloaded_areas

COLOUR_OPTIONS = [
    ("PCA – shared colours", ("pca", "shared")),
    ("PCA – this area only", ("pca", "self")),
    ("UMAP – shared colours (slow first time)", ("umap", "shared")),
]
BASEMAPS = {
    "Satellite": ipyleaflet.basemaps.Esri.WorldImagery,
    "OpenStreetMap": ipyleaflet.basemaps.OpenStreetMap.Mapnik,
}


@lru_cache(maxsize=None)
def _transformer(src, dst) -> Transformer:
    return Transformer.from_crs(src, dst, always_xy=True)


def lonlat_to_xy(lon: float, lat: float, crs: str = BNG) -> tuple[float, float]:
    return _transformer("EPSG:4326", crs).transform(lon, lat)


def colourbar_html(cmap: str, vmin: float, vmax: float, label: str) -> str:
    """A small horizontal colour bar as HTML (CSS gradient sampled from a matplotlib colormap)."""
    cm = matplotlib.colormaps[cmap]
    stops = ", ".join(matplotlib.colors.to_hex(cm(i / 10)) for i in range(11))
    return (
        f'<div style="font-size:12px">{label}'
        f'<div style="display:flex;align-items:center;gap:6px">'
        f"<span>{vmin:.2f}</span>"
        f'<div style="width:180px;height:12px;background:linear-gradient(to right, {stops})"></div>'
        f"<span>{vmax:.2f}</span></div></div>"
    )


def tile_layer_from_raster(path, *, colormap=None, vmin=None, vmax=None, name="", opacity=1.0,
                           attribution="") -> ipyleaflet.TileLayer:
    """A map layer whose tiles are rendered on demand from a local GeoTIFF by localtileserver."""
    from localtileserver import TileClient, get_leaflet_tile_layer

    client = TileClient(str(path))
    layer = get_leaflet_tile_layer(client, colormap=colormap, vmin=vmin, vmax=vmax,
                                   attribution=attribution or None, name=name, opacity=opacity)
    layer._tile_client = client  # keep the client alive as long as the layer
    return layer


def overlay_from_raster(path, *, colormap=None, vmin=None, vmax=None, max_size=2048, name="",
                        opacity=1.0, attribution="") -> ipyleaflet.ImageOverlay:
    """Fallback layer: the raster warped to Web Mercator, downsized and embedded as one PNG."""
    from PIL import Image

    with rasterio.open(path) as src:
        transform, width, height = calculate_default_transform(src.crs, "EPSG:3857", src.width, src.height, *src.bounds)
        scale = max(width, height) / max_size
        if scale > 1:
            w2, h2 = math.ceil(width / scale), math.ceil(height / scale)
            transform = transform * Affine.scale(width / w2, height / h2)
            width, height = w2, h2
        with WarpedVRT(src, crs="EPSG:3857", transform=transform, width=width, height=height,
                       resampling=Resampling.nearest) as vrt:
            data = vrt.read()
            left, bottom, right, top = vrt.bounds
    if data.shape[0] >= 4:  # RGBA raster
        rgba = np.ascontiguousarray(data[:4].transpose(1, 2, 0)).astype(np.uint8)
    else:  # single band: apply the colour map
        v = data[0].astype(np.float32)
        if vmin is None or vmax is None:
            vmin, vmax = np.nanpercentile(v, [2, 98]) if np.isfinite(v).any() else (0.0, 1.0)
        norm = np.clip((v - vmin) / max(vmax - vmin, 1e-12), 0, 1)
        rgba = (matplotlib.colormaps[colormap or "magma"](np.nan_to_num(norm)) * 255).astype(np.uint8)
        rgba[..., 3] = np.where(np.isfinite(v), 255, 0)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG")
    to_ll = _transformer("EPSG:3857", "EPSG:4326")
    west, south = to_ll.transform(left, bottom)
    east, north = to_ll.transform(right, top)
    return ipyleaflet.ImageOverlay(
        url="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii"),
        bounds=((south, west), (north, east)), name=name, opacity=opacity, attribution=attribution,
    )


def view_for_bounds(west, south, east, north, width_px=900, height_px=650) -> tuple[tuple[float, float], int]:
    """Centre (lat, lon) and the largest web-map zoom at which the bounds fit a map of the given size.

    Computed directly so it works before the map is displayed (ipyleaflet's fit_bounds needs the browser).
    """
    def merc_y(lat):
        return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))

    zx = math.log2(width_px * 360 / (256 * max(east - west, 1e-9)))
    zy = math.log2(height_px * 2 * math.pi / (256 * max(merc_y(north) - merc_y(south), 1e-9)))
    centre_lat = math.degrees(2 * math.atan(math.exp((merc_y(north) + merc_y(south)) / 2)) - math.pi / 2)
    return (centre_lat, (west + east) / 2), max(0, min(18, math.floor(min(zx, zy))))


def _area_label(name: str) -> str:
    return AREA_SPECS[name].label if name in AREA_SPECS else name


class Explorer:
    """Interactive map: embedding colours for one area at a time, plus a similarity layer on click.

    Display it in a notebook with `Explorer(...).show()`. It starts on `area` if that is downloaded, otherwise
    on the first downloaded area in `areas`.

    Subclasses (e.g. `HexExplorer`) change what is shown through the hooks `_after_load`, `_colour_file`
    and `_click_similarity`.
    """

    CLICK_PROMPT: ClassVar[str] = "click the map to see how similar every place is to the clicked spot."

    def __init__(self, source: str = "alphaearth", year: int = 2025, areas=DEFAULT_REFERENCE, *,
                 reference=DEFAULT_REFERENCE, method: str = "pca", colour_mode: str = "shared",
                 use_tile_server: bool | None = None, colormap: str = "magma", area: str | None = None):
        self.source_name, self.year = source, year
        self.source = get_source(source)
        self.reference = tuple(tuple(r) for r in reference)
        self.method, self.mode = method, colour_mode
        self.colormap = colormap
        self._tiles_requested = use_tile_server  # None = try the tile server, fall back to overlays
        self._use_tiles = use_tile_server

        present = downloaded_areas(source, year, areas)
        if not present:
            wanted = ", ".join(f"{a} {r:g}m" for a, r in areas)
            raise FileNotFoundError(
                f"No downloaded {source} {year} embeddings for any of: {wanted}. "
                "Run notebook 01 (or copy data/embeddings/ from another machine)."
            )
        self._res = dict(present)
        self._areas = {a: get_area(a) for a, _ in present}

        self.current_area: str | None = None
        self.loaded = None
        self.similarity: np.ndarray | None = None
        self.rgb_path: Path | None = None
        self.rgb_layer = None
        self.similarity_layer = None
        self.marker = None
        self._raster = None
        self._sim_file: Path | None = None
        self._sim_counter = itertools.count(1)
        self._updating = False
        self._text = {"status": "", "notice": "", "click": "", "hover": "", "legend": ""}

        self._build_map()
        self._build_controls()
        start = area if area in self._res else present[0][0]
        if area is not None and area != start:
            self._say(notice=f"<i>{_area_label(area)} is not on this computer; "
                             f"showing {self._areas[start].label} instead.</i>")
        self.select_area(start)

    # ---- construction -------------------------------------------------------------------------
    def _build_map(self) -> None:
        self._basemap_layer = ipyleaflet.TileLayer(base=True, max_zoom=21)
        self._set_basemap("Satellite")
        self.map = ipyleaflet.Map(basemap=self._basemap_layer, center=(53.8, -1.55), zoom=9, max_zoom=21,
                                  scroll_wheel_zoom=True, layout=W.Layout(height="650px"))
        self.map.add(ipyleaflet.ScaleControl(position="bottomleft", imperial=False))
        self.map.add(ipyleaflet.FullScreenControl())
        self.map.on_interaction(self._on_interaction)

    def _build_controls(self) -> None:
        c = {
            "area": W.Dropdown(options=[(self._areas[a].label, a) for a in self._res], description="Area"),
            "colours": W.Dropdown(options=COLOUR_OPTIONS, value=(self.method, self.mode), description="Colours",
                                  layout=W.Layout(width="360px")),
            "basemap": W.Dropdown(options=list(BASEMAPS), value="Satellite", description="Basemap"),
            "colour_label": W.HTML(),
            "show_rgb": W.Checkbox(value=True, description="Embedding colours", indent=False),
            "rgb_opacity": W.FloatSlider(value=0.8, min=0, max=1, step=0.05, description="Opacity"),
            "show_sim": W.Checkbox(value=True, description="Similarity", indent=False),
            "sim_opacity": W.FloatSlider(value=0.85, min=0, max=1, step=0.05, description="Opacity"),
            "sim_range": W.FloatRangeSlider(value=(0.5, 1.0), min=-1, max=1, step=0.01, description="Sim. range",
                                            continuous_update=False, readout_format=".2f"),
            "radius": W.IntSlider(value=0, min=0, max=200, step=10, description="Radius (m)"),
        }
        self.controls = c
        self.readout = W.HTML()
        c["area"].observe(lambda ch: self._guarded(self.select_area, ch["new"]), names="value")
        c["colours"].observe(lambda ch: self._guarded(self.set_colours, *ch["new"]), names="value")
        c["basemap"].observe(lambda ch: self._set_basemap(ch["new"]), names="value")
        for key in ("show_rgb", "rgb_opacity", "show_sim", "sim_opacity"):
            c[key].observe(lambda ch: self._apply_opacity(), names="value")
        c["sim_range"].observe(lambda ch: self._guarded(self._show_similarity_layer), names="value")

    def show(self) -> W.VBox:
        c = self.controls
        return W.VBox([
            W.HBox([c["area"], c["colours"], c["basemap"]]),
            c["colour_label"],
            W.HBox([c["show_rgb"], c["rgb_opacity"], c["show_sim"], c["sim_opacity"]]),
            W.HBox([c["sim_range"], c["radius"]]),
            self.map,
            self.readout,
        ])

    # ---- helpers --------------------------------------------------------------------------------
    def _guarded(self, fn, *args) -> None:
        """Run a widget callback unless we are the ones changing the widget."""
        if not self._updating:
            fn(*args)

    def _say(self, **parts) -> None:
        self._text.update(parts)
        t = self._text
        lines = [t["notice"], t["status"], t["click"], t["hover"]]
        self.readout.value = "<br>".join(x for x in lines if x) + t["legend"]

    def _set_basemap(self, name: str) -> None:
        bm = BASEMAPS[name]
        self._basemap_layer.url = bm.build_url()
        self._basemap_layer.attribution = bm.get("html_attribution", bm.get("attribution", ""))
        self._basemap_layer.name = name

    def _make_layer(self, path, *, name, opacity, colormap=None, vmin=None, vmax=None):
        if self._use_tiles is not False:
            try:
                layer = tile_layer_from_raster(path, colormap=colormap, vmin=vmin, vmax=vmax, name=name,
                                               opacity=opacity, attribution=self.source.attribution)
                self._use_tiles = True
                return layer
            except Exception as e:  # tile server could not start
                if self._tiles_requested:
                    raise
                self._use_tiles = False
                self._say(notice=f"<i>Tile server unavailable ({type(e).__name__}); "
                                 "showing lower-resolution images instead.</i>")
        return overlay_from_raster(path, colormap=colormap, vmin=vmin, vmax=vmax, name=name,
                                   opacity=opacity, attribution=self.source.attribution)

    def _swap(self, old, new) -> None:
        if old is not None and old in self.map.layers:
            self.map.substitute(old, new)
        else:
            self.map.add(new)

    def _apply_opacity(self) -> None:
        c = self.controls
        if self.rgb_layer is not None:
            self.rgb_layer.opacity = c["rgb_opacity"].value if c["show_rgb"].value else 0.0
        if self.similarity_layer is not None:
            self.similarity_layer.opacity = c["sim_opacity"].value if c["show_sim"].value else 0.0

    def _colour_label(self) -> str:
        m = self.method.upper()
        if self.mode == "shared":
            areas = " / ".join(_area_label(a) for a, _ in self.reference)
            return f"<b>Colours:</b> {m}, shared across {areas}"
        return (f"<b>Colours:</b> {m} fitted to {_area_label(self.current_area)} only — "
                "not comparable with other areas")

    # ---- public actions ---------------------------------------------------------------------------
    def select_area(self, name: str) -> None:
        """Show another area: load its embeddings, show its colours, clear the similarity layer."""
        area = self._areas[name]
        self.current_area = name
        self.loaded = None
        self.similarity = None
        gc.collect()
        # Forget the previous area's similarity completely (layer, file, marker), or a later slider change
        # would redraw it over the new area.
        for layer in (self.similarity_layer, self.marker):
            if layer is not None and layer in self.map.layers:
                self.map.remove(layer)
        self.similarity_layer = self.marker = None
        if self._sim_file is not None:
            self._sim_file.unlink(missing_ok=True)
            self._sim_file = None
        self._say(status=f"Loading {area.label}…", click="", hover="", legend="")
        self._raster = EmbeddingRaster.open(self.source_name, self.year, name, self._res[name])
        self.loaded = self._raster.load_valid()
        self._after_load()
        self._show_rgb()
        self.map.center, self.map.zoom = view_for_bounds(*area.bounds_wgs84())
        if self.controls["area"].value != name:
            self._updating = True
            self.controls["area"].value = name
            self._updating = False
        self._say(status=f"{area.label}: {self.CLICK_PROMPT}")

    def set_colours(self, method: str, mode: str) -> None:
        """Switch colour scheme, e.g. ("pca", "shared") or ("pca", "self")."""
        self.method, self.mode = method, mode
        if self.controls["colours"].value != (method, mode):
            self._updating = True
            self.controls["colours"].value = (method, mode)
            self._updating = False
        self._show_rgb()

    def _show_rgb(self) -> None:
        name, res = self.current_area, self._res[self.current_area]
        try:
            if self.mode == "shared":
                rname, reducer = get_reducer(self.source_name, self.year, self.method, reference=self.reference)
            else:
                rname, reducer = get_reducer(self.source_name, self.year, self.method, mode="self",
                                             area=name, resolution=res)
        except FileNotFoundError as e:
            # Shared colours need the reference areas (or the saved reducer file): fall back clearly.
            self._say(notice=f"<i>Shared colours unavailable: {e} Showing colours fitted to this area only.</i>")
            self.mode = "self"
            rname, reducer = get_reducer(self.source_name, self.year, self.method, mode="self",
                                         area=name, resolution=res)
        path = self._colour_file(rname, reducer)
        self.rgb_path = path
        layer = self._make_layer(path, name=f"Embedding colours ({self.method.upper()})",
                                 opacity=self.controls["rgb_opacity"].value)
        self._swap(self.rgb_layer, layer)
        self.rgb_layer = layer
        self.controls["colour_label"].value = self._colour_label()
        self._apply_opacity()

    # ---- hooks for subclasses ----------------------------------------------------------------------
    def _after_load(self) -> None:
        """Called after an area's embeddings are loaded into `self.loaded`, before its colours are shown."""

    def _colour_file(self, reducer_name: str, reducer: Reducer) -> Path:
        """The RGBA GeoTIFF to show as the colour layer (made the first time it is needed)."""
        name, res = self.current_area, self._res[self.current_area]
        path = rgb_path(self.source_name, self.year, name, res, reducer_name)
        if not path.exists():
            self._say(status=f"Computing colours for {self._areas[name].label} (first time only)…")
            write_rgb_raster(self._raster, reducer, reducer_name, progress=False)
        return path

    def _click_similarity(self, x: float, y: float) -> tuple[np.ndarray, str] | None:
        """Similarity of every pixel to the clicked point (x, y), plus text for the readout; None if no data there."""
        radius = self.controls["radius"].value
        q = query_vector(self.loaded, x, y, radius_m=radius)
        if q is None:
            return None
        return cosine_similarity_map(self.loaded, q), (f" (mean of {radius} m radius)" if radius else "")

    def handle_click(self, lat: float, lon: float) -> None:
        """Compare every pixel of the current area with the clicked place."""
        if self.marker is None:
            self.marker = ipyleaflet.CircleMarker(location=(lat, lon), radius=6, color="white", fill_color="black",
                                                  fill_opacity=1, weight=2)
            self.map.add(self.marker)
        else:
            self.marker.location = (lat, lon)
        label = self._areas[self.current_area].label
        x, y = lonlat_to_xy(lon, lat, self.loaded.grid.crs)
        result = self._click_similarity(x, y)
        if result is None:
            self._say(click=f"Clicked {lat:.4f}, {lon:.4f}: <b>No embedding data here</b> "
                            f"(outside {label} or no data).")
            return
        self.similarity, detail = result
        lo, hi = np.nanpercentile(self.similarity, [2, 98])
        self._updating = True
        self.controls["sim_range"].value = (round(float(lo), 2), round(float(hi), 2))
        self._updating = False
        old_file = self._sim_file
        tag = f"click{next(self._sim_counter)}"
        self._sim_file = similarity_path(self.source_name, self.year, self.current_area,
                                         self._res[self.current_area], tag)
        write_similarity_raster(self.similarity, self.loaded.grid, self._sim_file)
        self._show_similarity_layer()
        if old_file is not None:
            old_file.unlink(missing_ok=True)
        r, c = self.loaded.grid.rowcol(x, y)
        at = self.similarity[r, c] if self.loaded.grid.contains(r, c) else np.nan
        at_text = f"{at:.2f}" if np.isfinite(at) else "–"
        self._say(click=f"Clicked {lat:.4f}, {lon:.4f}{detail} · similarity at click: {at_text}")

    def _show_similarity_layer(self) -> None:
        if self._sim_file is None or not self._sim_file.exists():
            return
        vmin, vmax = self.controls["sim_range"].value
        layer = self._make_layer(self._sim_file, name="Similarity", opacity=self.controls["sim_opacity"].value,
                                 colormap=self.colormap, vmin=vmin, vmax=vmax)
        self._swap(self.similarity_layer, layer)
        self.similarity_layer = layer
        self._apply_opacity()
        self._say(legend=colourbar_html(self.colormap, vmin, vmax, "Cosine similarity to the clicked place"))

    def _on_interaction(self, **kwargs) -> None:
        kind = kwargs.get("type")
        if kind not in ("click", "mousemove"):
            return
        lat, lon = kwargs.get("coordinates", (None, None))
        if lat is None:
            return
        if kind == "click":
            self.handle_click(lat, lon)
        elif self.similarity is not None:
            x, y = lonlat_to_xy(lon, lat, self.loaded.grid.crs)
            r, c = self.loaded.grid.rowcol(x, y)
            v = self.similarity[r, c] if self.loaded.grid.contains(r, c) else np.nan
            self._say(hover=f"Similarity here: {v:.2f}" if np.isfinite(v) else "")
