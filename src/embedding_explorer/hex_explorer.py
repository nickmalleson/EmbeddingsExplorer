"""The interactive explorer with embeddings averaged into BEAHIV hexes.

Built on `Explorer`: the hexes' colours, similarities and outlines are painted onto the area's pixel grid
and shown with the same tile layers and controls. Clicking a hex colours every hex by its cosine similarity
to the clicked one, and the hex size can be changed on the fly (re-aggregating takes a few seconds).
"""

from __future__ import annotations

import itertools
from dataclasses import replace
from pathlib import Path

import ipywidgets as W

from .explore import Explorer
from .hexes import HexEmbeddings, HexGrid, aggregate, hex_raster_path, min_size, nearest_valid_size
from .reduce import DEFAULT_REFERENCE, Reducer, write_rgba_raster


class HexExplorer(Explorer):
    """`Explorer` for hexes. Display it in a notebook with `HexExplorer(...).show()`.

    `hexgrid` sets the hex size, measure and orientation (default: 350 m edge to edge, flat-topped, the Safer
    Streets grid). Other keyword arguments are passed to `Explorer` (reference, method, colour_mode, ...).
    """

    CLICK_PROMPT = "click a hex to see how similar every other hex is to it."

    def __init__(self, source: str = "alphaearth", year: int = 2025, areas=DEFAULT_REFERENCE, *,
                 area: str | None = "london", hexgrid: HexGrid = HexGrid(), **explorer_kwargs):
        # Set before Explorer.__init__, which shows the first area straight away
        self.hexgrid = hexgrid
        self.hexes: HexEmbeddings | None = None
        self.outline_layer = None
        self._colour_path: Path | None = None
        self._outline_path: Path | None = None
        self._file_counter = itertools.count(1)
        self._last_click: tuple[float, float] | None = None
        self._size_note = ""
        super().__init__(source, year, areas, area=area, **explorer_kwargs)

    # ---- construction -------------------------------------------------------------------------
    def _build_controls(self) -> None:
        super()._build_controls()
        c = self.controls
        c["hex_size"] = W.IntText(value=self.hexgrid.size, description="Hex size (m)", continuous_update=False,
                                  style={"description_width": "initial"}, layout=W.Layout(width="170px"))
        c["hex_info"] = W.HTML()
        c["show_outlines"] = W.Checkbox(value=False, description="Hex outlines", indent=False)
        c["outline_opacity"] = W.FloatSlider(value=0.6, min=0, max=1, step=0.05, description="Opacity")
        c["hex_size"].observe(lambda ch: self._guarded(self.set_hex_size, ch["new"]), names="value")
        for key in ("show_outlines", "outline_opacity"):
            c[key].observe(lambda ch: self._apply_opacity(), names="value")

    def show(self) -> W.VBox:
        c = self.controls
        return W.VBox([
            W.HBox([c["area"], c["colours"], c["basemap"]]),
            c["colour_label"],
            W.HBox([c["show_rgb"], c["rgb_opacity"], c["show_sim"], c["sim_opacity"]]),
            W.HBox([c["show_outlines"], c["outline_opacity"]]),
            W.HBox([c["sim_range"], c["hex_size"], c["hex_info"]]),
            self.map,
            self.readout,
        ])

    # ---- public actions ---------------------------------------------------------------------------
    def select_area(self, name: str) -> None:
        self._last_click = None
        super().select_area(name)

    def set_hex_size(self, size: float) -> None:
        """Re-make the hexes at another size (snapped to one BEAHIV allows, at least 3 pixels across)."""
        measure = self.hexgrid.measure
        smallest = min_size(self._res[self.current_area], measure)
        used = max(nearest_valid_size(size, measure), smallest)
        if used != size:
            why = (f"hexes must be at least 3 pixels ({smallest} m) across here" if used == smallest
                   else "BEAHIV sizes above 1023 m go in steps, up to 65472 m")
            self._size_note = f"No {size:g} m hexes ({why}), so using {used} m."
        self._sync_size_widget(used)
        if used == self.hexgrid.size and self.hexes is not None:
            self._show_hex_info()
            return
        self.hexgrid = replace(self.hexgrid, size=used)
        self._after_load()
        self._show_rgb()
        if self._last_click is not None:
            self.handle_click(*self._last_click)  # the same spot, at the new size
        self._say(status=f"{self._areas[self.current_area].label}: {self.CLICK_PROMPT}")

    def handle_click(self, lat: float, lon: float) -> None:
        before = self.similarity
        super().handle_click(lat, lon)
        if self.similarity is not before:  # only clicks that found data are remembered
            self._last_click = (lat, lon)

    # ---- hooks ------------------------------------------------------------------------------------
    def _after_load(self) -> None:
        """Make the hexes for the loaded area, and their outlines."""
        smallest = min_size(self._res[self.current_area], self.hexgrid.measure)
        if self.hexgrid.size < smallest:
            self._size_note = (f"{self.hexgrid.size} m hexes would be under 3 pixels across here, "
                               f"so using {smallest} m.")
            self.hexgrid = replace(self.hexgrid, size=smallest)
            self._sync_size_widget(smallest)
        self._say(status=f"Making {self.hexgrid.label}…")
        self.hexes = aggregate(self.loaded, self.hexgrid)
        self._show_hex_info()
        self._show_outlines()

    def _colour_file(self, reducer_name: str, reducer: Reducer) -> Path:
        path = self._new_file(reducer_name)
        write_rgba_raster(self.hexes.rgba(reducer.to_rgb(self.hexes.vectors)), self.hexes.grid, path)
        self._colour_path = path
        return path

    def _click_similarity(self, x: float, y: float):
        i = self.hexes.index_at(x, y)
        if i is None:
            return None
        sim = self.hexes.to_pixels(self.hexes.similarity(i))
        return sim, f" · hex {self.hexes.ids[i]} ({self.hexes.counts[i]:,} pixels)"

    # ---- layers -----------------------------------------------------------------------------------
    def _show_rgb(self) -> None:
        old = self._colour_path
        super()._show_rgb()
        if old is not None and old != self._colour_path:
            old.unlink(missing_ok=True)
        self._raise_outlines()

    def _show_similarity_layer(self) -> None:
        super()._show_similarity_layer()
        self._raise_outlines()

    def _show_outlines(self) -> None:
        old = self._outline_path
        self._outline_path = self._new_file("outlines")
        write_rgba_raster(self.hexes.outline_rgba(), self.hexes.grid, self._outline_path)
        layer = self._make_layer(self._outline_path, name="Hex outlines", opacity=0.0)
        self._swap(self.outline_layer, layer)
        self.outline_layer = layer
        self._apply_opacity()
        if old is not None:
            old.unlink(missing_ok=True)

    def _raise_outlines(self) -> None:
        """Keep the outlines above the colour and similarity layers."""
        layer = self.outline_layer
        if layer is not None and layer in self.map.layers and self.map.layers[-1] is not layer:
            self.map.remove(layer)
            self.map.add(layer)

    def _apply_opacity(self) -> None:
        super()._apply_opacity()
        if self.outline_layer is not None:
            c = self.controls
            self.outline_layer.opacity = c["outline_opacity"].value if c["show_outlines"].value else 0.0

    # ---- helpers ----------------------------------------------------------------------------------
    def _new_file(self, kind: str) -> Path:
        """A fresh file name for a display raster (old ones are deleted once replaced)."""
        tag = f"{self.hexgrid.key}_{kind}_{next(self._file_counter)}"
        return hex_raster_path(self.source_name, self.year, self.current_area, self._res[self.current_area], tag)

    def _show_hex_info(self) -> None:
        note = f"<br><i>{self._size_note}</i>" if self._size_note else ""
        self.controls["hex_info"].value = f"<span style='font-size:12px'>{self.hexes.summary()}{note}</span>"
        self._size_note = ""

    def _sync_size_widget(self, size: int) -> None:
        if self.controls["hex_size"].value != size:
            self._updating = True
            self.controls["hex_size"].value = size
            self._updating = False

    def _colour_label(self) -> str:
        return super()._colour_label() + " · each hex shows the mean embedding of its pixels"
