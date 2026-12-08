"""The target grid every stored raster is written on: north-up, British National Grid by default."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from affine import Affine
from rasterio.transform import from_origin
from rasterio.windows import Window

BNG = "EPSG:27700"


@dataclass(frozen=True)
class Grid:
    """A north-up raster grid: top-left corner (xmin, ymax), square pixels of `resolution`."""

    crs: str
    resolution: float
    xmin: float
    ymax: float
    width: int
    height: int

    @property
    def transform(self) -> Affine:
        return from_origin(self.xmin, self.ymax, self.resolution, self.resolution)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        r = self.resolution
        return (self.xmin, self.ymax - self.height * r, self.xmin + self.width * r, self.ymax)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    @classmethod
    def from_bounds(cls, bounds, resolution: float, crs: str = BNG) -> Grid:
        """Grid covering `bounds` (xmin, ymin, xmax, ymax), snapped outward to multiples of the resolution.

        Snapping makes grids at the same resolution line up across areas and runs.
        """
        xmin, ymin, xmax, ymax = bounds
        r = resolution
        x0, y0 = math.floor(xmin / r) * r, math.floor(ymin / r) * r
        x1, y1 = math.ceil(xmax / r) * r, math.ceil(ymax / r) * r
        return cls(crs, float(r), float(x0), float(y1), round((x1 - x0) / r), round((y1 - y0) / r))

    def blocks(self, size: int = 1024) -> list[Window]:
        """Non-overlapping windows covering the grid, row-major; edge blocks are truncated."""
        return [
            Window(col, row, min(size, self.width - col), min(size, self.height - row))
            for row in range(0, self.height, size)
            for col in range(0, self.width, size)
        ]

    def window_bounds(self, window: Window) -> tuple[float, float, float, float]:
        r = self.resolution
        x0 = self.xmin + window.col_off * r
        y1 = self.ymax - window.row_off * r
        return (x0, y1 - window.height * r, x0 + window.width * r, y1)

    def rowcol(self, x: float, y: float) -> tuple[int, int]:
        """Pixel (row, col) containing point (x, y); may lie outside the grid."""
        return (math.floor((self.ymax - y) / self.resolution), math.floor((x - self.xmin) / self.resolution))

    def contains(self, row: int, col: int) -> bool:
        return 0 <= row < self.height and 0 <= col < self.width

    def xy(self, row: int, col: int) -> tuple[float, float]:
        """Centre of pixel (row, col)."""
        r = self.resolution
        return (self.xmin + (col + 0.5) * r, self.ymax - (row + 0.5) * r)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Grid:
        return cls(d["crs"], float(d["resolution"]), float(d["xmin"]), float(d["ymax"]), int(d["width"]), int(d["height"]))
