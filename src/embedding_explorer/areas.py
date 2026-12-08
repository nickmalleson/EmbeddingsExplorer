"""Named areas (boundary polygons) to download and explore.

Boundaries come from the ONS Open Geography Portal and are cached in `<data>/boundaries/<name>.gpkg`.
To add an area, add one line to AREA_SPECS, or use `area_from_file` / `area_from_bbox`.
"""

from __future__ import annotations

import urllib.parse
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio.features import geometry_mask
from rasterio.windows import Window
from rasterio.windows import transform as window_transform
from shapely.geometry import box
from shapely.prepared import prep

from .config import data_dir
from .grid import BNG, Grid

ONS_QUERY_URL = (
    "https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/{service}/FeatureServer/0/query"
)


@dataclass(frozen=True)
class AreaSpec:
    """How to fetch an area's boundary from an ONS ArcGIS feature service."""

    name: str
    label: str
    service: str
    where: str


# Generalised (20 m), clipped-to-coastline boundaries. Services verified 2026-12-08.
AREA_SPECS: dict[str, AreaSpec] = {
    "england": AreaSpec("england", "England", "Countries_December_2024_Boundaries_UK_BGC", "CTRY24CD='E92000001'"),
    "leeds": AreaSpec("leeds", "Leeds", "Local_Authority_Districts_December_2024_Boundaries_UK_BGC", "LAD24CD='E08000035'"),
    "london": AreaSpec("london", "Greater London", "Regions_December_2024_Boundaries_EN_BGC", "RGN24CD='E12000007'"),
}


@dataclass
class Area:
    """A named area with its boundary in British National Grid (one dissolved row)."""

    name: str
    label: str
    boundary: gpd.GeoDataFrame

    @property
    def geometry(self):
        return self.boundary.geometry.union_all()

    def grid(self, resolution: float) -> Grid:
        return Grid.from_bounds(tuple(self.boundary.total_bounds), resolution, BNG)

    def mask(self, grid: Grid, window: Window | None = None) -> np.ndarray:
        """Boolean array, True for pixels whose centre lies inside the boundary."""
        if window is None:
            window = Window(0, 0, grid.width, grid.height)
        shape = (int(window.height), int(window.width))
        return geometry_mask(
            [self.geometry], out_shape=shape, transform=window_transform(window, grid.transform),
            invert=True, all_touched=False,
        )

    def intersects_window(self, grid: Grid, window: Window) -> bool:
        if not hasattr(self, "_prepared"):
            self._prepared = prep(self.geometry)
        return self._prepared.intersects(box(*grid.window_bounds(window)))

    def bounds_wgs84(self) -> tuple[float, float, float, float]:
        return tuple(self.boundary.to_crs(4326).total_bounds)


def _boundary_path(name: str) -> Path:
    return data_dir() / "boundaries" / f"{name}.gpkg"


def _clean(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Reproject to BNG and dissolve to a single row."""
    gdf = gdf.to_crs(BNG)
    return gpd.GeoDataFrame(geometry=[gdf.geometry.union_all()], crs=BNG)


def _save(name: str, boundary: gpd.GeoDataFrame) -> None:
    path = _boundary_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    boundary.to_file(path, driver="GPKG")


def _fetch_ons(spec: AreaSpec) -> gpd.GeoDataFrame:
    """Download a boundary from the ONS feature service (as WGS84 GeoJSON), returned in BNG."""
    query = urllib.parse.urlencode({"where": spec.where, "outFields": "*", "outSR": 4326, "f": "geojson"})
    gdf = gpd.read_file(ONS_QUERY_URL.format(service=spec.service) + "?" + query)
    if gdf.empty:
        raise RuntimeError(f"ONS returned no features for {spec.name} ({spec.service}, {spec.where})")
    return gdf.to_crs(BNG)


def get_area(name: str) -> Area:
    """Load an area from the boundary cache, fetching it from ONS the first time if it is a known area."""
    spec = AREA_SPECS.get(name)
    label = spec.label if spec else name
    path = _boundary_path(name)
    if path.exists():
        return Area(name, label, _clean(gpd.read_file(path)))
    if spec is None:
        raise KeyError(
            f"Unknown area '{name}'. Known areas: {', '.join(AREA_SPECS)} "
            f"(or create one with area_from_file / area_from_bbox)."
        )
    boundary = _clean(_fetch_ons(spec))
    _save(name, boundary)
    return Area(name, label, boundary)


def area_from_bbox(name: str, bbox_lonlat, label: str | None = None, save: bool = True) -> Area:
    """Area from a (west, south, east, north) bounding box in degrees."""
    boundary = _clean(gpd.GeoDataFrame(geometry=[box(*bbox_lonlat)], crs=4326))
    if save:
        _save(name, boundary)
    return Area(name, label or name, boundary)


def area_from_file(name: str, path, label: str | None = None, save: bool = True) -> Area:
    """Area from any vector file geopandas can read (all features are dissolved into one)."""
    boundary = _clean(gpd.read_file(path))
    if save:
        _save(name, boundary)
    return Area(name, label or name, boundary)
