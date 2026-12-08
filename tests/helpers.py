"""Test utilities: a tiny fake embedding source and a helper to write synthetic stored rasters."""

import numpy as np
from rasterio.windows import Window

from embedding_explorer.sources import EmbeddingSource, get_source, register
from embedding_explorer.store import EmbeddingRaster, EmbeddingWriter, embedding_path


@register
class FakeSource(EmbeddingSource):
    """4-band int8 source; decode is simply q / 100."""

    name = "fake"
    n_bands = 4
    band_names = ["F0", "F1", "F2", "F3"]
    native_resolution = 10
    available_years = (2025,)
    attribution = "Fake data for tests"
    stored_dtype = "int8"
    nodata = -128

    def decode(self, stored):
        return (np.asarray(stored) / 100).astype(np.float32)

    def download(self, area, year, resolution, *, overwrite=False, workers=8, progress=True, out_path=None):
        raise NotImplementedError

    def estimate_download_bytes(self, area, year, resolution):
        raise NotImplementedError


class FloatFake(FakeSource):
    """Unregistered float source whose nodata is NaN."""

    name = "floatfake"
    stored_dtype = "float32"
    nodata = float("nan")

    def decode(self, stored):
        return np.asarray(stored, np.float32)


def make_raster(area, data, grid, *, source="fake", year=2025, resolution=None):
    """Write `data` (bands, h, w) as a complete stored raster for `area` and open it."""
    src = get_source(source)
    res = resolution or grid.resolution
    path = embedding_path(source, year, area, res)
    with EmbeddingWriter(
        path, grid, band_names=src.band_names, dtype=src.stored_dtype, nodata=src.nodata,
        metadata={"source": source, "year": year, "area": area, "resolution": res},
    ) as w:
        w.write(Window(0, 0, grid.width, grid.height), data)
    return EmbeddingRaster.from_path(path)
