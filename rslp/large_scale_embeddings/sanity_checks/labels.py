"""External reference rasters the probes are scored against."""

import io
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.errors import RasterioIOError
from rasterio.windows import Window as RasterWindow

from rslp.large_scale_embeddings.sanity_checks.constants import (
    WORLDCLIM_URL,
    WORLDCLIM_VARS,
)
from rslp.log_utils import get_logger

logger = get_logger(__name__)


def worldcover_tile(lon: float, lat: float) -> str:
    """WorldCover's 3 degree tile name, keyed by its south-west corner."""
    la, lo = int(np.floor(lat / 3) * 3), int(np.floor(lon / 3) * 3)
    return (
        f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}"
    )


def dem_tile(lon: float, lat: float) -> str:
    """Copernicus GLO-30's 1 degree tile name, keyed by its south-west corner."""
    la, lo = int(np.floor(lat)), int(np.floor(lon))
    return (
        f"Copernicus_DSM_COG_10_{'N' if la >= 0 else 'S'}{abs(la):02d}_00_"
        f"{'E' if lo >= 0 else 'W'}{abs(lo):03d}_00_DEM"
    )


def sample_tiled(
    lon: np.ndarray,
    lat: np.ndarray,
    tile_of: Callable[[float, float], str],
    url_of: Callable[[str], str],
    missing: float,
    workers: int = 1,
) -> np.ndarray:
    """Nearest-pixel values of a tiled EPSG:4326 raster at points.

    Each overlapping tile is read once, over a window bounding its points. A tile
    that does not exist (open ocean, for both sources here) yields ``missing``.
    """
    out = np.full(lon.shape, missing, dtype=np.float32)
    keys = np.array([tile_of(a, b) for a, b in zip(lon, lat)])

    def one(key: str) -> tuple[np.ndarray, np.ndarray] | None:
        sel = keys == key
        try:
            with rasterio.open(url_of(key)) as src:
                rows, cols = rasterio.transform.rowcol(
                    src.transform, lon[sel], lat[sel]
                )
                rows = np.clip(np.asarray(rows), 0, src.height - 1)
                cols = np.clip(np.asarray(cols), 0, src.width - 1)
                r0, c0 = rows.min(), cols.min()
                win = RasterWindow(c0, r0, cols.max() - c0 + 1, rows.max() - r0 + 1)
                raw = src.read(1, window=win)[rows - r0, cols - c0]
                vals = raw.astype(np.float32)
                if src.nodata is not None:
                    vals[raw == src.nodata] = missing
                return sel, vals
        except RasterioIOError:
            return None

    unique = np.unique(keys)
    with ThreadPoolExecutor(min(workers, len(unique)) or 1) as ex:
        for got in ex.map(one, unique):
            if got is not None:
                out[got[0]] = got[1]
    return out


def worldclim_paths(cache_dir: Path) -> dict[str, Path]:
    """Download WorldClim 2.1 bioclim at 10 arc-minutes once, returning the layers used."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        name: cache_dir / f"wc2.1_10m_bio_{n}.tif" for name, n in WORLDCLIM_VARS.items()
    }
    if not all(p.exists() for p in paths.values()):
        logger.info("downloading %s", WORLDCLIM_URL)
        resp = requests.get(WORLDCLIM_URL, timeout=600)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            for p in paths.values():
                (cache_dir / p.name).write_bytes(zf.read(p.name))
    return paths
