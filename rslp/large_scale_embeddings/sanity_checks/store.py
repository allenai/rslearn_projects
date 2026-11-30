"""Opening the store and placing its pixels on the ground."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyproj
import zarr
from fsspec.core import url_to_fs

from rslp.large_scale_embeddings.sanity_checks.constants import TILE


@dataclass(frozen=True, eq=False)
class Zone:
    """One zone's array and the pieces needed to place its pixels on the ground."""

    array: zarr.Array
    years: list[int]
    crs: str
    transform: list[float]
    to_lonlat: pyproj.Transformer


@dataclass(frozen=True, eq=False)
class Store:
    """The opened store and its zones."""

    path: str
    root: zarr.Group
    zones: dict[str, Zone] = field(default_factory=dict)

    def zone(self, name: str) -> Zone:
        """Open a zone lazily; consolidated metadata makes this cheap."""
        if name not in self.zones:
            group = self.root[name]
            attrs = group.attrs
            self.zones[name] = Zone(
                array=group["embeddings"],
                years=[int(v) for v in group["time"][:]],
                crs=attrs["proj:code"],
                transform=list(attrs["spatial:transform"]),
                to_lonlat=pyproj.Transformer.from_crs(
                    attrs["proj:code"], "EPSG:4326", always_xy=True
                ),
            )
        return self.zones[name]

    def lonlat(self, name: str, y0: int, x0: int) -> tuple[np.ndarray, np.ndarray]:
        """Pixel-center lon/lat for a TILE x TILE block at (y0, x0)."""
        z = self.zone(name)
        a, _, c, _, e, f = z.transform
        cols = np.arange(x0, x0 + TILE) + 0.5
        rows = np.arange(y0, y0 + TILE) + 0.5
        xx, yy = np.meshgrid(c + a * cols, f + e * rows)
        return z.to_lonlat.transform(xx, yy)


def list_shards(
    store_path: str, time_index: int, storage_options: dict[str, Any]
) -> list[tuple[str, int, int]]:
    """Every written shard for one time index, as (zone, shard row, shard col)."""
    fs, root = url_to_fs(store_path, **storage_options)
    zones = [
        p.rsplit("/", 1)[-1]
        for p in fs.ls(root)
        if p.rsplit("/", 1)[-1].startswith("utm")
    ]

    def one(zone: str) -> list[tuple[str, int, int]]:
        prefix = f"{root}/{zone}/embeddings/c/{time_index}/0/"
        try:
            keys = fs.find(prefix)
        except FileNotFoundError:
            return []
        out = []
        for k in keys:
            sy, sx = k[len(prefix) :].split("/")
            out.append((zone, int(sy), int(sx)))
        return out

    with ThreadPoolExecutor(32) as ex:
        return [s for part in ex.map(one, zones) for s in part]
