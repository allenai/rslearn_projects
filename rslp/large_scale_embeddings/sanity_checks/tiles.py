"""Reading one sampled tile: value checks, labeled samples, and year comparisons."""

import hashlib
import json
import random
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rslearn.dataset import Dataset, Window
from rslearn.utils.geometry import Projection
from rslearn.utils.raster_format import GeotiffRasterFormat
from upath import UPath

from rslp.large_scale_embeddings.model import NODATA_VALUE
from rslp.large_scale_embeddings.predict_pipeline import (
    DATASET_CONFIG_FNAME,
    MATERIALIZE_PIPELINE_ARGS,
    PREDICTION_GROUP,
    SENTINEL2_LAYER,
    EmbeddingInputs,
)
from rslp.large_scale_embeddings.sanity_checks.constants import (
    SHARD,
    TILE,
    WORLDCOVER_CLASSES,
    WORLDCOVER_URL,
)
from rslp.large_scale_embeddings.sanity_checks.geometry import dequantize, unit
from rslp.large_scale_embeddings.sanity_checks.labels import (
    sample_tiled,
    worldcover_tile,
)
from rslp.large_scale_embeddings.sanity_checks.store import Store
from rslp.log_utils import get_logger
from rslp.utils.rslearn import materialize_dataset

logger = get_logger(__name__)


@dataclass
class TileResult:
    """What one sampled tile contributes."""

    zone: str
    y0: int
    x0: int
    partial_nodata: int = 0
    all_zero: int = 0
    saturated: int = 0
    values: int = 0
    digest: str = ""
    uniform_q: np.ndarray | None = None
    uniform_yx: np.ndarray | None = None
    valid_bits: np.ndarray | None = None
    uniform_lonlat: np.ndarray | None = None
    uniform_label: np.ndarray | None = None
    strat_q: np.ndarray | None = None
    strat_label: np.ndarray | None = None
    strat_lonlat: np.ndarray | None = None


def tile_origin(zone: str, sy: int, sx: int, rng: random.Random) -> tuple[int, int]:
    """A random inner tile within a shard."""
    k = SHARD // TILE
    return sy * SHARD + TILE * rng.randrange(k), sx * SHARD + TILE * rng.randrange(k)


def stage1_counts(q: np.ndarray, res: TileResult) -> np.ndarray:
    """Record value checks for a tile and return its valid-pixel mask."""
    nod = q == NODATA_VALUE
    any_nod, all_nod = nod.any(0), nod.all(0)
    res.partial_nodata = int((any_nod & ~all_nod).sum())
    valid = ~any_nod
    v = q[:, valid]
    res.all_zero = int((v == 0).all(0).sum())
    res.saturated = int((np.abs(v.astype(np.int16)) == 127).sum())
    res.values = int(v.size)
    if valid.any():
        res.digest = hashlib.sha1(np.where(valid, q, 0).tobytes()).hexdigest()
    return valid


def process_tile(
    store: Store,
    shard: tuple[str, int, int],
    time_index: int,
    uniform_per_tile: int,
    strat_per_class: int,
) -> TileResult:
    """Read one tile, run value checks, and draw the labeled samples."""
    zone, sy, sx = shard
    rng = random.Random(f"{zone}/{sy}/{sx}")
    y0, x0 = tile_origin(zone, sy, sx, rng)
    res = TileResult(zone=zone, y0=y0, x0=x0)
    q = np.asarray(
        store.zone(zone).array[time_index, :, y0 : y0 + TILE, x0 : x0 + TILE]
    )
    valid = stage1_counts(q, res)
    res.valid_bits = np.packbits(valid)
    if not valid.any():
        return res
    lon, lat = store.lonlat(zone, y0, x0)
    ys, xs = np.nonzero(valid)
    pick = rng.sample(range(len(ys)), min(uniform_per_tile, len(ys)))
    res.uniform_q = q[:, ys[pick], xs[pick]].T
    res.uniform_yx = np.stack([ys[pick], xs[pick]], 1)
    res.uniform_lonlat = np.stack([lon[ys[pick], xs[pick]], lat[ys[pick], xs[pick]]], 1)

    labels = sample_tiled(
        lon[valid],
        lat[valid],
        worldcover_tile,
        lambda t: WORLDCOVER_URL.format(tile=t),
        0,
    ).astype(np.int64)
    res.uniform_label = labels[pick]
    chosen = []
    for code in WORLDCOVER_CLASSES:
        idx = np.nonzero(labels == code)[0]
        if len(idx):
            chosen.extend(rng.sample(list(idx), min(strat_per_class, len(idx))))
    if chosen:
        chosen = np.array(chosen)
        res.strat_q = q[:, ys[chosen], xs[chosen]].T
        res.strat_label = labels[chosen]
        res.strat_lonlat = np.stack([lon[valid][chosen], lat[valid][chosen]], 1)
    return res


def year_tile(store: Store, shard: tuple[str, int, int], pixels: int) -> dict:
    """Read one tile across all years: adjacent-year cosine and cross-year repeats."""
    zone, sy, sx = shard
    rng = random.Random(f"years/{zone}/{sy}/{sx}")
    y0, x0 = tile_origin(zone, sy, sx, rng)
    z = store.zone(zone)
    q = np.asarray(z.array[:, :, y0 : y0 + TILE, x0 : x0 + TILE])
    valid = (q != NODATA_VALUE).all(1)
    digests = [
        hashlib.sha1(np.where(valid[t], q[t], 0).tobytes()).hexdigest()
        if valid[t].any()
        else ""
        for t in range(len(q))
    ]
    pairs = {}
    for t in range(len(q) - 1):
        both = valid[t] & valid[t + 1]
        ys, xs = np.nonzero(both)
        if len(ys) < pixels:
            continue
        sel = rng.sample(range(len(ys)), pixels)
        a = unit(dequantize(q[t][:, ys[sel], xs[sel]].T))
        b = unit(dequantize(q[t + 1][:, ys[sel], xs[sel]].T))
        pairs[f"{z.years[t]}-{z.years[t + 1]}"] = ((a * b).sum(1), a, b)
    return {"digests": [d for d in digests if d], "pairs": pairs}


def sentinel2_medians(
    store: Store, tiles: list[TileResult], year: int, ds_path: Path, workers: int
) -> tuple[list[str], list[np.ndarray | None], dict]:
    """Annual median Sentinel-2 reflectance at each tile's uniform pixels.

    Materializes the workers' Sentinel-2 layer over each tile, so the targets are the
    model's own inputs: up to twelve monthly mosaics, of which the median is taken per
    band over the months with data.

    The pipeline writes nodata exactly where every mosaic is empty, so the tiles'
    nodata masks are also compared against the imagery. Mosaics are built per window,
    and these windows are smaller than the workers', so a few scenes can differ.

    Returns:
        the band names; per tile a (pixels, bands) array (NaN where a pixel has no
        data) or None if nothing was materialized; and nodata agreement counts.
    """
    config = json.loads(
        Path(
            DATASET_CONFIG_FNAME.format(
                inputs=EmbeddingInputs.S2_S1_LANDSAT_DISTILLED.value
            )
        ).read_text()
    )
    layer = config["layers"][SENTINEL2_LAYER]
    config["layers"] = {SENTINEL2_LAYER: layer}
    bands = layer["band_sets"][0]["bands"]
    ds_path.mkdir(parents=True, exist_ok=True)
    (ds_path / "config.json").write_text(json.dumps(config))
    dataset = Dataset(UPath(ds_path))
    start = datetime(year, 1, 1, tzinfo=UTC)
    windows = []
    for i, t in enumerate(tiles):
        z = store.zone(t.zone)
        a, _, c, _, e, f = z.transform
        col0, row0 = round(c / a) + t.x0, round(f / e) + t.y0
        window = Window(
            storage=dataset.storage,
            # The pipeline's materialize args only apply to this group.
            group=PREDICTION_GROUP,
            name=str(i),
            projection=Projection(CRS.from_string(z.crs), a, e),
            bounds=(col0, row0, col0 + TILE, row0 + TILE),
            time_range=(start, start + timedelta(days=365)),
            data_factory=dataset.window_data_storage_factory,
        )
        window.save()
        windows.append(window)
    logger.info("materializing Sentinel-2 for %d tiles", len(windows))
    # The workers' pools are sized for a GPU node; cap them for a shared CPU one.
    stages = {
        name: replace(
            stage,
            apply_windows_args=replace(stage.apply_windows_args, workers=workers),
        )
        for name in ("prepare_args", "ingest_args", "materialize_args")
        if (stage := getattr(MATERIALIZE_PIPELINE_ARGS, name))
    }
    materialize_dataset(
        UPath(ds_path),
        materialize_pipeline_args=replace(MATERIALIZE_PIPELINE_ARGS, **stages),
    )

    out: list[np.ndarray | None] = []
    nodata = {"pixels": 0, "nodata_with_imagery": 0, "data_without_imagery": 0}
    for window, t in zip(windows, tiles):
        assert t.uniform_yx is not None and t.valid_bits is not None
        months = []
        has_imagery = np.zeros((TILE, TILE), dtype=bool)
        for layer_name, group_idx in window.list_completed_layers():
            if layer_name != SENTINEL2_LAYER:
                continue
            arr = window.data.read_raster(
                SENTINEL2_LAYER,
                bands,
                GeotiffRasterFormat(),
                bounds=window.bounds,
                group_idx=group_idx,
                resampling=Resampling.nearest,
            ).get_chw_array()
            has_imagery |= (arr != 0).any(0)
            months.append(arr[:, t.uniform_yx[:, 0], t.uniform_yx[:, 1]].T)
        valid = (
            np.unpackbits(t.valid_bits)[: TILE * TILE].reshape(TILE, TILE).astype(bool)
        )
        nodata["pixels"] += TILE * TILE
        nodata["nodata_with_imagery"] += int((~valid & has_imagery).sum())
        nodata["data_without_imagery"] += int((valid & ~has_imagery).sum())
        if not months:
            out.append(None)
            continue
        v = np.stack(months).astype(np.float32)
        # A month with every band zero is a mosaic gap, not a dark pixel.
        v[(v == 0).all(2)] = np.nan
        with np.errstate(all="ignore"):
            out.append(np.nanmedian(v, 0) / 10000)
    return bands, out, nodata
