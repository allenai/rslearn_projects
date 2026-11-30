"""Orchestration: sample the store, run every stage, and judge the gates."""

import argparse
import random
import subprocess  # nosec: fixed argv, no shell
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import zarr

from rslp.large_scale_embeddings.sanity_checks.constants import (
    DEFAULT_STORAGE_OPTIONS,
    DEFAULT_STORE,
    DEM_URL,
    DUPLICATE_COSINE,
    FOLDS,
    GATES,
    KNN_K,
    PREFIX_DIMS,
    S2_GATES,
    WORLDCOVER_CLASSES,
)
from rslp.large_scale_embeddings.sanity_checks.geometry import (
    dequantize,
    geometry,
    unit,
)
from rslp.large_scale_embeddings.sanity_checks.labels import (
    dem_tile,
    sample_tiled,
    worldclim_paths,
)
from rslp.large_scale_embeddings.sanity_checks.probes import (
    classification_metrics,
    knn_predict,
    region_of,
    ridge_oof_r2,
    silhouette_cosine,
)
from rslp.large_scale_embeddings.sanity_checks.store import Store, list_shards
from rslp.large_scale_embeddings.sanity_checks.tiles import (
    process_tile,
    sentinel2_medians,
    year_tile,
)
from rslp.log_utils import get_logger

logger = get_logger(__name__)


def cross_tile_duplicates(x: np.ndarray, tile_id: np.ndarray) -> tuple[float, int]:
    """Highest cosine and count of near-identical pairs between different tiles."""
    u = unit(x)
    best, count = -1.0, 0
    for s in range(0, len(u), 2048):
        sims = u[s : s + 2048] @ u.T
        sims[tile_id[s : s + 2048, None] == tile_id[None, :]] = -1
        best = max(best, float(sims.max()))
        count += int((sims >= DUPLICATE_COSINE).sum())
    return best, count // 2


def evaluate_gates(flat: dict) -> dict:
    """Check each gate whose value was measured."""
    gates = {}
    for key, (op, bound) in {**GATES, **S2_GATES}.items():
        if key not in flat:
            continue
        value = flat[key]
        ok = (
            value == bound
            if op == "=="
            else value <= bound
            if op == "<="
            else value >= bound
        )
        gates[key] = {"value": value, "op": op, "bound": bound, "pass": bool(ok)}
    return gates


def run(args: argparse.Namespace) -> dict:
    """Run every stage and return the results document."""
    storage_options = args.storage_options
    if storage_options is None:
        storage_options = (
            DEFAULT_STORAGE_OPTIONS if args.store_path == DEFAULT_STORE else {}
        )
    store = Store(
        path=args.store_path,
        root=zarr.open_group(
            args.store_path, mode="r", storage_options=storage_options or None
        ),
    )
    probe_zone = store.zone("utm31")
    years = probe_zone.years
    t_main = years.index(args.year)
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)

    logger.info("listing %d shards", args.year)
    shards = list_shards(args.store_path, t_main, storage_options)
    logger.info("%d shards written for %d", len(shards), args.year)
    picks = rng.sample(shards, min(args.tiles, len(shards)))
    with ThreadPoolExecutor(args.workers) as ex:
        tiles = list(
            ex.map(
                lambda s: process_tile(
                    store, s, t_main, args.uniform_per_tile, args.strat_per_class
                ),
                picks,
            )
        )
    logger.info("read %d tiles", len(tiles))

    # Stage 1.
    digests = [t.digest for t in tiles if t.digest]
    with_data = [t for t in tiles if t.uniform_q is not None]
    uq = np.concatenate([t.uniform_q for t in with_data])
    ull = np.concatenate([t.uniform_lonlat for t in with_data])
    ulabel = np.concatenate([t.uniform_label for t in with_data])
    utile = np.repeat(
        np.arange(len(with_data)),
        [len(t.uniform_q) for t in with_data if t.uniform_q is not None],
    )
    x = dequantize(uq)
    best, dup_pairs = cross_tile_duplicates(x, utile)
    stage1 = {
        "tiles_read": len(tiles),
        "tiles_without_data": len(tiles) - len(with_data),
        "pixels": len(x),
        "partial_nodata_pixels": sum(t.partial_nodata for t in tiles),
        "all_zero_pixels": sum(t.all_zero for t in tiles),
        "saturated_fraction": sum(t.saturated for t in tiles)
        / max(sum(t.values for t in tiles), 1),
        "max_cross_tile_cosine": best,
        "cross_tile_pairs_ge_0_99999": dup_pairs,
        "duplicate_tiles": len(digests) - len(set(digests)),
    }

    # Stage 2.
    stage2 = {"128": geometry(x, np_rng), "64": geometry(x[:, :PREFIX_DIMS], np_rng)}

    # Years: tiles written in every year.
    logger.info("listing %d shards for the year check", years[0])
    every_year = set(list_shards(args.store_path, 0, storage_options)) & set(shards)
    year_picks = rng.sample(sorted(every_year), min(args.year_tiles, len(every_year)))
    with ThreadPoolExecutor(args.workers) as ex:
        year_results = list(ex.map(lambda s: year_tile(store, s, 256), year_picks))
    year_digests = [d for r in year_results for d in r["digests"]]
    pair_stats = {}
    for name in sorted({k for r in year_results for k in r["pairs"]}):
        got = [r["pairs"][name] for r in year_results if name in r["pairs"]]
        cos = np.concatenate([g[0] for g in got])
        a = np.concatenate([g[1] for g in got])
        b = np.concatenate([g[2] for g in got])
        null = (a * b[np_rng.permutation(len(b))]).sum(1)
        pair_stats[name] = {
            "pixels": len(cos),
            "median": float(np.median(cos)),
            "p5": float(np.percentile(cos, 5)),
            "null_median": float(np.median(null)),
        }
    years_out = {
        "tiles": len(year_picks),
        "tiles_eligible": len(every_year),
        "pairs": pair_stats,
        "year_cosine_median_min": min(p["median"] for p in pair_stats.values()),
        "duplicate_tiles_across_years": len(year_digests) - len(set(year_digests)),
    }

    # Stage 3: land cover.
    labeled = [t for t in tiles if t.strat_q is not None]
    sq = np.concatenate([t.strat_q for t in labeled])
    sy_ = np.concatenate([t.strat_label for t in labeled])
    sll = np.concatenate([t.strat_lonlat for t in labeled])
    stile = np.repeat(
        np.arange(len(labeled)),
        [len(t.strat_q) for t in labeled if t.strat_q is not None],
    )
    # Cap common classes so the dominant ones do not set the score.
    keep = []
    for code in WORLDCOVER_CLASSES:
        idx = np.nonzero(sy_ == code)[0]
        keep.extend(np_rng.choice(idx, min(len(idx), args.class_cap), replace=False))
    keep = np.sort(np.array(keep))
    codes = [c for c in WORLDCOVER_CLASSES if (sy_[keep] == c).sum() >= FOLDS]
    keep = keep[np.isin(sy_[keep], codes)]
    sx_ = dequantize(sq[keep])
    cls = np.searchsorted(codes, sy_[keep])
    tile_folds = np_rng.permutation(len(labeled)) % FOLDS
    folds = tile_folds[stile[keep]]

    def grouped_knn(feats: np.ndarray) -> dict:
        pred = np.empty(len(cls), dtype=np.int64)
        for f in range(FOLDS):
            tr, te = folds != f, folds == f
            pred[te] = knn_predict(feats[tr], cls[tr], feats[te], len(codes))
        return classification_metrics(cls, pred, len(codes))

    knn128 = grouped_knn(sx_)
    knn64 = grouped_knn(sx_[:, :PREFIX_DIMS])
    sil_idx = np_rng.choice(len(sx_), min(len(sx_), 4000), replace=False)
    land_cover = {
        "classes": [WORLDCOVER_CLASSES[c] for c in codes],
        "class_counts": [int((cls == i).sum()) for i in range(len(codes))],
        "pixels": len(cls),
        "tiles": len(labeled),
        "knn_k": KNN_K,
        "folds": FOLDS,
        "128": knn128,
        "64": {k: v for k, v in knn64.items() if k != "confusion"},
        "silhouette": silhouette_cosine(sx_[sil_idx], cls[sil_idx]),
        "knn_accuracy": knn128["accuracy"],
    }

    # Stage 3: physical variables on the uniform sample.
    logger.info("sampling elevation and climate")
    elev = sample_tiled(
        ull[:, 0],
        ull[:, 1],
        dem_tile,
        lambda t: DEM_URL.format(tile=t),
        np.nan,
        args.workers,
    )
    targets = {"elevation": elev}
    for name, path in worldclim_paths(Path(args.cache_dir)).items():
        with rasterio.open(path) as src:
            vals = np.array([v[0] for v in src.sample(ull)], dtype=np.float32)
            vals[vals == src.nodata] = np.nan
            vals[vals < -1e30] = np.nan
        targets[name] = np.log1p(vals) if name == "precipitation" else vals
    ufolds = np_rng.permutation(len(with_data))[utile] % FOLDS
    # Gate on land, matching the article's land-only golden set; with water is reported
    # alongside. Both are global probes, so between-region spread carries much of R^2.
    land = (ulabel != 0) & (ulabel != 80)
    physical: dict[str, Any] = {}
    for name, y in targets.items():
        finite = np.isfinite(y)
        ok = finite & land
        physical[name] = {
            "pixels": int(ok.sum()),
            "r2_128": ridge_oof_r2(x[ok], y[ok], ufolds[ok]),
            "r2_64": ridge_oof_r2(x[ok, :PREFIX_DIMS], y[ok], ufolds[ok]),
            "r2_128_with_water": ridge_oof_r2(x[finite], y[finite], ufolds[finite]),
        }
    physical["elevation_r2"] = physical["elevation"]["r2_128"]

    # Stage 3: reconstruction, reported without a gate since LGND's bound has no units.
    reconstruction: dict[str, Any] | None = None
    if args.s2_tiles:
        s2_tiles = with_data[: args.s2_tiles]
        bands, medians, nodata = sentinel2_medians(
            store,
            s2_tiles,
            args.year,
            Path(args.cache_dir) / f"s2_{args.year}",
            args.workers,
        )
        got = [i for i, m in enumerate(medians) if m is not None]
        if not got:
            raise ValueError("no Sentinel-2 imagery was materialized for any tile")
        # The uniform sample is laid out tile by tile, in with_data order.
        offsets = np.cumsum(
            [0] + [len(t.uniform_q) for t in with_data if t.uniform_q is not None]
        )
        idx = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in got])
        y = np.concatenate([medians[i] for i in got])
        ok = np.isfinite(y).all(1)
        idx, y = idx[ok], y[ok]
        per_band = {
            b: {
                "r2_128": ridge_oof_r2(x[idx], y[:, j], ufolds[idx]),
                "r2_64": ridge_oof_r2(x[idx, :PREFIX_DIMS], y[:, j], ufolds[idx]),
            }
            for j, b in enumerate(bands)
        }
        reconstruction = {
            "tiles": len(s2_tiles),
            "tiles_with_imagery": len(got),
            "nodata": nodata,
            "pixels": len(idx),
            "bands": per_band,
            "mean_r2_128": float(np.mean([v["r2_128"] for v in per_band.values()])),
            "mean_r2_64": float(np.mean([v["r2_64"] for v in per_band.values()])),
        }

    # Stage 4: leave one region out.
    regions = region_of(sll[keep, 0], sll[keep, 1])
    per_region = {}
    for reg in sorted(set(regions)):
        te = regions == reg
        if te.sum() < 50:
            continue
        pred = knn_predict(sx_[~te], cls[~te], sx_[te], len(codes))
        m = classification_metrics(cls[te], pred, len(codes))
        per_region[reg] = {
            "pixels": int(te.sum()),
            "accuracy": m["accuracy"],
            "balanced_accuracy": m["balanced_accuracy"],
        }
    held_out = float(np.mean([r["accuracy"] for r in per_region.values()]))
    transfer = {
        "random_split_accuracy": knn128["accuracy"],
        "held_out_mean_accuracy": held_out,
        "transfer_ratio": held_out / knn128["accuracy"],
        "regions": per_region,
    }

    flat: dict[str, Any] = {
        **stage1,
        **stage2["128"],
        **years_out,
        **land_cover,
        **physical,
        **transfer,
    }
    if reconstruction is not None:
        flat.update(
            reconstruction["nodata"],
            reconstruction_r2=reconstruction["mean_r2_128"],
        )
    gates = evaluate_gates(flat)

    root_attrs = dict(store.root.attrs)
    commit = subprocess.run(  # nosec: fixed argv
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return {
        "meta": {
            "store": args.store_path,
            "model": root_attrs.get("geoemb:model"),
            "build_version": root_attrs.get("geoemb:build_version"),
            "year": args.year,
            "seed": args.seed,
            "shards_available": len(shards),
            "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "checks_commit": commit,
        },
        "gates": gates,
        "stage1": stage1,
        "stage2": stage2,
        "years": years_out,
        "land_cover": land_cover,
        "physical": physical,
        "reconstruction": reconstruction,
        "transfer": transfer,
    }
