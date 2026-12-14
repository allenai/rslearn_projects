"""Unit tests for the three-step embedding flow's render step."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import zarr

from rslp.large_scale_embeddings import pca, render_pca
from rslp.large_scale_embeddings import pca_store as ps
from rslp.large_scale_embeddings import zarr_store as zs
from rslp.large_scale_embeddings.model import quantize_embeddings
from rslp.large_scale_embeddings.tiling import get_zone_grid
from tests.unit.large_scale_embeddings.pca_fixtures import (
    fit_int8_basis,
    write_olmoearth_run_artifact,
)

RESOLUTION = 10
TILE_SIZE = 2048
SHARD = 512
CHUNK = 256
DIMS = 8
ZONE = 10
EPSG = 32610
MAX_LEVEL = 2
LICENSE_URL = "https://example.invalid/license"
MODEL_URL = "https://huggingface.co/allenai/OlmoEarth-v1_2-Small"
SOURCE_DATA = ["https://sentinel.esa.int/web/sentinel/missions/sentinel-2"]
PROJECTION = {
    "crs": f"EPSG:{EPSG}",
    "x_resolution": RESOLUTION,
    "y_resolution": -RESOLUTION,
}


def _unit_vectors(rng: np.random.Generator, n: int, dims: int) -> np.ndarray:
    scale = np.linspace(1.0, 0.05, dims)
    x = rng.normal(size=(n, dims)) * scale
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def _write_basis(tmp_path: Path, blocks: list[np.ndarray]) -> str:
    """Fit a basis on the valid pixels of the given blocks, as olmoearth_run would."""
    pixels = np.concatenate([b.reshape(DIMS, -1).T for b in blocks])
    pixels = pixels[pixels[:, 0] != zs.NODATA_VALUE]
    return write_olmoearth_run_artifact(
        tmp_path / "embedding_pca.pkl", fit_int8_basis(pixels)
    )


def _build_run(tmp_path: Path, n_windows: int = 3, nodata_last: bool = False) -> dict:
    """Write a small store and a basis fitted on it, returning the paths involved."""
    store_path = str(tmp_path / "s2.zarr")
    zs.init_store(
        store_path=store_path,
        zone_numbers=[ZONE],
        years=[2024],
        model_url=MODEL_URL,
        license_url=LICENSE_URL,
        source_data=SOURCE_DATA,
        resolution=RESOLUTION,
        tile_size=TILE_SIZE,
        dimensions=DIMS,
        chunk_size=CHUNK,
        shard_size=SHARD,
    )
    pca_store_path = str(tmp_path / "pca_v1.zarr")
    ps.init_pca_store(
        pca_store_path=pca_store_path,
        zone_numbers=[ZONE],
        years=[2024],
        model_url=MODEL_URL,
        license_url=LICENSE_URL,
        source_data=SOURCE_DATA,
        resolution=RESOLUTION,
        tile_size=TILE_SIZE,
        chunk_size=CHUNK,
        shard_size=SHARD,
        max_level=MAX_LEVEL,
    )
    _, (origin_x, origin_y), _ = get_zone_grid(ZONE, RESOLUTION, TILE_SIZE)
    rng = np.random.default_rng(3)

    written = []
    blocks = []
    for i in range(n_windows):
        bx0 = origin_x + i * SHARD
        by0 = origin_y + 2 * SHARD
        if nodata_last and i == n_windows - 1:
            block = np.full((DIMS, SHARD, SHARD), zs.NODATA_VALUE, dtype=np.int8)
        else:
            floats = _unit_vectors(rng, SHARD * SHARD, DIMS)
            block = np.asarray(quantize_embeddings(torch.from_numpy(floats))).T.reshape(
                DIMS, SHARD, SHARD
            )
        zs.write_window_region(
            store_path, ZONE, (bx0, by0, bx0 + SHARD, by0 + SHARD), 0, block
        )
        written.append([bx0, by0])
        blocks.append(block)

    # One step 1 marker naming every window, as a single block would produce.
    source_completed = tmp_path / "s2_2024_completed"
    source_completed.mkdir()
    source_marker = (
        source_completed / f"EPSG:{EPSG}_{written[0][0]}_{written[0][1]}.json"
    )
    with source_marker.open("w") as f:
        json.dump(
            {
                "projection": PROJECTION,
                "bounds": [
                    written[0][0],
                    written[0][1],
                    written[-1][0] + SHARD,
                    written[0][1] + SHARD,
                ],
                "time_index": 0,
                "written": written,
                "skipped_no_data": [],
                "skipped_longitude": [],
                "num_filtered_crops": 0,
            },
            f,
        )

    artifact_path = _write_basis(tmp_path, blocks)
    return {
        "store_path": store_path,
        "pca_store_path": pca_store_path,
        "source_completed": str(source_completed),
        "source_marker": str(source_marker),
        "artifact_path": artifact_path,
        "completed_path": str(tmp_path / "pca_2024_completed"),
        "written": written,
        "origin": (origin_x, origin_y),
    }


def test_render_writes_rgb_for_every_written_window(tmp_path: Path) -> None:
    run = _build_run(tmp_path)
    render_pca.render_pca_pipeline(
        store_path=run["store_path"],
        pca_store_path=run["pca_store_path"],
        artifact_path=run["artifact_path"],
        source_marker=run["source_marker"],
        completed_path=run["completed_path"],
        max_level=MAX_LEVEL,
    )

    group = zarr.open_group(store=run["pca_store_path"], path=f"utm{ZONE}", mode="r")
    origin_x, origin_y = run["origin"]
    for bx0, by0 in run["written"]:
        col0, row0 = bx0 - origin_x, by0 - origin_y
        got = np.asarray(
            group[ps.PCA_ARRAY][0, :, row0 : row0 + SHARD, col0 : col0 + SHARD]
        )
        assert got.shape == (ps.PCA_BANDS, SHARD, SHARD)
        assert got.min() >= 1  # fully valid windows never emit the nodata sentinel
        assert len(np.unique(got)) > 50

    marker = json.loads(
        (
            Path(run["completed_path"])
            / render_pca.pca_marker_name(Path(run["source_marker"]))
        ).read_text()
    )
    assert marker["rendered"] == run["written"]
    assert marker["skipped_empty"] == []
    assert marker["artifact_path"] == run["artifact_path"]


def test_render_is_idempotent(tmp_path: Path) -> None:
    run = _build_run(tmp_path)
    kwargs = {
        "store_path": run["store_path"],
        "pca_store_path": run["pca_store_path"],
        "artifact_path": run["artifact_path"],
        "source_marker": run["source_marker"],
        "completed_path": run["completed_path"],
        "max_level": MAX_LEVEL,
    }
    render_pca.render_pca_pipeline(**kwargs)
    marker_path = Path(run["completed_path"]) / render_pca.pca_marker_name(
        Path(run["source_marker"])
    )
    first = marker_path.read_text()

    # Corrupt the array, then re-run: the marker short-circuits so nothing is rewritten.
    group = zarr.open_group(store=run["pca_store_path"], path=f"utm{ZONE}", mode="r+")
    origin_x, origin_y = run["origin"]
    bx0, by0 = run["written"][0]
    col0, row0 = bx0 - origin_x, by0 - origin_y
    group[ps.PCA_ARRAY][0, :, row0 : row0 + SHARD, col0 : col0 + SHARD] = 7

    render_pca.render_pca_pipeline(**kwargs)
    assert marker_path.read_text() == first
    still = np.asarray(
        zarr.open_group(store=run["pca_store_path"], path=f"utm{ZONE}", mode="r")[
            ps.PCA_ARRAY
        ][0, :, row0 : row0 + SHARD, col0 : col0 + SHARD]
    )
    assert (still == 7).all()


def test_render_skips_all_nodata_windows(tmp_path: Path) -> None:
    run = _build_run(tmp_path, nodata_last=True)
    render_pca.render_pca_pipeline(
        store_path=run["store_path"],
        pca_store_path=run["pca_store_path"],
        artifact_path=run["artifact_path"],
        source_marker=run["source_marker"],
        completed_path=run["completed_path"],
        max_level=MAX_LEVEL,
    )
    marker = json.loads(
        (
            Path(run["completed_path"])
            / render_pca.pca_marker_name(Path(run["source_marker"]))
        ).read_text()
    )
    assert marker["skipped_empty"] == [run["written"][-1]]
    assert len(marker["rendered"]) == len(run["written"]) - 1


def test_get_render_jobs_excludes_completed(tmp_path: Path) -> None:
    run = _build_run(tmp_path)
    jobs = render_pca.get_render_jobs(
        store_path=run["store_path"],
        artifact_path=run["artifact_path"],
        pca_store_path=run["pca_store_path"],
        source_completed_paths=[run["source_completed"]],
        completed_path=run["completed_path"],
    )
    assert len(jobs) == 1
    assert "--source_marker" in jobs[0]

    render_pca.render_pca_pipeline(
        store_path=run["store_path"],
        pca_store_path=run["pca_store_path"],
        artifact_path=run["artifact_path"],
        source_marker=run["source_marker"],
        completed_path=run["completed_path"],
        max_level=MAX_LEVEL,
    )
    assert (
        render_pca.get_render_jobs(
            store_path=run["store_path"],
            pca_store_path=run["pca_store_path"],
            artifact_path=run["artifact_path"],
            source_completed_paths=[run["source_completed"]],
            completed_path=run["completed_path"],
        )
        == []
    )


def test_render_without_artifact_is_actionable(tmp_path: Path) -> None:
    run = _build_run(tmp_path)
    with pytest.raises(FileNotFoundError, match="fit-embedding-pca"):
        render_pca.render_pca_pipeline(
            store_path=run["store_path"],
            pca_store_path=run["pca_store_path"],
            artifact_path=str(tmp_path / "absent"),
            source_marker=run["source_marker"],
            completed_path=run["completed_path"],
        )


def test_annotate_pca_store_records_provenance(tmp_path: Path) -> None:
    run = _build_run(tmp_path)
    render_pca.annotate_pca_store(
        run["pca_store_path"], run["artifact_path"], max_level=MAX_LEVEL
    )

    group = zarr.open_group(store=run["pca_store_path"], path=f"utm{ZONE}", mode="r")
    attrs = dict(group[ps.PCA_ARRAY].attrs)
    assert attrs["geoemb:pca_components"] == pca.PCA_N_COMPONENTS
    assert attrs["geoemb:pca_artifact_path"] == run["artifact_path"]
    assert attrs["geoemb:pca_source_artifact"] == run["artifact_path"]
    assert attrs["geoemb:pca_input_space"] == "int8"
    assert "do not use these bands as features" in attrs["geoemb:pca_note"]

    # Every level carries the provenance, since any of them can be served.
    for level in range(MAX_LEVEL + 1):
        name = ps.pca_level_array_name(level)
        assert name in group, name
        assert (
            dict(group[name].attrs)["geoemb:pca_artifact_path"] == run["artifact_path"]
        )


def test_render_writes_every_pyramid_level(tmp_path: Path) -> None:
    """A window must land at every level, each covering the same ground."""
    run = _build_run(tmp_path)
    render_pca.render_pca_pipeline(
        store_path=run["store_path"],
        pca_store_path=run["pca_store_path"],
        artifact_path=run["artifact_path"],
        source_marker=run["source_marker"],
        completed_path=run["completed_path"],
        max_level=MAX_LEVEL,
    )

    group = zarr.open_group(store=run["pca_store_path"], path=f"utm{ZONE}", mode="r")
    origin_x, origin_y = run["origin"]
    bx0, by0 = run["written"][0]
    col0, row0 = bx0 - origin_x, by0 - origin_y

    for level in range(MAX_LEVEL + 1):
        factor = 2**level
        name = ps.pca_level_array_name(level)
        size = SHARD // factor
        got = np.asarray(
            group[name][
                0,
                :,
                row0 // factor : row0 // factor + size,
                col0 // factor : col0 // factor + size,
            ]
        )
        assert got.shape == (ps.PCA_BANDS, size, size), name
        # Fully-valid window, so no level may emit the reserved nodata value.
        assert got.min() >= 1, name
        # One shard per window footprint at every level keeps writes lock-free.
        assert group[name].shards[2] == size, name

    marker = json.loads(
        (
            Path(run["completed_path"])
            / render_pca.pca_marker_name(Path(run["source_marker"]))
        ).read_text()
    )
    assert marker["max_level"] == MAX_LEVEL
    assert marker["levels"] == [
        ps.pca_level_array_name(k) for k in range(MAX_LEVEL + 1)
    ]
    assert marker["pca_store_path"] == run["pca_store_path"]


def test_init_pca_store_rejects_indivisible_max_level(tmp_path: Path) -> None:
    """Every level must keep one shard per window, so the shard must divide down."""
    with pytest.raises(ValueError, match="divisible by 2\\*\\*max_level"):
        ps.init_pca_store(
            pca_store_path=str(tmp_path / "bad.zarr"),
            zone_numbers=[ZONE],
            years=[2024],
            model_url=MODEL_URL,
            license_url=LICENSE_URL,
            source_data=SOURCE_DATA,
            resolution=RESOLUTION,
            tile_size=TILE_SIZE,
            chunk_size=CHUNK,
            shard_size=512,
            max_level=10,
        )


def test_init_pca_store_records_multiscales(tmp_path: Path) -> None:
    path = str(tmp_path / "pca_v1.zarr")
    ps.init_pca_store(
        pca_store_path=path,
        zone_numbers=[ZONE],
        years=[2024],
        model_url=MODEL_URL,
        license_url=LICENSE_URL,
        source_data=SOURCE_DATA,
        resolution=RESOLUTION,
        tile_size=TILE_SIZE,
        chunk_size=CHUNK,
        shard_size=SHARD,
        max_level=MAX_LEVEL,
    )
    root = zarr.open_group(store=path, mode="r")
    scales = dict(root.attrs)["geoemb:multiscales"]
    assert [s["factor"] for s in scales] == [2**k for k in range(MAX_LEVEL + 1)]
    assert [s["resolution"] for s in scales] == [
        RESOLUTION * 2**k for k in range(MAX_LEVEL + 1)
    ]
    # The embeddings store is untouched by this: no pca arrays leak into it.
    assert "geoemb:multiscales" in dict(root[f"utm{ZONE}"].attrs)


def test_two_years_do_not_collide_on_one_marker(tmp_path: Path) -> None:
    """Step 1 gives a block the same file name in every year's directory.

    Keying step 3's marker on the file name alone therefore collapses all years onto one
    marker: the first year written makes the rest look already done and they are silently
    skipped. This asserts each year gets its own marker and its own rendered output.
    """
    run = _build_run(tmp_path)
    source_2022 = Path(run["source_marker"])

    # A second year, same block, identical file name in a sibling directory.
    completed_2023 = tmp_path / "s2_2023_completed"
    completed_2023.mkdir()
    source_2023 = completed_2023 / source_2022.name
    marker = json.loads(source_2022.read_text())
    marker["time_index"] = 0  # single-year store in this fixture
    source_2023.write_text(json.dumps(marker))
    assert source_2022.name == source_2023.name, "fixture must reuse the name"

    for src in (source_2022, source_2023):
        render_pca.render_pca_pipeline(
            store_path=run["store_path"],
            pca_store_path=run["pca_store_path"],
            artifact_path=run["artifact_path"],
            source_marker=str(src),
            completed_path=run["completed_path"],
            max_level=MAX_LEVEL,
        )

    written = sorted(p.name for p in Path(run["completed_path"]).iterdir())
    assert len(written) == 2, f"expected one marker per year, got {written}"

    # Each marker points back at its own year's source.
    sources = {
        json.loads((Path(run["completed_path"]) / n).read_text())["source_marker"]
        for n in written
    }
    assert sources == {str(source_2022), str(source_2023)}

    # And enumeration considers both done rather than re-offering them.
    remaining = render_pca.get_render_jobs(
        store_path=run["store_path"],
        pca_store_path=run["pca_store_path"],
        artifact_path=run["artifact_path"],
        source_completed_paths=[run["source_completed"], str(completed_2023)],
        completed_path=run["completed_path"],
    )
    assert remaining == [], f"expected nothing left to render, got {len(remaining)}"


def test_annotation_survives_consolidated_metadata(tmp_path: Path) -> None:
    """Annotations must be visible to a default reader, not just on the raw arrays.

    init_pca_store consolidates metadata at creation and readers prefer that snapshot,
    so writing array attrs without re-consolidating leaves the provenance invisible to
    everyone who opens the store normally.
    """
    run = _build_run(tmp_path)
    render_pca.annotate_pca_store(
        run["pca_store_path"], run["artifact_path"], max_level=MAX_LEVEL
    )

    # The default read path is the one that matters.
    group = zarr.open_group(store=run["pca_store_path"], mode="r")[f"utm{ZONE}"]
    for name in (ps.pca_level_array_name(k) for k in range(MAX_LEVEL + 1)):
        attrs = dict(group[name].attrs)
        assert attrs.get("geoemb:pca_components") == pca.PCA_N_COMPONENTS, name
        assert "do not use these bands as features" in attrs["geoemb:pca_note"], name


def test_render_maps_source_year_onto_the_pca_store_axis(tmp_path: Path) -> None:
    """A derived store need not share the source's time axis.

    The marker's time_index addresses the source store, whose axis spans every year the
    archive declares. A pca store built for one year has a single slot, so writing at
    the source index raised "index out of bounds for dimension with length 1" and every
    render job failed. The year is the stable identifier, so translate through it.
    """
    source_years = [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    source_index = source_years.index(2025)
    store_path = str(tmp_path / "s2.zarr")
    zs.init_store(
        store_path=store_path,
        zone_numbers=[ZONE],
        years=source_years,
        model_url=MODEL_URL,
        license_url=LICENSE_URL,
        source_data=SOURCE_DATA,
        resolution=RESOLUTION,
        tile_size=TILE_SIZE,
        dimensions=DIMS,
        chunk_size=CHUNK,
        shard_size=SHARD,
    )
    pca_store_path = str(tmp_path / "pca_v1.zarr")
    ps.init_pca_store(
        pca_store_path=pca_store_path,
        zone_numbers=[ZONE],
        years=[2025],
        model_url=MODEL_URL,
        license_url=LICENSE_URL,
        source_data=SOURCE_DATA,
        resolution=RESOLUTION,
        tile_size=TILE_SIZE,
        chunk_size=CHUNK,
        shard_size=SHARD,
        max_level=MAX_LEVEL,
    )
    _, (origin_x, origin_y), _ = get_zone_grid(ZONE, RESOLUTION, TILE_SIZE)
    rng = np.random.default_rng(11)
    bx0, by0 = origin_x, origin_y + 2 * SHARD
    floats = _unit_vectors(rng, SHARD * SHARD, DIMS)
    block = np.asarray(quantize_embeddings(torch.from_numpy(floats))).T.reshape(
        DIMS, SHARD, SHARD
    )
    zs.write_window_region(
        store_path, ZONE, (bx0, by0, bx0 + SHARD, by0 + SHARD), source_index, block
    )

    source_completed = tmp_path / "s2_2025_completed"
    source_completed.mkdir()
    source_marker = source_completed / f"EPSG:{EPSG}_{bx0}_{by0}.json"
    with source_marker.open("w") as f:
        json.dump(
            {
                "projection": PROJECTION,
                "bounds": [bx0, by0, bx0 + SHARD, by0 + SHARD],
                "time_index": source_index,
                "written": [[bx0, by0]],
                "skipped_no_data": [],
                "skipped_longitude": [],
                "num_filtered_crops": 0,
            },
            f,
        )
    artifact_path = _write_basis(tmp_path, [block])

    render_pca.render_pca_pipeline(
        store_path=store_path,
        pca_store_path=pca_store_path,
        artifact_path=artifact_path,
        source_marker=str(source_marker),
        completed_path=str(tmp_path / "pca_2025_completed"),
        max_level=MAX_LEVEL,
    )

    # Written at the pca store's own index for 2025, which is 0, not the source's 8.
    group = zarr.open_group(pca_store_path, path=zs.zone_group_name(ZONE), mode="r")
    rgb = np.asarray(
        group[ps.pca_level_array_name(0)][
            0, :, by0 - origin_y : by0 - origin_y + SHARD, 0:SHARD
        ]
    )
    assert rgb.any(), "nothing was written at the pca store's index for 2025"


def test_render_rejects_a_year_absent_from_the_pca_store(tmp_path: Path) -> None:
    """Naming the missing year beats an opaque out-of-bounds error deep in zarr."""
    run = _build_run(tmp_path, n_windows=1)
    other_pca = str(tmp_path / "pca_other.zarr")
    ps.init_pca_store(
        pca_store_path=other_pca,
        zone_numbers=[ZONE],
        years=[1999],
        model_url=MODEL_URL,
        license_url=LICENSE_URL,
        source_data=SOURCE_DATA,
        resolution=RESOLUTION,
        tile_size=TILE_SIZE,
        chunk_size=CHUNK,
        shard_size=SHARD,
        max_level=MAX_LEVEL,
    )
    with pytest.raises(ValueError, match="not on the pca store's time axis"):
        render_pca.render_pca_pipeline(
            store_path=run["store_path"],
            pca_store_path=other_pca,
            artifact_path=run["artifact_path"],
            source_marker=run["source_marker"],
            completed_path=run["completed_path"],
            max_level=MAX_LEVEL,
        )


def test_render_targets_writes_each_store_from_one_read(tmp_path: Path) -> None:
    """Two schemes rendered in one pass each land in their own store with their own marker."""
    run = _build_run(tmp_path)
    second_store = str(tmp_path / "pca_second.zarr")
    ps.init_pca_store(
        pca_store_path=second_store,
        zone_numbers=[ZONE],
        years=[2024],
        model_url=MODEL_URL,
        license_url=LICENSE_URL,
        source_data=SOURCE_DATA,
        resolution=RESOLUTION,
        tile_size=TILE_SIZE,
        chunk_size=CHUNK,
        shard_size=SHARD,
        max_level=MAX_LEVEL,
    )
    # A second basis: the first one's components with their signs flipped, so the two
    # stores must differ wherever the projection is off-center.
    artifact = pca.PcaArtifact.load(run["artifact_path"])
    flipped = write_olmoearth_run_artifact(
        tmp_path / "flipped.pkl",
        pca.PcaArtifact(
            mean=artifact.mean,
            components=-artifact.components,
            norm_bounds=-artifact.norm_bounds[::-1],
            explained_variance_ratio=artifact.explained_variance_ratio,
        ),
    )
    targets = [
        {
            "pca_store_path": run["pca_store_path"],
            "artifact_path": run["artifact_path"],
            "completed_path": run["completed_path"],
        },
        {
            "pca_store_path": second_store,
            "artifact_path": flipped,
            "completed_path": str(tmp_path / "second_completed"),
        },
    ]
    render_pca.render_pca_targets_pipeline(
        store_path=run["store_path"],
        source_marker=run["source_marker"],
        targets=targets,
        max_level=MAX_LEVEL,
    )

    origin_x, origin_y = run["origin"]
    bx0, by0 = run["written"][0]
    col0, row0 = bx0 - origin_x, by0 - origin_y
    first, second = (
        np.asarray(
            zarr.open_group(store=s, path=f"utm{ZONE}", mode="r")[ps.PCA_ARRAY][
                0, :, row0 : row0 + SHARD, col0 : col0 + SHARD
            ]
        )
        for s in (run["pca_store_path"], second_store)
    )
    assert first.min() >= 1 and second.min() >= 1
    assert not np.array_equal(first, second)
    for target in targets:
        marker = Path(target["completed_path"]) / render_pca.pca_marker_name(
            Path(run["source_marker"])
        )
        assert json.loads(marker.read_text())["rendered"] == run["written"]


def test_render_targets_skips_a_target_already_done(tmp_path: Path) -> None:
    """A finished target is left alone while an unfinished one is still rendered."""
    run = _build_run(tmp_path)
    done = {
        "pca_store_path": run["pca_store_path"],
        "artifact_path": run["artifact_path"],
        "completed_path": run["completed_path"],
    }
    render_pca.render_pca_targets_pipeline(
        store_path=run["store_path"],
        source_marker=run["source_marker"],
        targets=[done],
        max_level=MAX_LEVEL,
    )
    marker = Path(run["completed_path"]) / render_pca.pca_marker_name(
        Path(run["source_marker"])
    )
    before = marker.read_text()

    second_store = str(tmp_path / "pca_second.zarr")
    ps.init_pca_store(
        pca_store_path=second_store,
        zone_numbers=[ZONE],
        years=[2024],
        model_url=MODEL_URL,
        license_url=LICENSE_URL,
        source_data=SOURCE_DATA,
        resolution=RESOLUTION,
        tile_size=TILE_SIZE,
        chunk_size=CHUNK,
        shard_size=SHARD,
        max_level=MAX_LEVEL,
    )
    pending = {
        "pca_store_path": second_store,
        "artifact_path": run["artifact_path"],
        "completed_path": str(tmp_path / "second_completed"),
    }
    render_pca.render_pca_targets_pipeline(
        store_path=run["store_path"],
        source_marker=run["source_marker"],
        targets=[done, pending],
        max_level=MAX_LEVEL,
    )
    assert marker.read_text() == before
    assert (Path(pending["completed_path"]) / marker.name).exists()


def test_annotation_writes_through_the_stamping_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Annotation rewrites zarr.json, so it must keep the metadata Cache-Control."""
    run = _build_run(tmp_path)
    opened: list[str] = []
    real = render_pca.writable_store

    def spy(path: str, storage_options: object = None) -> object:
        opened.append(path)
        return real(path, storage_options)  # type: ignore[arg-type]

    monkeypatch.setattr(render_pca, "writable_store", spy)
    render_pca.annotate_pca_store(
        run["pca_store_path"], run["artifact_path"], max_level=MAX_LEVEL
    )
    assert opened == [run["pca_store_path"]]


def test_render_jobs_name_a_registered_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unregistered name is only caught on the cluster, after every worker rejects.

    The entry carries no error text, so the stage looks like it is running slowly
    rather than failing.
    """
    import importlib

    import rslp.common.worker

    run = _build_run(tmp_path)
    sent: list[tuple[str, str]] = []

    def spy(
        queue_name: str,
        rslp_project: str,
        rslp_workflow: str,
        args_list: list[list[str]],
        **kwargs: object,
    ) -> None:
        sent.append((rslp_project, rslp_workflow))

    monkeypatch.setattr(rslp.common.worker, "write_jobs", spy)
    render_pca.write_render_jobs(
        store_path=run["store_path"],
        pca_store_path=run["pca_store_path"],
        artifact_path=run["artifact_path"],
        source_completed_paths=[run["source_completed"]],
        completed_path=run["completed_path"],
        queue_name="a-queue",
        max_level=MAX_LEVEL,
    )
    assert sent, "no jobs were enqueued, so the name was never checked"
    project, workflow = sent[0]
    assert workflow in importlib.import_module(f"rslp.{project}").workflows
