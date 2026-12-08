"""Unit tests for in-season embeddings (in_season_months)."""

import json
import pathlib
import sys
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rasterio.crs import CRS
from rslearn.dataset import Dataset
from rslearn.dataset.window import WindowLayerData
from rslearn.utils.geometry import Projection
from upath import UPath

from rslp.large_scale_embeddings.in_season_model import InSeasonPeriodTimestamps
from rslp.large_scale_embeddings.model import NODATA_VALUE
from rslp.large_scale_embeddings.predict_pipeline import (
    DATASET_CONFIG_FNAME,
    IN_SEASON_MODEL_CLASS,
    MODEL_CONFIG_FNAME,
    OUTPUT_LAYER,
    PREDICTION_GROUP,
    SENTINEL2_LAYER,
    EmbeddingInputs,
    _get_model_extra_args,
    _in_season_dataset_config,
    _read_window_embeddings,
    in_season_output_layer,
    in_season_store_path,
    predict_pipeline,
    validate_in_season_months,
)
from rslp.large_scale_embeddings.write_jobs import get_jobs

T = datetime(2024, 2, 1, tzinfo=UTC)
INPUTS = EmbeddingInputs.S2_S1_LANDSAT_DISTILLED


def _period(idx: int) -> tuple[datetime, datetime]:
    return (T + timedelta(days=30 * idx), T + timedelta(days=30 * (idx + 1)))


def test_the_model_drops_images_after_the_season() -> None:
    """Seven monthly images against a three-period grid keep the first three."""
    model = object.__new__(InSeasonPeriodTimestamps)
    tensor = torch.arange(7, dtype=torch.float32).reshape(1, 7, 1, 1)
    periods = [_period(idx) for idx in range(3)]

    aligned, mask = model._align_tensor_to_periods(
        tensor, [_period(idx) for idx in range(7)], periods, 3, 1, torch.device("cpu")
    )

    assert aligned.flatten().tolist() == [0.0, 1.0, 2.0]
    assert (mask == 0).all()


def test_the_model_keeps_gaps_in_place() -> None:
    """A missing month stays a missing slot rather than shifting later months."""
    model = object.__new__(InSeasonPeriodTimestamps)
    tensor = torch.tensor([10.0, 30.0, 40.0]).reshape(1, 3, 1, 1)

    aligned, mask = model._align_tensor_to_periods(
        tensor,
        [_period(0), _period(2), _period(3)],
        [_period(idx) for idx in range(3)],
        3,
        1,
        torch.device("cpu"),
    )

    assert aligned.flatten().tolist() == [10.0, 0.0, 30.0]
    assert mask[:, 0, 0, 0].tolist()[1] != mask[:, 0, 0, 0].tolist()[0]


def test_the_dataset_config_requests_the_longest_season() -> None:
    """Every source covers max(months) periods, with one output layer per length."""
    config = _in_season_dataset_config(
        DATASET_CONFIG_FNAME.format(inputs=INPUTS.value), [3, 4, 5, 6, 7]
    )

    sources = [
        layer["data_source"]
        for layer in config["layers"].values()
        if "data_source" in layer
    ]
    assert len(sources) == 3
    for source in sources:
        assert source["duration"] == "210d"
        assert source["query_config"]["max_matches"] == 7
    assert OUTPUT_LAYER not in config["layers"]
    for months in range(3, 8):
        assert config["layers"][in_season_output_layer(months)]["type"] == "raster"


def test_the_derived_dataset_config_loads(tmp_path: pathlib.Path) -> None:
    """rslearn accepts the derived config."""
    config = _in_season_dataset_config(
        DATASET_CONFIG_FNAME.format(inputs=INPUTS.value), [3, 7]
    )
    (tmp_path / "config.json").write_text(json.dumps(config))

    dataset = Dataset(UPath(tmp_path))

    assert in_season_output_layer(7) in dataset.layers


def test_the_model_args_select_the_season() -> None:
    """A season length swaps in the in-season encoder with its own period grid."""
    args = _get_model_extra_args(
        model_config_fname=MODEL_CONFIG_FNAME.format(inputs=INPUTS.value),
        checkpoint_path="/checkpoint",
        patch_size=2,
        location_query_patch_size=2,
        window_size=480,
        overlap_size=32,
        season_months=4,
    )

    encoder = json.loads(
        args[args.index("--model.init_args.model.init_args.encoder") + 1]
    )
    assert encoder[0]["class_path"] == IN_SEASON_MODEL_CLASS
    init_args = encoder[0]["init_args"]
    assert init_args["max_matches"] == 4
    assert init_args["duration"] == "120 days, 0:00:00"
    # Same format as the config's period_duration, which jsonargparse already parses.
    assert init_args["period_duration"] == "30 days, 0:00:00"
    assert init_args["forward_kwargs"]["location_query_patch_size"] == 2
    callbacks = json.loads(args[args.index("--trainer.callbacks") + 1])
    assert callbacks[0]["init_args"]["output_layer"] == "output_m4"
    assert callbacks[0]["init_args"]["merger"]["init_args"]["downsample_factor"] == 2


def test_the_annual_model_args_are_unchanged() -> None:
    """Without a season length the stock encoder and output layer are kept."""
    args = _get_model_extra_args(
        model_config_fname=MODEL_CONFIG_FNAME.format(inputs=INPUTS.value),
        checkpoint_path="/checkpoint",
        patch_size=2,
        location_query_patch_size=1,
        window_size=480,
        overlap_size=32,
    )

    encoder = json.loads(
        args[args.index("--model.init_args.model.init_args.encoder") + 1]
    )
    assert encoder[0]["class_path"] != IN_SEASON_MODEL_CLASS
    assert "duration" not in encoder[0]["init_args"]
    callbacks = json.loads(args[args.index("--trainer.callbacks") + 1])
    assert callbacks[0]["init_args"]["output_layer"] == OUTPUT_LAYER


@pytest.mark.parametrize(
    "months, store_path",
    [
        ([], "gs://b/m{months}.zarr"),
        ([3, 3], "gs://b/m{months}.zarr"),
        ([0, 3], "gs://b/m{months}.zarr"),
        ([3, 4], "gs://b/store.zarr"),
    ],
)
def test_invalid_seasons_are_refused(months: list[int], store_path: str) -> None:
    """Season lengths must be distinct and positive, each with its own store."""
    with pytest.raises(ValueError):
        validate_in_season_months(months, store_path)


def test_the_store_path_names_each_season() -> None:
    """The placeholder is replaced by the season length."""
    assert in_season_store_path("gs://b/fr_m{months}.zarr", 5) == "gs://b/fr_m5.zarr"


class _FakeRaster:
    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    def get_chw_array(self) -> np.ndarray:
        return self.array


def test_only_mosaics_inside_the_season_make_a_pixel_valid() -> None:
    """A pixel with Sentinel-2 only after the season is nodata for that season."""
    # Group 0 (February) covers the left pixel, group 1 (March) the right one.
    s2 = {
        0: np.array([[[1, 0]]], dtype=np.uint16),
        1: np.array([[[0, 1]]], dtype=np.uint16),
    }

    def read_raster(layer: str, bands: object, fmt: object, **kwargs: object) -> object:
        if layer == SENTINEL2_LAYER:
            return _FakeRaster(s2[kwargs["group_idx"]])  # type: ignore[index]
        assert layer == "output_m1"
        return _FakeRaster(np.ones((2, 1, 2), dtype=np.int8))

    window = SimpleNamespace(
        name="0_0",
        projection=Projection(CRS.from_epsg(32631), 10, -10),
        data=SimpleNamespace(read_raster=read_raster),
        list_completed_layers=lambda: [(SENTINEL2_LAYER, 0), (SENTINEL2_LAYER, 1)],
        load_layer_datas=lambda: {
            SENTINEL2_LAYER: WindowLayerData(
                layer_name=SENTINEL2_LAYER,
                serialized_item_groups=[[], []],
                group_time_ranges=[_period(0), _period(1)],
            )
        },
    )
    band_set = SimpleNamespace(bands=["b"])
    dataset = SimpleNamespace(
        layers={
            SENTINEL2_LAYER: SimpleNamespace(band_sets=[band_set]),
            "output_m1": SimpleNamespace(band_sets=[band_set]),
        }
    )

    embeddings = _read_window_embeddings(
        dataset,  # type: ignore[arg-type]
        window,  # type: ignore[arg-type]
        (0, 0, 2, 1),
        1,
        output_layer="output_m1",
        season_end=_period(0)[1],
    )

    assert embeddings[:, 0, 0].tolist() == [1, 1]
    assert embeddings[:, 0, 1].tolist() == [NODATA_VALUE, NODATA_VALUE]


def test_one_materialization_feeds_every_season(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The block materializes once, then predicts and writes once per season."""
    import multiprocessing.dummy

    pp = sys.modules["rslp.large_scale_embeddings.predict_pipeline"]
    calls: list[str] = []
    writes: list[tuple[str, str, datetime | None]] = []
    scratch = tmp_path / "scratch"

    def fake_materialize(ds_path: UPath, materialize_pipeline_args: object) -> None:
        calls.append("materialize")
        for window in Dataset(ds_path).load_windows(groups=[PREDICTION_GROUP]):
            window.mark_layer_completed(SENTINEL2_LAYER)

    def fake_predict(config: str, ds_path: UPath, extra_args: list[str]) -> None:
        callbacks = json.loads(extra_args[extra_args.index("--trainer.callbacks") + 1])
        layer = callbacks[0]["init_args"]["output_layer"]
        calls.append(f"predict {layer}")
        for window in Dataset(UPath(scratch)).load_windows(groups=[PREDICTION_GROUP]):
            window.mark_layer_completed(layer)

    def fake_write(**kwargs: object) -> None:
        writes.append(
            (kwargs["store_path"], kwargs["output_layer"], kwargs["season_end"])  # type: ignore[arg-type]
        )

    class _InProcess:
        Pool = staticmethod(multiprocessing.dummy.Pool)

    monkeypatch.setattr(pp, "materialize_dataset", fake_materialize)
    monkeypatch.setattr(pp, "run_model_predict", fake_predict)
    monkeypatch.setattr(pp.multiprocessing, "get_context", lambda name: _InProcess)
    monkeypatch.setattr(pp, "_write_window_by_name", fake_write)
    monkeypatch.setattr(pp, "get_zone_wedge", lambda crs, res: None)
    monkeypatch.setattr(
        pp, "list_kept_crops", lambda proj, bounds, size, wedge: [(0, 0, 2048, 2048)]
    )
    monkeypatch.setattr(pp, "_crop_crosses_bad_longitude", lambda proj, b: False)

    predict_pipeline(
        inputs=INPUTS,
        projection_json=json.dumps(
            Projection(CRS.from_epsg(32631), 10, -10).serialize()
        ),
        bounds=(0, 0, 2048, 2048),
        time_range=(T, T),
        store_path=str(tmp_path / "fr_m{months}.zarr"),
        completed_path=str(tmp_path / "completed"),
        checkpoint_path=str(tmp_path / "ckpt"),
        time_index=0,
        location_query_patch_size=2,
        scratch_path=str(scratch),
        in_season_months=[5, 3],
    )

    assert calls == ["materialize", "predict output_m3", "predict output_m5"]
    (window,) = Dataset(UPath(scratch)).load_windows(groups=[PREDICTION_GROUP])
    # Materialized for the longest season only.
    assert window.time_range == (T, T + timedelta(days=150))
    assert sorted(writes) == [
        (str(tmp_path / "fr_m3.zarr"), "output_m3", T + timedelta(days=90)),
        (str(tmp_path / "fr_m5.zarr"), "output_m5", T + timedelta(days=150)),
    ]
    marker = json.loads(next((tmp_path / "completed").iterdir()).read_text())
    assert set(marker["in_season"]) == {"3", "5"}
    assert marker["in_season"]["3"]["store_path"] == str(tmp_path / "fr_m3.zarr")
    assert marker["in_season"]["5"]["written"] == [[0, 0]]
    assert marker["written"] == [[0, 0]]


def test_jobs_carry_the_seasons(monkeypatch: pytest.MonkeyPatch) -> None:
    """Queue entries pass in_season_months through to predict."""
    wj = sys.modules["rslp.large_scale_embeddings.write_jobs"]
    projection = Projection(CRS.from_epsg(32631), 10, -10)
    monkeypatch.setattr(
        wj, "enumerate_blocks", lambda **kw: [(projection, (0, 0, 8192, 8192))]
    )

    (job,) = get_jobs(
        inputs=INPUTS,
        timestamp=T,
        store_path="gs://b/fr_m{months}.zarr",
        completed_path="/nonexistent/completed",
        checkpoint_path="/checkpoint",
        time_index=0,
        location_query_patch_size=2,
        in_season_months=[3, 4],
    )

    assert json.loads(job[job.index("--in_season_months") + 1]) == [3, 4]
    assert job[job.index("--location_query_patch_size") + 1] == "2"


def test_init_store_creates_one_20m_store_per_season(tmp_path: pathlib.Path) -> None:
    """Each season gets a store on the 20 m grid, one 1024 px shard per window."""
    import zarr

    from rslp.large_scale_embeddings import zarr_store
    from rslp.large_scale_embeddings.write_jobs import init_store

    init_store(
        store_path=str(tmp_path / "fr_m{months}.zarr"),
        years=[2021, 2022],
        model_url="https://example.com/model",
        license_url="https://example.com/license",
        zone_numbers=[31],
        location_query_patch_size=2,
        in_season_months=[3, 7],
    )

    assert sorted(p.name for p in tmp_path.iterdir()) == ["fr_m3.zarr", "fr_m7.zarr"]
    for name in ("fr_m3.zarr", "fr_m7.zarr"):
        group = zarr.open_group(str(tmp_path / name / "utm31"), mode="r")
        array = group[zarr_store.EMBEDDINGS_ARRAY]
        assert isinstance(array, zarr.Array)
        assert array.shards is not None and array.shards[-2:] == (1024, 1024)
        transform = group.attrs["spatial:transform"]
        assert isinstance(transform, list) and transform[0] == 20
        assert zarr_store.get_store_years(str(tmp_path / name)) == [2021, 2022]


def test_windows_outside_the_geojson_are_dropped(tmp_path: pathlib.Path) -> None:
    """Only crops intersecting a feature survive, in their original order."""
    from rslp.large_scale_embeddings.predict_pipeline import _crops_in_geojson

    projection = Projection(CRS.from_epsg(32631), 10, -10)
    # A small square around 3E 45N, the centre of zone 31.
    feature = {
        "type": "Feature",
        "properties": {},
        "geometry": {
            "type": "Polygon",
            "coordinates": [
                [
                    [2.99, 44.99],
                    [3.01, 44.99],
                    [3.01, 45.01],
                    [2.99, 45.01],
                    [2.99, 44.99],
                ]
            ],
        },
    }
    fname = tmp_path / "aoi.geojson"
    fname.write_text(json.dumps({"type": "FeatureCollection", "features": [feature]}))
    # 3E 45N is about (500000, 4982950) m, i.e. pixel (50000, -498295) at 10 m.
    inside = (49152, -499712, 51200, -497664)
    far = (0, -499712, 2048, -497664)

    assert _crops_in_geojson(projection, [far, inside], str(fname)) == [inside]


def test_jobs_can_clip_windows_to_the_geojson(monkeypatch: pytest.MonkeyPatch) -> None:
    """clip_windows_to_geojson forwards the footprint to predict."""
    wj = sys.modules["rslp.large_scale_embeddings.write_jobs"]
    projection = Projection(CRS.from_epsg(32631), 10, -10)
    monkeypatch.setattr(
        wj, "enumerate_blocks", lambda **kw: [(projection, (0, 0, 8192, 8192))]
    )
    common = dict(
        inputs=INPUTS,
        timestamp=T,
        store_path="gs://b/fr_m{months}.zarr",
        completed_path="/nonexistent/completed",
        checkpoint_path="/checkpoint",
        time_index=0,
        geojson_fname="areas/fr.geojson",
    )

    (job,) = get_jobs(clip_windows_to_geojson=True, **common)  # type: ignore[arg-type]
    assert job[job.index("--geojson_fname") + 1] == "areas/fr.geojson"
    (job,) = get_jobs(**common)  # type: ignore[arg-type]
    assert "--geojson_fname" not in job
