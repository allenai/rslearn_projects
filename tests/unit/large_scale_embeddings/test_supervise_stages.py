"""Tests for supervise's stage dispatch.

The two stages share the shallow-queue and worker-top-up loop; what differs is how
remaining work is enumerated and which workflow the queue entries name. These tests
cover the validation and the enumeration branch without touching Beaker.
"""

import importlib
import pathlib
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
from typing_extensions import Self

from rslp.large_scale_embeddings.predict_pipeline import EmbeddingInputs
from rslp.large_scale_embeddings.supervise import SuperviseConfig

# The package re-exports the workflow functions under their module names, so
# `from rslp.large_scale_embeddings import supervise` yields the function. Import the
# module itself to reach its constants.
sup = importlib.import_module("rslp.large_scale_embeddings.supervise")


def _base_kwargs(**overrides: object) -> dict:
    kwargs: dict[str, object] = {
        "inputs": EmbeddingInputs.S2_S1_LANDSAT_DISTILLED,
        "years": [2024],
        "store_path": "gs://bucket/s2.zarr",
        "completed_path_template": "gs://bucket/s2_{year}_completed/",
        "queue_name": "user/queue",
        "model": sup.ModelConfig(checkpoint_path="/weka/ckpt"),
        "worker": sup.WorkerConfig(
            image_name="user/image", cluster=["ai2/cluster"], batch_size=128
        ),
        "cycle": sup.CycleConfig(max_cycles=0),
    }
    kwargs.update(overrides)
    return kwargs


def test_stages_are_the_three_expected() -> None:
    """The stage names are the queue's workflow names, so they are a wire contract."""
    assert sup.STAGES == (
        sup.STAGE_PREDICT,
        sup.STAGE_RENDER_UTM_PCA,
        sup.STAGE_RENDER_WEB_PCA,
    )
    assert sup.STAGE_PREDICT == "predict"
    assert sup.STAGE_RENDER_UTM_PCA == "render_utm_pca"
    assert sup.STAGE_RENDER_WEB_PCA == "render_web_pca"


def test_every_stage_has_a_registered_workflow() -> None:
    """A stage a worker cannot run would enqueue jobs that fail one by one."""
    from rslp.large_scale_embeddings import workflows

    for stage in sup.STAGES:
        assert stage in workflows, f"stage {stage} has no worker entry point"


def test_unknown_stage_is_rejected() -> None:
    with pytest.raises(ValueError, match="stage must be one of"):
        sup.supervise(**_base_kwargs(stage="nonsense"))


def test_render_stage_requires_its_three_paths() -> None:
    with pytest.raises(
        ValueError, match="pca.artifact_path, pca.store_path, pca.completed_path"
    ):
        sup.supervise(**_base_kwargs(stage=sup.STAGE_RENDER_UTM_PCA))

    # Naming two of the three still fails, and the error names only what is missing.
    with pytest.raises(ValueError, match="pca.completed_path"):
        sup.supervise(
            **_base_kwargs(
                stage=sup.STAGE_RENDER_UTM_PCA,
                pca=sup.PcaConfig(
                    artifact_path="gs://bucket/pca",
                    store_path="gs://bucket/pca_v1.zarr",
                ),
            )
        )

    with pytest.raises(ValueError, match="pca.store_path"):
        sup.supervise(
            **_base_kwargs(
                stage=sup.STAGE_RENDER_UTM_PCA,
                pca=sup.PcaConfig(
                    artifact_path="gs://bucket/pca",
                    completed_path="gs://bucket/pca_completed/",
                ),
            )
        )


def test_render_stage_error_points_at_the_fit() -> None:
    with pytest.raises(ValueError, match="fit-embedding-pca"):
        sup.supervise(**_base_kwargs(stage=sup.STAGE_RENDER_UTM_PCA))


def test_predict_stage_needs_no_pca_arguments() -> None:
    """max_cycles=0 exits before any Beaker call, so this only exercises validation."""
    sup.supervise(**_base_kwargs())


def test_render_stage_refuses_a_basis_from_another_model(tmp_path: Any) -> None:
    """A basis of the wrong width belongs to a different foundation model."""
    import numpy as np

    from rslp.large_scale_embeddings.pca import PcaArtifact
    from tests.unit.large_scale_embeddings.pca_fixtures import (
        write_olmoearth_run_artifact,
    )

    dims = 768
    basis = write_olmoearth_run_artifact(
        tmp_path / "embedding_pca.pkl",
        PcaArtifact(
            mean=np.zeros(dims, np.float32),
            components=np.eye(3, dims, dtype=np.float32),
            norm_bounds=np.array([[0, 0, 0], [1, 1, 1]], np.float32),
            explained_variance_ratio=np.ones(3, np.float32),
        ),
    )
    with pytest.raises(ValueError, match="768-dim"):
        sup.supervise(
            **_base_kwargs(
                pca=sup.PcaConfig(
                    artifact_path=basis,
                    store_path="gs://bucket/pca_v1.zarr",
                    completed_path="gs://bucket/pca_completed/",
                ),
                stage=sup.STAGE_RENDER_UTM_PCA,
            )
        )


def test_render_stage_refuses_a_missing_basis(tmp_path: Any) -> None:
    """The render projects with the artifact, so every worker would fail without it."""
    with pytest.raises(ValueError, match="fit-embedding-pca"):
        sup.supervise(
            **_base_kwargs(
                pca=sup.PcaConfig(
                    artifact_path=str(tmp_path / "missing"),
                    store_path="gs://bucket/pca_v1.zarr",
                    completed_path="gs://bucket/pca_completed/",
                ),
                stage=sup.STAGE_RENDER_UTM_PCA,
            )
        )


class _FakeQueueApi:
    """A queue with nothing in it and no workers registered."""

    def get(self, name: str) -> object:
        return object()

    def list_entries(self, queue: object) -> list:
        return []

    def list_workers(self, queue: object) -> list:
        # The pool is counted from live registrations plus workloads that have not
        # started; these tests care about stage dispatch, not pool size.
        return []


class _FakeWorkspaceApi:
    def get(self, name: str) -> object:
        return object()


class _FakeUserApi:
    def get(self) -> object:
        return object()


class _FakeExperiment:
    def __init__(self, queue_name: str) -> None:
        self.name = "worker_abc"
        spec = SimpleNamespace(
            arguments=["common", "worker", "--queue_name", queue_name]
        )
        # An allocated worker: any min_runtime but the backfill one.
        details = SimpleNamespace(min_runtime=SimpleNamespace(seconds=7200))
        self.tasks = [SimpleNamespace(container_spec=spec, system_details=details)]


class _FakeWorkload:
    def __init__(self, queue_name: str) -> None:
        self.experiment = _FakeExperiment(queue_name)


class _FakeWorkloadApi:
    """Stands in for the workload listing the worker count is derived from."""

    def __init__(self, queue_names: list[str] | None = None) -> None:
        self.queue_names = queue_names or []

    def list(self, **kwargs: object) -> list:
        return [_FakeWorkload(queue_name) for queue_name in self.queue_names]


class _FakeBeaker:
    queue = _FakeQueueApi()
    workspace = _FakeWorkspaceApi()
    user = _FakeUserApi()
    workload = _FakeWorkloadApi()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    @classmethod
    def from_env(cls, **kwargs: object) -> "_FakeBeaker":
        return cls()


def _install_cycle_fakes(
    monkeypatch: pytest.MonkeyPatch, existing_workers: int = 0
) -> dict[str, object]:
    """Stub out Beaker and the enqueue/launch calls, returning what they recorded.

    `existing_workers` seeds that many non-finalized workers for the test's queue,
    which is what the cycle counts against its target.
    """
    recorded: dict[str, object] = {}
    _FakeBeaker.workload = _FakeWorkloadApi(["user/queue"] * existing_workers)
    monkeypatch.setattr(sup, "Beaker", _FakeBeaker)

    def fake_write_jobs(
        queue_name: str,
        project: str,
        workflow: str,
        batch: list,
        prefetch: dict | None = None,
    ) -> None:
        recorded["workflow"] = workflow
        recorded["count"] = len(batch)
        recorded["prefetch"] = prefetch

    def fake_launch_workers(**kwargs: object) -> None:
        recorded["launched"] = kwargs.get("num_workers")
        recorded["gpus"] = kwargs.get("gpus")
        recorded["queue_name"] = kwargs.get("queue_name")

    monkeypatch.setattr("rslp.common.worker.write_jobs", fake_write_jobs)
    monkeypatch.setattr("rslp.common.worker.launch_workers", fake_launch_workers)
    return recorded


def _render_cycle_config(num_workers: int = 2, **overrides: object) -> SuperviseConfig:
    """A complete render-stage config for _run_cycle, with overrides applied."""
    config = sup.SuperviseConfig(
        inputs=EmbeddingInputs.S2_S1_LANDSAT_DISTILLED,
        years=[2024, 2025],
        store_path="gs://bucket/s2.zarr",
        completed_path_template="gs://bucket/s2_{year}_completed/",
        queue_name="user/queue",
        stage=sup.STAGE_RENDER_UTM_PCA,
        model=sup.ModelConfig(checkpoint_path="/weka/ckpt"),
        worker=sup.WorkerConfig(
            batch_size=128,
            image_name="user/image",
            cluster=["ai2/cluster"],
            num_workers=num_workers,
            gpus=0,
            shared_memory="64GiB",
            priority="normal",
            weka_bucket="b",
            weka_mount_path="/m",
            datasets_api_url="https://example.invalid",
            datasets_token_secret="SECRET",
        ),
        cycle=sup.CycleConfig(),
        aoi=sup.AoiConfig(),
        pca=sup.PcaConfig(
            artifact_path="gs://bucket/pca",
            store_path="gs://bucket/pca_v1.zarr",
            completed_path="gs://bucket/pca_completed/",
            max_level=3,
        ),
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


class _Result:
    value = -1


def _stub_render_jobs(monkeypatch: pytest.MonkeyPatch, count: int) -> dict[str, object]:
    """Make the render enumerator return `count` jobs, capturing its arguments."""
    calls: dict[str, object] = {}

    def fake_get_render_jobs(**kwargs: object) -> list[list[str]]:
        calls.update(kwargs)
        return [["--source_marker", f"{i}.json"] for i in range(count)]

    monkeypatch.setattr(sup, "get_render_jobs", fake_get_render_jobs)
    return calls


def test_run_cycle_render_stage_enumerates_from_source_markers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The render stage must call get_render_jobs, not the predict enumerator."""
    calls = _stub_render_jobs(monkeypatch, 2)
    enqueued = _install_cycle_fakes(monkeypatch)
    result = _Result()
    sup._run_cycle(_render_cycle_config(), result)

    # Both years' marker directories are handed to the render enumerator.
    assert calls["source_completed_paths"] == [
        "gs://bucket/s2_2024_completed/",
        "gs://bucket/s2_2025_completed/",
    ]
    assert calls["completed_path"] == "gs://bucket/pca_completed/"
    assert calls["artifact_path"] == "gs://bucket/pca"
    assert calls["pca_store_path"] == "gs://bucket/pca_v1.zarr"
    assert calls["max_level"] == 3
    # Entries name the render workflow, not predict.
    assert result.value == 2
    assert enqueued["workflow"] == sup.STAGE_RENDER_UTM_PCA
    assert enqueued["count"] == 2
    # Only predict has a materialize step worth prefetching.
    assert enqueued["prefetch"] is None
    # The render stage asks for no GPUs.
    assert enqueued["gpus"] == 0


def test_render_stage_reads_at_pixels_per_embedding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pix512 model tokenizes at 2 but stores one embedding per pixel.

    The render divides marker offsets by this value to find the window, so passing the
    token size would read every window from half its true offset.
    """
    calls = _stub_render_jobs(monkeypatch, 1)
    _install_cycle_fakes(monkeypatch)
    model = sup.ModelConfig(
        checkpoint_path="/weka/ckpt", patch_size=2, location_query_patch_size=1
    )
    sup._run_cycle(_render_cycle_config(model=model), _Result())
    assert calls["patch_size"] == 1


def test_worker_launches_are_capped_by_outstanding_jobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tail with fewer jobs than workers must not launch the full worker count.

    A worker holds one job at a time, so a surplus worker starts, finds an empty queue
    and exits, and the next cycle launches it again. On a real resume this churned
    toward num_workers=32 for four outstanding jobs.
    """
    _stub_render_jobs(monkeypatch, 3)
    enqueued = _install_cycle_fakes(monkeypatch)
    result = _Result()
    sup._run_cycle(_render_cycle_config(num_workers=32), result)

    assert result.value == 3
    assert enqueued["launched"] == 3


def test_worker_launches_use_the_full_count_when_work_is_plentiful(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cap must not throttle the bulk of a run, where jobs outnumber workers."""
    _stub_render_jobs(monkeypatch, 50)
    enqueued = _install_cycle_fakes(monkeypatch)
    result = _Result()
    sup._run_cycle(_render_cycle_config(num_workers=8), result)

    assert result.value == 50
    assert enqueued["launched"] == 8


def test_a_starting_worker_counts_toward_the_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker that exists but is not yet working still counts against the target.

    This is the whole over-launch bug: a worker only registers with the queue once its
    container runs, so counting queue registrations misses every worker still pulling
    its image and the shortfall is launched again every cycle. Counting non-finalized
    worker experiments sees them from the moment they are created.
    """
    _stub_render_jobs(monkeypatch, 50)
    enqueued = _install_cycle_fakes(monkeypatch, existing_workers=6)
    result = _Result()
    sup._run_cycle(_render_cycle_config(num_workers=8), result, _Result())

    # Six already exist, so only the remaining two are launched.
    assert enqueued["launched"] == 2


def test_a_full_pool_launches_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """Once the target is accounted for, a cycle launches nothing at all."""
    _stub_render_jobs(monkeypatch, 50)
    enqueued = _install_cycle_fakes(monkeypatch, existing_workers=8)
    result = _Result()
    sup._run_cycle(_render_cycle_config(num_workers=8), result, _Result())

    assert enqueued.get("launched", 0) == 0


def test_another_runs_workers_do_not_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only workers for this run's queue count toward its target.

    Worker experiments are named `worker_<random>`, so a supervisor tells its own
    workers from another run's by the queue in their command.
    """
    _stub_render_jobs(monkeypatch, 50)
    enqueued = _install_cycle_fakes(monkeypatch)
    _FakeBeaker.workload = _FakeWorkloadApi(["user/other-queue"] * 8)
    result = _Result()
    sup._run_cycle(_render_cycle_config(num_workers=8), result, _Result())

    assert enqueued["launched"] == 8


def test_workers_launch_on_the_run_queue(monkeypatch: pytest.MonkeyPatch) -> None:
    """The launch must use the same queue the count looks for, or nothing matches."""
    _stub_render_jobs(monkeypatch, 50)
    enqueued = _install_cycle_fakes(monkeypatch)
    result = _Result()
    sup._run_cycle(_render_cycle_config(num_workers=8), result, _Result())

    assert enqueued["queue_name"] == "user/queue"


def test_the_cycle_reports_what_it_launched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The parent's ledger is only correct if the cycle reports its launches back.

    The cycle runs in a spawned process, so this shared int is the only channel. Left
    unset, the parent counts nothing as starting and the overshoot returns.
    """
    _stub_render_jobs(monkeypatch, 50)
    _install_cycle_fakes(monkeypatch)
    result, launched = _Result(), _Result()
    sup._run_cycle(_render_cycle_config(num_workers=5), result, launched)

    assert launched.value == 5


# ---------------------------------------------------------------- marker detection
#
# A remaining count of zero on the first cycle is ambiguous: either the stage is
# already finished, or the AOI and zone filters excluded everything. Conflating the
# two made a resumed run fail instead of skipping its completed stage, so these
# pin down the distinction.


def test_stage_marker_paths_predict_expands_every_year() -> None:
    paths = sup._stage_marker_paths(
        _render_cycle_config(
            stage=sup.STAGE_PREDICT,
            years=[2023, 2024],
            completed_path_template="gs://bucket/done_{year}/",
        )
    )
    assert paths == ["gs://bucket/done_2023/", "gs://bucket/done_2024/"]


def test_stage_marker_paths_render_uses_the_pca_path() -> None:
    paths = sup._stage_marker_paths(
        _render_cycle_config(
            stage=sup.STAGE_RENDER_UTM_PCA,
            pca=sup.PcaConfig(completed_path="gs://bucket/pca_done/"),
        )
    )
    assert paths == ["gs://bucket/pca_done/"]


def test_any_completion_markers_true_when_a_marker_exists(
    tmp_path: pathlib.Path,
) -> None:
    done = tmp_path / "done_2024"
    done.mkdir()
    (done / "EPSG:32610_0_0.json").write_text("{}")
    assert sup._any_completion_markers(
        _render_cycle_config(
            stage=sup.STAGE_PREDICT,
            years=[2024],
            completed_path_template=str(tmp_path / "done_{year}") + "/",
        )
    )


def test_any_completion_markers_false_for_missing_and_empty_dirs(
    tmp_path: pathlib.Path,
) -> None:
    # 2023's directory does not exist at all; 2024's exists but is empty. Neither is
    # evidence of work, so a zero remaining count really does mean nothing matched.
    (tmp_path / "done_2024").mkdir()
    assert not sup._any_completion_markers(
        _render_cycle_config(
            stage=sup.STAGE_PREDICT,
            years=[2023, 2024],
            completed_path_template=str(tmp_path / "done_{year}") + "/",
        )
    )


# ------------------------------------------------------- repeated cycle failures
#
# A cycle reports nothing whether it was killed for running long or crashed outright.
# Retrying forever is right for the first and wrong for the second: a missing
# geojson_fname failed identically every 15 minutes for an hour on a real run, and the
# job looked alive the whole time.


class _InlineProcess:
    """Runs the cycle in-process instead of spawning.

    supervise uses a spawn context so it can kill a hung cycle, but spawn pickles the
    target, and a test's local function is unpicklable. Running inline keeps the
    supervise loop under test while letting the fake cycle be a closure.
    """

    def __init__(self, target: Callable[..., Any], args: tuple[Any, ...]) -> None:
        self._target, self._args = target, args
        self.exitcode = 0

    def start(self) -> None:
        try:
            self._target(*self._args)
        except Exception:  # noqa: BLE001 - mirrors a real cycle crashing for any reason
            self.exitcode = 1

    def join(self, timeout: float | None = None) -> None:
        return None

    def is_alive(self) -> bool:
        return False

    def terminate(self) -> None:
        return None

    def kill(self) -> None:
        return None


class _Shared:
    def __init__(self, value: Any) -> None:
        self.value = value


class _InlineContext:
    def Value(self, _typecode: str, init: Any) -> "_Shared":
        return _Shared(init)

    def Array(self, _typecode: str, size: int) -> list[int]:
        # The real one is a shared ctypes array; the cycle only indexes and lists it.
        return [0] * size

    def Process(
        self, target: Callable[..., Any], args: tuple[Any, ...]
    ) -> "_InlineProcess":
        return _InlineProcess(target, args)


def _inline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sup.multiprocessing, "get_context", lambda _m: _InlineContext())
    monkeypatch.setattr(sup.time, "sleep", lambda _s: None)


def test_failure_cap_is_small_but_tolerates_one_hang() -> None:
    assert 2 <= sup.MAX_CONSECUTIVE_CYCLE_FAILURES <= 5


def test_supervise_raises_after_repeated_cycle_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _inline(monkeypatch)
    calls = {"n": 0}

    def never_reports(
        config: Any,
        result: Any,
        launched: Any = None,
        stats: Any = None,
        fleet: Any = None,
    ) -> None:
        # Leave result at _NO_RESULT, as a crashed or killed cycle does.
        calls["n"] += 1

    monkeypatch.setattr(sup, "_run_cycle", never_reports)
    with pytest.raises(RuntimeError, match="consecutive cycles failed"):
        sup.supervise(**_base_kwargs(cycle=sup.CycleConfig(max_cycles=None, seconds=0)))
    assert calls["n"] == sup.MAX_CONSECUTIVE_CYCLE_FAILURES


def test_a_reporting_cycle_resets_the_failure_streak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fail, fail, report, fail, fail -> never three consecutively, so no raise; the loop
    # ends on max_cycles instead.
    _inline(monkeypatch)
    script = [None, None, 4, None, None]
    seen = {"i": 0}

    def scripted(
        config: Any,
        result: Any,
        launched: Any = None,
        stats: Any = None,
        fleet: Any = None,
    ) -> None:
        val = script[seen["i"] % len(script)]
        seen["i"] += 1
        if val is not None:
            result.value = val

    monkeypatch.setattr(sup, "_run_cycle", scripted)
    sup.supervise(**_base_kwargs(cycle=sup.CycleConfig(max_cycles=5, seconds=0)))
    assert seen["i"] == 5


# ------------------------------------------------------------ stale claim detection
#
# Claims are never released by the queue, so a dead worker's claim lingers forever.
# Skipping every claimed job would deadlock the run on the first worker death; trusting a
# claim only while it is young keeps recovery while cutting duplicate work.


class _Val:
    def __init__(self, s: str) -> None:
        self.string_value = s


class _ListVal:
    def __init__(self, args: list[str]) -> None:
        self.values = [_Val(a) for a in args]


class _Field:
    def __init__(self, args: list[str]) -> None:
        self.list_value = _ListVal(args)


class _Input:
    def __init__(self, args: list[str]) -> None:
        self.fields = {"args": _Field(args)}


class _Claimed:
    def __init__(self, seconds: int) -> None:
        self.seconds = seconds


class _Status:
    def __init__(self, state: str, claimed_at: int = 0) -> None:
        # _state_name reads this; mirror the shape it expects.
        self.state = state
        self.claimed = _Claimed(claimed_at)


class _Entry:
    def __init__(
        self, args: list[str], state: str, claimed_at: int = 0, worker_id: str = ""
    ) -> None:
        self.input = _Input(args)
        self.status = _Status(state, claimed_at)
        self.worker_id = worker_id


def test_entry_job_key_reads_the_args() -> None:
    assert sup._entry_job_key(_Entry(["--a", "1"], "PENDING")) == ("--a", "1")


def test_entry_job_key_tolerates_a_malformed_payload() -> None:
    class Broken:
        input = object()

    assert sup._entry_job_key(Broken()) is None


def test_pending_and_fresh_claims_count_as_in_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sup, "_state_name", lambda e: e.status.state)
    now = 10_000
    entries = [
        _Entry(["job", "a"], "PENDING"),
        _Entry(["job", "b"], "CLAIMED", claimed_at=now - 60),  # 1 min old
        _Entry(["job", "c"], "CLAIMED", claimed_at=now - 100_000),  # long dead
        _Entry(["job", "d"], "COMPLETED"),
    ]
    keys = sup._in_flight_job_keys(entries, now, claim_stale_seconds=5400)
    assert ("job", "a") in keys, "a pending entry needs no duplicate"
    assert ("job", "b") in keys, "a fresh claim is being worked"
    assert ("job", "c") not in keys, "a stale claim must be re-offered, or work is lost"
    assert ("job", "d") not in keys, "a finished entry says nothing about pending work"


def test_a_claim_without_a_timestamp_is_treated_as_live(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Re-offering a job that is genuinely being worked costs one duplicate; wrongly
    # skipping one costs the whole run, so the unknown case errs toward live.
    monkeypatch.setattr(sup, "_state_name", lambda e: e.status.state)
    entries = [_Entry(["job", "x"], "CLAIMED", claimed_at=0)]
    assert ("job", "x") in sup._in_flight_job_keys(entries, 10_000)


def test_a_claim_held_by_a_dead_worker_is_reoffered_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A worker killed outright never releases its claims. Waiting on claim age left
    # those jobs unoffered for the whole stale window; a dead heartbeat frees them now.
    monkeypatch.setattr(sup, "_state_name", lambda e: e.status.state)
    now = 10_000
    entries = [
        _Entry(["job", "live"], "CLAIMED", claimed_at=now - 60, worker_id="w1"),
        _Entry(["job", "dead"], "CLAIMED", claimed_at=now - 60, worker_id="w2"),
        _Entry(["job", "no-id"], "CLAIMED", claimed_at=now - 60),
    ]
    keys = sup._in_flight_job_keys(entries, now, 5400, live_workers={"w1"})
    assert ("job", "live") in keys, "a claim by a live worker is being worked"
    assert ("job", "dead") not in keys, "a dead worker's claim must be re-offered"
    assert ("job", "no-id") in keys, "with no worker id, fall back to claim age"
    # Without a live set, claims are judged by age alone, as before.
    assert ("job", "dead") in sup._in_flight_job_keys(entries, now, 5400)


def test_stale_threshold_is_well_clear_of_one_job() -> None:
    # A predict job at job_size 8192 runs ~25 min; the threshold must not sit near that.
    assert sup.DEFAULT_CLAIM_STALE_SECONDS >= 3 * 25 * 60


def test_time_index_comes_from_the_store_not_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A year must land in the slot the store gave it, not this run's list position.

    The time axis is fixed at init_store, so an archive built for 2017-2025 reserves
    nine slots. A run invoked with --years '[2025]' has a one-element list, and taking
    the index from that list writes 2025 into slot 0, which is 2017. The markers still
    read completed_2025, so nothing downstream notices.
    """
    captured: dict[str, object] = {}

    def fake_get_jobs(**kwargs: object) -> list[list[str]]:
        captured.update(kwargs)
        return []

    monkeypatch.setattr(sup, "get_jobs", fake_get_jobs)
    monkeypatch.setattr(sup, "get_store_years", lambda _p: [2017, 2018, 2025])
    _install_cycle_fakes(monkeypatch)

    sup._run_cycle(
        _render_cycle_config(stage=sup.STAGE_PREDICT, years=[2025]), _Result()
    )
    assert captured["time_index"] == 2, (
        "2025 is the store's third year, so it must be written at index 2; index 0 "
        "would overwrite 2017"
    )


def test_a_year_the_store_lacks_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Writing a year the axis has no slot for must fail loudly, not silently."""
    monkeypatch.setattr(sup, "get_jobs", lambda **kw: [])
    monkeypatch.setattr(sup, "get_store_years", lambda _p: [2024])
    _install_cycle_fakes(monkeypatch)

    with pytest.raises(ValueError, match="do not include"):
        sup._run_cycle(
            _render_cycle_config(stage=sup.STAGE_PREDICT, years=[2025]), _Result()
        )


def test_queue_depth_counts_workers_outside_beaker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Workers outside Beaker claim from the same queue, so they set its depth too.

    Sized on the Beaker count alone, the GCE fleet emptied the queue before the Beaker
    workers reached it: 198 GCE workers against 64 Beaker ones left every Beaker worker
    idling out having claimed nothing, and a whole cycle's markers came from GCE.
    """
    _stub_render_jobs(monkeypatch, 500)
    monkeypatch.setattr(sup, "count_gce_workers", lambda project, label: 20)
    enqueued = _install_cycle_fakes(monkeypatch)
    config = _render_cycle_config(
        num_workers=8,
        cycle=sup.CycleConfig(pending_per_worker=3, gce_project="a-project"),
    )
    sup._run_cycle(config, _Result())

    assert (
        enqueued["count"] == (8 + 20) * 3
    ), "the queue must be deep enough for both pools, not just the Beaker one"
    # Only Beaker workers are launched; the others are already running.
    assert enqueued["launched"] == 8


def test_queue_depth_ignores_outside_workers_when_none_are_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run with no outside fleet must not pay for a lookup or change its depth."""
    _stub_render_jobs(monkeypatch, 500)

    def fail(project: str, label: str) -> int:
        raise AssertionError("no project is configured, so nothing should be counted")

    monkeypatch.setattr(sup, "count_gce_workers", fail)
    enqueued = _install_cycle_fakes(monkeypatch)
    config = _render_cycle_config(
        num_workers=8, cycle=sup.CycleConfig(pending_per_worker=3)
    )
    sup._run_cycle(config, _Result())

    assert enqueued["count"] == 24


def test_an_uncountable_outside_fleet_falls_back_to_the_beaker_depth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed instance lookup returns None; depth must not become zero or crash."""
    _stub_render_jobs(monkeypatch, 500)
    monkeypatch.setattr(sup, "count_gce_workers", lambda project, label: None)
    enqueued = _install_cycle_fakes(monkeypatch)
    config = _render_cycle_config(
        num_workers=8,
        cycle=sup.CycleConfig(pending_per_worker=3, gce_project="a-project"),
    )
    sup._run_cycle(config, _Result())

    assert enqueued["count"] == 24


def _gce_lookups(monkeypatch: pytest.MonkeyPatch, results: list) -> list:
    """Make each GCE lookup return or raise the next of `results`."""
    calls: list = []

    def lookup(project: str, label: str) -> int:
        calls.append(project)
        result = results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(sup, "_list_running_gce", lookup)
    monkeypatch.setattr(sup, "_LAST_GCE_COUNT", {})
    return calls


def test_a_failed_gce_count_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """One DNS blip must not cost the count: the lookup is tried again."""
    calls = _gce_lookups(monkeypatch, [OSError("name resolution"), 188])
    assert sup.count_gce_workers("p", "role=embedding-worker") == 188
    assert len(calls) == 2


def test_a_failed_gce_count_falls_back_to_the_last_good_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lookup that keeps failing reports the recent count, not that it is unknown.

    A single failed lookup left the status page without its A100 line for a whole
    build, with all 188 machines running.
    """
    _gce_lookups(monkeypatch, [188, OSError("dns"), OSError("dns")])
    assert sup.count_gce_workers("p", "role=embedding-worker") == 188
    assert sup.count_gce_workers("p", "role=embedding-worker") == 188


def test_a_stale_gce_count_is_not_reused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Past the age limit the count is unknown again rather than silently old."""
    _gce_lookups(monkeypatch, [188, OSError("dns"), OSError("dns")])
    now = [1000.0]
    monkeypatch.setattr(sup.time, "monotonic", lambda: now[0])
    assert sup.count_gce_workers("p", "role=embedding-worker") == 188
    now[0] += sup.GCE_COUNT_MAX_AGE_SECONDS + 1
    assert sup.count_gce_workers("p", "role=embedding-worker") is None
