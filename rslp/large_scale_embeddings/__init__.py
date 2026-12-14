"""Global quantized OlmoEarth embedding inference.

The forward flow, each stage depending on the one before it. The false-color basis is
olmoearth_run's per-model ``embedding_pca.pkl``, which must exist before the run.

``predict``
    Writes int8 embeddings into the GeoZarr archive (``write_jobs`` or ``supervise``
    enqueues the work).
``render_utm_pca``
    Reads the embeddings back and writes the ``pca_rgb`` layer (``write_render_jobs``
    enqueues the work). CPU only.
``render_web_pca``
    Warps that layer into a single web-mercator pyramid for display. The UTM pyramid
    keeps ``shard == one prediction window`` at every level, so object count for a view
    never falls however far you zoom out and a view spanning two zones cannot be drawn
    at all. This stage fixes both. CPU only, no model.
"""

from .batch_slice import run_batch_slice
from .export_provenance import export_provenance
from .full_run import launch_run_all, run_all
from .pca_store import init_pca_store
from .predict_pipeline import materialize_pipeline, predict_pipeline
from .render_pca import (
    annotate_pca_store,
    render_pca_pipeline,
    render_pca_targets_pipeline,
    write_render_jobs,
)
from .render_web_pca import (
    compose_web_shard_pipeline,
    init_web_store,
    render_web_pca_pipeline,
)
from .status_page import publish_status
from .supervise import launch_supervisor, supervise
from .tools import build_variants, measure
from .write_jobs import init_store, write_jobs

workflows = {
    "annotate_pca_store": annotate_pca_store,
    "batch_slice": run_batch_slice,
    "bench_build_variants": build_variants,
    "bench_measure": measure,
    "compose_web_pca": compose_web_shard_pipeline,
    "export_provenance": export_provenance,
    "init_pca_store": init_pca_store,
    "init_store": init_store,
    "init_web_store": init_web_store,
    "launch_run_all": launch_run_all,
    "launch_supervisor": launch_supervisor,
    "materialize": materialize_pipeline,
    "predict": predict_pipeline,
    "publish_status": publish_status,
    "render_utm_pca": render_pca_pipeline,
    "render_utm_pca_targets": render_pca_targets_pipeline,
    "render_web_pca": render_web_pca_pipeline,
    "run_all": run_all,
    "supervise": supervise,
    "write_jobs": write_jobs,
    "write_render_jobs": write_render_jobs,
}
