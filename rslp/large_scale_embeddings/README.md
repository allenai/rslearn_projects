Large-Scale Embeddings
======================

This project computes OlmoEarth embeddings over large areas (up to global scale) and
writes them to a GeoZarr store. The embeddings are:

- 10 m/pixel, in the UTM zone for each location.
- 128-dimensional and quantized to int8 (see Quantization below). The first 64
  dimensions are a trained Matryoshka prefix and can be used on their own.
- Computed from one year of Sentinel-2 L2A imagery starting at a reference timestamp,
  plus Sentinel-1 RTC and Landsat 8/9 where available.

The configuration files are in `data/large_scale_embeddings/`:
`s2_s1_landsat_distilled.json` is the rslearn dataset config (imagery comes from the
OlmoEarth Datasets sources) and `s2_s1_landsat_distilled.yaml` is the model config.
The model config always runs inference with Searchlight and `torch.compile`.

The model settings are arguments to `write_jobs`/`predict` and are recorded in each
queue job. All of them change the embeddings, so a store and its `completed_path` must
be computed with one fixed set:

- `--checkpoint_path` (required): an OlmoEarth training checkpoint, or a released
  model bundle (a directory with `config.json` and `weights.pth`), such as
  `allenai/OlmoEarth-v1_3-Base` from Hugging Face. The bundle's `config.json` must
  include the `train_module` section.
- `--patch_size` (default `2`): the encoder's token patch size.
- `--location_query_patch_size` (default `1`): input pixels per output embedding.
- `--window_size` (default `480`): the size of the crops the model operates on. Lower
  it on GPUs with less memory (384 fits a 40 GB A100). Unlike the others, this may
  vary between workers (see Running at Scale): the v1.3 store mixes 480 on H100s and
  384 on A100s. Each marker records the value used.
- `--overlap_size` (default `32`): overlap in pixels between adjacent crops.
- `--context_pixels` (default `48`): imagery margin around each 2048 px window that
  the model sees but that is not written, so pixels at window edges get context.


How It Works
------------

Each UTM zone is processed in its northern CRS (EPSG:326NN), with northing going
negative south of the equator, so one grid covers both hemispheres. The zone is divided
into blocks of `--job_size` pixels (default 8192), and each block is one queue job.

The prediction pipeline for a block creates 2048x2048-pixel windows in a scratch
rslearn dataset, materializes the input mosaics, runs the model, and writes each
window into the store as exactly one shard. Windows are skipped unless they intersect
their zone's canonical 6-degree wedge (see `tiling.py`) and the coverage mask in
`coverage_mask.tif` (land plus coastal water). Windows touching the antimeridian are
also skipped, since mosaics there are unreliable.

The store follows the
[geoemb embeddings-zarr-convention](https://github.com/geo-embeddings/embeddings-zarr-convention)
with one `utm{NN}` group per zone, each holding an `embeddings` array with dimensions
`(time, band, y, x)`. Shards are 2048x2048 pixels by 128 bands, with 256x256x64 inner
chunks.

When a block finishes, a marker `{crs}_{x}_{y}.json` is written to `completed_path`,
recording which windows were written and which were skipped (`skipped_no_data` for
windows without Sentinel-2, `skipped_longitude`, and `num_filtered_crops` for
wedge or coverage filtered windows). A provenance file with the same name, listing
the source scenes behind each window's mosaics, is written to a sibling directory
(`completed_2025/` becomes `provenance_2025/`). Blocks with markers are skipped, so
jobs can safely be re-enqueued to retry failures.

A block whose model output contains a non-finite value fails rather than being
written, so that retrying it recovers the pixels.


Running One Block Locally
-------------------------

This requires a GPU and access to the checkpoint. First create the store (once):

    python -m rslp.main large_scale_embeddings init_store \
        --store_path gs://BUCKET/embeddings.zarr \
        --years '[2024, 2025]' \
        --model_url https://huggingface.co/allenai/MODEL \
        --license_url https://example.com/LICENSE.txt

Then, from the rslearn_projects root:

    python -m rslp.main large_scale_embeddings predict \
        --inputs S2_S1_LANDSAT_DISTILLED \
        --projection_json '{"crs": "EPSG:32610", "x_resolution": 10, "y_resolution": -10}' \
        --bounds '[32768, -557056, 40960, -548864]' \
        --time_range '["2024-01-01T00:00:00+00:00", "2024-01-01T00:00:00+00:00"]' \
        --store_path gs://BUCKET/embeddings.zarr \
        --completed_path gs://BUCKET/completed_2024/ \
        --time_index 0 \
        --checkpoint_path /path/to/checkpoint

`bounds` can be any box whose extents are multiples of 2048. `time_range` is `(T, T)`
where T is the reference timestamp; the dataset config derives the monthly mosaics
over the year following T. `time_index` is T's year's position in the store's time
axis. Pass `--scratch_path` to keep the scratch dataset for debugging.


Running at Scale
----------------

Jobs are distributed via a Beaker queue and processed by `rslp.common` workers.

1. Build and push an image with `olmoearth_pretrain.Dockerfile`. On H100s, pass
   `--build-arg NATTEN_VERSION=...` matching the installed torch, and pass
   `--build-arg CODE_VERSION=...` to record the commits in every marker.

2. Create the store with `init_store` (see above), listing every year it will hold.
   `--zstd_level` (default `3`) sets the compression level for every shard written
   to it.

3. Write jobs to a Beaker queue, one per uncompleted block:

        python -m rslp.main large_scale_embeddings write_jobs \
            --inputs S2_S1_LANDSAT_DISTILLED \
            --timestamp '2025-01-01T00:00:00+00:00' \
            --store_path gs://BUCKET/embeddings.zarr \
            --completed_path gs://BUCKET/completed_2025/ \
            --checkpoint_path /path/to/checkpoint \
            --queue_name USER/embeddings-queue

   Without further arguments this enumerates every covered block globally. To limit
   the extent:

   - `--epsg_code 32610`: only one UTM zone.
   - `--wgs84_bounds '[-125.0, 45.0, -116.0, 49.0]'`: only blocks intersecting these
     WGS84 bounds.
   - `--geojson_fname aoi.geojson`: only blocks intersecting a feature in the given
     WGS84 GeoJSON file.
   - `--blocks_fname blocks.json`: exactly the blocks named in a JSON list of
     `{crs}_{x}_{y}` ids.
   - `--count 10`: randomly sample this many blocks.

4. Launch GPU workers. The OlmoEarth Datasets data source needs `OEDATASETS_API_URL`
   and a `DATASETS_API_TOKEN` secret, and `GS_USER_PROJECT` names the project billed
   for requester-pays Landsat reads:

        python -m rslp.main common launch \
            --image_name USER/IMAGE \
            --queue_name USER/embeddings-queue \
            --num_workers 4 \
            --gpus 1 \
            --cluster '["ai2/jupiter"]' \
            --weka_mounts+='{"bucket_name": "dfive-default", "mount_path": "/weka/dfive-default"}' \
            --extra_env_vars '{"OEDATASETS_API_URL": "https://datasets.olmoearth.allenai.org", "GS_USER_PROJECT": "PROJECT"}' \
            --extra_env_secrets '{"DATASETS_API_TOKEN": "LCC_DATASETS_API_TOKEN"}' \
            --shared_memory 256GiB

To share one queue between H100s and 40 GB A100s, launch the A100 pool separately
with `--worker_args '["--window_size", "384"]'`. Each worker appends these to every
job it runs, overriding the job's own values.

Each worker materializes its next block in a subprocess while the GPU runs the current
one. This needs the queue created with `max_claimed_entries=2`; with 1, blocks run
serially.

Progress can be monitored by counting markers in `completed_path`. To retry failed
blocks, run `write_jobs` again: completed blocks are excluded.


Supervised Runs (recommended)
-----------------------------

For anything longer than a few hours, use `supervise` instead of driving `write_jobs`
and `launch` by hand. It loops: recompute the remaining work from the completion
markers, top the queue up only if it is running shallow, and refill the worker pool.
It exits when every tile has a marker.

        python -m rslp.main large_scale_embeddings supervise \
            --inputs S2_S1_LANDSAT_DISTILLED \
            --years '[2024, 2025]' \
            --store_path gs://BUCKET/PREFIX/embeddings.zarr \
            --completed_path_template 'gs://BUCKET/PREFIX/s2_{year}_completed/' \
            --queue_name USER/QUEUE \
            --model.checkpoint_path allenai/OlmoEarth-v1_3-Base \
            --worker.image_name USER/IMAGE \
            --worker.cluster '["ai2/jupiter"]' \
            --worker.batch_size 1 \
            --worker.num_workers 8 \
            --aoi.wgs84_bounds '[-125.0, 45.0, -116.0, 49.0]' \
            --aoi.job_size 4096

Its options are grouped into config objects, so they are namespaced on the command
line: `--model.*` (checkpoint, patch, window, overlap and context settings),
`--worker.*` (image, cluster, count, priority, credentials), `--cycle.*` (loop pacing),
`--aoi.*` (the ground to cover) and `--pca.*` (paths for the render stages). The five
required values are `--inputs`, `--years`, `--store_path`,
`--completed_path_template` and `--queue_name`, plus `--model.checkpoint_path`,
`--worker.image_name` and `--worker.cluster`.

Run it as a cheap CPU Beaker job, not from a workstation: it must outlive any single
login session, and a laptop-side loop dies with the session (or silently hangs -- the
Beaker client has no RPC timeout, so an in-process watchdog cannot bound it).

`--stage` picks what the loop drives: `predict` (the default) writes embeddings,
`render_utm_pca` renders the false-color `pca_rgb` pyramid from them into the sibling
pca store (created once with `init_pca_store`), and `render_web_pca` warps that into
the web-mercator display pyramid. The render stages need no GPU. Each reads the
markers of the stage before it, so it can run while that stage is still going.
`run_all` drives all three in order, plus `annotate_pca_store`, which records the
basis provenance on every pca level.

The render stages need the PCA basis first: olmoearth_run's `embedding_pca.pkl` for
this foundation model, fitted with its `fit-embedding-pca`. Point `pca.artifact_path`
at it. The supervisor refuses one fitted on a different embedding width, and the basis
defines what every rendered pixel means, so it cannot change once any are written.
Three components capture roughly 21-40% of local variance, so `pca_rgb` is a
visualization of the embeddings, not a reduced-dimension version of them.

With `--status.path` set, the predict supervisor also publishes a status page beside
the store, rebuilt from the markers as the run goes.

Operational envelope
--------------------

Hard-won numbers from the 2024/2025 `initial_regions` run. Re-measure if the model,
image, or cluster changes, but start here.

**Size jobs to finish inside the preemption window.** Workers are preemptible and the
GPU clusters are routinely at zero free slots, so jobs are interrupted constantly. A
job that runs longer than the typical gap between preemptions never completes at all.
Measured throughput was ~2.4 min per window end-to-end (~0.6 min materialize, ~1.8 min
predict) at `patch_size=1`, `window_size=16` on an H100:

    job_size   windows   ~duration   outcome
       32768       256       ~9 h     never completed (always preempted first)
        8192        16      ~38 min   completes reliably
        4096         4      ~12 min   completes, but ~55% of the time is fixed overhead

Smaller jobs survive better but pay model load and compile per job, so total GPU time
rises. `job_size` is the unit of work a preemption destroys: the completion marker is
written once, after every window in the block, so a job killed near the end redoes all
of it. Note also that `urgent` is preempted by other `urgent` work, so priority reduces
the rate rather than removing it.

The default is 8192, because materialize cost is mostly per block rather than per
window. Measured on one AOI with four workers each, 2026-10-05:

    job_size   windows   materialize   whole block   per 4096 of area
        4096         4      13.4 min      32.3 min        32.3 min
        8192        16      16.4 min     124.3 min        31.1 min

Four times the ground for a fifth more materialize, so 3.3x the materialize throughput
per unit area. Whole-block time barely moved, because with prefetching a block costs
`max(materialize, inference)` and inference was the longer half. The size only pays
once a faster model inverts that: at a 5x inference speedup the same numbers give 16.1
min per 4096 of area against 6.7, a 2.4x difference. Pick the smaller size for a run
that is inference-bound, or one on a pool preempted often enough that losing four times
the work per preemption outweighs it.

`job_size` does not affect the store's layout: shard and chunk sizes are fixed at
`init_store`. It is purely a scheduling knob, so it can differ between runs against one
store. It cannot change *within* a run, though, because a marker is keyed on its
block's bounds and a different size will not match the markers already written.

**Preemption is normal, not an error.** Exit 143 with `canceled_for` naming another job
means preempted; retry is the correct response.

**Ask for a min_runtime, or the job is unallocated.** On the clusters using the newer
scheduler (jupiter, ceres, titan), a job counts as *allocated* only if its `min_runtime`
exceeds five minutes; anything at or below that is unallocated and runs only when no
allocated job wants the slot. `canceled_for` says so directly: "allocated workloads are
scheduled ahead of unallocated ones". Priority (urgent/high/normal/low) orders jobs
*within* a workspace and does not decide between budgets, so it cannot rescue an
unallocated job. Set `min_runtime` to roughly the time one job needs to make real
progress: a shorter request is placed sooner, and the maximum is eight hours. Pair it
with `auto_resume` so a preempted job is replaced. The older `preemptible` flag is
deprecated and maps to `min_runtime=0`, i.e. unallocated.

Scheduling between budgets is driven by usage against allocation over a 5-7 day
lookback, not by priority, so bursting above the allocation lowers priority later.

**Keep the queue shallow.** A queue entry claimed by a worker that then dies is not
released back to the queue: entries were still CLAIMED 5 hours after being claimed, with
no worker alive for the last 1.4 of those, and the queue API has no call to release one.
They do eventually age out, since `status.expiry` is set from `expires_in_sec` (7 days
by default), but a week is far longer than any job, so within a run that work is lost.
`max_claimed_entries=1` makes it worse: a dead worker's claim permanently occupies that
entry's only claim slot. `wait_timeout` on the queue is unrelated to this; it bounds how
long a worker waits for work to appear. Untested: whether expiry deletes the entry or
returns it to PENDING. Enqueuing a
whole run up front therefore bleeds work steadily -- one run accumulated 327 orphaned
entries. `supervise` enqueues only a small buffer and refills from the markers, which
bounds the loss to about one entry per worker death.

**`MATERIALIZE_PIPELINE_ARGS` pool sizes are the working default; changing them is
untested.** Scaling them to the job's window count was tried and reverted, but the
revert was based on a mismeasured elapsed time, so it is neither proven harmful nor
proven safe. If you revisit it, note that materialize parallelizes over window x
item-group units (each window pulls 12 monthly mosaics, so a 12-window job is ~144
units, not 12), so sizing by window count alone under-parallelizes.

**Measure elapsed time carefully.** These logs are emitted in the machine's local
time, not UTC. Comparing a log timestamp against `date -u` silently adds the UTC
offset -- doing so produced a "7 hours with zero completions" reading of what was
actually 7 minutes, and a wrong conclusion about the pool sizes above. Prefer deltas
between two timestamps from the same log, and remember a single job takes ~38 minutes
at `job_size=8192`, so any window shorter than that tells you nothing.

**Worker deaths are common and not yet explained.** Roughly 68% of attempts on an
8-worker pool ended in SIGKILL (137) or SIGSEGV (139) rather than preemption (143).
Memory pressure from co-location is the leading theory -- a single-GPU worker can share
an 8-GPU node with seven siblings -- but it is unproven, and the materialize pool is
*not* the cause. The cheapest experiment is to request more GPUs per worker so fewer
land per node, which needs no code change. Vary one thing at a time and measure the
completion rate; the failure is frequent enough that a few hours gives a clear signal.

**Storage.** ~385 MB per written window on GCS (2048x2048x128 int8 at zstd level 1,
measured compression ratio 0.717 on real embeddings, range 0.534-0.794). Roughly
5.4 GB per `job_size=8192` block. Only shards intersecting land are written.

**A smaller `job_size` also tightens AOI clipping.** Blocks outside the GeoJSON
features are dropped, whereas a large tile merely intersecting a feature had all of its
land crops processed. `initial_regions` covers ~7,700 windows/year at `job_size=8192`
versus ~11,300 at 32768. That is usually desirable, but it means output extent is not
comparable across `job_size` values.

Coverage area
-------------

`data/large_scale_embeddings/coverage_mask.tif` defines the ground a run covers: a
global 1/120 degree (about 926 m) raster, one bit per cell, baked into the image so
workers share one read-only lookup. `coverage.py` loads and caches it.

It is the union of three things, and it is a strict superset of the land mask it
replaced, so blocks already computed stay valid:

- the previous `global_land_mask` land, kept wholesale as the floor;
- GSHHG full-resolution shorelines (L1 land, L5 Antarctic ice front), rasterised with
  ALL_TOUCHED, which is what recovers barrier islands, keys and atolls that the old
  mask reported as ocean;
- water with all three sensors present in at least 11 months of at least 7 of the years
  2017 to 2025, measured against the datasets service rather than assumed.

To limit a run to part of it, pass `--aoi.wgs84_bounds` or `--aoi.epsg_code`;
`--aoi.geojson_fname` still works if you have a footprint of your own.

To do part of it first rather than only, pass `--aoi.priority` a list of tiers in
priority order. Each tier takes a `geojson_fname`, a list of `years`, or both. A job is
enqueued in the first tier matching it on both counts, then everything else, shuffled
within each tier:

    --aoi.priority '[
      {"geojson_fname": "conus.geojson"},
      {"geojson_fname": "kenya.geojson", "years": [2021, 2022, 2023, 2024, 2025]},
      {"years": [2025]}
    ]'

That runs every year of CONUS, then Kenya's five most recent, then 2025 everywhere
else, then the rest. Omitting `geojson_fname` matches anywhere and omitting `years`
matches every year, so a tier can select on either axis alone; a tier setting neither
is rejected, since it would match everything and strand the tiers after it.

No second queue is involved: the supervisor keeps the queue shallow, a few hundred
entries against tens of thousands outstanding, so enqueue order is already what decides
what gets worked on next. Matching is on the block's centre, which is right for
ordering but is not AOI clipping: a block straddling a footprint's edge is in or out by
its centre alone.

`coverage_world.png` renders it in Equal Earth: magenta is covered, and the
land showing through uncovered is water the mask correctly excludes, or land dropped
on purpose. Antarctica is the second kind: it reaches to about 60S, well inside the UTM
grid, and was removed from the mask rather than being unreachable. The hatched bands
above 84N and below 80S are the unreachable part, where UTM defines no zone.

That PNG is a committed artifact and does not rebuild itself, so regenerate it whenever
the mask changes: `python -m rslp.large_scale_embeddings.tools.render_coverage_world`.
It went six days showing a mask that still included Antarctica.

Sizing a new area before committing to it is one call, and worth making:

    python -c "
    from datetime import UTC, datetime
    from rslp.large_scale_embeddings.predict_pipeline import EmbeddingInputs
    from rslp.large_scale_embeddings.write_jobs import get_jobs
    print(len(get_jobs(inputs=EmbeddingInputs.S2_S1_LANDSAT_DISTILLED,
        timestamp=datetime(2024, 1, 1, tzinfo=UTC), store_path='/tmp/x.zarr',
        completed_path='/tmp/c/', checkpoint_path='/weka/x', time_index=0,
        wgs84_bounds=(-5.0, 42.0, 8.0, 51.0))))"

Point `store_path` and `completed_path` at local paths, not a bucket: enumeration only
needs them to check for markers, and an unauthenticated bucket read fails on the
completion check before it reports a count.

Chunk shape
-----------

The store fixes three geometry parameters, and all three are measured. See
`CHUNKING.md` for the full table and the reasoning; the short version is
`DEFAULT_CHUNK_SIZE = 256`, `DEFAULT_BAND_CHUNK = 64` and `DEFAULT_ZSTD_LEVEL = 3`. 256
matches the earlier embeddings already computed at that size, and its read cost does not
depend on the reader's coalescing setting. 64 was tried on 2026-10-06 for 11x cheaper
point reads and reverted on 2026-10-07.

`DEFAULT_SHARD_SIZE = 2048` is not a tuning parameter at all. One prediction window
writes exactly one object, which is what keeps concurrent writers on disjoint objects
and needs no locking. It moves only if the write path does.

The other two are chosen once and for good: zarr cannot re-chunk an array in place, so
changing them means rewriting every object. Re-run the benchmark before creating a store
if the embedding dimensionality changes, if the emitted Matryoshka widths move, or if
the dominant access pattern stops being the point and AOI reads measured there.

`tools/bench_chunking.py` is what produced them. Two commands:

    python -m rslp.main large_scale_embeddings bench_build_variants \
        --source_store_path gs://BUCKET/.../embeddings.zarr \
        --out_prefix gs://BUCKET/bench/chunking_v1 \
        --model_url https://huggingface.co/allenai/OlmoEarth-v1_3-Base \
        --license_url https://data.source.coop/olmoearth/olmoearth-v1-3-embeddings/LICENSE.txt \
        --source_data '["https://sentinel.esa.int/web/sentinel/missions/sentinel-2"]'

    python -m rslp.main large_scale_embeddings bench_measure \
        --out_prefix gs://BUCKET/bench/chunking_v1 \
        --results_path gs://BUCKET/bench/chunking_v1/results.json

Design, and why each choice is what it is:

- **No prediction re-run.** A 3x3 block of finished shards is read out of an existing
  store and rewritten into one variant store per chunk shape. Every variant then holds
  byte-identical embeddings, so any difference between them is layout and nothing else.
  The experiment costs a rewrite, not a run.
- **Area: 3x3 shards, 6,144 px, 61.44 km.** Three is the smallest meaningful number.
  The 20 km AOI pattern is exactly one shard wide, so a 2x2 block can only place it
  shard-aligned or corner-straddling; at 3x3 there is also a centre shard with written
  neighbours on all sides, which is the ordinary case globally. A single shard would
  report its own terrain rather than the layout.
- **Reads placed off-alignment on purpose.** Every pattern starts at an offset divisible
  by none of 128, 256, 512 or 1024. A benchmark that aligns its reads to chunk
  boundaries measures the best case for large chunks and describes no AOI anyone draws.
  A unit test asserts this, and it has already caught the AOI read sitting exactly on a
  shard boundary.
- **Five patterns**: a point at 128 dims and at 64, a 1 km area, a shard-straddling
  20 km Matryoshka AOI, and a 40 km transect.
- **The continental view is deliberately absent.** That read belongs to the PCA pyramid
  in `pca_v1.zarr`, whose levels exist so a wide extent touches a bounded number of
  chunks. Benchmarking it against `embeddings.zarr` would argue for a chunk shape
  nothing needs.
- **Compression held at `DEFAULT_ZSTD_LEVEL`**, which was settled offline by
  recompressing real chunks (the table in `zarr_store.py`). One control variant carries
  the old level 1 so the in-situ result can be checked against the offline one.

Each measurement reports bytes moved, requests made, distinct objects touched, wall
clock, and read amplification (bytes moved over bytes wanted). The store is reopened for
every repeat, because zarr caches a shard index per array handle and reusing one would
hide a cost every cold client pays.

A reference row, measured against the live Kenya store, which is `sp256/d32/z1`:

| pattern | moved | requests | objects | amplification |
| --- | --- | --- | --- | --- |
| point, 128 dims | 6.15 MB | 5 | 1 | 48,053x |
| point, 64 dims | 3.09 MB | 3 | 1 | 48,357x |
| 1 km area, 128 dims | 6.15 MB | 5 | 1 | 5x |
| 40 km transect, 64 dims | 51.02 MB | 37 | 3 | 12x |

Cost of the sweep: 17 variants at 4.8 GB of array each, so about 55 GB written and
roughly an hour of one core per variant in compression. It parallelises one process per
variant. Set `--only sp128_d64_z3.zarr` to build a single one.

Only one reference year is copied (`--time_index`, default 0). T is chunked at 1, so
every year is an independent shard and no pattern here crosses the time axis; copying
all three years of the Kenya store would raise that 55 GB to 246 GB and triple the
compression time for no extra signal.

Workers on GCE
--------------

`deploy/gce_worker_startup.sh` boots a GCP GPU VM as a worker on the same Beaker
queue. The queue is reachable from anywhere with a Beaker token, so the supervisor
needs no change and does not know these workers exist; it keeps managing the Beaker
pool while they consume the same entries.

Use it when the Beaker clusters cannot place what the allocation allows. Standard
provisioning returned STOCKOUT in three of four us-central1 zones for a single A100,
while a Dynamic Workload Scheduler Flex Start request for 100 filled in four minutes.

    gcloud compute instances create embed-worker-1 \
      --machine-type=a2-highgpu-1g --zone=us-central1-f \
      --image-family=common-cu129-ubuntu-2204-nvidia-580 \
      --image-project=deeplearning-platform-release \
      --boot-disk-size=300GB --maintenance-policy=TERMINATE \
      --scopes=https://www.googleapis.com/auth/cloud-platform \
      --labels=role=embedding-worker \
      --metadata-from-file=startup-script=rslp/large_scale_embeddings/deploy/gce_worker_startup.sh \
      --metadata=install-nvidia-driver=True,embed-image-tag=rc-20260930d

Every path, project, secret name and image tag is an instance metadata attribute with
a default; run `grep 'attr '` on the script for the list. The project defaults to the
VM's own, so the script is not tied to one. The `role=embedding-worker` label is what
the coverage slide counts to report GCP workers separately from Beaker ones.

Batch size follows the worker, not the job. `--worker.batch_size` is required and the
supervisor passes it to each worker with `--worker_args`, which the worker appends to
every entry it runs; queue entries carry no `--batch_size` at all. That is what lets
one queue feed an H100 pool and an A100 pool at once. On GCE the same override is the
`embed-worker-extra-args` metadata attribute, a JSON list such as
`["--window_size", "384"]` for 40 GB A100s.

Four things Beaker's executor provides implicitly, which the script has to do itself.
Each was found by a run failing without it:

- A container runtime. The deep learning VM images carry the driver and
  `nvidia-container-runtime` but no engine, so docker is installed and the runtime
  registered with `nvidia-ctk`.
- The env set, above all `OEDATASETS_API_URL`. Without it the data source builds
  `/api/v1/items/search` with no scheme and retries forever.
- `--shm-size`. The 64 MB docker default kills DataLoader workers.
- `--ulimit nofile`. The 1024 default exhausts descriptors in the file-descriptor
  sharing strategy, and the loader dies with `EOFError` in `recvfds`.

Secrets are read at boot with the VM's own service account, which needs
`roles/secretmanager.secretAccessor` on each. Nothing lands on the image or in
metadata.

The checkpoint is copied to the path the queue entries name. The supervisor bakes
`--checkpoint_path` into every entry when it enqueues, so reproducing that path
locally is what lets a GCE worker consume an unmodified entry.

A 40 GB A100 runs Searchlight at `--window_size 384` (480 does not fit) and matches
H100 output at cosine 0.9999. One 8192 block took about 84 minutes on an A100 against
about 30 on an H100.


Exporting Provenance
--------------------

`export_provenance` turns one year's provenance files into three GeoParquet tables
for release, each written as `<table>/<year>.parquet`:

- `windows`: one row per 2048 px window, keyed by its shard in the store, with its
  WGS84 footprint and whether it was written.
- `window_scenes`: the scenes behind each window's monthly mosaics, in mosaic order.
- `scenes`: one row per scene, with its WGS84 footprint and the public STAC item it
  came from.

Only blocks with a completion marker are exported:

    python -m rslp.main large_scale_embeddings export_provenance \
        --run_path gs://BUCKET/ \
        --year 2025 \
        --out_dir gs://BUCKET/provenance_tables/

`run_path` is the directory holding `completed_2025/` and `provenance_2025/`. Looking
scenes up in the datasets service needs `DATASETS_API_TOKEN`; pass
`--resolve_sources false` to skip it and leave the source columns empty.


Sanity Checks
-------------

`sanity_checks/` samples tiles worldwide from a finished store and checks valid
values and duplicates, embedding geometry, land cover, elevation, and climate
probes, and leave-one-region-out transfer, judging each against a gate:

    python -m rslp.large_scale_embeddings.sanity_checks \
        --year 2025 \
        --output results.json

See `sanity_checks/README.md` for what every check measures and why its gate sits
where it does.


Quantization
------------

Embeddings are quantized following the AlphaEarth scheme (see `model.py`):
`quantized = round(sign(x) * |x|^0.5 * 127.5)` clipped to [-127, 127], with -128
reserved for nodata. They are not L2-normalized. To recover approximate float
embeddings:

```python
import numpy as np

def dequantize(v: np.ndarray) -> np.ndarray:
    x = v.astype(np.float32) / 127.5
    return np.sign(x) * np.abs(x) ** 2.0
```

Pixels where all Sentinel-2 mosaics are empty are set to -128 in all bands.
