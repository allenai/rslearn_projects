Sanity Checks
=============

Post-hoc checks on a finished embeddings store. They sample tiles worldwide and ask
four questions in turn: are the values well formed, do the vectors fill the space,
do they know things they should know, and do they still know them in a region they
were never fit on. Every measurement is compared against a gate, and the gates that
failed are logged at the end of the run.

These are inspired by
[LGND's sanity checks for geospatial embeddings](https://lgnd.ai/resources/sanity-checks-for-geospatial-embeddings),
which are written for chip embeddings. Four things change for a pixel store:

- Neighboring pixels are near-identical by construction, so duplicates are only
  sought between different 256 px tiles.
- Values are int8, so "finite" becomes no partial nodata, no all-zero vectors, and
  little saturation at +-127.
- Vectors are not L2-normalized, so norm outliers use the raw dequantized length.
- Years exist, so adjacent years are compared at the same pixels.


Running
-------

    python -m rslp.large_scale_embeddings.sanity_checks \
        --year 2025 \
        --output results.json

By default this reads the public v1.3 store on Source Cooperative anonymously. Pass
`--store_path` (and `--storage_options` as JSON if needed) to check another store.
A full default run takes roughly an hour on a well-connected CPU machine, almost
all of it reading tiles.

`--s2_tiles N` adds the Sentinel-2 reconstruction probe on N tiles. That
materializes imagery through the workers' own Sentinel-2 layer, so it needs the
worker image and a `DATASETS_API_TOKEN`; without it the probe is skipped and its
three gates are not evaluated.

Other arguments: `--tiles` (shards sampled, default 1500), `--year_tiles` (tiles for
the year comparison, default 80), `--uniform_per_tile` (default 32),
`--strat_per_class` (default 24), `--class_cap` (default 3000), `--workers`
(default 16), `--seed`, and `--cache_dir` for the downloaded reference rasters.


The sample
----------

Shards are listed from the store's chunk keys for the requested year, and `--tiles`
of them are drawn at random. Inside each 2048 px shard one 256 px tile is picked,
seeded by the shard id so a rerun reads the same pixels. Every tile is read once and
yields two samples:

- **uniform**: `--uniform_per_tile` pixels drawn at random from the valid ones. This
  is the sample stages 1, 2, and the physical probes use, and it is distributed the
  way the store itself is.
- **stratified**: up to `--strat_per_class` pixels per WorldCover class present in
  the tile. This is the sample the land cover and transfer stages use, so rare
  classes are not drowned out by trees and water.

Folds are grouped by tile, never by pixel, so a tile is never split between train
and test. Tiles are scattered worldwide, so a fold still spans continents.


Stage 1: pipeline
-----------------

Whether the written values are well formed.

| Check | What it measures | Gate |
| --- | --- | --- |
| `partial_nodata_pixels` | Pixels where some bands are -128 and others are not. Nodata is written per pixel, so a partial vector means a write went wrong. | `== 0` |
| `all_zero_pixels` | Valid pixels whose 128 values are all zero. A zero vector is not a legal embedding and is what the H100 corruption produced. | `== 0` |
| `saturated_fraction` | Fraction of values at +-127, the quantization rails. A little is expected; a lot means the quantizer is clipping. | `<= 0.01` |
| `duplicate_tiles` | Tiles whose valid pixels hash identically. Two tiles thousands of kilometres apart with the same bytes means a window was written to the wrong place. | `== 0` |
| `cross_tile_pairs_ge_0_99999` | Pixel pairs from different tiles with cosine at or above 0.99999. Catches repetition too small to show up as a whole duplicated tile. | `== 0` |
| `max_cross_tile_cosine` | The highest such cosine, reported for context. | none |

Baseline agreement, LGND's check that the same input gives the same embedding
twice, needs a GPU rerun of fixed windows and is not done here.


Stage 2: geometry
-----------------

Whether the vectors use the space they are given. Every metric is computed twice,
on all 128 dimensions and on the 64-dimensional Matryoshka prefix, so the prefix is
confirmed to be usable on its own.

| Check | What it measures | Gate |
| --- | --- | --- |
| `participation_ratio` | Effective dimensionality as a fraction of the total: `sum(l)^2 / sum(l^2) / d` over the covariance eigenvalues. 1.0 is isotropic, near 0 means the cloud has collapsed onto a few directions. | `>= 0.08` |
| `dims_for_90pct_variance` | Components needed for 90% of the variance, the same idea in a readable unit. | none |
| `dead_dims` | Dimensions whose standard deviation is under 1% of the median dimension's. A dead dimension carries no information and costs a byte per pixel. | `== 0` |
| `mean_abs_offdiag_corr` | Mean absolute correlation between distinct dimensions. High means the dimensions are redundant copies of each other. | `<= 0.3` |
| `uniformity` | Wang and Isola's uniformity, `log mean exp(-2 d^2)` over pairs on the unit sphere. More negative is better spread; it rises toward 0 as vectors clump. | `<= -1.5` |
| `norm_outlier_fraction` | Fraction of vectors more than 3.5 robust z-scores from the median norm. The store is not L2-normalized, so an unusual length is a real signal of an unusual pixel, but a large fraction of them is not. | `<= 0.005` |

A separate year comparison reads `--year_tiles` tiles that were written in every
year and compares adjacent years at the same pixels:

| Check | What it measures | Gate |
| --- | --- | --- |
| `year_cosine_median_min` | Median cosine between consecutive years at a pixel, taken over all year pairs and reduced to the worst pair. Most ground does not change in a year, so this should be high. | `>= 0.9` |
| `duplicate_tiles_across_years` | A tile hashing identically in two years, which would mean a year was copied rather than computed. | `== 0` |
| `null_median`, `p5` | Per pair: the same cosine under a random pixel permutation, and the 5th percentile of the real one. Reported so the median can be read against chance. | none |


Stage 3: semantics
------------------

Whether the embeddings predict things they were never trained on. Labels come from
public rasters sampled at the pixel centers.

| Check | What it measures | Gate |
| --- | --- | --- |
| `knn_accuracy` | Cosine kNN (k=10, similarity-weighted votes) predicting ESA WorldCover 2021 class, 5-fold grouped by tile, with classes capped at `--class_cap` so the dominant ones do not set the score. | `>= 0.55` |
| `balanced_accuracy`, `recall`, `confusion` | The same prediction broken out per class, so a score carried by one class is visible. | none |
| `silhouette` | Mean cosine silhouette of the land cover classes. Positive means classes are tighter than they are far apart. | none |
| `elevation_r2` | Out-of-fold R^2 of a ridge regression from the embedding to Copernicus GLO-30 elevation, on land pixels. | `>= 0.3` |
| `temperature`, `precipitation` | The same ridge against WorldClim 2.1 annual mean temperature and annual precipitation (log1p). Reported, not gated. | none |

Each ridge is reported at 128 dimensions, at 64, and at 128 including water pixels.
Gating is on land, matching the article's land-only golden set. These are global
probes, so a good part of the R^2 comes from between-region spread rather than local
detail.

With `--s2_tiles`, the stage also probes reconstruction: the ridge R^2 from the
embedding to each band's annual median Sentinel-2 reflectance, read through the
workers' own Sentinel-2 layer so the targets are the model's own inputs.

| Check | What it measures | Gate |
| --- | --- | --- |
| `reconstruction_r2` | Mean per-band R^2 across the Sentinel-2 bands. LGND's bound has no units, so ours is R^2 set below our first run's 0.857. | `>= 0.75` |
| `nodata_with_imagery` | Pixels written as nodata where imagery existed, which would mean the pipeline dropped data it had. | `== 0` |
| `data_without_imagery` | Pixels written with data where no imagery existed, which would mean the model embedded an empty mosaic. | `== 0` |

Mosaics here are built per 256 px window and the workers' are built per 2048 px
window, so a few source scenes can differ.


Stage 4: transfer
-----------------

Whether the land cover signal is global or regional. The stratified sample is split
into nine coarse regions by longitude and latitude (a full partition, so every pixel
lands in exactly one). Each region in turn is held out entirely, kNN is fit on the
other eight, and accuracy is measured on the held-out one.

| Check | What it measures | Gate |
| --- | --- | --- |
| `transfer_ratio` | Mean held-out accuracy divided by the random-split accuracy from stage 3. A ratio near 1 means the embeddings generalize; a low one means stage 3 was reading regional shortcuts. | `>= 0.7` |
| `regions` | Per-region pixel count, accuracy, and balanced accuracy, so one weak region is visible. | none |


Gates
-----

Gates live in `constants.py`, as `{metric: (operator, bound)}`. LGND's bounds are
kept where they discriminate; where our pilot run sat far inside theirs, ours are
tightened so the gate catches a regression rather than only a collapse. A gate whose
metric was not measured in a run is skipped rather than failed, which is how the
Sentinel-2 gates stay out of a run without `--s2_tiles`.

The run always writes results and exits zero. Failures are logged as a list of gate
names; read `results["gates"]` to act on them.


Output
------

`--output` is a JSON document with:

- `meta`: store path, model, build version, year, seed, shard count, run time, and
  the short commit of the checks themselves.
- `gates`: per gate the measured value, the operator, the bound, and pass or fail.
- `stage1`, `stage2`, `years`, `land_cover`, `physical`, `reconstruction`,
  `transfer`: the full measurements behind the gates, including the ones that are
  reported without a bound.

`stage2` is keyed `"128"` and `"64"`, and the probes carry `r2_128` and `r2_64`
alongside each other, so the Matryoshka prefix can be compared against the full
vector at a glance.


Modules
-------

| File | Contents |
| --- | --- |
| `constants.py` | Tunables, label raster URLs, and the gate table. |
| `geometry.py` | Dequantization and the stage 2 metrics. |
| `probes.py` | kNN, ridge, silhouette, classification metrics, and the region split. |
| `labels.py` | WorldCover, Copernicus DEM, and WorldClim reads. |
| `store.py` | Opening the store, placing pixels on the ground, and listing shards. |
| `tiles.py` | Per-tile reading, value checks, sampling, and Sentinel-2 medians. |
| `run.py` | Stage orchestration and gate evaluation. |
| `__main__.py` | Command line entry point. |


Caveats
-------

- WorldCover is 2021 while the main sample defaults to 2025, the only full-world
  year. Land cover accuracy pays for that wherever the ground changed.
- The physical probes are global, so between-region spread carries much of their
  R^2. They detect a collapse, not a loss of local detail.
- Gates were set from a pilot run on the v1.3 store. A different model or a
  different quantization will need them re-fit before a failure means anything.
