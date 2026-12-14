"""Tunables, external label sources, and the gates results are judged against."""

# The public v1.3 store on Source Cooperative, read anonymously through its S3 API.
DEFAULT_STORE = "s3://olmoearth/olmoearth-v1-3-embeddings/embeddings.zarr"
DEFAULT_STORAGE_OPTIONS = {
    "anon": True,
    "client_kwargs": {"endpoint_url": "https://data.source.coop"},
}
TILE = 256
SHARD = 2048
PREFIX_DIMS = 64

WORLDCOVER_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
)
DEM_URL = "https://copernicus-dem-30m.s3.amazonaws.com/{tile}/{tile}.tif"
WORLDCLIM_URL = (
    "https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_10m_bio.zip"
)
# BIO1 is annual mean temperature, BIO12 annual precipitation.
WORLDCLIM_VARS = {"temperature": 1, "precipitation": 12}

WORLDCOVER_CLASSES = {
    10: "tree",
    20: "shrub",
    30: "grass",
    40: "crop",
    50: "built",
    60: "bare",
    70: "snow",
    80: "water",
    90: "wetland",
    95: "mangrove",
    100: "moss",
}

# Gates. LGND's are kept where they discriminate; where our pilot sat far inside
# theirs, ours are tightened to catch a regression rather than only a collapse.
GATES = {
    "partial_nodata_pixels": ("==", 0),
    "all_zero_pixels": ("==", 0),
    "saturated_fraction": ("<=", 0.01),
    "cross_tile_pairs_ge_0_99999": ("==", 0),
    "duplicate_tiles": ("==", 0),
    "duplicate_tiles_across_years": ("==", 0),
    "participation_ratio": (">=", 0.08),
    "dead_dims": ("==", 0),
    "mean_abs_offdiag_corr": ("<=", 0.3),
    "uniformity": ("<=", -1.5),
    "norm_outlier_fraction": ("<=", 0.005),
    "year_cosine_median_min": (">=", 0.9),
    "knn_accuracy": (">=", 0.55),
    "elevation_r2": (">=", 0.3),
    "transfer_ratio": (">=", 0.7),
}
# Gated only when --s2_tiles runs the Sentinel-2 probe. LGND's reconstruction bound
# has no units, so ours is R^2, set below our first run's 0.857.
S2_GATES = {
    "nodata_with_imagery": ("==", 0),
    "data_without_imagery": ("==", 0),
    "reconstruction_r2": (">=", 0.75),
}

KNN_K = 10
FOLDS = 5
RIDGE_ALPHA = 1.0
NORM_ROBUST_Z = 3.5
DUPLICATE_COSINE = 0.99999
# A dimension is dead if its spread is under this fraction of the median dimension's.
DEAD_DIM_FRACTION = 0.01
