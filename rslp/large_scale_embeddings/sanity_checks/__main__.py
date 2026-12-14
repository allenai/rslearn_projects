"""Sanity checks for a finished embeddings store.

Usage:
    python -m rslp.large_scale_embeddings.sanity_checks --output results.json
"""

import argparse
import json
import os
from pathlib import Path

from rslp.large_scale_embeddings.sanity_checks.constants import DEFAULT_STORE
from rslp.large_scale_embeddings.sanity_checks.run import run
from rslp.log_utils import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Parse arguments, run the checks, write the results."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--store_path", default=DEFAULT_STORE)
    parser.add_argument(
        "--storage_options",
        type=json.loads,
        default=None,
        help="fsspec options as JSON; defaults to anonymous access for the default store.",
    )
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--tiles", type=int, default=1500)
    parser.add_argument("--year_tiles", type=int, default=80)
    parser.add_argument("--uniform_per_tile", type=int, default=32)
    parser.add_argument("--strat_per_class", type=int, default=24)
    parser.add_argument("--class_cap", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--s2_tiles",
        type=int,
        default=0,
        help="Tiles to probe Sentinel-2 reconstruction on; 0 skips it (needs olmoearth_run).",
    )
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--cache_dir", default=str(Path.home() / ".cache" / "rslp_sanity")
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    # Remote COGs: skip directory listings on open, and never wait forever on a read.
    os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    os.environ.setdefault("GDAL_HTTP_TIMEOUT", "60")
    os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
    os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")
    results = run(args)
    Path(args.output).write_text(json.dumps(results, indent=1, default=float))
    failed = [k for k, g in results["gates"].items() if not g["pass"]]
    logger.info("%d gates, %d failed: %s", len(results["gates"]), len(failed), failed)


if __name__ == "__main__":
    main()
