"""Stage 2 metrics: how the embeddings fill the space they live in."""

import numpy as np

from rslp.large_scale_embeddings.model import QUANTIZE_POWER, QUANTIZE_SCALE
from rslp.large_scale_embeddings.sanity_checks.constants import (
    DEAD_DIM_FRACTION,
    NORM_ROBUST_Z,
)


def dequantize(q: np.ndarray) -> np.ndarray:
    """Invert the signed-power quantization, as model.dequantize_embeddings does."""
    r = q.astype(np.float32) / QUANTIZE_SCALE
    return np.abs(r) ** QUANTIZE_POWER * np.sign(r)


def unit(x: np.ndarray) -> np.ndarray:
    """L2-normalize rows."""
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def participation_ratio(x: np.ndarray) -> tuple[float, int]:
    """Effective dimensionality as a fraction of the total, and dims for 90% variance.

    Args:
        x: samples by dimensions.

    Returns:
        (sum(l)^2 / sum(l^2) / d, components needed for 90% of variance).
    """
    xc = x - x.mean(0)
    lam = np.clip(np.linalg.eigvalsh(xc.T @ xc / (len(x) - 1))[::-1], 0, None)
    pr = lam.sum() ** 2 / (lam**2).sum() / x.shape[1]
    dims90 = int(np.searchsorted(np.cumsum(lam) / lam.sum(), 0.9) + 1)
    return float(pr), dims90


def uniformity(x: np.ndarray, t: float = 2.0) -> float:
    """Wang and Isola's uniformity: log mean exp(-t * squared distance) on the sphere."""
    u = unit(x)
    sq = np.clip(2 - 2 * u @ u.T, 0, None)
    iu = np.triu_indices(len(u), 1)
    return float(np.log(np.mean(np.exp(-t * sq[iu]))))


def geometry(x: np.ndarray, rng: np.random.Generator) -> dict:
    """Stage 2 metrics for one set of vectors."""
    pr, dims90 = participation_ratio(x)
    std = x.std(0)
    corr = np.corrcoef(x.T)
    off = np.abs(corr[~np.eye(len(corr), dtype=bool)])
    sub = x[rng.choice(len(x), min(len(x), 5000), replace=False)]
    norms = np.linalg.norm(x, axis=1)
    med = np.median(norms)
    mad = np.median(np.abs(norms - med)) * 1.4826
    return {
        "participation_ratio": pr,
        "dims_for_90pct_variance": dims90,
        "dead_dims": int((std < DEAD_DIM_FRACTION * np.median(std)).sum()),
        "dim_std_min_over_median": float(std.min() / np.median(std)),
        "mean_abs_offdiag_corr": float(off.mean()),
        "max_abs_offdiag_corr": float(off.max()),
        "uniformity": uniformity(sub),
        "norm_median": float(med),
        "norm_outlier_fraction": float(
            (np.abs(norms - med) / mad > NORM_ROBUST_Z).mean()
        ),
    }
