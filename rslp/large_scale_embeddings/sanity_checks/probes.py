"""Estimators and scoring for stages 3 and 4, plus the region split they use."""

import numpy as np

from rslp.large_scale_embeddings.sanity_checks.constants import KNN_K, RIDGE_ALPHA
from rslp.large_scale_embeddings.sanity_checks.geometry import unit


def knn_predict(
    train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, n_classes: int
) -> np.ndarray:
    """Cosine kNN with similarity-weighted votes.

    Args:
        train_x: training vectors.
        train_y: training class indices.
        test_x: vectors to classify.
        n_classes: number of classes.

    Returns:
        predicted class index per test vector.
    """
    tr = unit(train_x)
    te = unit(test_x)
    out = np.empty(len(te), dtype=np.int64)
    for s in range(0, len(te), 2048):
        sims = te[s : s + 2048] @ tr.T
        top = np.argpartition(-sims, KNN_K, axis=1)[:, :KNN_K]
        w = np.take_along_axis(sims, top, 1)
        votes = np.zeros((len(sims), n_classes))
        np.add.at(votes, (np.arange(len(sims))[:, None], train_y[top]), w)
        out[s : s + 2048] = votes.argmax(1)
    return out


def ridge_oof_r2(x: np.ndarray, y: np.ndarray, folds: np.ndarray) -> float:
    """Out-of-fold R^2 of a ridge regression on standardized features."""
    pred = np.empty_like(y)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-9
        a = (x[tr] - mu) / sd
        ym = y[tr].mean()
        w = np.linalg.solve(
            a.T @ a + RIDGE_ALPHA * np.eye(a.shape[1]), a.T @ (y[tr] - ym)
        )
        pred[te] = ((x[te] - mu) / sd) @ w + ym
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def silhouette_cosine(x: np.ndarray, y: np.ndarray) -> float:
    """Mean silhouette under cosine distance."""
    u = unit(x)
    d = 1 - u @ u.T
    classes = np.unique(y)
    means = np.stack([d[:, y == c].mean(1) for c in classes], 1)
    counts = np.array([(y == c).sum() for c in classes])
    own = np.searchsorted(classes, y)
    # Exclude self (distance 0) from the own-class mean.
    a = means[np.arange(len(y)), own] * counts[own] / np.maximum(counts[own] - 1, 1)
    means[np.arange(len(y)), own] = np.inf
    b = means.min(1)
    s = (b - a) / np.maximum(a, b)
    return float(s[counts[own] > 1].mean())


def classification_metrics(y: np.ndarray, pred: np.ndarray, n: int) -> dict:
    """Accuracy, balanced accuracy and confusion matrix (rows are truth)."""
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    recall = np.diag(cm) / np.maximum(cm.sum(1), 1)
    present = cm.sum(1) > 0
    return {
        "accuracy": float(np.diag(cm).sum() / cm.sum()),
        "balanced_accuracy": float(recall[present].mean()),
        "recall": recall.tolist(),
        "confusion": cm.tolist(),
    }


def region_of(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Assign each point to one of nine coarse regions (a full partition)."""
    r = np.full(lon.shape, "", dtype=object)
    w = lon < -30
    r[w & (lat >= 15)] = "north_america"
    r[w & (lat < 15)] = "south_america"
    mid = (lon >= -30) & (lon < 60)
    r[(lon >= -30) & (lon < 45) & (lat >= 35)] = "europe"
    r[mid & (lat >= 15) & (lat < 35)] = "n_africa_middle_east"
    r[mid & (lat < 15)] = "sub_saharan_africa"
    r[(lon >= 45) & (lon < 100) & (lat >= 35)] = "central_asia"
    r[(lon >= 60) & (lon < 100) & (lat < 35)] = "south_asia"
    r[(lon >= 100) & (lat >= -10)] = "east_se_asia"
    r[(lon >= 100) & (lat < -10)] = "oceania"
    return r
