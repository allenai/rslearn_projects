"""Task and metrics for the LCC change model.

- ``LCCMultiTask``: injects per-window annotation metadata (consumed by
  ``transforms.StackSampler``) and stacks the per-task outputs into the uint16
  raster described by ``output_bands``.
- ``BalancedBinaryMetric``: sample-balanced accuracy / AUROC / PRAUC for the
  binary change task.
- ``TimestepToleranceAccuracy``: accuracy of the per-pixel start/end timestep
  predictions at change pixels, for the ``ts_start`` / ``ts_end`` tasks.
- ``NegativeWindowMaxScore``: mean over negative-only crops of the max change
  probability anywhere in the crop (a hallucination proxy).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from rslearn.train.model_context import RasterImage, SampleMetadata
from rslearn.train.tasks.multi_task import MultiTask
from rslearn.train.tasks.task import Task
from rslearn.utils import Feature
from sklearn.metrics import average_precision_score, roc_auc_score
from torchmetrics import Metric
from torchmetrics.utilities import dim_zero_cat
from typing_extensions import override
from upath import UPath

from .calibration import ScoreCalibration, class_score_bands, quantize, score_bands
from .output_bands import OUTPUT_BANDS
from .timestamp_encoding import MAX_DAY_VALUE, parse_date
from .transforms import ANNOTATION_KEY, TS_END_KEY, TS_START_KEY


def start_end_day_bands(
    start_probs: torch.Tensor,
    end_probs: torch.Tensor,
    timestep_days: Sequence[int],
) -> torch.Tensor:
    """Two day bands from start/end timestep distributions via per-pixel argmax.

    The per-timestep day values come from the model output
    (``raw_output["timestep_days"]``), which the model forward passes through from
    its input image timestamps, since ``process_output`` and ``SampleMetadata`` have
    no access to the per-timestep acquisition dates.

    Args:
        start_probs: (T, H, W) softmax over timesteps for the change-start boundary.
        end_probs: (T, H, W) softmax over timesteps for the change-end boundary.
        timestep_days: per-timestep day-values (days since 1970-01-01, length T).

    Returns:
        (2, H, W) tensor of clamped day-values (pre, post).
    """
    days = torch.tensor(
        list(timestep_days), dtype=torch.float32, device=start_probs.device
    )
    pre_idx = start_probs.argmax(dim=0)  # (H, W)
    post_idx = end_probs.argmax(dim=0)  # (H, W)
    bands = torch.stack([days[pre_idx], days[post_idx]], dim=0)
    return bands.clamp(0, MAX_DAY_VALUE).round()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


class BalancedBinaryMetric(Metric):
    """Sample-wise balanced accuracy, AUROC, or PRAUC for the binary change task.

    Each valid point is weighted by ``1 / (count of points of its own class
    within that sample)``, so that every sample contributes equally regardless
    of how many points it has. This prevents samples with many (auto-annotated)
    negatives from dominating samples with few (strong) negatives, mirroring the
    per-sample balancing in the model's balanced binary loss.

    Binary labels follow the segmentation convention: class 1 = no_change
    (negative), class 2 = change (positive); class 0 / invalid points are
    ignored. The AUROC/PRAUC score is the softmax probability of the change class.
    """

    def __init__(self, metric: str = "auroc") -> None:
        """Initialize accumulators for the requested balanced metric.

        Args:
            metric: which metric to compute, "accuracy", "auroc", or "prauc".
        """
        super().__init__()
        if metric not in ("accuracy", "auroc", "prauc"):
            raise ValueError(
                f"metric must be 'accuracy', 'auroc', or 'prauc', got {metric!r}"
            )
        self.metric_name = metric
        if metric == "accuracy":
            self.add_state(
                "weighted_correct",
                default=torch.tensor(0.0, dtype=torch.float64),
                dist_reduce_fx="sum",
            )
            self.add_state(
                "weighted_total",
                default=torch.tensor(0.0, dtype=torch.float64),
                dist_reduce_fx="sum",
            )
        else:
            self.add_state("scores", default=[], dist_reduce_fx="cat")
            self.add_state("bin_labels", default=[], dist_reduce_fx="cat")
            self.add_state("weights", default=[], dist_reduce_fx="cat")

    @override
    def update(self, preds: list[torch.Tensor], targets: list[dict[str, Any]]) -> None:
        for pred, target in zip(preds, targets):
            label = target["classes"].get_hw_tensor().long()  # (H, W)
            valid = target["valid"].get_hw_tensor() > 0  # (H, W)

            neg = valid & (label == 1)
            pos = valid & (label == 2)
            neg_count = neg.sum()
            pos_count = pos.sum()

            weight = torch.zeros_like(label, dtype=torch.float64)
            if neg_count > 0:
                weight[neg] = 1.0 / neg_count.double()
            if pos_count > 0:
                weight[pos] = 1.0 / pos_count.double()

            # Only the two binary classes (1, 2) carry weight; everything else
            # stays at zero so it does not contribute.
            point_mask = neg | pos
            if not point_mask.any():
                continue

            if self.metric_name == "accuracy":
                pred_cls = pred.argmax(dim=0)  # (H, W)
                correct = (pred_cls == label) & point_mask
                self.weighted_correct += (weight * correct).sum().double()
                self.weighted_total += weight.sum().double()
            else:
                # Keep accumulated tensors on the metric's device so that DDP
                # all_gather works (NCCL cannot gather CPU tensors); move to CPU
                # only at compute() time for sklearn.
                change_prob = pred[2]  # (H, W) softmax prob of change class
                self.scores.append(change_prob[point_mask].detach())
                self.bin_labels.append(pos[point_mask].detach().long())
                self.weights.append(weight[point_mask].detach())

    @override
    def compute(self) -> torch.Tensor:
        if self.metric_name == "accuracy":
            if self.weighted_total > 0:
                return (self.weighted_correct / self.weighted_total).float()
            return torch.tensor(0.0)

        # After DDP sync the "cat" list states become a single tensor, so use
        # dim_zero_cat to handle both the list (pre-sync) and tensor cases.
        has_scores = (
            len(self.scores) > 0
            if isinstance(self.scores, list)
            else self.scores.numel() > 0
        )
        if not has_scores:
            return torch.tensor(float("nan"))

        scores = dim_zero_cat(self.scores).cpu().numpy()
        labels = dim_zero_cat(self.bin_labels).cpu().numpy()
        weights = dim_zero_cat(self.weights).cpu().numpy()
        # roc_auc_score/average_precision_score require both classes to be present.
        if labels.min() == labels.max():
            return torch.tensor(float("nan"))
        if self.metric_name == "prauc":
            return torch.tensor(
                float(average_precision_score(labels, scores, sample_weight=weights))
            )
        return torch.tensor(float(roc_auc_score(labels, scores, sample_weight=weights)))


class TimestepToleranceAccuracy(Metric):
    """Accuracy of a per-pixel timestep-index prediction within a tolerance.

    For use in ``SegmentationTask.other_metrics`` on the ``ts_start`` / ``ts_end``
    tasks, whose classes are the input timestep indices. A prediction is correct
    when the absolute difference between the argmax timestep and the target
    timestep is at most ``tolerance``. Only valid (change) pixels count.
    """

    def __init__(self, tolerance: int = 0) -> None:
        """Initialize counters.

        Args:
            tolerance: max absolute timestep-index difference counted as correct.
        """
        super().__init__()
        self.tolerance = tolerance
        self.add_state(
            "correct", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum"
        )
        self.add_state(
            "total", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum"
        )

    @override
    def update(self, preds: list[torch.Tensor], targets: list[dict[str, Any]]) -> None:
        for pred, target in zip(preds, targets):
            pred_idx = pred.argmax(dim=0)  # (H, W)
            target_idx = target["classes"].get_hw_tensor().to(pred_idx.device).long()
            valid = target["valid"].get_hw_tensor().to(pred_idx.device) > 0
            within = (pred_idx - target_idx).abs() <= self.tolerance
            self.correct += (within & valid).sum()
            self.total += valid.sum()

    @override
    def compute(self) -> torch.Tensor:
        if self.total == 0:
            return torch.tensor(0.0)
        return self.correct.float() / self.total.float()


class NegativeWindowMaxScore(Metric):
    """Mean over negative-only samples of the max change probability anywhere.

    For each sample whose labeled pixels contain no change point, this records
    the maximum predicted change probability over ALL pixels of the crop
    (labeled or not). Per-labeled-pixel metrics like the balanced AUROC cannot
    see hallucinations on the unlabeled 99.99% of each window; this metric is a
    direct proxy for the in-the-wild false-positive density. Lower is better.
    """

    def __init__(self) -> None:
        """Initialize accumulators."""
        super().__init__()
        self.add_state(
            "total",
            default=torch.tensor(0.0, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "count",
            default=torch.tensor(0, dtype=torch.long),
            dist_reduce_fx="sum",
        )

    @override
    def update(self, preds: list[torch.Tensor], targets: list[dict[str, Any]]) -> None:
        for pred, target in zip(preds, targets):
            label = target["classes"].get_hw_tensor().long()
            valid = target["valid"].get_hw_tensor() > 0
            has_pos = bool((valid & (label == 2)).any())
            has_neg = bool((valid & (label == 1)).any())
            if has_pos or not has_neg:
                continue
            self.total += pred[2].max().double()
            self.count += 1

    @override
    def compute(self) -> torch.Tensor:
        if self.count == 0:
            return torch.tensor(float("nan"))
        return (self.total / self.count).float()


# ---------------------------------------------------------------------------
# Task
# ---------------------------------------------------------------------------


class LCCMultiTask(MultiTask):
    """MultiTask that injects per-window LCC annotations.

    Annotations are loaded from a sidecar JSON written by the prepare script,
    keyed by "{group}/{name}". The injected metadata is consumed by
    ``transforms.StackSampler`` to pick the frequent option and mask ``dst``.

    The ``ts_start`` / ``ts_end`` tasks (with ``TimestepToleranceAccuracy`` in
    ``other_metrics``) can be configured in two ways:

    - As ``SegmentationTask`` over the input timesteps (``ChangeModel``, in
      ``config_bp_abs_bpcat_1pass.yaml``), with StackSampler computing the
      timestep-index targets from the window's sidecar dates. Their
      ``input_mapping`` entries only need a placeholder label since StackSampler
      overwrites the targets.
    - As rslearn's ``PerPixelTimestepTask`` (``config_rslearn_bpcat_notemporal.yaml``),
      reading the per-point dates from the ``label_ts_start`` / ``label_ts_end``
      layers, with StackSampler's ``emit_timestep_targets`` disabled.
      ``PerPixelTimestepHead`` maps the dates to timestep indices of the sampled
      stack.

    ``process_output`` only supports ``ChangeModel`` outputs. With
    ``PerPixelTimestepHead`` the per-task outputs are dicts, so the rslearn-native
    model predicts with ``config_rslearn_bpcat_notemporal_predict.yaml``, which uses
    a plain ``MultiTask``.
    """

    def __init__(
        self,
        tasks: dict[str, Task],
        input_mapping: dict[str, dict[str, str]],
        annotations_path: str,
        score_calibration: dict[str, Any] | None = None,
    ):
        """Create a new LCCMultiTask.

        Args:
            tasks: map from task name to task object (binary, src, dst,
                pre_change, post_change, ts_start, ts_end).
            input_mapping: per-task raw-input remapping.
            annotations_path: path to lcc_annotations.json sidecar.
            score_calibration: calibration of the score bands and per-category
                score bands, in the dict form of calibration.ScoreCalibration; None
                stores the raw probabilities.
        """
        super().__init__(tasks=tasks, input_mapping=input_mapping)
        self.annotations_path = annotations_path
        self.score_calibration = (
            ScoreCalibration.from_dict(score_calibration)
            if score_calibration is not None
            else None
        )
        self._annotations: dict[str, dict[str, Any]] | None = None

    def _load_annotations(self) -> dict[str, dict[str, Any]]:
        if self._annotations is None:
            with UPath(self.annotations_path).open() as f:
                self._annotations = json.load(f)
        return self._annotations

    def process_inputs(
        self,
        raw_inputs: dict[str, RasterImage | list[Feature]],
        metadata: SampleMetadata,
        load_targets: bool = True,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Process inputs and inject annotation metadata.

        When load_targets=False (predict mode), the annotation injection does not
        happen since the StackSampler transform is not used during prediction.
        """
        input_dict, target_dict = super().process_inputs(
            raw_inputs, metadata=metadata, load_targets=load_targets
        )
        if load_targets:
            ann = self._load_annotations().get(
                f"{metadata.window_group}/{metadata.window_name}"
            )
            if ann is None:
                raise KeyError(
                    f"No annotation found for {metadata.window_group}/"
                    f"{metadata.window_name} in {self.annotations_path}"
                )
            input_dict[ANNOTATION_KEY] = {
                "pre_change": parse_date(ann["pre_change"]),
                "post_change": parse_date(ann["post_change"]),
            }
        return input_dict, target_dict

    def process_output(
        self, raw_output: Any, metadata: SampleMetadata
    ) -> npt.NDArray[np.uint16]:
        """Stack per-task outputs into an 86-band uint16 CHW array.

        The two timestamp bands hold the predicted pre-change and post-change
        dates as integer days since 1970-01-01, derived from the per-pixel
        argmax of the start/end distributions over the input timesteps (mapped to
        real dates via ``raw_output["timestep_days"]``). Probability and score
        bands are stored as 0..255 within the uint16 raster. The score bands are
        computed from the float softmax before quantization (see calibration.py).

        Band layout (see ``output_bands.OUTPUT_BANDS``):
        0..2   = binary (softmax probs)
        3..13  = src (softmax probs)
        14..24 = dst (softmax probs)
        25     = ts_pre_days (days since 1970-01-01)
        26     = ts_post_days (days since 1970-01-01)
        27..35 = pre_change (softmax probs)
        36..56 = post_change (softmax probs)
        57..59 = binary_change / pre_change / post_change scores
        60..66 = per-category pre_change scores (without nodata and none)
        67..85 = per-category post_change scores (without nodata and none)
        """
        parts: list[npt.NDArray[np.uint16]] = []
        for task_name in ("binary", "src", "dst"):
            probs = raw_output[task_name].float()
            parts.append(quantize(probs).cpu().numpy().astype(np.uint16))

        day_bands = start_end_day_bands(
            raw_output[TS_START_KEY],
            raw_output[TS_END_KEY],
            raw_output["timestep_days"],
        )
        parts.append(day_bands.cpu().numpy().astype(np.uint16))

        for task_name in ("pre_change", "post_change"):
            probs = raw_output[task_name].float()
            parts.append(quantize(probs).cpu().numpy().astype(np.uint16))

        scores = score_bands(
            raw_output["binary"].float(),
            raw_output["pre_change"].float(),
            raw_output["post_change"].float(),
            self.score_calibration,
        )
        parts.append(quantize(scores).cpu().numpy().astype(np.uint16))

        class_scores = class_score_bands(
            raw_output["pre_change"].float(),
            raw_output["post_change"].float(),
            self.score_calibration,
        )
        parts.append(quantize(class_scores).cpu().numpy().astype(np.uint16))

        output = np.concatenate(parts, axis=0)
        if output.shape[0] != len(OUTPUT_BANDS):
            raise ValueError(
                f"expected {len(OUTPUT_BANDS)} output bands but got {output.shape[0]}"
            )
        return output
