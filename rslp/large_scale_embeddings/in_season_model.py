"""OlmoEarth encoder for in-season embeddings computed from a prefix of the mosaics.

An in-season block materializes the longest season once, then runs the model once per
season length with a shorter period grid. The stock OlmoEarthPeriodTimestamps raises
when a modality has more images than periods, so this subclass first drops the images
that fall after the grid ends.
"""

from datetime import datetime

import torch
from rslearn.models.olmoearth_pretrain.model_period_timestamps import (
    OlmoEarthPeriodTimestamps,
)


class InSeasonPeriodTimestamps(OlmoEarthPeriodTimestamps):
    """OlmoEarthPeriodTimestamps that ignores images outside its period grid."""

    def _align_tensor_to_periods(
        self,
        tensor: torch.Tensor,
        actual_timestamps: list[tuple[datetime, datetime]] | None,
        periods: list[tuple[datetime, datetime]],
        max_timesteps: int,
        num_band_sets: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Drop images whose midpoint is outside the periods, then align the rest.

        See OlmoEarthPeriodTimestamps._align_tensor_to_periods for the arguments.
        """
        if actual_timestamps is None:
            raise ValueError(
                "in-season embeddings need image timestamps to drop the images after "
                "the season"
            )
        start, end = periods[0][0], periods[-1][1]
        keep = [
            idx
            for idx, (ts_start, ts_end) in enumerate(actual_timestamps)
            if start <= ts_start + (ts_end - ts_start) / 2 < end
        ]
        return super()._align_tensor_to_periods(
            tensor[:, keep],
            [actual_timestamps[idx] for idx in keep],
            periods,
            max_timesteps,
            num_band_sets,
            device,
        )
