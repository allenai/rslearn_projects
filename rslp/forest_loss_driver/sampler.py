"""Build the forest loss driver time series the same way as at inference time.

At inference time (the OlmoEarth Run config in olmoearth_projects), the model inputs,
for a prediction time R:

- the weekly mosaics of the latest 8 non-empty weeks among the 12 weeks before R (the
  8 weeks before R, falling back to up to 4 earlier weeks when weeks have no images);
- the 60-day mosaics of the latest 4 non-empty periods among the 8 periods that end 12
  weeks before R (R - 84 days).

So the 60-day history always ends at R - 84 days, strictly before every weekly image,
even when the weekly images fall back to earlier weeks.

The dataset (see rslp.forest_loss_driver.create_dataset) has a `frequent` layer with
the weekly mosaics of the window, a `pre_frequent` layer with the weekly mosaics of the
4 weeks before the window, and an `infrequent` layer with the 60-day mosaics ending 4
weeks before the window start. A prediction window covers the 8 weeks before R, so its
pre_frequent weeks are the fallback weeks and its infrequent layer ends at R - 84 days:
with select="latest", this sampler keeps the latest 8 weekly images and the latest 4
60-day images, exactly as at inference time.

A train window covers more weeks than the model inputs (7 weeks before to 8 weeks
after the event). With select="random", the sampler simulates a prediction time R
within it:

1. Pick the last weekly image e at random, so that at least num_frequent images of
   the frequent layer end at e (8 consecutive weeks ending 1 to 8 weeks after the
   event when no weeks are missing).
2. Pick R between that image and the next weekly image (at most max_gap after it),
   since R is somewhere after the latest image used at inference time.
3. Keep the latest num_frequent weekly images up to e that are after R - history_offset.
4. Use as history the 60-day images (they end before every weekly image) plus weekly
   images before R - history_offset as virtual 60-day images, so that the history
   ends at R - history_offset as at inference time. The span from the first weekly
   image to R - history_offset is divided into virtual periods of infrequent_period
   (rounded up or down at random); each is represented by a random weekly image in it,
   like a mosaic whose timestamp is one scene in its period. If rounding down gives no
   periods, the span is merged into the last 60-day period, which is then represented
   by a random weekly image in the span with probability span / (span +
   infrequent_period). Keep the latest num_infrequent history images.
"""

import math
import random
from datetime import datetime, timedelta
from typing import Any, Literal

import torch
from rslearn.train.model_context import RasterImage
from rslearn.train.transforms.transform import Transform

# The probability of rounding the number of virtual infrequent periods up rather than
# down.
ROUND_UP_PROBABILITY = 0.5

# An image in the time series: (raster, timestep index, start time).
Image = tuple[RasterImage, int, datetime]


def _images(raster: RasterImage | None, key: str) -> list[Image]:
    """List the timesteps of a raster input (none if the input is missing)."""
    if raster is None:
        return []
    if raster.timestamps is None:
        raise ValueError(f"input {key} has no timestamps")
    return [(raster, idx, ts[0]) for idx, ts in enumerate(raster.timestamps)]


class ForestLossTimeSeriesSampler(Transform):
    """Build the 60-day history and weekly time series as at inference time.

    See the module docstring.
    """

    def __init__(
        self,
        frequent_key: str = "frequent",
        pre_frequent_key: str | None = "pre_frequent",
        infrequent_key: str = "infrequent",
        num_frequent: int = 8,
        num_infrequent: int = 4,
        output_key: str = "image",
        select: Literal["random", "latest"] = "random",
        history_offset: timedelta = timedelta(days=84),
        infrequent_period: timedelta = timedelta(days=60),
        max_gap: timedelta = timedelta(days=35),
        last_period: timedelta = timedelta(days=7),
    ) -> None:
        """Create a new ForestLossTimeSeriesSampler.

        Args:
            frequent_key: the input key of the weekly images of the window.
            pre_frequent_key: the input key of the weekly images before the window (the
                input may be missing in a sample, e.g. if those weeks have no images).
            infrequent_key: the input key of the 60-day images.
            num_frequent: the number of weekly images to use.
            num_infrequent: the number of 60-day images to use.
            output_key: the input key to write the time series to.
            select: "random" to simulate a prediction time within a train window, or
                "latest" for prediction windows.
            history_offset: how long before R the history ends.
            infrequent_period: the period of the 60-day images.
            max_gap: with select="random", the latest R after the last picked image
                when there is no later weekly image within it.
            last_period: with select="random", the latest R after the last picked
                image when it is the last image of the window.
        """
        super().__init__()
        if select not in ("random", "latest"):
            raise ValueError(f"select must be random or latest, got {select}")
        if num_frequent < 1:
            raise ValueError(f"num_frequent must be positive, got {num_frequent}")
        self.frequent_key = frequent_key
        self.pre_frequent_key = pre_frequent_key
        self.infrequent_key = infrequent_key
        self.num_frequent = num_frequent
        self.num_infrequent = num_infrequent
        self.output_key = output_key
        self.select = select
        self.history_offset = history_offset
        self.infrequent_period = infrequent_period
        self.max_gap = max_gap
        self.last_period = last_period

    def _virtual_history(
        self, candidates: list[Image], span_start: datetime, history_end: datetime
    ) -> tuple[list[Image], bool]:
        """Pick weekly images before history_end as virtual 60-day images.

        Args:
            candidates: the weekly images before history_end.
            span_start: the start of the span (the first weekly image).
            history_end: the end of the history.

        Returns:
            a tuple (virtual images, replace_last) where replace_last means that the
                single virtual image replaces the last real 60-day image.
        """
        span = history_end - span_start
        if not candidates or span <= timedelta(0):
            return [], False
        ratio = span / self.infrequent_period
        if random.random() < ROUND_UP_PROBABILITY:
            num_periods = math.ceil(ratio)
        else:
            num_periods = math.floor(ratio)
        if num_periods == 0:
            if random.random() < span / (span + self.infrequent_period):
                return [random.choice(candidates)], True
            return [], False
        duration = span / num_periods
        virtual = []
        for period in range(num_periods):
            start = span_start + period * duration
            end = start + duration
            in_period = [image for image in candidates if start <= image[2] < end]
            if in_period:
                virtual.append(random.choice(in_period))
        return virtual, False

    def _select(
        self,
        weekly: list[Image],
        num_pre: int,
        infrequent: list[Image],
    ) -> tuple[list[Image], list[Image]]:
        """Select the history and weekly images.

        Args:
            weekly: the chronological weekly images (pre_frequent then frequent).
            num_pre: the number of pre_frequent images at the start of weekly.
            infrequent: the chronological 60-day images.

        Returns:
            a tuple (history, weekly images to use).
        """
        if self.select == "latest":
            return (
                infrequent[-self.num_infrequent :] if self.num_infrequent else [],
                weekly[-self.num_frequent :],
            )

        num_window = len(weekly) - num_pre
        last_idx = num_pre + random.randint(
            min(self.num_frequent, num_window) - 1, num_window - 1
        )
        last_time = weekly[last_idx][2]
        if last_idx + 1 < len(weekly):
            max_offset = min(weekly[last_idx + 1][2] - last_time, self.max_gap)
        else:
            max_offset = self.last_period
        prediction_time = last_time + random.random() * max_offset
        history_end = prediction_time - self.history_offset

        kept = [image for image in weekly[: last_idx + 1] if image[2] > history_end]
        kept = kept[-self.num_frequent :]
        if self.num_infrequent == 0:
            return [], kept

        candidates = [image for image in weekly if image[2] <= history_end]
        virtual, replace_last = self._virtual_history(
            candidates, weekly[0][2], history_end
        )
        history = list(infrequent)
        if replace_last and history:
            history = history[:-1]
        history = sorted(history + virtual, key=lambda image: image[2])
        return history[-self.num_infrequent :], kept

    def forward(
        self, input_dict: dict[str, Any], target_dict: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Build the time series.

        Args:
            input_dict: the input dict, containing the weekly and 60-day inputs.
            target_dict: the target dict (unchanged).

        Returns:
            the updated (input_dict, target_dict).
        """
        frequent = _images(input_dict.get(self.frequent_key), self.frequent_key)
        if not frequent:
            raise ValueError(f"no images available for input {self.frequent_key}")
        pre: list[Image] = []
        if self.pre_frequent_key is not None:
            pre = _images(input_dict.get(self.pre_frequent_key), self.pre_frequent_key)
        infrequent = _images(input_dict.get(self.infrequent_key), self.infrequent_key)

        history, kept = self._select(pre + frequent, len(pre), infrequent)
        selected = history + kept
        image = torch.cat(
            [raster.image[:, idx : idx + 1] for raster, idx, _ in selected], dim=1
        )
        timestamps = [raster.timestamps[idx] for raster, idx, _ in selected]  # type: ignore[index]

        for key in (self.frequent_key, self.pre_frequent_key, self.infrequent_key):
            if key is not None:
                input_dict.pop(key, None)
        input_dict[self.output_key] = RasterImage(image, timestamps=timestamps)
        return input_dict, target_dict
