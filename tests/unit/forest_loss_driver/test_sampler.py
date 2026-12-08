import random
from datetime import UTC, datetime, timedelta

import pytest
import torch
from rslearn.train.model_context import RasterImage

from rslp.forest_loss_driver.sampler import ForestLossTimeSeriesSampler

DAY = timedelta(days=1)
WEEK = timedelta(days=7)
# The start of a train window (7 weeks before the event).
WINDOW_START = datetime(2024, 1, 1, tzinfo=UTC)


def _raster(times: list[datetime], value: float) -> RasterImage:
    """A 1-band 1x1 raster with one timestep per time, filled with value + index."""
    image = torch.tensor([value + idx for idx in range(len(times))]).reshape(
        1, len(times), 1, 1
    )
    return RasterImage(image, timestamps=[(t, t) for t in times])


def _weekly_times(
    start: datetime, num_weeks: int, skip: frozenset[int] = frozenset()
) -> list[datetime]:
    """One scene time (day 3 of the week) per week, except the skipped weeks."""
    return [start + k * WEEK + 3 * DAY for k in range(num_weeks) if k not in skip]


def _inputs(
    frequent_skip: frozenset[int] = frozenset(),
    num_frequent_weeks: int = 15,
    with_pre: bool = True,
) -> dict:
    """Inputs of a window starting at WINDOW_START (100s/200s/300s identify layers)."""
    infrequent_end = WINDOW_START - 4 * WEEK
    inputs = {
        "frequent": _raster(
            _weekly_times(WINDOW_START, num_frequent_weeks, frequent_skip), 100
        ),
        "infrequent": _raster(
            [infrequent_end - (60 * k + 30) * DAY for k in reversed(range(4))], 300
        ),
    }
    if with_pre:
        inputs["pre_frequent"] = _raster(_weekly_times(WINDOW_START - 4 * WEEK, 4), 200)
    return inputs


def _run(sampler: ForestLossTimeSeriesSampler, inputs: dict) -> RasterImage:
    output, _ = sampler(inputs, {})
    assert set(output) == {"image"}
    return output["image"]


def test_latest_matches_inference() -> None:
    sampler = ForestLossTimeSeriesSampler(select="latest")
    # A prediction window (8 weeks) with weeks 2 and 5 empty: the two latest
    # pre_frequent (fallback) weeks are used.
    image = _run(
        sampler, _inputs(frequent_skip=frozenset({2, 5}), num_frequent_weeks=8)
    )
    values = image.image.flatten().tolist()
    assert values == [300, 301, 302, 303, 202, 203, 100, 101, 102, 103, 104, 105]
    times = [ts[0] for ts in image.timestamps]
    assert times == sorted(times)


def test_latest_without_pre_frequent() -> None:
    sampler = ForestLossTimeSeriesSampler(select="latest")
    image = _run(
        sampler,
        _inputs(frequent_skip=frozenset({2}), num_frequent_weeks=8, with_pre=False),
    )
    assert image.image.shape[1] == 4 + 7


@pytest.mark.parametrize(
    "skip", [frozenset(), frozenset({3, 9}), frozenset({0, 1, 2, 12, 13, 14})]
)
def test_random_history_ends_before_weekly_images(skip: frozenset[int]) -> None:
    sampler = ForestLossTimeSeriesSampler(select="random")
    random.seed(0)
    for _ in range(300):
        image = _run(sampler, _inputs(frequent_skip=skip))
        values = image.image.flatten().tolist()
        times = [ts[0] for ts in image.timestamps]
        assert times == sorted(times)
        assert len(values) == 12
        history, weekly = values[:4], values[4:]
        # Each weekly image is after every history image (the history may contain
        # weekly images as virtual 60-day images).
        assert len(set(values)) == len(values)
        assert max(image.timestamps[:4])[0] < min(image.timestamps[4:])[0]
        # The history ends at least 12 weeks before the last weekly image's week
        # ends, minus the random offset of R (at most a week here, since there are
        # weeks without gaps after it or it is the last image).
        last = times[-1]
        assert times[3] <= last + WEEK - 84 * DAY or 300 <= history[-1] < 400
        # At least 8 of the window's weekly images end at the last picked image, so
        # the latest weekly image is at least the 8th of the window.
        frequent_values = [v for v in weekly if 100 <= v < 200]
        assert max(frequent_values) >= 107 - len([k for k in skip if k < 8])


def test_random_history_covers_offset() -> None:
    # With no missing weeks, the weekly images used are within the 12 weeks before R,
    # and weekly images before R - 84 days are only used as history.
    sampler = ForestLossTimeSeriesSampler(select="random")
    random.seed(1)
    seen_virtual = False
    for _ in range(300):
        image = _run(sampler, _inputs())
        values = image.image.flatten().tolist()
        times = [ts[0] for ts in image.timestamps]
        last = times[-1]
        assert all(last - t < 12 * WEEK for t in times[4:])
        if any(v < 300 for v in values[:4]):
            seen_virtual = True
            # Virtual history is at least 11 weeks before the last weekly image.
            virtual_times = [t for t, v in zip(times[:4], values[:4]) if v < 300]
            assert all(last - t > 11 * WEEK for t in virtual_times)
    assert seen_virtual
