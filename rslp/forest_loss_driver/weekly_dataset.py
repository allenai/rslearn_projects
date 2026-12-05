"""Create the weekly (change alert style) forest loss driver dataset.

The model inputs 4 infrequent Sentinel-2 mosaics (60 days each) followed by 8 weekly
mosaics, with the forest loss event 1 to 8 weeks before the end of the time series. This
uses the change alert components in rslearn (rslearn.change_alerts): the dataset has a
"frequent" layer with weekly mosaics covering the window time range, and an
"infrequent" layer with the 60-day mosaics before the window start.

The windows are derived from an existing forest loss driver dataset (e.g.
20261120_hierarchy), keeping the window location, label and split:

- Train windows span from 7 weeks before to 8 weeks after the event, and
  ChangeTimeSeriesSampler picks 8 consecutive weeks at a random position during
  training, so the event can be anywhere from the first to the last week.
- Val windows are prediction windows covering the 8 weeks before a time that is
  post_weeks weeks after the event (one window per post_weeks in VAL_POST_WEEKS, named
  {name}_w{post_weeks}), so we can evaluate the model with 1 to 8 weekly images after
  the event.
"""

import argparse
import json
import multiprocessing
from datetime import datetime, timedelta
from typing import Any

import tqdm
from rslearn.change_alerts.layers import ChangeAlertTiming, make_layer_configs
from rslearn.dataset import Dataset, Window
from rslearn.utils.mp import star_imap_unordered
from upath import UPath

LABEL_LAYER = "label"
# The Sentinel-2 layer in the source dataset whose data source we reuse.
SOURCE_S2_LAYER = "pre_sentinel2"

TIMING = ChangeAlertTiming(
    frequent_period=timedelta(days=7),
    num_frequent=8,
    detection_range=timedelta(days=56),
)
INFREQUENT_PERIOD = timedelta(days=60)
NUM_INFREQUENT = 4
VAL_POST_WEEKS = [1, 2, 4, 8]


def make_config(src_config: dict[str, Any]) -> dict[str, Any]:
    """Make the dataset config from the source dataset config.

    Args:
        src_config: the source dataset config.json.

    Returns:
        the new dataset config, with the frequent and infrequent Sentinel-2 layers and
            the label and output layers from the source config.
    """
    s2_layer = src_config["layers"][SOURCE_S2_LAYER]
    data_source = dict(s2_layer["data_source"])
    # make_layer_configs sets the space mode, period and number of matches.
    data_source.pop("query_config", None)
    layers = make_layer_configs(
        TIMING,
        data_source,
        s2_layer["band_sets"],
        infrequent_period=INFREQUENT_PERIOD,
        infrequent_duration=INFREQUENT_PERIOD * NUM_INFREQUENT,
    )
    layers[LABEL_LAYER] = src_config["layers"][LABEL_LAYER]
    layers["output"] = src_config["layers"]["output"]
    return {"layers": layers}


def get_window_specs(
    src_window: Window,
) -> list[tuple[str, tuple[datetime, datetime], dict[str, Any]]]:
    """Get the (name, time range, options) of the windows for a source window."""
    event_time = datetime.fromisoformat(src_window.options["event_time"])
    if src_window.options["split"] != "val":
        return [
            (
                src_window.name,
                TIMING.train_time_range(event_time),
                dict(src_window.options),
            )
        ]
    specs = []
    for post_weeks in VAL_POST_WEEKS:
        options = dict(src_window.options)
        options["post_weeks"] = str(post_weeks)
        options["source_window"] = src_window.name
        end_time = event_time + post_weeks * TIMING.frequent_period
        specs.append(
            (
                f"{src_window.name}_w{post_weeks}",
                TIMING.predict_time_range(end_time),
                options,
            )
        )
    return specs


def create_windows_for(src_window: Window, dst_dataset: Dataset) -> int:
    """Create the windows for one source window, copying its label.

    Returns:
        the number of windows created (existing windows are skipped).
    """
    src_label_dir = src_window.get_layer_dir(LABEL_LAYER)
    num_created = 0
    for name, time_range, options in get_window_specs(src_window):
        window = Window(
            storage=dst_dataset.storage,
            group=src_window.group,
            name=name,
            projection=src_window.projection,
            bounds=src_window.bounds,
            time_range=time_range,
            options=options,
            data_factory=dst_dataset.window_data_storage_factory,
        )
        if window.is_layer_completed(LABEL_LAYER):
            continue
        window.save()
        dst_label_dir = window.get_layer_dir(LABEL_LAYER)
        dst_label_dir.mkdir(parents=True, exist_ok=True)
        for fname in src_label_dir.iterdir():
            if fname.name == "completed":
                continue
            (dst_label_dir / fname.name).write_bytes(fname.read_bytes())
        window.mark_layer_completed(LABEL_LAYER)
        num_created += 1
    return num_created


def create_dataset(src_path: UPath, dst_path: UPath, workers: int) -> None:
    """Create the weekly dataset from the source dataset.

    Args:
        src_path: the source dataset path.
        dst_path: the new dataset path.
        workers: number of worker processes.
    """
    with (src_path / "config.json").open() as f:
        src_config = json.load(f)
    dst_path.mkdir(parents=True, exist_ok=True)
    with (dst_path / "config.json").open("w") as f:
        json.dump(make_config(src_config), f, indent=2)

    src_dataset = Dataset(src_path)
    dst_dataset = Dataset(dst_path)
    src_windows = [
        window
        for window in src_dataset.load_windows(workers=workers, show_progress=True)
        if window.is_layer_completed(LABEL_LAYER)
    ]
    print(f"creating windows for {len(src_windows)} source windows")
    jobs = [
        {"src_window": window, "dst_dataset": dst_dataset} for window in src_windows
    ]
    p = multiprocessing.Pool(workers)
    num_created = 0
    outputs = star_imap_unordered(p, create_windows_for, jobs)
    for count in tqdm.tqdm(outputs, total=len(jobs)):
        num_created += count
    p.close()
    print(f"created {num_created} windows")


if __name__ == "__main__":
    multiprocessing.set_start_method("forkserver")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--src_path", required=True, help="source dataset path")
    parser.add_argument("--dst_path", required=True, help="new dataset path")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    create_dataset(UPath(args.src_path), UPath(args.dst_path), args.workers)
