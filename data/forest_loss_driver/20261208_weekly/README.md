Weekly (change alert style) forest loss driver model. Given a forest loss event and a
prediction time R after it, the model classifies the driver of the loss from Sentinel-2
L2A time series: 8 weekly mosaics before R, plus 4 60-day mosaics further back as the
history. It predicts the leaves of the label hierarchy in
`rslp/forest_loss_driver/hierarchy.py` with `HierarchicalClassificationHead` on top of
OlmoEarth-v1.2-Base, and the training time series are built the same way as the
OlmoEarth Run inference config.

## Inference timing

The OlmoEarth Run config inputs, for a prediction time R:

- the weekly mosaics of the latest 8 non-empty weeks among the 12 weeks before R (the 8
  weeks before R, falling back to up to 4 earlier weeks when weeks have no images);
- the 60-day mosaics of the latest 4 non-empty periods among the 8 periods ending 84 days
  before R (offset_days 84).

So the 60-day images always end before every weekly image, even when the weekly images
fall back to earlier weeks.

## Labels

The dataset is created directly from the Studio projects listed in `PROJECTS` in
`rslp/forest_loss_driver/create_dataset.py`. Each annotation's label is mapped to the
set of hierarchy leaves it allows:

- Annotations with any of the level1-level3 fields of the new hierarchy set use the
  levels: Forest Loss Driver Validation 2026-09 and Monocrop Validation 2026-10 (labeled
  with the hierarchy), and the annotations of the older projects relabeled in Forest
  Loss Relabel 2026-12 (synced back to the level fields of those projects on
  2026-12-08).
- Other annotations use the project's flat label field (e.g. `tag_name`, `validate`, or
  `monoculture_tag`) through a per-project mapping to the leaves.
- Rejected annotations are skipped, and in projects still being annotated only reviewed
  tasks are used.

There are 6,782 events (6,080 train, 702 val). Splits are assigned per event and are
the same as in earlier versions of the dataset for the events they share.

## Dataset

Layers (`config.json`, all Sentinel-2 L2A from OlmoEarth Datasets):

- `frequent`: weekly mosaics covering the window.
- `pre_frequent`: weekly mosaics of the 4 weeks before the window.
- `infrequent`: the latest 4 non-empty 60-day mosaics among the 8 periods ending 4 weeks
  before the window start.
- `label`: the event polygon with the allowed leaves (`leaf_labels`), the raw label,
  the legacy flat category, and the level fields.

Windows:

- Train events: one window from 7 weeks before to 8 weeks after the event.
  `ForestLossTimeSeriesSampler` (`rslp/forest_loss_driver/sampler.py`) with
  `select: random` picks a prediction time R in it, keeps up to 8 weekly images after
  R - 84 days, and uses the 60-day images plus weekly images before R - 84 days (as
  virtual 60-day images) as the history.
- Val events: prediction windows covering the 8 weeks before R = event + 1, 2, 4, or 8
  weeks (option `post_weeks`, named `{task}_w{post_weeks}`), 2,808 windows in all. With
  `select: latest`, the pre_frequent weeks are the fallback weeks and the infrequent
  layer ends at R - 84 days, exactly as at inference time.

```
python -m rslp.forest_loss_driver.create_dataset \
    --ds-path /weka/dfive-default/rslearn-eai/datasets/forest_loss_driver/dataset_v1/20261208_weekly
rslearn dataset prepare --root [DS_PATH] --workers 64
rslearn dataset materialize --root [DS_PATH] --workers 64 --no-use-initial-job
```

## Training

`config.yaml`: OlmoEarth-v1.2-Base encoder with layer-decay AdamW, attention pooling, and
the hierarchical classification head, trained for 100 epochs; the best checkpoint is
selected by `val_set_accuracy` (the top predicted leaf is one of the allowed leaves).

```
python -m rslp.main common beaker_train \
    --config_path data/forest_loss_driver/20261208_weekly/config.yaml \
    --image_name [IMAGE] --cluster+=ai2/jupiter --cluster+=ai2/ceres --gpus 1
```

## Results

2026-12-08 run (best checkpoint at epoch 5; validation loss rises after the first few
epochs while set accuracy plateaus). Accuracy on the val windows by `post_weeks` (702
events each):

| post_weeks | set | leaf | level1 | level2 | legacy |
|---|---|---|---|---|---|
| 1 | 0.620 | 0.572 | 0.861 | 0.739 | 0.811 |
| 2 | 0.610 | 0.560 | 0.854 | 0.729 | 0.809 |
| 4 | 0.598 | 0.547 | 0.851 | 0.728 | 0.806 |
| 8 | 0.610 | 0.556 | 0.855 | 0.742 | 0.816 |

Compared with the previous weekly model (trained on the labels before the relabeling and
without the Monocrop Validation 2026-10 events) on the same windows, set accuracy is
+0.043, +0.027, +0.000, and +0.027 at post_weeks 1, 2, 4, and 8. The gain comes from
the relabeled and the Monocrop Validation 2026-10 events; on events whose labels did not
change, the two models are about the same.
