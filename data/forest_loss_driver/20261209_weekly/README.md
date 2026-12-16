Weekly (change alert style) forest loss driver model. Given a forest loss event and a
prediction time R after it, the model classifies the driver of the loss from Sentinel-2
L2A time series: the weekly mosaics of the 8 weeks before R, plus 4 60-day mosaics
before them as the history. It predicts the leaves of the label hierarchy in
`rslp/forest_loss_driver/hierarchy.py` with `HierarchicalClassificationHead` on top of
OlmoEarth-v1.2-Base. The time series are built with
`rslearn.change_alerts.sampler.ChangeTimeSeriesSampler`.

## Inference timing

The OlmoEarth Run config inputs, for a prediction time R:

- the weekly mosaics of the 8 weeks before R, skipping weeks without images
  (`min_periods: 1`, no recovery periods), so between 1 and 8 weekly images;
- the 60-day mosaics of the latest 4 non-empty periods among the 8 periods ending 56 days
  before R (offset_days 56), i.e. ending where the weekly weeks start.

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
- `infrequent`: the latest 4 non-empty 60-day mosaics among the 8 periods ending at the
  window start.
- `label`: the event polygon with the allowed leaves (`leaf_labels`), the raw label,
  the legacy flat category, and the level fields.

Windows:

- Train events: one window from 7 weeks before to 8 weeks after the event.
  `ChangeTimeSeriesSampler` with `select: random` picks 8 consecutive weekly images in
  it (ending 1 to 8 weeks after the event), and uses the 60-day images plus the weekly
  images before them (as virtual 60-day images) as the history, so that the history ends
  where the picked weeks start. With probability 0.2 (`full_frequent_probability: 0.8`)
  it keeps only the latest 1 to 7 of the picked images, since at inference time weeks
  without images are skipped.
- Val events: prediction windows covering the 8 weeks before R = event + 1, 2, 4, or 8
  weeks (option `post_weeks`, named `{task}_w{post_weeks}`), 2,808 windows in all. With
  `select: latest`, the sampler uses the window's weekly images and the 60-day history
  ending at the window start, exactly as at inference time.

```
python -m rslp.forest_loss_driver.create_dataset \
    --ds-path /weka/dfive-default/rslearn-eai/datasets/forest_loss_driver/dataset_v1/20261209_weekly
rslearn dataset prepare --root [DS_PATH] --workers 64
rslearn dataset materialize --root [DS_PATH] --workers 64 --no-use-initial-job
```

## Training

`config.yaml`: OlmoEarth-v1.2-Base encoder with layer-decay AdamW, attention pooling, and
the hierarchical classification head, trained for 100 epochs; the best checkpoint is
selected by `val_set_accuracy` (the top predicted leaf is one of the allowed leaves).

```
python -m rslp.main common beaker_train \
    --config_path data/forest_loss_driver/20261209_weekly/config.yaml \
    --image_name [IMAGE] --cluster+=ai2/jupiter --cluster+=ai2/ceres --gpus 1
```

## Results

2026-12-09 run (best checkpoint at epoch 9, pooled `val_set_accuracy` 0.616; validation
loss rises after the first few epochs while set accuracy plateaus). Accuracy on the val
windows by `post_weeks` (702 events each):

| post_weeks | set | leaf | level1 | level2 | legacy |
|---|---|---|---|---|---|
| 1 | 0.618 | 0.570 | 0.840 | 0.729 | 0.814 |
| 2 | 0.614 | 0.563 | 0.840 | 0.726 | 0.816 |
| 4 | 0.618 | 0.567 | 0.849 | 0.726 | 0.820 |
| 8 | 0.613 | 0.565 | 0.852 | 0.737 | 0.816 |

Compared with the previous weekly model, which used up to 4 earlier fallback weeks when
weeks had no images (each model on its own inference-matching windows of the same
events), set accuracy is -0.001, +0.004, +0.020, and +0.003 at post_weeks 1, 2, 4, and 8,
with every 95% CI including 0. On the 105 val windows (about 4%) whose 8 weeks have only 7
images, where the previous model used a fallback week instead, set accuracy is lower by
0.105 (95% CI -0.171 to -0.048, pooled over post_weeks).
