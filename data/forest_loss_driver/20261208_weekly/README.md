This is the weekly (change alert style) forest loss driver model of `20261205_weekly`,
with the training time series built the same way as at inference time, and the labels
read from the level1-level4 fields where ACA relabeled the old annotations.

Changes from `20261205_weekly`:

- The dataset is created directly from the Studio labels by
  `rslp/forest_loss_driver/create_dataset.py`, which writes the weekly windows (the
  intermediate `20261120_hierarchy` dataset and `weekly_dataset.py` are no longer used).
  The ACA projects and Monocrop - Bolivia now use the level1-level4 fields when they are
  set (the Forest Loss Relabel 2026-12 project was synced back to them on 2026-12-08),
  and annotations rejected there are skipped.
- Timing matches the OlmoEarth Run config, whose 60-day observation ends 84 days before
  the prediction time R (offset_days 84), with 4 recovery periods for both the weekly
  and the 60-day observations. At inference time the model inputs the latest 8 non-empty
  weeks among the 12 weeks before R, and the latest 4 non-empty 60-day periods among the
  8 periods ending at R - 84 days, so the 60-day images are always before the weekly
  images. The previous model was trained with the 60-day history ending where the weekly
  images start.

Dataset layers (`config.json`):

- `frequent`: weekly mosaics covering the window.
- `pre_frequent`: weekly mosaics of the 4 weeks before the window.
- `infrequent`: the latest 4 non-empty 60-day mosaics among the 8 periods ending 4 weeks
  before the window start.

Windows (6,782 events: the `20261205_weekly` events with the same splits, with 427
relabeled and 8 rejected events, plus 493 events of Monocrop Validation 2026-10):

- Train events: one window from 7 weeks before to 8 weeks after the event.
  `ForestLossTimeSeriesSampler` (`rslp/forest_loss_driver/sampler.py`) with
  `select: random` picks a prediction time R in it, keeps up to 8 weekly images after
  R - 84 days, and uses the 60-day images plus weekly images before R - 84 days (as
  virtual 60-day images) as the history.
- Val events: prediction windows covering the 8 weeks before R = event + 1, 2, 4, or 8
  weeks (option `post_weeks`, named `{task}_w{post_weeks}`). With `select: latest`, the
  pre_frequent weeks are the fallback weeks and the infrequent layer ends at R - 84
  days, as at inference time.

The model and training recipe are the same as `20261205_weekly`.

```
python -m rslp.forest_loss_driver.create_dataset \
    --ds-path /weka/dfive-default/rslearn-eai/datasets/forest_loss_driver/dataset_v1/20261208_weekly
rslearn dataset prepare --root [DS_PATH] --workers 64
rslearn dataset materialize --root [DS_PATH] --workers 64 --no-use-initial-job
```

Results (2026-12-08, 2,808 val windows = 702 events x post_weeks; best.ckpt by
val_set_accuracy, epoch 5; set accuracy vs the `20261205_weekly` best.ckpt on the same
windows and v2 labels, with paired bootstrap 95% CIs):

| post_weeks | 20261205 | v2 | diff (95% CI) |
|---|---|---|---|
| 1 | 0.577 | 0.620 | +0.043 (+0.009, +0.078) |
| 2 | 0.583 | 0.610 | +0.027 (-0.009, +0.063) |
| 4 | 0.598 | 0.598 | +0.000 (-0.036, +0.036) |
| 8 | 0.583 | 0.610 | +0.027 (-0.010, +0.063) |

The gain comes from the 39 relabeled val events (about +0.15 to +0.26) and the 80 new
Monocrop Validation events (about +0.18), which the previous model was not trained on.
On the 583 val events with unchanged labels the two models are about the same (-0.034
to +0.010, all CIs include 0).
