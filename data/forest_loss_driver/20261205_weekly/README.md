This dataset and model configuration switches the forest loss driver model to a change
alert style time series (see `rslearn.change_alerts`): 4 Sentinel-2 mosaics covering 60
days each, followed by 8 weekly mosaics, where the forest loss event is anywhere from 1
to 8 weeks before the end of the time series.

The previous model (`20261120_hierarchy`) inputs 4 images from 120-300 days before the
event and 4 images from 7-187 days after it. Since the post-event images extend up to 6
months after the event, recent events cannot be predicted (and OlmoEarth Studio rejects
prediction requests whose observation window extends into the future). With this model,
an event is predicted with whatever weeks are available after it, up to 8.

The windows, labels, and splits are the same as `20261120_hierarchy`, and the task and
head are the same (22 leaves of the label hierarchy). The dataset is created from the
`20261120_hierarchy` dataset with `rslp/forest_loss_driver/weekly_dataset.py` (removed after
commit 8d3db736; `20261208_weekly` creates the weekly windows directly from Studio):

- `frequent`: weekly mosaics covering the window time range.
- `infrequent`: four 60-day mosaics ending at the window start.
- Train windows span from 7 weeks before to 8 weeks after the event.
  `ChangeTimeSeriesSampler` picks 8 consecutive weeks at a random position, and uses the
  weekly mosaics before them as virtual 60-day history.
- Val windows are prediction windows covering the 8 weeks before a time 1, 2, 4, or 8
  weeks after the event (window option `post_weeks`, named `{name}_w{post_weeks}`).

The model is OlmoEarth v1.2 Base over the whole time series (real timestamps), with
attention pooling over the timesteps followed by the same pooling decoder and
hierarchical head as `20261120_hierarchy`.

```
python -m rslp.forest_loss_driver.weekly_dataset \
    --src_path /weka/dfive-default/rslearn-eai/datasets/forest_loss_driver/dataset_v1/20261120_hierarchy \
    --dst_path /weka/dfive-default/rslearn-eai/datasets/forest_loss_driver/dataset_v1/20261205_weekly
rslearn dataset prepare --root [DST_PATH] --workers 64
rslearn dataset materialize --root [DST_PATH] --workers 64 --no-use-initial-job
```
