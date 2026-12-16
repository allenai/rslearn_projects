# Forest loss driver: hierarchy-label training subsets (2026-12-16)

Two variants of the `20261209_weekly` model, trained on the same dataset and train/val
split but on a subset of the train events, to test whether the legacy labels that only
give a set of possible categories (e.g. old "Burned_areas_Fire" = burned_area or
natural_other) hurt the specific categories.

The subsets are selected with window options added to each window's metadata.json:

- `label_source`: `hierarchy` if the label has level1/2/3 from Studio, else `legacy`.
- `label_single`: `single` if `leaf_labels` has exactly one leaf, else `multi`.
- `subset_hier_airstrip`: `in` if hierarchy-labeled, or a legacy single-leaf airstrip
  label (the hierarchy projects have very few airstrips), else `out`.

The values avoid `yes`/`no`, which the config parser turns into booleans that never
match a window option.

Configs (identical to `20261209_weekly/config.yaml` except for the tags and names):

- `config_hier_airstrip.yaml`: train on `subset_hier_airstrip: in` (1,392 events).
- `config_single_leaf.yaml`: train on `label_single: single` (3,985 events).

Both validate (and select the checkpoint) on the 308 hierarchy-labeled val events
(`label_source: hierarchy`, 1,232 windows). `predict_config` keeps all 2,808 val windows
so the models can be compared with `20261209_weekly` on all val as well.
