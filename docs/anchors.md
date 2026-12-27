# From a wide observation to relative targets

Use this for **absolute scalar joint positions** in recordings. Keep the original observation and use an extra projected array only as the subtraction base. A velocity, a wrapped angle, an end-effector rotation or a precomputed delta needs its own transformation. A value match alone cannot identify the physical quantity.

## A working CSV example

Run from a checkout with Python 3.10 or newer.

```sh
python -m pip install .
actmatch demo --training --out train-demo
actmatch map train-demo/two-arms.csv --absolute 2,5 --angular --out proposal.json --review review.html
```

Open `review.html`. The slider shows the first 16 rows of episode zero. Select an action in the dropdown or the channel grid. The example uses degrees on the left elbow command, radians on its observed state, and a reversed sign on the right elbow. The two grippers are explicitly absolute.

| Action | Observed state used for subtraction | Conversion |
|---|---|---:|
| 0 · left base | 0 | +1 |
| 1 · left elbow | 2 | +180/π |
| 2 · left gripper | none | leave absolute |
| 3 · right base | 6 | +1 |
| 4 · right elbow | 8 | −1 |
| 5 · right gripper | none | leave absolute |

The general scanner can associate a gripper with an observation even when the target recipe leaves it absolute. In a scan, `null` means unresolved. In the recipe's `axes` list, `null` means the user explicitly chose absolute output. An unresolved relative axis prevents a recipe from being written.

Confirm the proposal against the recorder's joint names, zero positions, signs and units. The CLI cannot perform this independent check for you. Its map is a hypothesis about an observed relationship. The following command applies the reviewed recipe.

```sh
actmatch apply train-demo/two-arms.csv --map proposal.json --horizon 16 --out training.npz
```

Recipes include the input channel names and order, reader settings, signed multipliers and the measurements used to challenge another log. The checksum catches accidental edits. It gives no assurance of authorship. If a proposal is wrong, investigate with `actmatch scan` and fit again after correcting the cause. Both `map` and `apply` require new output paths.

## Python

```python
import numpy as np
from actmatch import AnchorMap, load

recording = load("train-demo/two-arms.csv")
plan = AnchorMap.fit(recording, absolute=[2, 5], angular=True)
print(plan.mapping, plan.multipliers)
plan.write("layout.json")

reviewed = AnchorMap.read("layout.json")
batch = reviewed.apply(recording, horizon=16, stride=1)
assert batch.targets.shape == (2940, 16, 6)
np.testing.assert_allclose(batch.restore()[0], recording.episodes[0].action[:16])
batch.write("batch.npz")
```

Pass a [`Recording`](inputs.md#numpy) for arrays or a path for CSV, Parquet or HDF5. `AnchorMap.fit(path, state_key=["observation.state", "observation.effort"], interleave=True)` uses the same Parquet field options as the CLI. When `apply` reads a path it reuses those options. For array inputs you supply the already assembled columns in the same order.

### Array contract

For chunk start row `s`, time offset `h` and relative action `j`, the arithmetic is

```text
anchor[s,j]     = state[s, selected_column[j]] × multiplier[j]
target[s,h,j]   = action[s+h, j] − anchor[s,j]
```

A positive measured lag may help identify an actuator. Using a future state as the anchor would leak future information into this calculation. ActMatch always uses the current row.

| NPZ field | Meaning |
|---|---|
| `targets` | float64, shape `[chunks, horizon, actions]`. Original values retained for absolute axes |
| `starts` | int64 start row of each chunk in the concatenated input, zero-based |
| `anchors` | float64, shape `[rows, actions]`. Zero for absolute axes. This is the subtraction base only |
| `episode` | String episode label per input row |
| `time` | Original seconds per row, omitted if unavailable |
| `action_names`, `state_names` | Input column order |
| `relative_mask` | Boolean per action. True means subtraction was requested |
| `map_digest` | SHA-256 of the canonical recipe fields, matching `anchors.json` |

The defaults are horizon 1 and stride 1. Stride restarts at row zero in each episode. Incomplete tails are dropped. An episode shorter than the horizon fails the export. The materialized targets have a 512 MiB limit. Increase stride, shorten the horizon or use a smaller recording if necessary. Other arrays and scan buffers use additional memory.

### Using the LeRobot helpers

Supply the projected anchors as the **state argument for relative conversion only**. Keep the original sensory inputs for the policy. Do not subtract twice. The following optional check uses LeRobot 0.7.1.

```python
import torch
from lerobot.processor.relative_action_processor import to_relative_actions, to_absolute_actions

actions = torch.from_numpy(batch.restore())
current = torch.from_numpy(batch.anchors[batch.starts])
mask = batch.relative_mask.tolist()
relative = to_relative_actions(actions, current, mask)
torch.testing.assert_close(relative, torch.from_numpy(batch.targets))
torch.testing.assert_close(to_absolute_actions(relative, current, mask), actions)
```

This round trip verifies arithmetic. Check the chosen columns independently. A wrong base cancels if used on both sides. The [integration experiment](training-evaluation.md) compares to the original, unshuffled position table. Recompute statistics for the new targets using your training split. A model trained on incompatible targets may require retraining.

## When a state matches a rounded command

A recorder may write a delayed command into a feedback field after reducing its precision. Check the source of the field before training if `map` or `apply` prints a `RoundedCommandWarning` like this one.

```text
A0 state[0] matches the command (rounded to 3 decimal places) at lag 5 in all 1095 aligned rows of episode '49'. Check whether the recorder logged commands as feedback.
```

The warning identifies the first matching episode per relative axis. After applying the proposed sign and unit conversion, **every** aligned state must equal the command cast to float32 or rounded with NumPy to the same 1–6 decimal places. The test requires at least 32 aligned rows, 16 distinct projected values and 16 rows changed by rounding. A partial copy, another quantizer or additional conversion noise can escape detection. A simulator can intentionally produce the same values.

The warning leaves the export and exit status unchanged under default warning settings. Exact copies still block export. To stop a Python pipeline on a rounded match, use the same warning filter around `AnchorMap.fit` or `apply`.

```python
import warnings
from actmatch import RoundedCommandWarning

with warnings.catch_warnings():
    warnings.simplefilter("error", RoundedCommandWarning)
    batch = reviewed.apply(recording, horizon=16)
```

## When export stops

1. The complete recording passes through the [normal scan](method.md). Skipped short episodes and time gaps block the entire export.
2. Each relative action needs a resolved value link with no scan flags. The fitted bias must be within 0.2 fitted response standard deviations. Absolute axes bypass per-axis requirements only.
3. The multiplier is +1 or −1. With `--angular` the exact factors ±π/180 and ±180/π are also possible. The fitted response slope times the chosen multiplier must be within 0.15 of +1, both overall and in each episode or single-recording block.
4. At the selected lag and sign each block must score at least 0.75. Its absolute score must beat every competing column or action by at least 0.025. The usual split-level tests also compare competing relations. An aligned copy of a command, even after the signed unit projection, blocks export at relative and absolute tolerances of 1e−12.
5. `apply` independently scans the proposed input again. It checks the full channel-name lists, chosen indices, signed multipliers, clock availability and median period. Changes above 5% in period, one sample in lag, 15% in gain or 0.2 original dispersions in fitted bias require review.

A guard failure raises `actmatch.Refused` or exits 3. Malformed inputs, incompatible file options and write failures exit 2. A successful conversion exits 0. No existing files are replaced.

**Limits.** Similar gains can arise from dynamics or calibration. Small changes within the thresholds, very short faults, consistently incorrect labels, and simultaneous relabeling of unnamed state and action arrays can evade detection. Motion shared across axes can force refusal on a correctly wired log. These are offline checks. They neither verify physical units nor establish a safe control interface.
