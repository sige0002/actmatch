# Inputs and reports

For reviewed state projections and relative target export, see [the training guide](anchors.md).

## Install

Run the commands in a local checkout. The base install, `python -m pip install .`, includes CSV and NumPy support. Add `python -m pip install '.[parquet,hdf5]'` to read both optional formats. The scanner requires aligned rows. It can estimate a sample offset between streams that already share a row clock.

## LeRobot and Parquet

```sh
actmatch scan path/to/dataset --max-episodes 30 --out first-pass
```

Pass a [LeRobot dataset](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3) root, a directory of numbered shards, or a single Parquet file. ActMatch reads vector columns from local files under `data/` in lexicographic order. It projects the required columns and skips cameras and videos. It joins contiguous episode rows even when they cross a file boundary. A directory with multiple files needs `episode_index`.

| Field | Purpose |
|---|---|
| `observation.state` | Numeric vector of candidate observations |
| `action` | Numeric vector of commands |
| `timestamp` | Optional seconds, strictly increasing within each episode |
| `episode_index` | Integer or string ID, required across multiple files |
| `frame_index` | Optional consecutive integers, validated within each episode |

Use `--action-key key` or `--state-key key` to change vector names. Repeat `--state-key` to search multiple vectors in the order given. By default fields are concatenated. With `--interleave`, fields must have equal widths and the order becomes `q0, effort0, q1, effort1, ...`. Folder-level `meta/info.json` names are used for display and a name-conflict check after fitting. A file passed directly gets numbered axes.

`--max-episodes N` reads the first N episode groups in file order. When reading a single shard, its edges can be partial episodes. Use the dataset root to include adjacent shards. A successful check applies only to selected rows. No format reader imputes gaps, sorts frames or estimates missing camera timestamps.

## CSV

Headers beginning with `action.` form the action array. Use `state.` or `observation.state.` for state channels. Column order is significant. Add one optional episode column named `episode` or `episode_index`, one timestamp column named `timestamp`, `time` or `time_s`, and optionally `frame_index`. Other columns are ignored. Values must be finite. IDs can be opaque strings but must occur in a contiguous group.

A complete example is generated with the demo.

```sh
actmatch demo --out demo
actmatch scan demo/two-arms.csv --out replay
```

## ALOHA HDF5

Each local `.hdf5` or `.h5` file is a separate episode with numeric matrices `/action` and `/observations/qpos`. Directories are read in lexicographic filename order, so zero padding helps preserve chronological order. The HDF5 reader assumes no wall-clock information. Only use trusted HDF5 files.

## NumPy

```python
import numpy as np
from actmatch import Recording, scan

rng = np.random.default_rng(9)
actions = rng.normal(size=(800, 2))
states = np.column_stack((2 * actions[:, 1], rng.normal(size=800), -actions[:, 0]))
log = Recording(
    action=actions,
    state=states,
    episode=np.repeat(np.arange(8), 100),
    time=np.tile(np.arange(100) / 50, 8),
)
result = scan(log, expect_map=[2, 0])
assert result.mapping == [2, 0]
assert result.ok
result.write("array-report")
```

Provide two-dimensional matrices with shapes `[rows, actions]` and `[rows, states]`. State width can exceed action width. Optional `action_names` and `state_names` each need one distinct label per column. Input arrays are copied for analysis.

## Length and memory

- The minimum rows per episode is `2 * max_lag + 21`. The default radius of eight samples requires 37 rows. Two or more episodes are preferable.
- A single usable episode needs twice that length. It is split into contiguous time blocks with no overlapping evaluation windows. This cannot test transfer to a different demonstration. Shorter episodes are reported as skipped and prevent a strict pass.
- The scan keeps selected arrays and evaluates up to 24 million episode × action × state × relation × lag combinations. If a dataset is too large, use a representative shard, fewer episodes or a narrower search radius. CPU memory also depends on row count.
- `--max-lag 0` tests only same-row alignment. This rules out exploration of any other lag.

## Report files

- `report.json` contains the ordered labels, index map, fitted gains and offsets, selected relation, alignment alternatives, per-episode flags, numerical diagnostics and the fit/test split. It omits raw plotted samples. Channel labels and episode IDs can still be sensitive.
- `report.html` needs a browser with JavaScript enabled. It contains a sample of the relevant traces, including the first test episode and up to three flagged examples per action. It uses no external resources.
- `Audit.ok` means the hypotheses checked on the selected data produced neither an unresolved channel nor a review flag. The CLI implements [exit codes and optional assertions](../README.md#catch-a-converter-regression-in-ci).
