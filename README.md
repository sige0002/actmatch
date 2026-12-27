# ActMatch

**Which state column goes with `action[3]`? Did it change halfway through collection?**

Give ActMatch a LeRobot folder, CSV or ALOHA HDF5 file. It finds the observation that best matches each action and the episodes where the layout changes. Check a new dataset or converter before training an imitation policy.

On a [real ALOHA coffee log](docs/benchmarks.md) with 14 actions and 28 interleaved signals, ActMatch found all 14 expected positions. It localized 30 of 30 planted changes in held-out episodes. A tuned correlation baseline scored higher on [synthetic assignment accuracy](docs/benchmarks.md#synthetic-assignment-ablation).

## See a left/right swap in one command

[Download the demo ZIP](https://github.com/sige0002/actmatch/raw/main/docs/demo.zip), extract `demo.html` and open it in a browser. The synthetic example needs no Python installation.

With `uv` installed, run this from an empty folder.

```sh
uvx --from git+https://github.com/sige0002/actmatch.git actmatch demo --out demo
```

Open `demo/report.html` in a browser. The demo creates a synthetic log with six actions, twelve observations and three affected episodes. Select episode 8, then episode 10. One has the base commands exchanged between arms. The other has a reversed elbow signal.

```text
Index map  [?, 2, 4, ?, 8, 10]
Episode 8    state_changed    actions 0, 3
Episode 9    state_changed    actions 0, 3
Episode 10    sign_changed    actions 4
```

Each entry in the map is a **zero-based state index** in action order. A question mark means the scanner withheld a link. The JSON equivalent is `null`.

![ActMatch shows two uncertain base channels, the conflicting signal in episode 8 and a timeline of affected episodes.](docs/report.png)

## Scan your data

For a local LeRobot folder, run the scanner directly with `uv`.

```sh
uvx --with pyarrow --from git+https://github.com/sige0002/actmatch.git actmatch scan ./my_dataset --out scan
```

From a local checkout, install the scanner with Python 3.10 or newer. This also runs the demo without `uv`.

```sh
python -m pip install '.[parquet]'
actmatch demo --out local-demo
```

| Input | Command |
|---|---|
| LeRobot v2 or v3 checkout | `actmatch scan ./my_dataset --out scan` |
| One Parquet shard | `actmatch scan file-000.parquet --max-episodes 20 --out sample` |
| Flat control log | `actmatch scan recording.csv --out signals` |
| Directory of ALOHA HDF5 episodes | `actmatch scan ./episodes --out trial` with `python -m pip install '.[hdf5]'` |

CSV needs one action and one state column per signal. Use headers such as `episode,timestamp,action.base,action.elbow,state.base,state.elbow,state.current`. Episode labels and timestamps are optional. Time is in seconds. Index order follows the file. See the [input guide](docs/inputs.md) for array inputs, episode lengths and batching.

### Try a real two-arm log

The first command downloads one pinned 3.3 MB numerical table from [LeRobot ALOHA static coffee](https://huggingface.co/datasets/lerobot/aloha_static_coffee/tree/b144896feb1f37398a862927b22cd3abdf005a6b) and verifies its digest. The second interleaves positions with measured efforts, mimicking a wider state vector with 28 inputs.

```sh
python benchmarks/coffee.py
actmatch scan .actmatch/coffee.parquet \
  --state-key observation.state --state-key observation.effort \
  --interleave --out coffee
```

ActMatch recovered all 14 position indices. It also flagged an unusual gain for the left gripper in episode 30. The recording alone cannot tell us whether contact, calibration or logging caused that change.

On a separate copy, we planted two arm swaps, one sign reversal and one scale change. The scanner localized all **30 affected episode–channel pairs** with no additional flags on the 15 held-out episodes. These are injected changes to recorded data. [Reproduce the comparison with ActionABI](docs/benchmarks.md).

### Catch a converter regression in CI

Use an explicit index list when you know the layout. A second option is to compare against a previously reviewed, consistent scan. Replace the input paths below with your local logs.

```sh
actmatch scan incoming.csv --expect-map 0,2,4,6,8,10 --out check-order
actmatch scan reference.csv --strict --out reference
actmatch scan incoming.csv --against reference/report.json --out check-drift
```

- `--prefix` checks the assumption that actions correspond to the first state values in the same order, with near-identity scale and offset.
- `--expect-map` checks a specified ordering. `--against` also checks signs, scale, offset, representation, alignment, sampling period and channel names.
- The default scan exits 0 after writing a report, including reports that need review. With `--strict`, `--prefix`, `--expect-map` or `--against`, review flags and unresolved channels exit **3**. Invalid inputs exit **2**.
- Add `--json-only` to omit the HTML previews. Existing report files are protected unless you use `--overwrite`.

### Python

```python
from actmatch import load, scan

log = load("local-demo/two-arms.csv")
audit = scan(log, max_lag=8)
print(audit.mapping)
for row in audit.report["channels"]:
    print(row["action"], row["candidate_state"], row["near_lags"], row["flags"])
```

## How strong is the evidence?

The fit uses earlier episodes. The scanner checks the selected pair, sign and sample offset on later episodes. It tests observed values, one-step changes and, when sample periods vary enough, rates. A lag of +3 aligns the command at row `t` with the observation at `t+3`. Sampling, interpolation and the plant all affect this number.

- **Public logs** · On four additional OpenArm, Mobile ALOHA and SO-101 tables with shuffled, rescaled and augmented observations, 38 of 44 channels matched the expected index and sign. Six were withheld. [Field tests](docs/field.md).
- **Alternatives** · [ActionABI](https://github.com/Archerkattri/actionabi) scores supplied contracts and models equivalence sets. ActMatch directly searches rectangular arrays and pinpoints episodes to inspect. A tuned change-correlation baseline recovered more labels on our synthetic cases. [Measured strengths and losses](docs/benchmarks.md).
- **Limits** · An association does not establish command causality, hardware units, gripper meaning or safety. Unknown gain makes a velocity and a step proportional at fixed sample rate. Coupling, nonlinear controls and shared motion can hide the actual mapping. A matching index alone cannot validate replay. [Method and failure cases](docs/method.md).

ActMatch runs locally, reads numerical data and never commands a robot. HTML embeds sampled traces. Review reports before sharing them.

## Development

```sh
python -m pip install '.[dev]'
python -m pytest
ruff check .
ruff format --check .
python -m build
```

[MIT license](LICENSE). Input datasets and external tools have their own terms.
