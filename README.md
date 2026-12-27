# ActMatch

**Build relative action chunks when the state columns are in the wrong order.**

Give ActMatch a LeRobot folder, CSV or ALOHA HDF5 file. It finds which state column tracks each action, shows the signed calculation, then checks the recording again before writing training targets. You can keep grippers absolute and leave extra sensors in the original observation.

Why check the columns? **A wrong target can pass a round trip.** Subtract a torque reading from a joint command, then add it back. You recover the command perfectly.

We tested the installed LeRobot 0.7.1 helpers on ALOHA recordings with positions and efforts deliberately interleaved. Raw prefix subtraction disagreed with the manually selected positions on **19,356 of 19,356 held-out chunks**, even though the inverse check passed. ActMatch matched the manual targets exactly on three tasks. It refused two other tasks due to weak evidence or a large offset. [Experiment, failures and competing methods](docs/training-evaluation.md)

## Try it in one command

```sh
uvx --from git+https://github.com/sige0002/actmatch.git actmatch demo --training --out train-demo
```

Open `train-demo/report.html`, choose the right elbow and move the step slider. The reference stays at the start of the chunk while the command changes. The example writes a synthetic CSV, a reviewable `anchors.json` and `train.npz` with 2,940 complete 16-step chunks.

[Download the offline demo ZIP](https://github.com/sige0002/actmatch/raw/main/docs/demo.zip) and open `training.html` to try the preview without Python.

![Interactive signed projection of action 4 onto state column 8, with the resulting target and a raw prefix comparison.](docs/training.png)

## Use your own recording

Install from a checkout with `python -m pip install '.[parquet]'`. This example assumes 14 absolute joint commands with grippers at indices 6 and 13. Replace those indices for your robot. Omit `--absolute` to make every action relative.

```sh
actmatch map ./my_dataset --absolute 6,13 --review review.html --out anchors.json
```

Check the selected columns, signs and units against the recorder. Use `--angular` only when degree/radian conversion is a plausible convention. ActMatch never applies the fitted delay, arbitrary gain or offset to training observations.

```sh
actmatch apply ./my_dataset --map anchors.json --horizon 16 --stride 4 --out train.npz
```

```python
import numpy as np

with np.load("train.npz", allow_pickle=False) as data:
    targets = data["targets"]  # [chunks, 16, actions]
    anchors = data["anchors"][data["starts"]]  # [chunks, actions]
    absolute_actions = targets + anchors[:, None, :]
```

The second command also accepts another recording with the same layout. Ambiguous links, conflicting names, changed signs and other failed checks block export with exit code 3. If you see a [rounded command warning](docs/anchors.md#when-a-state-matches-a-rounded-command), verify the feedback source before training. The warning alone allows export. No chunk crosses an episode. The NPZ is a numerical companion to your dataset. Keep images, observations and source files in place. [Python API, LeRobot integration and refusal rules](docs/anchors.md)

## Diagnose a converter regression

The same ZIP includes `demo.html`, a second recording with planted faults. To generate it yourself, run the command below.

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

- **Public logs** · On four OpenArm, Mobile ALOHA and SO-101 tables with shuffled, rescaled and augmented observations, 38 of 44 channels matched the expected index and sign. Six were withheld. [Field tests](docs/field.md).
- **Alternatives** · [ActionABI](https://github.com/Archerkattri/actionabi) scores supplied contracts and models equivalence sets. ActMatch directly searches rectangular arrays and pinpoints episodes to inspect. A tuned change-correlation baseline recovered more labels on our synthetic cases. On recorded ALOHA layouts, level correlation tied our matching accuracy. The extra value comes from checking targets and refusing suspect exports. [Measured strengths and losses](docs/benchmarks.md).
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
