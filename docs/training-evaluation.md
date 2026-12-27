# Can the wrong training targets pass a round trip?

Yes. If the encoder subtracts an incorrect state column and the decoder adds it back, the two errors cancel. We ran the installed [LeRobot 0.7.1](https://pypi.org/project/lerobot/0.7.1/) relative and absolute action helpers on recorded ALOHA actions. Both the raw prefix and the reviewed projection passed the round trip. Only the projection reproduced the intended training targets on the constructed wide layouts.

[LeRobot issue 3863](https://github.com/huggingface/lerobot/issues/3863) describes this layout problem. [UMI](https://arxiv.org/html/2402.10329v1#S3.SS2) illustrates why all steps in a chunk can share one observation as their anchor. UMI uses end-effector transforms. Here we subtract scalar joint positions, without any rotation conversion.

## Direct LeRobot integration

The [integration script](../benchmarks/lerobot_targets.py) reads 14 commands, 14 joint positions and 14 efforts per row. It interleaves the two observation vectors as `q0, effort0, q1, effort1, …`. The two grippers at command indices 6 and 13 stay absolute. This emulates a telemetry converter. **The original datasets store positions and efforts separately.** If the correct columns are already known and ordered, use them directly.

For each task the script fits the recipe on the first 70% of episodes, rounded down. It writes the JSON, reads it back and runs `apply` on the remaining episodes. Each scan includes a separate internal split. The later episodes can veto the fixed recipe. They cannot change the proposed indices or coefficients.

| Recorded task | Calibration episodes | Later episodes | Complete 16-step chunks | Wrong with raw prefix | Wrong with ActMatch |
|---|---:|---:|---:|---:|---:|
| [Mobile shrimp](https://huggingface.co/datasets/lerobot/aloha_mobile_shrimp/tree/6e828202059d2cc204b61ff968c232d202127a34) | 12 | 6 | 5,604 | 5,604 | 0 |
| [Mobile cabinet](https://huggingface.co/datasets/lerobot/aloha_mobile_cabinet/tree/7a752b39f7e69de7e38aee485a6bab07528a061a) | 59 | 26 | 9,672 | 9,672 | 0 |
| [Static coffee](https://huggingface.co/datasets/lerobot/aloha_static_coffee/tree/b144896feb1f37398a862927b22cd3abdf005a6b) | 35 | 15 | 4,080 | 4,080 | 0 |
| [Mobile chair](https://huggingface.co/datasets/lerobot/aloha_mobile_chair/tree/95a969f868bd2179b36dc7a2721697cd49455530) | 38 | 17 | Refused | — | — |
| [Mobile elevator](https://huggingface.co/datasets/lerobot/aloha_mobile_elevator/tree/015f899eb28089c3b9d0328345875e89157471f5) | 14 | 6 | Refused | — | — |

The reference calls `to_relative_actions` with the original positions in action order. We also call it with the first columns of the wider layout and with the proposed projected anchors. One chunk counts as wrong if any component differs from the reference by more than 1e−6. We check the exported NPZ against the reference independently. Both inverse checks use `to_absolute_actions` with a tolerance of 1e−12.

- **19,356 complete chunks** matched the manual projection exactly. On a second layout of the same rows with shuffled columns, reversed signs and changed angle units, the largest absolute difference was 4.44e−16. The stride is four rows. Overlapping chunks are dependent observations.
- On chair, action 12 failed the holdout test. Two additional axes had small local margins in episode 10. Elevator had a large fitted offset for action 2 relative to its observed motion. These refusals reduce coverage. They do not establish an error in either dataset.
- A manual column list plus the correct signs and units also solves the task. ActMatch supplies a proposal and checks whether it continues to hold. We did not evaluate a policy, robot motion or task success.

## How much does automatic matching add?

The [layout challenge](../benchmarks/anchors.py) separately runs on **all** episodes from the five tables. Three seeds (715–717) permute the 28 columns, reverse seven position signs, and assign scale factors of 1, π/180 and 180/π. No names are supplied. Tests score only the 12 arm joints per task. We count a match only when the state index, sign and value relation all agree with the known transformation.

| Method | Correct of 180 | Wrong | Withheld | Median scan |
|---|---:|---:|---:|---:|
| Lagged Pearson levels | 177 | 0 | 3 | 340 ms |
| Lagged Pearson changes | 162 | 0 | 18 | 340 ms |
| Lagged levels with every-episode checks | 177 | 0 | 3 | 341 ms |
| ActMatch scan | 177 | 0 | 3 | 382 ms |

All baselines search ±8 rows and test both state values and first differences. They use a rectangular linear assignment with signed holdout and competing-channel checks. The [earlier synthetic calibration](benchmarks.md#synthetic-assignment-ablation) selected a score cutoff of 0.95 with margins of 0.001 for levels and 0.01 for the five-row change signal. The local variant repeats the level tests on every episode. These are implemented controls, independent of the ActMatch scorer.

The tuned change signal won the synthetic experiment. On the three recordings added in this release (chair, elevator, shrimp), it matched 90 of 108, while both the level method and ActMatch matched 105. The simpler level method tied ActMatch and ran faster. We kept the existing scanner thresholds. Timings are one wall-clock run per method, task and seed, measured after loading, with previews disabled. Map fitting and the mandatory second scan on application are additional work. For example, the cabinet table took a median 0.87 s to propose the map and 1.21 s to recheck and construct the arrays. The input had 127,500 rows.

Complete exports require more evidence than an individual match. **Nine of fifteen** layouts passed. Their 62,032 distinct window starts were each tested under three permutations. We recomputed every target from the original position data and compared the starts using an independent loop. Maximum absolute error was 4.44e−16. The same two tasks were refused as in the disjoint integration test.

## What happens when only one episode changes?

For the first seed, we altered copies of the final episode of the three accepted recordings. Each experiment changes one signal. The rest of the recording still supports the earlier map.

| Planted change | Pooled level or change correlation | Levels checked per episode | ActMatch export |
|---|---:|---:|---:|
| Reverse one state sign | 0/3 | 3/3 | 3/3 |
| Replace an effort with an identical position copy | 0/3 | 3/3 | 3/3 |
| Double a state scale | 0/3 | 0/3 | 3/3 |
| Shift a zero by one standard deviation | 0/3 | 0/3 | 3/3 |
| Replace feedback with a delayed command copy in the state units | 0/3 | 0/3 | 3/3 |
| **Changes blocked** | **0/15** | **6/15** | **15/15** |

For the correlation controls, losing or changing any previously accepted index, sign or relation counts as blocking the export. For ActMatch the original map must refuse the changed file. Pearson correlation is invariant to positive scale and constant offset, and command copies can score perfectly. Adding separate calibration, provenance and drift checks to a custom converter could close this gap. The 15 cases were chosen to exercise specific failure modes. They are not estimates of real fault prevalence.

## ActionABI and known layouts

We also reran [ActionABI 1.1.1](https://github.com/Archerkattri/actionabi/tree/93cf1e154c949565a0069441fc05ed5ef9e311c0) using the CPU CLI and the coffee table. Its scorer rejected the 14-action, 28-state case. With the correct projection and eight supplied hypotheses it picked a +4 sample offset, the best shared offset on the test data. ActionABI models equivalence sets and has its own converter machinery. We tested its scorer only. Its action-contract inference problem differs from gathering a subset of observations to compute training labels. [Commands and full results](benchmarks.md#aloha-coffee)

## Reproduce

Run from a checkout. Scripts fetch only the pinned numerical Parquet shards and check each SHA-256 digest. The five files total about 26.6 MB. Use `--local DIR` with `chair.parquet`, `elevator.parquet`, `shrimp.parquet`, `cabinet.parquet` and `coffee.parquet` to avoid downloads. Select a single task with `--task cabinet`. No dataset is redistributed. Credit to the ALOHA and LeRobot teams. See the linked dataset cards for provenance and terms.

```sh
python -m pip install '.[parquet]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/anchors.py
```

For the integration experiment, install LeRobot in a separate Python 3.12 environment. The test uses PyTorch CPU tensors.

```sh
python3.12 -m venv .venv-lerobot
.venv-lerobot/bin/python -m pip install '.[parquet]' 'lerobot==0.7.1' 'torch==2.15.0'
.venv-lerobot/bin/python benchmarks/lerobot_targets.py
```

Recorded on Linux aarch64 with Python 3.12.12, NumPy 2.5.5, SciPy 1.18.1, PyArrow 27.0.0 and one BLAS thread. Wall times vary with the machine. We did not measure inference or training speed.
