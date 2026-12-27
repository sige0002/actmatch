# What does ActMatch add?

For end-to-end label checks using the LeRobot processors, see [the five-task training comparison](training-evaluation.md).

**The practical gain is finding and checking the layout when the observation is wider than the command.** A user with a documented, correctly projected observation and known candidates may already have all they need.

[ActionABI](https://github.com/Archerkattri/actionabi) scores a supplied set of contracts, retains equivalence sets and supports converter workflows. [LeRobot Doctor](https://github.com/jashshah999/lerobot-doctor) offers broader dataset and video diagnostics. [Forge](https://github.com/arpitg1304/forge) covers curation and conversion. Only ActionABI's CPU CLI was run in the external comparison below.

## ALOHA coffee

The [benchmark script](../benchmarks/coffee.py) uses the pinned [LeRobot ALOHA static coffee table](https://huggingface.co/datasets/lerobot/aloha_static_coffee/tree/b144896feb1f37398a862927b22cd3abdf005a6b). Credit to the ALOHA and LeRobot authors. The script downloads only the numerical table, verifies its SHA-256 digest and leaves the source unchanged. The repository does not redistribute its contents.

There are 50 recorded episodes with 1,100 rows each. We interleaved the 14 logged positions with the 14 logged efforts. This is a constructed **layout** using original signals. A manually reviewed projection should pick the even-numbered columns. We supplied no channel names to the inference methods.

| Condition | Result |
|---|---|
| ActionABI 1.1.1 CPU CLI, interleaved input | Rejected the 14 × 28 dimensions |
| ActionABI with the correct projection and eight supplied contracts | Selected a shared alignment of +4 samples |
| ActMatch, interleaved input | Found 14 of 14 expected state indices, with offsets of +3 to +5 samples |
| ActMatch on a copy with four modified episodes | Detected all 30 planted episode–action–flag combinations and zero extra combinations on the 15 test episodes |

The [CLI](https://github.com/Archerkattri/actionabi/blob/93cf1e154c949565a0069441fc05ed5ef9e311c0/src/cli/main.cpp#L30-L60) reads supplied contracts. Its [CPU scorer](https://github.com/Archerkattri/actionabi/blob/93cf1e154c949565a0069441fc05ed5ef9e311c0/src/score_cpu.cpp#L46-L55) checks that state, action and permutation have equal width. An external preprocessing or candidate generation step can change the scope of this comparison. We did not run ActionABI's other research workflows or evaluate its converter.

### After manual projection

For ActionABI, we supplied the correct channel order, positive signs, unit scale and absolute targets. Its `lag_steps` 0–7 corresponds to offsets +1 to +8. The CPU CLI ranks candidates by its own held-out Huber loss. ActMatch learned per-axis offsets on episodes 0–34 with a search radius of eight samples. The comparison below uses episodes 35–49 and identical interior rows for both methods. The ActionABI choice has access to those episodes through its ranking. It is not an independent test of that choice.

| Alignment | Raw pooled RMSE | Pooled RMSE after per-channel normalization |
|---|---:|---:|
| ActionABI, best supplied shared offset | 0.024965 | 0.102532 |
| Best possible shared offset in +1 to +8 on the test episodes | 0.024965 | 0.102532 |
| ActMatch, per-channel offsets | 0.024804 | 0.101674 |

Both methods were evaluated on unmodified action and state values at their chosen offsets, without applying fitted gains or offsets. For the normalized metric we divided residuals by each position channel's standard deviation over the fitting episodes before pooling. Raw values mix gripper and joint scales. This small difference does not demonstrate a general accuracy advantage. Neither metric measures transport delay or control performance.

### Episode-level diagnosis

We changed copies of the actions in two episodes by swapping the two arms at indices 0–6 and 7–13. This creates 28 expected `state_changed` events. We reversed action 9 in episode 39 and multiplied action 1 in episode 48 by 180/π. The expected remaining flags are `sign_changed` and `gain_changed`. A hit requires the correct episode, channel **and** event type. These changes were planted after recording and supply ground truth only for the injection test.

The original log also produced one `gain_changed` alert for action 6, the left gripper, in fitting episode 30. Its cause is unknown. That alert is outside the stated held-out event counts. The alert alone makes the whole log request review.

### Reproduction

Run from the checkout root. Use `--parquet FILE` for a local copy of the same table. With no path, the script downloads the table once under `.actmatch/`.

```sh
python -m pip install '.[parquet]'
python benchmarks/coffee.py
actmatch scan .actmatch/coffee.parquet \
  --state-key observation.state --state-key observation.effort \
  --interleave --out coffee
```

To run the external CLI comparison, use CMake 3.26 or newer and a C++20 compiler. The upstream build retrieves its dependencies. The script expects a dimension rejection on the wide input and then runs the projected case with a fresh JSONL trace.

```sh
git clone https://github.com/Archerkattri/actionabi.git .actmatch/actionabi
git -C .actmatch/actionabi checkout --detach 93cf1e154c949565a0069441fc05ed5ef9e311c0
cmake -S .actmatch/actionabi -B .actmatch/build \
  -DACTIONABI_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build .actmatch/build --target actionabi
python benchmarks/coffee.py --actionabi .actmatch/build/actionabi
```

## Synthetic assignment ablation

The [seeded comparison](../benchmarks/association.py) tests the matching component in isolation. Every log has six actions and twelve shuffled state candidates. Each log has ten episodes and resolves links using the first seven for fitting and the rest for checking. Each score uses a search radius of six samples. A hit needs the correct state index, sign and relation, including value versus single-step change. This test does not score exact lag or scale.

The baselines use lag-optimized correlation, rectangular assignment, a competing-channel margin and a signed held-out check. We tuned their cutoffs by F1 on 16 separate synthetic calibration logs. One searches only raw correlations. The other also tunes the weight of a five-row change correlation over 0, 0.15, 0.3, 0.5, 0.8 and 1. Both try thresholds 0.6, 0.75, 0.85 and 0.95 and margins 0.001, 0.005, 0.01, 0.025 and 0.05. The change-weight search selected changes alone. ActMatch used its standard scoring and abstention rules.

| Test group | Identifiable channels | Lagged Pearson | Tuned change weight | ActMatch |
|---|---:|---:|---:|---:|
| Independent axes | 72 | 72 | 72 | 71 |
| Shared reach with slow tracking bias | 72 | 48 | 72 | 67 |
| Mixed values and steps | 72 | 72 | 72 | 72 |
| Remaining informative signals among exact duplicates and static axes | 36 | 36 | 36 | 35 |
| **Correct / identifiable** | **252** | **228** | **252** | **245** |

All three methods made zero incorrect assignments in the 48 test logs and withheld the 36 deliberately unidentifiable channels. Precision among released links was 100% on this generator. Recall over identifiable links was 90.5%, 100% and 97.2% respectively. The tuned baseline outperformed ActMatch. This finite test does not establish a general precision bound or the best settings for real data.

```sh
python benchmarks/association.py
```

The results above were obtained with Linux aarch64, Python 3.12.12, NumPy 2.5.5, SciPy 1.18.1 and PyArrow 27.0.0. Additional signed-permutation tests on [four more public datasets](field.md) include cases where ActMatch withheld links. Dataset issues, model quality and physical task performance were not evaluated.
