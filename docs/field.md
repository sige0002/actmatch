# What if the joint names went missing?

The [public replay](../examples/field_test.py) runs on four LeRobot tables without using names to select the mapping. It then hides the real columns among velocity-like channels, changes signs and scales, and adds one deliberately ambiguous pair. This tests evidence for an association. Wiring, causal delay and safe replay need independent checks.

## Run it

From the project root, the following downloads four pinned Parquet shards into a temporary directory, verifies SHA-256 digests, reads the numeric channels and deletes the temporary files. No videos or training code are loaded. The downloads total about 20 MB.

```sh
python -m pip install '.[parquet]'
python examples/field_test.py
```

Use `--local DIR` for local copies of the same shards named `openarm.parquet`, `aloha.parquet`, `so101.parquet` and `sim.parquet`. All are `data/chunk-000/file-000.parquet` at the linked revisions. The script uses seed 7719. Change `--seed` to vary permutations.

## Results on the hidden columns

| Dataset | Episodes | Logged rows | Actions → state candidates | Correct index and sign | Wrong | Withheld |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Anvil OpenArm block](https://huggingface.co/datasets/anvil-robotics/openarm-pick-and-place-ikea-red-block/tree/1e79c38034872b73e29fc033654d0bb21705a879) | 250 | 140,282 | 8 → 16 | 6 | 0 | 2 |
| [Mobile ALOHA cabinet](https://huggingface.co/datasets/lerobot/aloha_mobile_cabinet/tree/7a752b39f7e69de7e38aee485a6bab07528a061a) | 85 | 127,500 | 14 → 28 | 12 | 0 | 2 |
| [LeRobot SO-101 pick and place](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657) | 50 | 11,939 | 6 → 12 | 6 | 0 | 0 |
| [Enactic OpenArm simulation](https://huggingface.co/datasets/enactic/openarm-2-cell-pick_up_cube_mujoco-lerobot/tree/c37b77992de5004bf0f6f582cbe2e369fc8f9fe4) | 30 | 5,405 | 16 → 32 | 14 | 0 | 2 |

Across these four tables, 38 of 44 action channels received an association. All 38 agreed with the expected index and sign. Six were left unresolved, including both grippers in the cabinet recordings. A mapping for a subset of the channels is not a pass for the entire recording.

### How to interpret the scores

1. The expected order comes from each dataset's action and state descriptions. We assume positive direction in the original data. This is a metadata check, with no independent measurement of what each actuator controls.
2. For the blinded test, hold the action channels fixed. Flip half of the state signs, vary the scale by factors of 1, π/180 and 180/π, add offsets, append within-episode first differences of the original states, and shuffle all columns. ActMatch receives numbered arrays. We count the index and slope sign jointly. Neither the physical units nor the estimated delay are scored.
3. For a negative control, duplicate state channel zero exactly before shuffling. The repeated channel is observationally indistinguishable from its copy. The scanner withheld the association in all four cases. The remaining 40 actions produced 34 expected matches and six abstentions.
4. The 44 cases are channels, not independent robots or a random population sample. Different logging practices, control modes, coupled joints, limited motion and task correlations can produce other results. For a comparison against external software, see the [project overview](../README.md).

Credit to Anvil Robotics, the LeRobot dataset maintainers and Enactic. The tables contain computed counts only. Refer to the pinned dataset cards for attribution, provenance and terms.
