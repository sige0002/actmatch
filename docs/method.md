# What the scanner can infer

A log can suggest which observation covaries with a command, its relative scale and the best observed row offset. It cannot certify that a command was executed, that the state came from an independent sensor, or that the inferred gain is a physical unit conversion.

The output is a diagnostic hypothesis. ActMatch writes no corrected actions and never starts a robot interface.

## Why check the association?

- [LeRobot issue 3863](https://github.com/huggingface/lerobot/issues/3863) describes a relative-action transform selecting the first state dimensions even when positions and velocities are interleaved. `--prefix` tests this assumption on a recording.
- [OpenPI issue 899](https://github.com/Physical-Intelligence/openpi/issues/899) illustrates ambiguity about dimensions, units and control modes. A fitted gain near π/180 is a reason to inspect units and conversions. Other calibration factors can yield the same ratio.
- [LeRobot issue 5184](https://github.com/huggingface/lerobot/issues/5184) raises a provenance question about an exact one-frame copy. `exact_copy` flags identical observed values across the entire aligned overlap when that pair is the strongest local match.
- [Aljalbout et al.](https://arxiv.org/abs/2312.03673) studied the effect of action-space choices on learning and transfer. [Belkhale et al.](https://arxiv.org/abs/2306.02437) studied dataset quality for imitation learning. Neither paper evaluates this scanner. No downstream success-rate claim follows from the reported matches.

## Scoring

Let `k` be a signed offset in samples. For each action column and each state column, the scanner tries an affine relation between the action at row `t` and one of the following responses.

| Label | Response at i = t + k |
|---|---|
| `value` | State value at i |
| `step` | State value at i minus the preceding value |
| `rate` | Step divided by the elapsed seconds ending at i |

The names describe numerical relations. A `value` link to a telemetry field that already contains a velocity does not establish an absolute position command. A `step` match does not establish how an action chunk was anchored.

The search tests rate separately only when time is available and the 90th–10th percentile spread of fitting time steps exceeds 5% of their median. At a constant period, step and rate differ by a constant factor absorbed by the fitted gain. Similar scores for different relations cause an abstention.

1. **Split before fitting.** Use the first floor of 70% of usable episodes for fitting. Reserve the rest for checking. A single episode is split into two disjoint blocks with at least the required overlap in both. Each episode or block gets one vote. No lagged window crosses a reset or split.
2. **Compare equal spans.** For a search radius R and an episode of n samples, the action slice starts at R+1 and stops before n−R. Each candidate therefore uses exactly n−2R−1 samples. This leaves room for the preceding observation.
3. **Combine level and movement.** Compute signed Pearson correlations for the pair, and again after differencing both sequences at a short horizon. The horizon is the smaller of five rows and the integer part of one eighth of the overlap. The score is 0.68 times the level correlation plus 0.32 times the change correlation. Constant channels provide no evidence. A constant change contributes zero. This reduces the influence of shared slow trends.
4. **Pool within each split.** Take a signed median per candidate over usable episodes. Require finite support from at least half the split. For each action–state cell, the fit heatmap shows the greatest absolute pooled fitting score over relations and offsets.
5. **Find a rectangular assignment.** Maximize the sum of cell scores using [SciPy linear assignment](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html), subtracting a 0.75 abstention score and clipping at zero so weak candidates can be left out. The global assignment cannot rescue a locally ambiguous pair.
6. **Challenge the chosen links.** The fit and test scores must each reach 0.75 in the selected sign. The fitting relation must lead competing observations, competing relations and other actions targeting the same state by at least 0.025 on both splits. Keep the fit offset fixed on test. Report offsets within 0.003 of the same-sign fitting peak in `near_lags`. An opposing sign tied at a different offset prevents resolution. A peak at the search edge or a negative alignment requests review.
7. **Estimate direction and magnitude.** Fit `response ≈ gain × action + bias`. Use the median of fitting-episode least-squares slopes that agree with the selected sign. At this slope, take the median of mean residual offsets. The normalizer for NRMSE is the median within-episode standard deviation of the response on those fitting episodes.

The cutoffs above are engineering heuristics. A score of 0.95 is a correlation statistic, not a probability or confidence bound. Offsets are integer sample indices. Neither an exact transfer delay nor a causal direction can be inferred from alignment alone. If both streams were generated from a common reference, an excellent match may have no physical meaning.

## Episode checks

For each candidate with enough training evidence, recompute the strongest local association and compare it with the frozen fit. The local alternative can change which state it prefers without changing the fitted mapping.

| Flag | Review trigger |
|---|---|
| `state_changed`, `representation_changed`, `alignment_changed` | An alternative reaches 0.75 and exceeds the frozen absolute score by over 0.07. Test the state first, relation second and finally any offset outside the near-peak set. |
| `inactive` | No usable local affine fit for the selected pair |
| `unexplained` | Frozen absolute score below 0.62 |
| `sign_changed` | Fitted and local slopes have opposite signs |
| `gain_changed` | Relative slope change over 20% with NRMSE over 0.2 |
| `offset_changed` | Mean residual magnitude above 0.25 times the fitted dispersion |
| `poor_fit` | NRMSE above 0.65 |
| `exact_copy` | An almost perfectly correlated local value pair is exactly equal over every overlapping row, including the edges |

A second alignment test covers smooth motion. For the same channel, relation and sign, the alternative offset must be outside the near-peak set, reach 0.75, improve the absolute score by more than 0.003 and reduce error more than fourfold at the frozen gain and offset. This test requires original NRMSE over 0.01.

Checks run in priority order, with an independent exact-copy check. Timing gaps larger than 2.5 median periods and skipped short episodes trigger recording-level flags. A match between disagreeing labels triggers a separate warning when at least one of those labels also occurs in the opposite list.

A change in task, load, saturation, contact or controller response can shift the measured association. Inspect an event before attributing it to a conversion bug. Changes in a small part of one episode can be missed by episode-level statistics.

## Regression checks

- `--expect-map` requires a distinct, valid state index per action. Use zero-based indices in the combined observation order.
- `--prefix` requires the same index, a value relation, gain within 0.15 of +1 and bias within 0.2 fitted dispersions.
- `--against` accepts a prior `consistent` report. It flags a changed name list, index, relation, sampling period by over 5%, gain by over 15%, offset by over 0.2 reference dispersions, or lag by more than one sample. A missing clock on just one side requests review.
- A resolved channel can still carry a review flag. Only a result with no unresolved channels and no review flags is `consistent`. The absence of a warning applies to the selected log and tests alone.

## Outside scope

Many-to-one muscles, Cartesian rotations, changing reference frames, piecewise gripper deadbands, mixed contact modes, nonlinear couplings and asynchronous queues may defeat a per-channel linear fit. A one-to-one association can also look convincing when two unmeasured axes move together. Use the robot description, actuator feedback and the original recording code to check the hypothesis. Do not feed a guessed map into a live controller.
