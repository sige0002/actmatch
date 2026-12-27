"""Labelled synthetic ablation with a lag-optimized Pearson assignment baseline.

Both methods use a rectangular one-to-one assignment, signed evidence, earlier
episode search, and frozen-pair, sign and lag tests on later episodes. This is
an ablation against an implemented alternative, not a comparison to ActionABI.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

from actmatch import Recording, scan

GROUPS = ("independent", "shared_reach", "increments", "unidentifiable")
LAG = 6


@dataclass
class Trial:
    data: Recording
    truth: list[tuple[int, int, str] | None]


def make_trial(seed: int, group: str) -> Trial:
    """Generate independent axes, common motion, differences or forced ambiguity."""
    rng = np.random.default_rng(seed)
    n, channels, episodes = 160, 6, 10
    perm = rng.permutation(2 * channels)
    signs = rng.choice([-1, 1], channels)
    scale = signs * rng.choice([1.0, 180 / np.pi, np.pi / 180], channels)
    lags = rng.integers(-2, LAG, channels)
    offsets = rng.uniform(-0.5, 0.5, channels)
    t = np.arange(n + 16)[:, None] / n
    amplitudes = rng.uniform(0.6, 1.2, channels)
    kinds = ["step" if group == "increments" and j % 2 == 0 else "value" for j in range(channels)]
    states, actions = [], []
    for _ in range(episodes):

        def wave(low, high, count):
            return sum(
                np.sin(
                    t * rng.uniform(low, high, channels) * 2 * np.pi
                    + rng.uniform(0, 2 * np.pi, channels)
                )
                for _ in range(count)
            ) / np.sqrt(count)

        distinct = amplitudes * wave(2, 10, 4)
        auxiliary = wave(1, 15, 4)
        if group == "shared_reach":
            # All joints track a similar low-frequency motion. State has slow
            # per-joint tracking bias, while fine-scale corrections identify axes.
            trend = np.tanh((t - rng.uniform(0.35, 0.7)) * rng.uniform(4, 9))
            command = trend + rng.uniform(0.035, 0.10) * distinct
            reading = command + rng.uniform(0.03, 0.12) * wave(0.1, 1.2, 2)
            auxiliary = trend + 0.14 * auxiliary
        else:
            command = distinct
            reading = command + 0.02 * wave(0.5, 3, 3)
        reading += rng.normal(0, 0.003, reading.shape)
        if group == "unidentifiable":
            # Column 0 is constant. The next two observations each have an exact
            # copy elsewhere. Which copy is physical cannot be determined here.
            reading[:, 0] = 0.4
            auxiliary[:, 1:3] = reading[:, 1:3]
        a = np.empty((n, channels))
        for j, k in enumerate(lags):
            raw = command[8 + k : 8 + k + n, j]
            if kinds[j] == "step":
                raw = raw - command[7 + k : 7 + k + n, j]
            a[:, j] = (raw - offsets[j]) / scale[j]
        if group == "unidentifiable":
            a[:, 0] = 0.1
        a += np.where(np.std(a, axis=0) > 1e-8, np.std(a, axis=0), 0) * rng.normal(0, 0.01, a.shape)
        y = np.empty((n, 2 * channels))
        y[:, perm] = np.column_stack([reading, auxiliary])[8 : 8 + n]
        states.append(y)
        actions.append(a)
    truth = [
        None if group == "unidentifiable" and j < 3 else (int(perm[j]), int(signs[j]), kinds[j])
        for j in range(channels)
    ]
    return Trial(
        Recording(np.vstack(actions), np.vstack(states), episode=np.repeat(np.arange(episodes), n)),
        truth,
    )


def normalized(x):
    centered = x - np.mean(x, axis=0)
    length = np.linalg.norm(centered, axis=0)
    return np.divide(centered, length, where=length > 1e-8, out=np.zeros_like(centered))


def pearson(data, weight, *, radius=LAG, every_episode=False):
    scores = []
    for e in data.episodes:
        action = e.action[radius + 1 : len(e) - radius]
        n = len(action)
        change = normalized(action[5:] - action[:-5])
        states = np.column_stack([e.state[1:], np.diff(e.state, axis=0)])
        curve = []
        for k in range(2 * radius + 1):
            sample = states[k : k + n]
            base = normalized(action).T @ normalized(sample)
            diff = change.T @ normalized(sample[5:] - sample[:-5])
            cue = (1 - weight) * base + weight * diff
            curve.append(cue.reshape(action.shape[1], 2, -1).transpose(0, 2, 1))
        scores.append(np.stack(curve, axis=-1))
    split = len(scores) * 7 // 10
    fit = np.median(scores[:split], axis=0)
    test = np.median(scores[split:], axis=0)
    matrix = np.max(np.abs(fit), axis=(2, 3))
    rows, cols = linear_sum_assignment(matrix, maximize=True)
    options = []
    for i, j in zip(rows, cols, strict=True):
        mode, lag = np.unravel_index(np.argmax(abs(fit[i, j])), fit[i, j].shape)
        sign = int(np.sign(fit[i, j, mode, lag]))
        margin, score = 1.0, 1.0
        for tar in [fit, test, *(scores if every_episode else [])]:
            alt = np.abs(tar[i])
            alt[j, mode] = 0
            already = np.abs(tar[:, j])
            already[i] = 0
            match = tar[i, j, mode, lag] * sign
            margin = min(margin, match - max(alt.max(), already.max()))
            score = min(score, match)
        options.append(((int(j), sign, ["value", "step"][mode]), score, margin))
    return options


def decide(options, score, margin):
    return [key if test >= score and gap >= margin else None for key, test, gap in options]


def actmatch(data):
    found = scan(data, max_lag=LAG, preview=False)
    return [
        None if m["state"] is None else (m["state"], int(np.sign(m["gain"])), m["relation"])
        for m in found.report["channels"]
    ]


def counts(guess, truth):
    hits = sum(x == y and y is not None for x, y in zip(guess, truth, strict=True))
    return np.array(
        [hits, sum(x is not None for x in guess) - hits, sum(y is not None for y in truth)]
    )


def metrics(totals):
    good, wrong, possible = map(int, totals)
    precision = good / max(good + wrong, 1)
    recall = good / max(possible, 1)
    return 2 * precision * recall / max(1e-10, precision + recall), precision, recall


def calibrate():
    pool = [make_trial(100 * i + j, group) for i, group in enumerate(GROUPS) for j in range(4)]
    scores = []
    for weight in [0, 0.15, 0.3, 0.5, 0.8, 1.0]:
        pairs = [(pearson(trial.data, weight), trial.truth) for trial in pool]
        for threshold, gap in product([0.6, 0.75, 0.85, 0.95], [0.001, 0.005, 0.01, 0.025, 0.05]):
            total = sum(counts(decide(row, threshold, gap), truth) for row, truth in pairs)
            scores.append((metrics(total)[0], (weight, threshold, gap)))
    return max(x for x in scores if x[1][0] == 0)[1], max(scores)[1]


def main():
    ordered, blend = calibrate()
    print("Calibration optima (change weight, score threshold, minimum margin)")
    print("Pearson:", ordered, "  tuned blend:", blend)
    names = ["Lagged Pearson", "Tuned blend", "ActMatch"]
    results = np.zeros((len(GROUPS), len(names), 3), dtype=int)
    for i, group in enumerate(GROUPS):
        for j in range(12):
            trial = make_trial(10000 + 100 * i + j, group)
            for method, (w, s, g) in enumerate([ordered, blend]):
                answer = decide(pearson(trial.data, w), s, g)
                results[i, method] += counts(answer, trial.truth)
            results[i, 2] += counts(actmatch(trial.data), trial.truth)
    print(f"{'group':20} {'method':16}  hits errors supported precision recall")
    for group, group_results in zip([*GROUPS, "all"], [*results, results.sum(axis=0)], strict=True):
        for name, total in zip(names, group_results, strict=True):
            _, p, r = metrics(total)
            print(f"{group:20} {name:16}  {total[0]:4} {total[1]:6} {total[2]:9} {p:9.3f} {r:6.3f}")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
