"""Deterministic two-arm example, entirely synthetic."""

from __future__ import annotations

import csv
import io

import numpy as np

from .data import Recording


def example(*, clean: bool = False) -> Recording:
    """Six actions, twelve state columns, and three episode-level faults."""
    rng = np.random.default_rng(41)
    labels = [
        f"{side}.{joint}" for side in ("left", "right") for joint in ("base", "elbow", "grip")
    ]
    names = [name + suffix for name in labels for suffix in ("", ".effort")]
    gains = [1.0, np.pi / 180, 1.0, 1.0, -1.0, 1.0]
    alignment = [4, 3, 2, 5, 3, 2]
    n = 260
    time = np.arange(n) / 50
    actions, states = [], []
    for ep in range(12):
        t = np.arange(n + 6)[:, None] / 50
        pos = sum(
            rng.uniform(0.15, 0.6, 6)
            * np.sin(t * rng.uniform(2, 12, 6) + rng.uniform(-np.pi, np.pi, 6))
            for _ in range(4)
        )
        pos[:, (2, 5)] = 1 / (1 + np.exp(-3 * pos[:, (2, 5)]))
        state = np.empty((n, 12))
        state[:, ::2] = pos[:n] + rng.normal(0, 0.002, (n, 6))
        state[:, 1::2] = rng.normal(size=(n, 6)) + 0.5 * pos[:n]
        action = np.column_stack(
            [
                (pos[k : k + n, j] + rng.normal(0, 0.003, n)) / gains[j]
                for j, k in enumerate(alignment)
            ]
        )
        if not clean:
            if ep in (8, 9):
                action[:, [0, 3]] = action[:, [3, 0]]
            if ep == 10:
                action[:, 4] *= -1
        actions.append(action)
        states.append(state)
    return Recording(
        np.concatenate(actions),
        np.concatenate(states),
        time=np.tile(time, 12),
        episode=np.repeat(np.arange(12), n),
        action_names=labels,
        state_names=names,
        source="two-arms.csv",
    )


def csv_text(data: Recording) -> str:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "episode",
            "timestamp",
            *("action." + s for s in data.action_names),
            *("state." + s for s in data.state_names),
        ]
    )
    for e in data.episodes:
        for i, (a, x) in enumerate(zip(e.action, e.state, strict=True)):
            writer.writerow([e.label, e.time[i], *a, *x])
    return stream.getvalue()
