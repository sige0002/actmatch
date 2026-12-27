"""Run the installed LeRobot processors on held-out ALOHA chunks.

This optional integration test needs a separate Python 3.12 environment with
lerobot==0.7.1. Neither torch nor lerobot is needed for the ActMatch CLI.
"""

from __future__ import annotations

import argparse
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from anchors import ABSOLUTE, HORIZON, SEEDS, STRIDE, TABLES, challenge, read
from lerobot.processor.relative_action_processor import to_absolute_actions, to_relative_actions

from actmatch import AnchorMap, Recording, Refused


def subset(eps):
    return Recording(
        np.vstack([e.action for e in eps]),
        np.vstack([e.state for e in eps]),
        time=np.concatenate([e.time for e in eps]),
        episode=np.repeat([e.label for e in eps], [len(e) for e in eps]),
    )


def check(data, truth, directory):
    # Calibration and application are disjoint. Each scan also does its own
    # internal 70/30 check. There is no choice of mapping on the final 30%.
    cut = len(data.episodes) * 7 // 10
    calibration, test = subset(data.episodes[:cut]), subset(data.episodes[cut:])
    plan = AnchorMap.fit(calibration, absolute=ABSOLUTE, angular=True)
    plan.write(directory / "projection.json")
    approved = AnchorMap.read(directory / "projection.json")
    batch = approved.apply(test, horizon=HORIZON, stride=STRIDE)
    batch.write(directory / "targets.npz")
    q = np.vstack([e.state[:, ::2] for e in truth.episodes[cut:]])
    action = np.vstack([e.action for e in test.episodes])
    state = np.vstack([e.state for e in test.episodes])
    with np.load(directory / "targets.npz", allow_pickle=False) as archive:
        starts = archive["starts"]
        anchors = torch.from_numpy(archive["anchors"][starts])
        actual = torch.from_numpy(archive["targets"])
        mask = archive["relative_mask"].tolist()
    assert mask == [i not in ABSOLUTE for i in range(14)]
    windows = torch.from_numpy(action[starts[:, None] + np.arange(HORIZON)])
    manual = to_relative_actions(windows, torch.from_numpy(q[starts]), mask)
    prefix = to_relative_actions(windows, torch.from_numpy(state[starts]), mask)
    auto = to_relative_actions(windows, anchors, mask)
    decoded = to_absolute_actions(actual, anchors, mask)
    # Test a tempting but insufficient sanity check. A wrong anchor used in
    # both directions also passes a round trip.
    raw_round_trip = to_absolute_actions(prefix, torch.from_numpy(state[starts]), mask)
    torch.testing.assert_close(decoded, windows, atol=1e-12, rtol=0)
    torch.testing.assert_close(raw_round_trip, windows, atol=1e-12, rtol=0)
    torch.testing.assert_close(manual, actual, atol=1e-12, rtol=0)
    torch.testing.assert_close(manual, auto, atol=1e-12, rtol=0)
    errors = int(torch.any(abs(prefix - manual) > 1e-6, dim=(1, 2)).sum())
    print(
        f"  first {cut} episodes → last {len(test.episodes)}: {len(starts)} chunks, "
        f"{errors} prefix errors, projected peak error {float(abs(auto - manual).max()):.3g}, "
        "both round trips passed"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="directory containing <task>.parquet files")
    parser.add_argument("--task", choices=TABLES, action="append")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(f"lerobot {version('lerobot')} torch {torch.__version__}, CPU float64")
    with tempfile.TemporaryDirectory() as temp:
        for task in args.task or TABLES:
            d = read(task, args.local or Path(temp), args.local is not None)
            for name, layout in (("interleaved", d), ("hidden", challenge(d, SEEDS[0])[0])):
                print(task, name, flush=True)
                with tempfile.TemporaryDirectory() as export:
                    try:
                        check(layout, d, Path(export))
                    except Refused as exc:
                        print("  REFUSED", exc)


if __name__ == "__main__":
    main()
