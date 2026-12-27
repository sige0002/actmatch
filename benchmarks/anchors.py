"""Run the held-layout challenge and verify complete relative targets on public ALOHA data.

The first three tasks are new to the benchmark. Cabinet and coffee were measured
in v0.1. Only numerical Parquet tables are used, with SHA-256 checked before reading.
"""

from __future__ import annotations

import argparse
import hashlib
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from association import decide, pearson

from actmatch import AnchorMap, Recording, Refused, load, scan

# Task, Hub revision, file bytes, SHA-256. No sensor data is vendored.
TABLES = {
    "chair": (
        "95a969f868bd2179b36dc7a2721697cd49455530",
        7485926,
        "f86a4af1cb5dcb6e22f6988875e2312254b460b5fa2c111ceced76261861468b",
    ),
    "elevator": (
        "015f899eb28089c3b9d0328345875e89157471f5",
        2408188,
        "4bebe07543d1aeb6cf3afb1d21b432a3aef59d1714db4a3070660b283a5937b7",
    ),
    "shrimp": (
        "6e828202059d2cc204b61ff968c232d202127a34",
        4349211,
        "17506c513d4fa19534c66ed3facef5ffb6b1841b9b260ad8722cc41f8378a2c0",
    ),
    "cabinet": (
        "7a752b39f7e69de7e38aee485a6bab07528a061a",
        9040158,
        "a3409d3282b2cf9a94d32b301756fbd15dca5862cc1c32973c7316dd8853c57a",
    ),
    "coffee": (
        "b144896feb1f37398a862927b22cd3abdf005a6b",
        3328560,
        "ed62be90cd794f6672b26485be2b01af47409ba4cd31042fe261ddc79090bcc1",
    ),
}
SEEDS = (715, 716, 717)
ABSOLUTE = (6, 13)
JOINTS = [i for i in range(14) if i not in ABSOLUTE]
# Winners from association.py on the separate synthetic calibration suite.
BASELINES = {"level": (0.0, 0.95, 0.001), "change": (1.0, 0.95, 0.01)}
HORIZON, STRIDE = 16, 4


def read(task: str, directory: Path, local: bool):
    revision, size, digest = TABLES[task]
    path = directory / f"{task}.parquet"
    if not local:
        label = f"mobile_{task}" if task != "coffee" else "static_coffee"
        url = f"https://huggingface.co/datasets/lerobot/aloha_{label}/resolve/{revision}"
        with urllib.request.urlopen(url + "/data/chunk-000/file-000.parquet", timeout=90) as stream:
            path.write_bytes(stream.read(size + 1))
    if path.stat().st_size != size or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Invalid checksum for {path.name}")
    return load(path, state_key=["observation.state", "observation.effort"], interleave=True)


def challenge(data, seed):
    rng = np.random.default_rng(seed)
    q = np.vstack([e.state for e in data.episodes])
    truth = q[:, ::2].copy()
    truth[:, ABSOLUTE] = 0
    signs = np.ones(14)
    signs[rng.permutation(14)[:7]] = -1
    factor = signs * rng.permutation(np.resize([1.0, 180 / np.pi, np.pi / 180], 14))
    q[:, ::2] *= factor
    order = rng.permutation(28)
    columns = np.argsort(order)[::2]
    data = Recording(
        np.vstack([e.action for e in data.episodes]),
        q[:, order],
        time=np.concatenate([e.time for e in data.episodes]),
        episode=np.repeat(np.arange(len(data.episodes)), [len(e) for e in data.episodes]),
    )
    expected = [(j, int(s), "value") for j, s in zip(columns, signs, strict=True)]
    return data, expected, truth, int(np.argsort(order)[1])


def predict(d, method):
    if method == "ActMatch":
        rows = scan(d, preview=False).report["channels"]
        return [
            None if m["state"] is None else (m["state"], int(np.sign(m["gain"])), m["relation"])
            for m in rows
        ]
    guarded = method.endswith("+local")
    weight, threshold, margin = BASELINES[method.split("+")[0]]
    scores = pearson(d, weight, radius=8, every_episode=guarded)
    return decide(scores, threshold, margin)


def counts(predicted, expected):
    correct = sum(predicted[i] == expected[i] for i in JOINTS)
    missing = sum(predicted[i] is None for i in JOINTS)
    return np.array([correct, len(JOINTS) - correct - missing, missing])


def changed(d, fault, pos, other, axis):
    # Only the last episode changes. The majority still supports the old map.
    states = np.vstack([e.state for e in d.episodes])
    tail = states[-len(d.episodes[-1]) :]
    if fault == "duplicate":
        tail[:, other] = tail[:, pos]
    elif fault == "sign":
        tail[:, pos] *= -1
    elif fault == "scale":
        tail[:, pos] *= 2
    elif fault == "offset":
        tail[:, pos] += np.std(states[:, pos])
    elif fault == "copy":
        # Mimic a logger publishing the command in place of its feedback,
        # preserving the sign, unit convention and estimated response lag.
        k = axis.lag
        tail[k:, pos] = d.episodes[-1].action[: len(tail) - k, 0] / axis.multiplier
    else:
        raise ValueError(fault)
    return Recording(
        np.vstack([e.action for e in d.episodes]),
        states,
        time=np.concatenate([e.time for e in d.episodes]),
        episode=np.repeat(np.arange(len(d.episodes)), [len(e) for e in d.episodes]),
    )


def test_targets(d, recipe, expected, truth):
    # A mathematical round trip alone can conceal an incorrect anchor. Independently
    # reconstruct the intended labels from the *unshuffled* original position rows.
    clock = time.perf_counter()
    b = recipe.apply(d, horizon=HORIZON, stride=STRIDE)
    elapsed = time.perf_counter() - clock
    assert all(recipe.mapping[i] == expected[i][0] for i in JOINTS)
    a = np.vstack([e.action for e in d.episodes])
    starts, offset = [], 0
    for e in d.episodes:
        starts.extend(range(offset, offset + len(e) - HORIZON + 1, STRIDE))
        offset += len(e)
    np.testing.assert_array_equal(b.starts, starts)
    np.testing.assert_allclose(b.anchors, truth, atol=1e-12, rtol=0)
    peak = 0.0
    for j in range(HORIZON):
        correct = a[b.starts + j] - truth[b.starts]
        peak = max(peak, float(np.max(np.abs(correct - b.targets[:, j]))))
        np.testing.assert_allclose(correct, b.targets[:, j], atol=1e-12, rtol=0)
    return len(starts), peak, elapsed


def run(task, data, summaries, times):
    raw = np.vstack([e.state for e in data.episodes])
    mismatch = np.any(abs(raw[:, JOINTS] - raw[:, ::2][:, JOINTS]) > 1e-6, axis=1)
    print(f"{task}: rows={len(raw)} episodes={len(data.episodes)} prefix wrong={mismatch.sum()}")
    for seed in SEEDS:
        d, truth, q, extra = challenge(data, seed)
        guesses = {}
        for method in ("level", "change", "level+local", "ActMatch"):
            start = time.perf_counter()
            guesses[method] = predict(d, method)
            elapsed = time.perf_counter() - start
            times.setdefault(method, []).append(elapsed)
            tally = counts(guesses[method], truth)
            summaries.setdefault(method, np.zeros(3, dtype=int))[:] += tally
            print(
                f"  seed={seed} {method:12} correct/wrong/withheld={tally.tolist()} {elapsed:.3f}s"
            )
        try:
            before = time.perf_counter()
            recipe = AnchorMap.fit(d, absolute=ABSOLUTE, angular=True)
            t1 = time.perf_counter()
            chunks, peak, elapsed = test_targets(d, recipe, truth, q)
            print(
                f"  EXPORTED {chunks} chunks max error {peak:.3g}, map {t1 - before:.3f}s apply {elapsed:.3f}s"
            )
        except Refused as exc:
            print(f"  REFUSED {exc}")
            continue
        if seed != SEEDS[0]:
            continue
        for fault in ("sign", "duplicate", "scale", "offset", "copy"):
            mutation = changed(d, fault, truth[0][0], extra, recipe.axes[0])
            controls = []
            for method in ("level", "change", "level+local"):
                if any(guesses[method][i] is None for i in JOINTS):
                    verdict = "no clean mapping"
                else:
                    new = predict(mutation, method)
                    verdict = (
                        "blocked" if any(new[i] != guesses[method][i] for i in JOINTS) else "missed"
                    )
                controls.append(f"{method} {verdict}")
            try:
                recipe.apply(mutation, horizon=HORIZON, stride=STRIDE)
            except Refused as exc:
                print(f"  {fault}: {', '.join(controls)}, ActMatch blocked ({exc})")
            else:
                raise AssertionError(f"unexpected export on {fault}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="directory containing <task>.parquet files")
    parser.add_argument("--task", choices=TABLES, action="append")
    args = parser.parse_args()
    totals, times = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for task in args.task or TABLES:
            data = read(task, args.local or Path(tmp), args.local is not None)
            run(task, data, totals, times)
    for method, summary in totals.items():
        print(f"{method}: {summary.tolist()} median {np.median(times[method]):.3f}s")


if __name__ == "__main__":
    main()
