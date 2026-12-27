"""Run the native ActionABI CPU CLI and ActMatch against one public robot dataset.

No retargeting, control outputs or model downloads. The Parquet file remains local.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from actmatch import Recording, load, scan

REVISION = "b144896feb1f37398a862927b22cd3abdf005a6b"
URL = (
    "https://huggingface.co/datasets/lerobot/aloha_static_coffee/resolve/"
    + REVISION
    + "/data/chunk-000/file-000.parquet"
)
DIGEST = "ed62be90cd794f6672b26485be2b01af47409ba4cd31042fe261ddc79090bcc1"
MAX_LAG = 8


def get_log(path: Path):
    if not path.exists():
        print(f"Downloading {URL}")
        with urllib.request.urlopen(URL, timeout=60) as response:
            content = response.read(3_328_561)
        if hashlib.sha256(content).hexdigest() != DIGEST:
            raise ValueError("Download checksum mismatch")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as dest:
            dest.write(content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Input checksum mismatch")
    data = pq.read_table(
        path,
        columns=["episode_index", "timestamp", "action", "observation.state", "observation.effort"],
    )
    episodes, t, a, x, force = [np.array(col.to_pylist()) for col in data.columns]
    assert x.shape == (55000, 14)
    # Keep the original episode order and values. Interleave two *observed*
    # columns to emulate joint telemetry in a combined observation vector.
    wide = np.stack([x, force], axis=-1).reshape(len(x), -1)
    return a, x, wide, episodes, t


def cli(binary: Path, a, states, ids, t, folder: Path):
    n = a.shape[1]
    jsonl = folder / "trace.jsonl"
    with jsonl.open("w") as f:
        metadata = dict(
            record_type="metadata",
            schema_version="1.0",
            source_filename="file-000.parquet",
            source_sha256=DIGEST,
            extraction_date=datetime.date.today().isoformat(),
            state_columns=[f"column_{j}" for j in range(states.shape[1])],
            state_units=["unspecified"] * states.shape[1],
        )
        print(json.dumps(metadata), file=f)
        for i in range(len(ids)):
            sample = dict(
                record_type="sample",
                episode_id=int(ids[i]),
                t_ns=round(t[i] * 1e9),
                action=a[i].tolist(),
                state=states[i].tolist(),
            )
            print(json.dumps(sample), file=f)
    report = folder / "abi.json"
    cmd = [str(binary.resolve()), "infer", "--input", str(jsonl), "--output", str(report)]
    # Give ActionABI the correct ordered action columns, signs and target type.
    # It indexes the following step at lag_steps=0, so this covers offsets 1..8.
    for steps in range(MAX_LAG):
        file = folder / f"contract_{steps}.json"
        contract = dict(
            schema_version="1.0",
            target="absolute_position",
            space="joint",
            frame="unspecified",
            permutation=list(range(n)),
            sign=[1] * n,
            scale=[1.0] * n,
            lag_steps=steps,
            gripper_inverted=False,
        )
        file.write_text(json.dumps(contract))
        cmd += ["--contract", str(file)]
    result = subprocess.run(cmd, text=True, capture_output=True, cwd=folder, timeout=120)
    if states.shape[1] != n:
        error = "contract dimension must match state and action dimensions"
        if error not in result.stderr:
            raise RuntimeError(f"Unexpected ActionABI output: {result.stderr}")
        print("ActionABI, interleaved:", error)
        return None
    result.check_returncode()
    ranked = json.loads(report.read_text())
    assert ranked["split"]["heldout_episode_ids"] == list(range(35, 50))
    winner = ranked["ranked_hypotheses"][0]
    lag = winner["contract"]["lag_steps"] + 1
    print(
        "ActionABI, oracle projection:",
        ranked["build_revision"],
        "best shared offset",
        lag,
        f"held-out Huber loss {winner['score']['heldout_loss']:.8f}",
    )
    return lag


def mse(x, action, ids, offsets, normalize=False):
    # Common support across all methods. No difference in the number of evaluated rows.
    m = np.arange(9, len(x) - 8)
    m = m[(ids[m] >= 35) & (ids[m - 9] == ids[m + 8])]
    j = np.arange(x.shape[1])
    y = x[m[:, None] + np.asarray(offsets), j]
    error = y - action[m]
    if normalize:
        error /= np.std(x[ids < 35], axis=0)
    return float(np.mean(error**2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=Path(".actmatch/coffee.parquet"))
    parser.add_argument("--actionabi", type=Path, help="ActionABI 1.1.1 CLI to run alongside")
    args = parser.parse_args()
    a, x, wide, ids, t = get_log(args.parquet)
    lag = None
    if args.actionabi:
        with tempfile.TemporaryDirectory() as folder:
            cli(args.actionabi, a, wide, ids, t, Path(folder))
            lag = cli(args.actionabi, a, x, ids, t, Path(folder))
    target = list(range(0, 28, 2))
    generated = load(
        args.parquet, state_key=["observation.state", "observation.effort"], interleave=True
    )
    np.testing.assert_array_equal(np.vstack([e.state for e in generated.episodes]), wide)
    result = scan(generated, preview=False)
    print("ActMatch, interleaved:", result.mapping)
    print(
        "Index agreements / 14:", sum(i == j for i, j in zip(result.mapping, target, strict=True))
    )
    print(
        "Review:",
        [
            (m["action"], e["episode"], e["flags"])
            for m in result.report["channels"]
            for e in m["episodes"]
            if e["flags"]
        ],
    )
    if result.mapping == target:
        offsets = [m["lag"] for m in result.report["channels"]]
        print("Offsets from earlier episodes:", offsets)
        # Evaluate unmodified command vs state for *both* methods. A lower error
        # cannot establish the actual underlying control delays.
        rmse = [np.sqrt(mse(x, a, ids, i)) for i in range(1, MAX_LAG + 1)]
        if lag is not None:
            print(f"ActionABI shared lag raw RMSE: {rmse[lag - 1]:.8f}")
        print(f"Oracle best shared lag raw RMSE: {min(rmse):.8f}")
        print(f"ActMatch per-axis raw RMSE: {np.sqrt(mse(x, a, ids, offsets)):.8f}")
        normalized = [np.sqrt(mse(x, a, ids, k, normalize=True)) for k in range(1, MAX_LAG + 1)]
        if lag is not None:
            print(f"ActionABI shared lag NRMSE: {normalized[lag - 1]:.8f}")
        print(f"Oracle best shared lag NRMSE: {min(normalized):.8f}")
        print(f"ActMatch per-axis NRMSE: {np.sqrt(mse(x, a, ids, offsets, normalize=True)):.8f}")
    # Exercise a realistic conversion regression on a *copy* of the public log.
    altered = a.copy()
    expected = set()
    for ep in (36, 43):
        rows = ids == ep
        altered[rows] = np.roll(a[rows], 7, axis=1)
        expected.update((ep, j, "state_changed") for j in range(14))
    for ep, j, factor, flag in [(39, 9, -1, "sign_changed"), (48, 1, 180 / np.pi, "gain_changed")]:
        altered[ids == ep, j] *= factor
        expected.add((ep, j, flag))
    replay = scan(Recording(altered, wide, episode=ids, time=t), preview=False)
    found = {
        (int(e["episode"]), m["action"], flag)
        for m in replay.report["channels"]
        for e in m["episodes"]
        for flag in e["flags"]
        if int(e["episode"]) >= 35
    }
    print(
        "Planted episode/action/flag combinations:",
        f"{len(found & expected)}/{len(expected)} found, {len(found - expected)} extra on holdout",
    )
    if expected - found:
        print("Missed", sorted(expected - found))
    if found - expected:
        print("Extra", sorted(found - expected))


if __name__ == "__main__":
    main()
