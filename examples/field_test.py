"""Blind column-order challenge on public LeRobot tables.

Optional network access. --local reads a directory of previously downloaded,
digest-checked files called openarm.parquet, aloha.parquet, etc.
"""

from __future__ import annotations

import argparse
import hashlib
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from actmatch import Recording, load, scan


@dataclass(frozen=True)
class Source:
    name: str
    dataset: str
    revision: str
    size: int
    digest: str


SOURCES = (
    Source(
        "openarm",
        "anvil-robotics/openarm-pick-and-place-ikea-red-block",
        "1e79c38034872b73e29fc033654d0bb21705a879",
        9206412,
        "e039432c69a0fabfee5c8f068d9ea32e9ed85d7bd1e1a9dfe4a05c9ea7743453",
    ),
    Source(
        "aloha",
        "lerobot/aloha_mobile_cabinet",
        "7a752b39f7e69de7e38aee485a6bab07528a061a",
        9040158,
        "a3409d3282b2cf9a94d32b301756fbd15dca5862cc1c32973c7316dd8853c57a",
    ),
    Source(
        "so101",
        "lerobot/svla_so101_pickplace",
        "f641879e22172be7e8161d5e6c1503c2d2feb657",
        369943,
        "579ad57e2454359fa9f2c0e83525991bd2e0305b7b2914d0b1181da3c6ad9949",
    ),
    Source(
        "sim",
        "enactic/openarm-2-cell-pick_up_cube_mujoco-lerobot",
        "c37b77992de5004bf0f6f582cbe2e369fc8f9fe4",
        1075141,
        "e03742cc5ca55a429a2d16f8ed6d97872311b704e27468ddf7d16f1340d8cf3e",
    ),
)


def read(source: Source, local: Path | None, tmp: Path) -> Recording:
    path = (local or tmp) / f"{source.name}.parquet"
    if local is None:
        url = (
            f"https://huggingface.co/datasets/{source.dataset}/resolve/"
            f"{source.revision}/data/chunk-000/file-000.parquet"
        )
        with urllib.request.urlopen(url, timeout=90) as response:
            path.write_bytes(response.read(source.size + 1))
    if (
        path.stat().st_size != source.size
        or hashlib.sha256(path.read_bytes()).hexdigest() != source.digest
    ):
        raise ValueError(f"Unexpected data for {source.name}, check revision and SHA-256")
    return load(path)


def challenge(d: Recording, seed: int, duplicate: bool):
    rng = np.random.default_rng(seed)
    # Shuffle positions together with their first differences. Each difference
    # starts at zero in its own episode. Actions stay in the original order.
    a = np.vstack([e.action for e in d.episodes])
    q = np.vstack([e.state for e in d.episodes])
    n = a.shape[1]
    assert n == q.shape[1]
    sign = np.ones(n)
    sign[rng.permutation(n)[: n // 2]] = -1
    scales = np.resize([1.0, 180 / np.pi, np.pi / 180], n)
    rng.shuffle(scales)
    states = q * sign * scales + rng.normal(size=n)
    delta = np.vstack([np.diff(e.state, axis=0, prepend=e.state[:1]) for e in d.episodes])
    wide = np.column_stack([states, delta])
    if duplicate:
        wide = np.column_stack([wide, states[:, 0]])
    order = rng.permutation(wide.shape[1])
    blinded = Recording(
        a,
        wide[:, order],
        episode=np.repeat(np.arange(len(d.episodes)), [len(e) for e in d.episodes]),
        time=np.concatenate([e.time for e in d.episodes]),
    )
    return blinded, np.argsort(order)[:n], sign


def score(d: Recording, truth, sign, duplicate=False) -> str:
    result = scan(d, preview=False)
    correct = wrong = abstain = 0
    for i, channel in enumerate(result.report["channels"]):
        chosen = channel["state"]
        if duplicate and i == 0:
            continue
        if chosen is None:
            abstain += 1
        elif chosen == truth[i] and np.sign(channel["gain"]) == sign[i]:
            correct += 1
        else:
            wrong += 1
    if duplicate:
        print("  duplicated axis 0:", "abstained" if result.mapping[0] is None else "answered")
    return f"{correct}/{wrong}/{abstain}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="directory of pinned Parquet shards")
    parser.add_argument("--seed", type=int, default=7719)
    args = parser.parse_args()
    print("Correct (state and sign) / wrong / abstained")
    with tempfile.TemporaryDirectory() as directory:
        for source in SOURCES:
            d = read(source, args.local, Path(directory))
            n = len(d.action_names)
            print(
                f"{source.name}: {len(d.episodes)} episodes, {sum(map(len, d.episodes))} rows, {n} axes"
            )
            print("  original order:", score(d, np.arange(n), np.ones(n)))
            print("  hidden order:", score(*challenge(d, args.seed, False)))
            print("  other axes:", score(*challenge(d, args.seed, True), duplicate=True))


if __name__ == "__main__":
    main()
