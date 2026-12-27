"""Local numerical logs. Never decode images or run dataset code."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Episode:
    label: str
    action: np.ndarray
    state: np.ndarray
    time: np.ndarray | None

    def __len__(self) -> int:
        return len(self.action)


def _array(x, what: str, ndim: int) -> np.ndarray:
    if not isinstance(x, np.ndarray):
        raw = np.asarray(x, dtype=object)
        if any(isinstance(value, (bool, np.bool_)) for value in raw.flat):
            raise ValueError(f"{what} needs numeric entries without booleans")
    array = np.asarray(x)
    if array.dtype.kind not in "fiu" or array.ndim != ndim or not array.size:
        raise ValueError(f"{what} needs a nonempty, {ndim}D numeric array")
    array = np.array(array, dtype=np.float64, copy=True)
    if not np.isfinite(array).all():
        raise ValueError(f"{what} contains missing or non-finite values")
    if np.max(np.abs(array)) > 1e50:
        raise ValueError(f"{what} magnitude too large, rescale before scanning")
    array.setflags(write=False)
    return array


def _names(names: Sequence[str] | None, n: int, base: str) -> tuple[str, ...]:
    if names is None:
        return tuple(f"{base}[{i}]" for i in range(n))
    if (
        isinstance(names, str)
        or len(names) != n
        or any(not isinstance(s, str) or not s.strip() for s in names)
        or len(set(names)) != n
    ):
        raise ValueError(f"Expected {n} distinct nonempty names for {base}")
    return tuple(names)


@dataclass(frozen=True, init=False)
class Recording:
    """Aligned rows, with sample times in seconds and contiguous episode labels."""

    episodes: tuple[Episode, ...]
    action_names: tuple[str, ...]
    state_names: tuple[str, ...]
    source: str
    episode_limit: int | None

    def __init__(
        self,
        action,
        state,
        *,
        episode=None,
        time=None,
        action_names: Sequence[str] | None = None,
        state_names: Sequence[str] | None = None,
        source: str = "arrays",
        episode_limit: int | None = None,
    ):
        a = _array(action, "action", 2)
        x = _array(state, "state", 2)
        if len(a) != len(x):
            raise ValueError("action and state need the same number of rows")
        t = None if time is None else _array(time, "time", 1)
        if t is not None and len(t) != len(a):
            raise ValueError("time should have one value per row")
        ids = np.zeros(len(a), dtype=int) if episode is None else np.asarray(episode)
        if ids.shape != (len(a),) or ids.dtype.kind not in "iuUSO":
            raise ValueError("episode needs one string or integer label per row")
        if ids.dtype.kind == "O" and any(
            not isinstance(k, (int, str, np.integer)) or isinstance(k, bool) for k in ids
        ):
            raise ValueError("episode labels must be integers or strings")
        boundaries = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(a)]
        parts = []
        seen = set()
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
            label = str(ids[start])
            if not label.strip() or label in seen:
                raise ValueError(f"Episode labels must be nonempty and contiguous, got {label!r}")
            seen.add(label)
            clock = None if t is None else t[start:stop]
            if clock is not None and np.any(np.diff(clock) < 1e-10):
                raise ValueError(
                    f"Expected strictly increasing time in seconds in episode {label!r}"
                )
            parts.append(Episode(label, a[start:stop], x[start:stop], clock))
        object.__setattr__(self, "episodes", tuple(parts))
        object.__setattr__(self, "action_names", _names(action_names, a.shape[1], "action"))
        object.__setattr__(self, "state_names", _names(state_names, x.shape[1], "state"))
        object.__setattr__(self, "source", str(source))
        object.__setattr__(self, "episode_limit", episode_limit)


def _validate_frame(frame, episode) -> None:
    index = np.asarray(frame)
    ids = np.asarray(episode)
    if index.ndim != 1 or index.dtype.kind not in "iu" or index.shape != ids.shape:
        raise ValueError("frame_index must contain integers")
    if np.any((ids[1:] == ids[:-1]) & (np.diff(index.astype(np.int64)) != 1)):
        raise ValueError("frame_index is repeated, out of order or skips a frame inside an episode")


def _csv(path: Path, limit: int | None) -> Recording:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = csv.reader(file, strict=True)
        fields = next(rows, None)
        if not fields or any(not key for key in fields) or len(fields) != len(set(fields)):
            raise ValueError("Expected a CSV header with distinct nonempty columns")

        def select(*aliases):
            found = [fields.index(key) for key in aliases if key in fields]
            if len(found) > 1:
                raise ValueError(f"Ambiguous CSV columns {aliases}")
            return found[0] if found else None

        def vector(*prefixes):
            return [
                (i, key.removeprefix(p))
                for i, key in enumerate(fields)
                for p in prefixes
                if key.startswith(p)
            ]

        ai = vector("action.")
        xi = vector("state.", "observation.state.")
        if not ai or not xi:
            raise ValueError("CSV needs action.<name> and state.<name> numeric columns")
        ti = select("time", "timestamp", "time_s")
        ei = select("episode", "episode_index")
        fi = select("frame_index")
        a, x, t, e, frames = [], [], [], [], []
        runs = 0
        for rownum, row in enumerate(rows, 2):
            if len(row) != len(fields):
                raise ValueError(f"Wrong field count on CSV line {rownum}")
            label = row[ei] if ei is not None else "0"
            if not e or label != e[-1]:
                runs += 1
                if limit is not None and runs > limit:
                    break
            try:
                a.append([float(row[j]) for j, _ in ai])
                x.append([float(row[j]) for j, _ in xi])
                if ti is not None:
                    t.append(float(row[ti]))
                if fi is not None:
                    frames.append(int(row[fi]))
                e.append(label)
            except ValueError as exc:
                raise ValueError(f"Bad number on CSV line {rownum}") from exc
    if frames:
        _validate_frame(frames, e)
    return Recording(
        a,
        x,
        time=t or None,
        episode=e,
        action_names=[s for _, s in ai],
        state_names=[s for _, s in xi],
        source=path.name,
        episode_limit=limit,
    )


def _feature_names(info: dict, key: str):
    names = info.get("features", {}).get(key, {}).get("names")
    if isinstance(names, dict):
        if len(names) != 1:
            return None
        names = next(iter(names.values()))
    return names


def _parquet(
    paths: Iterable[Path],
    root: Path,
    state_keys: list[str],
    action_key: str,
    limit: int | None,
    interleave: bool,
) -> Recording:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError("For LeRobot logs install actmatch[parquet]") from exc

    vectors = [action_key, *state_keys]
    if (
        not state_keys
        or any(not isinstance(s, str) or not s for s in vectors)
        or len(set(vectors)) != len(vectors)
        or set(vectors).intersection(("episode_index", "timestamp", "frame_index"))
    ):
        raise ValueError("State and action column names must be distinct, nonempty vector keys")
    if interleave and len(state_keys) < 2:
        raise ValueError("Use --interleave with at least two --state-key fields")
    meta_path = root / "meta/info.json"
    info = {}
    if meta_path.is_file():
        info = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(info, dict) or not isinstance(info.get("features", {}), dict):
            raise ValueError("Unexpected LeRobot info.json")
        for key in vectors:
            if not isinstance(info.get("features", {}).get(key, {}), dict):
                raise ValueError(f"Unexpected metadata for {key}")
    expected = None
    widths = None
    n_files = 0
    runs = 0
    previous = None
    enough = False
    a, x, times, episodes, frames = [], [], [], [], []
    for path in paths:
        if enough:
            break
        n_files += 1
        with pq.ParquetFile(path) as dataset:
            fields = dataset.schema_arrow.names
            if any(fields.count(key) != 1 for key in vectors):
                raise ValueError(f"Expected {vectors} in {path.name}")
            extras = [key for key in ("timestamp", "episode_index", "frame_index") if key in fields]
            if expected is not None and expected != extras:
                raise ValueError("Inconsistent timestamp, episode or frame_index columns")
            expected = extras
            if n_files > 1 and "episode_index" not in fields:
                raise ValueError("Reading multiple Parquet files requires episode_index")
            for batch in dataset.iter_batches(
                batch_size=65536, columns=[*vectors, *extras], use_threads=False
            ):
                if limit is not None and "episode_index" in extras and batch.num_rows:
                    col_ids = batch.column(len(vectors) + extras.index("episode_index")).to_numpy(
                        zero_copy_only=False
                    )
                    starts = np.flatnonzero(
                        np.r_[
                            previous is None or previous != col_ids[0], col_ids[1:] != col_ids[:-1]
                        ]
                    )
                    previous = col_ids[-1]
                    if runs + len(starts) > limit:
                        enough = True
                        batch = batch.slice(0, int(starts[limit - runs]))
                        if not batch.num_rows:
                            break
                    runs += len(starts)
                a.append(np.asarray(batch.column(0).to_pylist()))
                blocks = [np.asarray(batch.column(i).to_pylist()) for i in range(1, len(vectors))]
                if any(
                    block.ndim != 2 or block.shape[1] == 0 or block.dtype.kind not in "fiu"
                    for block in blocks
                ):
                    raise ValueError("Each state field must have equal-length numeric vectors")
                sizes = [block.shape[1] for block in blocks]
                if widths is not None and widths != sizes:
                    raise ValueError("State vector widths changed between batches")
                widths = sizes
                if interleave:
                    if len(set(sizes)) > 1:
                        raise ValueError("Interleaving requires equal state field widths")
                    x.append(np.stack(blocks, axis=2).reshape(batch.num_rows, -1))
                else:
                    x.append(np.concatenate(blocks, axis=1))
                for idx, key in enumerate(extras, len(vectors)):
                    col = batch.column(idx)
                    if col.null_count:
                        raise ValueError(f"Nulls in {key}")
                    out = {"timestamp": times, "episode_index": episodes, "frame_index": frames}[
                        key
                    ]
                    out.append(col.to_numpy(zero_copy_only=False))
                if enough:
                    break
    if not a:
        raise ValueError("No Parquet samples")
    if len(state_keys) == 1:
        labels = _feature_names(info, state_keys[0])
    else:
        groups = []
        for key, width in zip(state_keys, widths, strict=True):
            source = _feature_names(info, key)
            values = _names(source, width, key)
            if key != "observation.state" and source is not None:
                values = [f"{key}.{v}" for v in values]
            groups.append(values)
        labels = (
            [s for pair in zip(*groups, strict=True) for s in pair]
            if interleave
            else [s for group in groups for s in group]
        )
    ids = np.concatenate(episodes) if episodes else None
    if frames:
        frame = np.concatenate(frames)
        _validate_frame(frame, np.zeros_like(frame) if ids is None else ids)
    return Recording(
        np.concatenate(a),
        np.concatenate(x),
        episode=ids,
        time=np.concatenate(times) if times else None,
        source=root.name,
        action_names=_feature_names(info, action_key),
        state_names=labels,
        episode_limit=limit,
    )


def _hdf5(paths: Sequence[Path], root: Path, limit: int | None) -> Recording:
    try:
        import h5py
    except ImportError as exc:
        raise ValueError("For ALOHA HDF5 files install actmatch[hdf5]") from exc
    a, x, ids = [], [], []
    for path in paths[:limit]:
        with h5py.File(path, "r") as f:
            if "action" not in f or "observations/qpos" not in f:
                raise ValueError(f"{path.name} needs /action and /observations/qpos")
            action = f["action"][...]
            state = f["observations/qpos"][...]
            if not action.ndim or not state.ndim or len(action) != len(state) or not len(action):
                raise ValueError(f"Empty or mismatched rows in {path.name}")
            a.append(action)
            x.append(state)
            ids.extend([path.name] * len(action))
    return Recording(
        np.concatenate(a), np.concatenate(x), episode=ids, source=root.name, episode_limit=limit
    )


def load(
    path: str | Path,
    *,
    state_key: str | Sequence[str] = "observation.state",
    interleave: bool = False,
    action_key="action",
    max_episodes: int | None = None,
) -> Recording:
    """Load CSV, LeRobot Parquet or one or more ALOHA HDF5 episodes from disk."""
    if max_episodes is not None and (type(max_episodes) is not int or max_episodes < 1):
        raise ValueError("max_episodes must be a positive integer")
    keys = [state_key] if isinstance(state_key, str) else list(state_key)
    parquet_options = interleave or keys != ["observation.state"] or action_key != "action"
    path = Path(path).resolve()
    if path.is_dir():
        root = path / "data" if (path / "data").is_dir() else path
        files = sorted(root.rglob("*.parquet"))
        hdf = sorted([*path.glob("*.hdf5"), *path.glob("*.h5")])
        if files and hdf:
            raise ValueError("Ambiguous folder. Choose Parquet or HDF5 inputs separately")
        if files:
            return _parquet(files, path, keys, action_key, max_episodes, interleave)
        if hdf:
            if parquet_options:
                raise ValueError("Column keys and interleave are for Parquet only")
            return _hdf5(hdf, path, max_episodes)
        raise ValueError("Folder needs data/**/*.parquet or ALOHA *.hdf5 files")
    if not path.is_file():
        raise ValueError(f"Input not found: {path}")
    if parquet_options and path.suffix.lower() != ".parquet":
        raise ValueError("Column keys and interleave are for Parquet only")
    if path.suffix.lower() == ".csv":
        return _csv(path, max_episodes)
    if path.suffix.lower() == ".parquet":
        return _parquet([path], path, keys, action_key, max_episodes, interleave)
    if path.suffix.lower() in (".hdf5", ".h5"):
        return _hdf5([path], path, max_episodes)
    raise ValueError("Expected CSV, LeRobot Parquet or ALOHA HDF5")
