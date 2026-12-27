"""Review a signed projection, then build episode-local relative action targets."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import warnings
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ._signals import MIN_EVIDENCE, MIN_MARGIN
from .audit import _over, scan
from .data import Recording, _names, load

SCHEMA = "actmatch/anchors/1"
MAX_TARGET_BYTES = 512 * 1024**2


class Refused(ValueError):
    """The observed evidence does not support exporting this layout."""


class RoundedCommandWarning(UserWarning):
    """A state exactly matches a reduced-precision command across an episode."""


@contextmanager
def _publish(path):
    """Never expose an incomplete output or overwrite an existing file."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            yield stream
            stream.close()
            os.link(tmp, dest)
        finally:
            stream.close()
            tmp.unlink(missing_ok=True)


@dataclass(frozen=True)
class Targets:
    """Row-aligned anchors and contiguous full action chunks beginning at starts."""

    anchors: np.ndarray
    targets: np.ndarray
    starts: np.ndarray
    episode: np.ndarray
    time: np.ndarray | None
    action_names: tuple[str, ...]
    state_names: tuple[str, ...]
    relative_mask: np.ndarray
    map_digest: str

    def restore(self) -> np.ndarray:
        """Recover the logged absolute action windows to numerical precision."""
        return self.targets + self.anchors[self.starts, None, :]

    def write(self, path: str | Path) -> None:
        """Store numeric and Unicode arrays without pickling."""
        entries = {k: v for k, v in vars(self).items() if v is not None}
        with _publish(path) as stream:
            np.savez(stream, **entries)


@dataclass(frozen=True)
class _Axis:
    state: int
    multiplier: float
    gain: float
    bias: float
    dispersion: float
    lag: int
    min_margin: float


def _multiplier(gain: float, angular: bool) -> float:
    # Invert only a *nominal* unit ratio. The measured gain includes dynamics,
    # so treating its arbitrary inverse as a unit conversion would change data.
    choices = (1.0, math.pi / 180, 180 / math.pi) if angular else (1.0,)
    for scale in choices:
        if not _over(abs(gain) * scale - 1, 0.15):
            return math.copysign(scale, gain)
    raise Refused("unsupported gain. Check units and use angular mode only for degrees/radians")


def _rounded_command(commanded: np.ndarray, observed: np.ndarray) -> str | None:
    """Look for reproducible formatting operations, not small tracking errors."""
    if len(commanded) < 32 or np.count_nonzero(commanded != observed) < 16:
        return None

    # Compare in command units. A small residual alone is normal for a good servo.
    def matches(candidate: np.ndarray) -> bool:
        return np.array_equal(candidate, observed) and np.unique(observed).size >= 16

    if np.max(np.abs(commanded)) <= np.finfo(np.float32).max:
        if matches(commanded.astype(np.float32).astype(np.float64)):
            return "float32"
    for digits in range(1, 7):
        rounded = np.round(commanded, digits)
        if matches(rounded):
            return f"rounded to {digits} decimal places"
    return None


def _link(m: dict, angular: bool, data: Recording) -> _Axis:
    reasons = m["unresolved"] + m["flags"]
    if reasons:
        raise Refused(", ".join(reasons))
    if m["relation"] != "value":
        raise Refused("need absolute positions, found " + m["relation"])
    if _over(m["bias"] / m["dispersion"], 0.2):
        raise Refused("large offset. Check zero conventions")
    scale = _multiplier(m["gain"], angular)
    for e in m["episodes"]:
        if e["score"] * math.copysign(1, scale) < MIN_EVIDENCE or e["index_margin"] < MIN_MARGIN:
            raise Refused(f"weak or ambiguous evidence in episode {e['episode']!r}")
        if e["gain"] is None or _over(e["gain"] * scale - 1, 0.15):
            raise Refused(f"unexpected scale in episode {e['episode']!r}")
    # A logged command can masquerade as telemetry after a converter flips
    # its sign or changes units. Require independent evidence in every episode.
    warning = None
    k = m["lag"]
    for episode in data.episodes:
        observed = episode.state[k:, m["state"]] * scale
        commanded = episode.action[: len(episode) - k, m["action"]]
        if np.allclose(commanded, observed, rtol=1e-12, atol=1e-12):
            raise Refused(f"aligned command copy in episode {episode.label!r}")
        if warning is None and (operation := _rounded_command(commanded, observed)):
            warning = (
                f"A{m['action']} state[{m['state']}] matches the command ({operation}) "
                f"at lag {k} in all {len(commanded)} aligned rows of episode {episode.label!r}. "
                "Check whether the recorder logged commands as feedback."
            )
    if warning is not None:
        warnings.warn(warning, RoundedCommandWarning, stacklevel=3)
    return _Axis(
        m["state"],
        scale,
        m["gain"],
        m["bias"],
        m["dispersion"],
        m["lag"],
        min(e["index_margin"] for e in m["episodes"]),
    )


def _digest(fields: dict) -> str:
    encoded = json.dumps(fields, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _recording(source, state_keys, action_key, interleave):
    if isinstance(source, Recording):
        return source
    return load(source, state_key=state_keys, action_key=action_key, interleave=interleave)


@dataclass(frozen=True)
class AnchorMap:
    """Reviewed rule for subtracting a current state from a chunk of joint targets.

    An axis set to None is an explicit request to retain absolute actions.
    The learned lag is a diagnostic only. Projection never looks ahead.
    """

    action_names: tuple[str, ...]
    state_names: tuple[str, ...]
    axes: tuple[_Axis | None, ...]
    period_s: float | None
    max_lag: int
    angular: bool
    state_keys: tuple[str, ...]
    action_key: str
    interleave: bool

    @classmethod
    def fit(
        cls,
        source: Recording | str | Path,
        *,
        absolute: Sequence[int] = (),
        angular: bool = False,
        max_lag: int = 8,
        state_key: str | Sequence[str] = "observation.state",
        action_key: str = "action",
        interleave: bool = False,
        review: str | Path | None = None,
    ) -> AnchorMap:
        """Propose a projection. Optional review path receives a local HTML preview."""
        keys = (state_key,) if isinstance(state_key, str) else tuple(state_key)
        if type(angular) is not bool or type(interleave) is not bool:
            raise ValueError("angular and interleave must be booleans")
        if isinstance(source, Recording) and (
            keys != ("observation.state",) or action_key != "action" or interleave
        ):
            raise ValueError("Column keys and interleaving require a Parquet path")
        data = _recording(source, keys, action_key, interleave)
        n = len(data.action_names)
        if (
            any(type(i) is not int or not 0 <= i < n for i in absolute)
            or len(set(absolute)) != len(absolute)
            or len(absolute) == n
        ):
            raise ValueError(
                "absolute needs distinct action indices and at least one relative axis"
            )
        audit = scan(data, max_lag=max_lag, preview=review is not None)
        report = audit.report
        if report["flags"]:
            # Do not compare dropped episodes against a lag they may not span.
            raise Refused(", ".join(report["flags"]) + ". Use actmatch scan for details")
        issues = []
        axes = []
        for i, m in enumerate(report["channels"]):
            if i in absolute:
                axes.append(None)
                continue
            try:
                axes.append(_link(m, angular, data))
            except Refused as exc:
                issues.append(f"A{i} {exc}")
        if issues:
            raise Refused(" | ".join(issues) + ". Use actmatch scan for details")
        plan = cls(
            data.action_names,
            data.state_names,
            tuple(axes),
            report["median_period_s"],
            max_lag,
            angular,
            keys,
            action_key,
            interleave,
        )
        if review is not None:
            from .output import render

            preview = render(audit, training=plan._preview(data))
            with _publish(review) as stream:
                stream.write(preview.encode())
        return plan

    def _preview(self, data: Recording) -> dict:
        """One real chunk for visual review, anchored at the first recorded row."""
        episode = data.episodes[0]
        raw = episode.state[0]
        axis = []
        for i, link in enumerate(self.axes):
            axis.append(
                {
                    "state": None if link is None else link.state,
                    "multiplier": None if link is None else link.multiplier,
                    "anchor": 0.0 if link is None else float(raw[link.state] * link.multiplier),
                    "prefix": float(raw[i]) if i < len(raw) else None,
                }
            )
        return {
            "episode": episode.label,
            "axes": axis,
            "actions": episode.action[:16].tolist(),
            "recipe": self._json(),
        }

    @property
    def mapping(self) -> tuple[int | None, ...]:
        return tuple(None if x is None else x.state for x in self.axes)

    @property
    def multipliers(self) -> tuple[float | None, ...]:
        return tuple(None if x is None else x.multiplier for x in self.axes)

    def _fields(self) -> dict:
        return {"schema": SCHEMA, **asdict(self)}

    @property
    def digest(self) -> str:
        return _digest(self._fields())

    def _json(self) -> str:
        fields = self._fields()
        return json.dumps({**fields, "sha256": _digest(fields)}, indent=2, allow_nan=False) + "\n"

    def write(self, path: str | Path) -> None:
        """Export an inspectable JSON recipe. The checksum catches accidental edits."""
        with _publish(path) as stream:
            stream.write(self._json().encode())

    @classmethod
    def read(cls, path: str | Path) -> AnchorMap:
        """Load a recipe. Applying it will independently rescan the complete input."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
            raise ValueError(f"Expected a {SCHEMA} map")
        if raw.pop("sha256", None) != _digest(raw):
            raise ValueError("Map checksum mismatch. Fit a new map instead of editing a recipe")
        del raw["schema"]
        try:
            for key in ("action_names", "state_names", "state_keys"):
                names = raw[key]
                if not isinstance(names, list) or not names:
                    raise ValueError("Invalid layout")
                raw[key] = _names(names, len(names), key)
            raw["axes"] = tuple(None if x is None else _Axis(**x) for x in raw["axes"])
            obj = cls(**raw)
            obj._validate()
            return obj
        except (TypeError, KeyError, ValueError, OverflowError) as exc:
            raise ValueError("Malformed anchor map") from exc

    def _validate(self):
        def number(x):
            return type(x) in (int, float) and math.isfinite(x)

        if (
            type(self.max_lag) is not int
            or not 0 <= self.max_lag <= 128
            or type(self.angular) is not bool
            or type(self.interleave) is not bool
            or not isinstance(self.action_key, str)
            or not self.action_key
            or (self.period_s is not None and (not number(self.period_s) or self.period_s <= 0))
            or len(self.axes) != len(self.action_names)
            or not any(self.axes)
        ):
            raise ValueError("Invalid anchor configuration")
        seen = set()
        for axis in self.axes:
            if axis is None:
                continue
            if (
                not isinstance(axis, _Axis)
                or type(axis.state) is not int
                or not 0 <= axis.state < len(self.state_names)
                or axis.state in seen
                or type(axis.lag) is not int
                or not 0 <= axis.lag <= max(0, self.max_lag - 1)
                or not all(number(x) for x in vars(axis).values())
                or axis.dispersion <= 0
                or axis.min_margin < MIN_MARGIN
                or axis.multiplier != _multiplier(axis.gain, self.angular)
                or _over(axis.bias / axis.dispersion, 0.2)
            ):
                raise ValueError("Invalid anchor axis")
            seen.add(axis.state)

    def _check(self, data: Recording):
        self._validate()
        if self.action_names != data.action_names or self.state_names != data.state_names:
            raise Refused("Channel names, order or dimension changed")
        current = AnchorMap.fit(
            data,
            angular=self.angular,
            max_lag=self.max_lag,
            absolute=[i for i, axis in enumerate(self.axes) if axis is None],
        )
        old, new = self.period_s, current.period_s
        if (old is None) != (new is None) or (old is not None and _over(new / old - 1, 0.05)):
            raise Refused("Sampling period changed or timestamp missing")
        for i, (a, b) in enumerate(zip(self.axes, current.axes, strict=True)):
            if a is None:
                continue
            if a.state != b.state or a.multiplier != b.multiplier:
                raise Refused(f"A{i} state index, sign or scale changed")
            if (
                abs(a.lag - b.lag) > 1
                or _over(b.gain / a.gain - 1, 0.15)
                or _over((b.bias - a.bias) / a.dispersion, 0.2)
            ):
                raise Refused(f"A{i} alignment, gain or offset changed")

    def apply(
        self, source: Recording | str | Path, *, horizon: int = 1, stride: int = 1
    ) -> Targets:
        """Re-check evidence and return full, unpadded chunks anchored at the first row."""
        if any(type(k) is not int or k < 1 for k in (horizon, stride)):
            raise ValueError("horizon and stride must be positive integers")
        data = _recording(source, self.state_keys, self.action_key, self.interleave)
        self._check(data)
        if any(len(e) < horizon for e in data.episodes):
            raise ValueError("horizon exceeds an episode length. Use a shorter horizon")
        n = sum(len(e) for e in data.episodes)
        count = sum(1 + (len(e) - horizon) // stride for e in data.episodes)
        if count * horizon * len(self.axes) * 8 > MAX_TARGET_BYTES:
            raise ValueError("Targets exceed 512 MiB. Increase stride or reduce horizon")
        anchors = np.zeros((n, len(self.axes)))
        labels = []
        starts = np.empty(count, dtype=np.int64)
        chunks = np.empty((count, horizon, len(self.axes)))
        mask = np.array([a is not None for a in self.axes])
        row = batch = 0
        for e in data.episodes:
            q = anchors[row : row + len(e)]
            for i, axis in enumerate(self.axes):
                if axis is not None:
                    q[:, i] = e.state[:, axis.state] * axis.multiplier
            windows = np.lib.stride_tricks.sliding_window_view(e.action, horizon, axis=0)
            step = min(stride, len(e))
            selected = windows[::step].swapaxes(1, 2)
            part = slice(batch, batch + len(selected))
            starts[part] = row + np.arange(len(selected)) * step
            np.subtract(selected, q[: len(windows) : step, None, :], out=chunks[part])
            labels.extend([e.label] * len(e))
            row += len(e)
            batch += len(selected)
        time = (
            None
            if data.episodes[0].time is None
            else np.concatenate([e.time for e in data.episodes])
        )
        return Targets(
            anchors,
            chunks,
            starts,
            np.asarray(labels),
            time,
            self.action_names,
            self.state_names,
            mask,
            self.digest,
        )
