"""Episode-local, dimensionless evidence for rectangular channel matching."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import linear_sum_assignment

from .data import Episode, Recording

# All lags and transforms use the very same action rows in an episode.
MIN_OVERLAP = 20
MIN_EVIDENCE = 0.75
MIN_MARGIN = 0.025
MIN_SUPPORT = 0.5
LAG_TIE = 0.003


def _portion(e: Episode, where: slice, name: str) -> Episode:
    return Episode(name, e.action[where], e.state[where], None if e.time is None else e.time[where])


@dataclass(frozen=True)
class Design:
    episodes: tuple[Episode, ...]
    dropped: list[str]
    single: bool
    train_n: int
    radius: int
    kinds: tuple[str, ...]
    seconds: float | None
    timing_spread: float | None
    max_gap: float | None

    @property
    def lags(self) -> range:
        return range(-self.radius, self.radius + 1)


def prepare(data: Recording, radius: int) -> Design:
    if type(radius) is not int or not 0 <= radius <= 128:
        raise ValueError("max_lag must be an integer in [0, 128]")
    need = 2 * radius + 1 + MIN_OVERLAP
    dropped = [e.label for e in data.episodes if len(e) < need]
    episodes = tuple(e for e in data.episodes if len(e) >= need)
    if not episodes:
        raise ValueError(f"Need episodes of at least {need} rows. Try reducing max_lag")
    # A single recording will be partitioned for alignment. The clock check
    # still needs the interval between its last fit row and first test row.
    raw_episodes = episodes
    single = len(episodes) == 1
    if single:
        e = episodes[0]
        if len(e) < 2 * need:
            raise ValueError(f"Need at least {2 * need} rows for one episode, or two of {need}")
        cut = min(len(e) - need, len(e) * 7 // 10)
        episodes = (
            _portion(e, slice(None, cut), e.label + " / fit"),
            _portion(e, slice(cut, None), e.label + " / test"),
        )
    train_n = len(episodes) * 7 // 10
    kinds = ("value", "step")
    seconds = spread = max_gap = None
    if episodes[0].time is not None:
        dts = np.concatenate([np.diff(e.time) for e in raw_episodes])
        seconds = float(np.median(dts))
        fitting_dt = np.concatenate([np.diff(e.time) for e in episodes[:train_n]])
        spread = float(
            (np.percentile(fitting_dt, 90) - np.percentile(fitting_dt, 10)) / np.median(fitting_dt)
        )
        max_gap = float(np.max(dts) / seconds)
        # At fixed dt and arbitrary gain, step and rate are the same hypothesis.
        if spread > 0.05:
            kinds = (*kinds, "rate")
    cells = len(episodes) * len(data.action_names) * len(data.state_names)
    if cells * len(kinds) * (radius * 2 + 1) > 24_000_000:
        raise ValueError("Too many channel/lag pairs. Use a smaller dataset shard or max_lag")
    return Design(episodes, dropped, single, train_n, radius, kinds, seconds, spread, max_gap)


def _normalized(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = m - np.mean(m, axis=0)
    ss = np.sqrt(np.einsum("ij,ij->j", c, c))
    usable = ss > (1 + np.max(np.abs(m), axis=0)) * 1e-10 * np.sqrt(len(c))
    z = np.divide(c, ss, where=usable, out=np.zeros_like(c))
    return z, usable


def observations(e: Episode, design: Design) -> np.ndarray:
    """Rows start at state[1] so all one-step differences exist."""
    step = np.diff(e.state, axis=0)
    columns = [e.state[1:], step]
    if "rate" in design.kinds:
        columns.append(step / np.diff(e.time)[:, None])
    return np.concatenate(columns, axis=1)


def _episode_scores(e: Episode, design: Design) -> np.ndarray:
    k = design.radius
    a = e.action[k + 1 : len(e) - k]
    y = observations(e, design)
    n, ac = a.shape
    w = min(5, n // 8)
    state_count = e.state.shape[1]
    az, active = _normalized(a)
    da, _ = _normalized(a[w:] - a[:-w])
    scores = np.empty((ac, state_count, len(design.kinds), 2 * k + 1))
    for j in range(2 * k + 1):
        block = y[j : j + n]
        yz, moving = _normalized(block)
        dy, _ = _normalized(block[w:] - block[:-w])
        evidence = 0.68 * (az.T @ yz) + 0.32 * (da.T @ dy)
        evidence[~active] = np.nan
        evidence[:, ~moving] = np.nan
        scores[:, :, :, j] = evidence.reshape(ac, -1, state_count).transpose(0, 2, 1)
    return np.clip(scores, -1, 1)


def _pool(scores: np.ndarray) -> np.ndarray:
    with catch_warnings():
        filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        summary = np.nanmedian(scores, axis=0)
    summary[np.sum(np.isfinite(scores), axis=0) < ceil(len(scores) * MIN_SUPPORT)] = 0
    return np.nan_to_num(summary)


@dataclass(frozen=True)
class Ranking:
    episodes: np.ndarray
    train: np.ndarray
    test: np.ndarray
    pairs: np.ndarray
    assignment: dict[int, int]


def rank(design: Design) -> Ranking:
    cube = np.stack([_episode_scores(e, design) for e in design.episodes])
    train, test = _pool(cube[: design.train_n]), _pool(cube[design.train_n :])
    pairs = np.max(np.abs(train), axis=(2, 3))
    # Subtracting the abstention score and clipping at zero avoids allocating
    # a square dummy block when there are far more actions than states.
    work = np.maximum(pairs - MIN_EVIDENCE, 0.0)
    row, col = linear_sum_assignment(work, maximize=True)
    chosen = {int(i): int(j) for i, j in zip(row, col, strict=True) if pairs[i, j] >= MIN_EVIDENCE}
    return Ranking(cube, train, test, pairs, chosen)


@dataclass(frozen=True)
class Link:
    action: int
    state: int
    kind: int
    lag: int


def series(
    e: Episode, design: Design, link: Link, *, full: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = link.lag
    if full:
        # A value at state[0] is available. A step ending there is not.
        lo, hi = max(0, int(link.kind != 0) - k), min(len(e), len(e) - k)
    else:
        lo, hi = design.radius + 1, len(e) - design.radius
    ind = np.arange(lo, hi)
    x = e.state[:, link.state]
    y = x[ind + k]
    if link.kind:
        y = y - x[ind + k - 1]
        if link.kind == 2:
            y /= e.time[ind + k] - e.time[ind + k - 1]
    return e.action[ind, link.action], y, ind


@dataclass(frozen=True)
class LinearFit:
    gain: float
    bias: float
    dispersion: float


def affine(a: np.ndarray, y: np.ndarray) -> LinearFit | None:
    x0 = a - np.mean(a)
    y0 = y - np.mean(y)
    sxx = float(x0 @ x0)
    sd = float(np.std(y0))
    if sd < 1e-10 or sxx < 1e-20 * len(a):
        return None
    gain = float(x0 @ y0) / sxx
    return LinearFit(gain, float(np.mean(y) - gain * np.mean(a)), sd)


def fit_link(design: Design, link: Link, sign: int) -> LinearFit | None:
    xy = [series(e, design, link)[:2] for e in design.episodes[: design.train_n]]
    fitted = [affine(a, y) for a, y in xy]
    keep = [i for i, fit in enumerate(fitted) if fit is not None and fit.gain * sign > 0]
    if not keep:
        return None
    slope = float(np.median([fitted[i].gain for i in keep]))
    # Recompute the offset at the shared slope. Median aggregation gives
    # each episode one vote even when lengths differ.
    offset = float(np.median([np.mean(xy[i][1] - slope * xy[i][0]) for i in keep]))
    dispersion = float(np.median([fitted[i].dispersion for i in keep]))
    return LinearFit(slope, offset, dispersion)
