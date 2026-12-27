"""Infer channel associations, then challenge them on later episodes."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ._signals import (
    LAG_TIE,
    MIN_EVIDENCE,
    MIN_MARGIN,
    Design,
    LinearFit,
    Link,
    Ranking,
    affine,
    fit_link,
    prepare,
    rank,
    series,
)
from .data import Recording, load

SCHEMA = "actmatch/1"


def _over(ratio: float, limit: float) -> bool:
    """Ignore sub-nanounit roundoff at inclusive relative tolerances."""
    return abs(ratio) > limit + 1e-10


@dataclass(frozen=True)
class Audit:
    """JSON-ready aggregate report and separate sampled traces for the local viewer."""

    report: dict
    traces: list[dict]

    @property
    def ok(self) -> bool:
        return self.report["status"] == "consistent"

    @property
    def mapping(self) -> list[int | None]:
        return self.report["mapping"]

    def write(self, directory: str | Path, *, overwrite=False, html=True) -> None:
        from .output import write

        write(self, Path(directory), overwrite=overwrite, html=html)


def _peak(m: np.ndarray) -> tuple[int, ...]:
    return tuple(int(i) for i in np.unravel_index(np.argmax(abs(m)), m.shape))


def _lag_set(curve: np.ndarray, sign: int, k: int) -> list[int]:
    aligned = sign * curve
    return (np.flatnonzero(aligned >= max(aligned) - LAG_TIE) - k).tolist()


def _competing(m: np.ndarray, i: int, j: int, mode: int | None) -> float:
    # An action tied to two states, or two actions tied to one state, is
    # undecidable even if a global one-to-one assignment happens to fit.
    row = np.nan_to_num(abs(m[i]), copy=False)
    if mode is None:
        row[j] = 0
    else:
        row[j, mode] = 0
    col = np.nan_to_num(abs(m[:, j]), copy=False)
    col[i] = 0
    return float(max(row.max(), col.max()))


def _hint(gain: float) -> str | None:
    g = abs(gain)
    for reference, label in [
        (np.pi / 180, "near π/180"),
        (180 / np.pi, "near 180/π"),
        (1.0, "near 1"),
    ]:
        if abs(g / reference - 1) < 0.05:
            return label
    return None


def _episode(
    d: Design, r: Ranking, row: int, link: Link, fit: LinearFit, lag_set: list[int]
) -> dict:
    e = d.episodes[row]
    evidence = r.episodes[row]
    scores = np.nan_to_num(evidence[link.action])
    js, mode, pos = _peak(scores)
    local_score = float(scores[js, mode, pos])
    locked = float(scores[link.state, link.kind, link.lag + d.radius])
    a, y, _ = series(e, d, link)
    local = affine(a, y)
    rmse = float(np.sqrt(np.mean((fit.gain * a + fit.bias - y) ** 2)))
    normalized = rmse / fit.dispersion
    issues = []
    if local is None:
        issues.append("inactive")
    if abs(local_score) >= MIN_EVIDENCE and abs(local_score) - abs(locked) > 0.07:
        if js != link.state:
            issues.append("state_changed")
        elif mode != link.kind:
            issues.append("representation_changed")
        elif pos - d.radius not in lag_set:
            issues.append("alignment_changed")
    # A smooth delayed trace can keep high correlation even after a clear
    # time shift. Require a large residual improvement at the frozen gain
    # and offset before overriding the usual score-gap threshold.
    if (
        not issues
        and js == link.state
        and mode == link.kind
        and pos - d.radius not in lag_set
        and local_score * locked > 0
        and abs(local_score) >= MIN_EVIDENCE
        and abs(local_score) - abs(locked) > LAG_TIE
        and normalized > 0.01
    ):
        _, alternate, _ = series(e, d, Link(link.action, js, mode, pos - d.radius))
        alt_error = float(np.sqrt(np.mean((fit.gain * a + fit.bias - alternate) ** 2)))
        if alt_error * 4 < rmse:
            issues.append("alignment_changed")
    if not issues and local is not None:
        if abs(locked) < 0.62:
            issues.append("unexplained")
        elif local.gain * fit.gain < 0:
            issues.append("sign_changed")
        elif _over(local.gain / fit.gain - 1, 0.2) and normalized > 0.2:
            issues.append("gain_changed")
        elif abs(float(np.mean(y - fit.gain * a - fit.bias))) / fit.dispersion > 0.25:
            issues.append("offset_changed")
        elif normalized > 0.65:
            issues.append("poor_fit")
    # Equality on all aligned samples is a provenance clue, not evidence of tracking.
    if mode == 0 and local_score >= 1 - 1e-10:
        x_all, y_all, _ = series(e, d, Link(link.action, js, mode, pos - d.radius), full=True)
        if np.array_equal(x_all, y_all):
            issues.append("exact_copy")
    return {
        "episode": e.label,
        "split": "fit" if row < d.train_n else "test",
        "score": locked,
        "index_margin": abs(locked) - _competing(evidence, link.action, link.state, None),
        "nrmse": normalized,
        "gain": local.gain if local is not None else None,
        "local": {
            "state": js,
            "relation": d.kinds[mode],
            "lag": pos - d.radius,
            "score": local_score,
        }
        if abs(local_score) >= MIN_EVIDENCE
        else None,
        "flags": issues,
    }


def _traces(d: Design, link: Link, fit: LinearFit, checks: list[dict]) -> dict:
    bad = [idx for idx, c in enumerate(checks) if c["flags"]]
    clean = [idx for idx, c in enumerate(checks) if not c["flags"]]
    selected = [d.train_n, *(clean[:1]), *bad[:3]]
    plots = {}
    for idx in dict.fromkeys(selected):
        a, y, sample = series(d.episodes[idx], d, link)
        pick = np.linspace(0, len(a) - 1, min(240, len(a)), dtype=int)
        plots[str(idx)] = {
            "samples": sample[pick].tolist(),
            "observed": y[pick].tolist(),
            "predicted": (fit.gain * a[pick] + fit.bias).tolist(),
        }
    return plots


def _match(
    i: int,
    d: Design,
    r: Ranking,
    *,
    prefix: bool,
    common_names: set[str],
    data: Recording,
    preview: bool,
) -> tuple[dict, dict]:
    j = r.assignment.get(i, int(r.pairs[i].argmax()))
    mode, pos = _peak(r.train[i, j])
    k = pos - d.radius
    link = Link(i, j, mode, k)
    train_curve = r.train[i, j, mode]
    train_score = float(train_curve[pos])
    sign = -1 if train_score < 0 else 1
    fit = fit_link(d, link, sign)
    lag_set = _lag_set(train_curve, sign, d.radius)
    signed_test = float(r.test[i, j, mode, pos])
    runner = _competing(r.train, i, j, mode)
    val_runner = _competing(r.test, i, j, mode)
    train_margin = abs(train_score) - runner
    val_margin = sign * signed_test - val_runner
    unresolved = []
    if not np.any(np.isfinite(r.episodes[: d.train_n, i])):
        unresolved.append("no_excitation")
    elif abs(train_score) < MIN_EVIDENCE or fit is None:
        unresolved.append("weak_fit")
    elif i not in r.assignment or train_margin < MIN_MARGIN:
        unresolved.append("ambiguous")
    elif sign * signed_test < MIN_EVIDENCE:
        unresolved.append("failed_holdout")
    elif val_margin < MIN_MARGIN:
        unresolved.append("ambiguous_holdout")
    warnings = []
    if abs(train_score) >= MIN_EVIDENCE:
        if (
            data.action_names[i] in common_names or data.state_names[j] in common_names
        ) and data.action_names[i] != data.state_names[j]:
            warnings.append("name_conflict")
        if k < 0:
            warnings.append("state_leads_action")
        if d.radius and abs(k) == d.radius:
            warnings.append("at_search_limit")
        if np.min(sign * train_curve) <= -abs(train_score) + LAG_TIE:
            unresolved.append("sign_lag_tie")
        if prefix:
            if j != i:
                warnings.append("prefix_order")
            if mode != 0:
                warnings.append("prefix_relation")
            if fit and (_over(fit.gain - 1, 0.15) or _over(fit.bias / fit.dispersion, 0.2)):
                warnings.append("prefix_scale_or_offset")
    candidate = fit is not None and abs(train_score) >= MIN_EVIDENCE
    checks, plots = [], {}
    if candidate:
        checks = [_episode(d, r, ix, link, fit, lag_set) for ix in range(len(d.episodes))]
        for code in sorted({flag for c in checks for flag in c["flags"]}):
            warnings.append(code)
        if preview:
            plots = _traces(d, link, fit, checks)
    result = {
        "action": i,
        "state": None if unresolved else j,
        "candidate_state": j if candidate else None,
        "relation": d.kinds[mode] if candidate else None,
        "gain": fit.gain if candidate else None,
        "bias": fit.bias if candidate else None,
        "dispersion": fit.dispersion if candidate else None,
        "ratio_hint": _hint(fit.gain) if candidate else None,
        "lag": k if candidate else None,
        "near_lags": lag_set if candidate else [],
        "fit_score": train_score,
        "test_score": signed_test,
        "fit_margin": train_margin,
        "test_margin": val_margin,
        "unresolved": unresolved,
        "flags": warnings,
        "test_nrmse_median": float(np.median([q["nrmse"] for q in checks[d.train_n :]]))
        if candidate
        else None,
        "episodes": checks,
        "fit_curve": train_curve.tolist(),
        "test_curve": r.test[i, j, mode].tolist(),
    }
    return result, plots


def _compare(current: dict, reference: dict):
    if not isinstance(reference, dict) or reference.get("schema") != SCHEMA:
        raise ValueError(f"Expected a {SCHEMA} reference report")
    if reference.get("status") != "consistent":
        raise ValueError("Reference is unresolved or needs review. Choose a consistent scan")
    rows = reference.get("channels")
    if not isinstance(rows, list) or len(rows) != len(current["channels"]):
        raise ValueError("Incompatible reference action count")
    expected = reference.get("mapping")
    states = reference.get("state_names")
    if (
        not isinstance(expected, list)
        or len(expected) != len(rows)
        or not isinstance(states, list)
        or any(type(i) is not int or not 0 <= i < len(states) for i in expected)
        or len(set(expected)) != len(expected)
        or reference.get("flags") != []
    ):
        raise ValueError("Invalid reference layout")
    before, now = reference.get("median_period_s"), current["median_period_s"]
    if before is not None and (
        type(before) not in (int, float) or not np.isfinite(before) or before <= 0
    ):
        raise ValueError("Invalid reference period")
    if (before is None) != (now is None) or (now is not None and _over(now / before - 1, 0.05)):
        current["flags"].append("reference_period")
    for name in ("action_names", "state_names"):
        if reference.get(name) != current[name]:
            current["flags"].append(f"changed_{name}")
    for row, old in zip(current["channels"], rows, strict=True):
        fields = ("gain", "bias", "lag", "dispersion")
        if (
            not isinstance(old, dict)
            or type(old.get("action")) is not int
            or old.get("action") != row["action"]
            or old.get("state") != expected[row["action"]]
            or old.get("unresolved") != []
            or old.get("flags") != []
            or type(old.get("lag")) is not int
            or type(old.get("state")) is not int
            or old.get("relation") not in ("value", "step", "rate")
            or any(
                type(old.get(f)) not in (int, float) or not np.isfinite(float(old[f]))
                for f in fields
            )
            or not old["gain"]
            or old["dispersion"] <= 0
        ):
            raise ValueError("Invalid reference channel")
        if row["state"] is None:
            continue
        flags = row["flags"]
        if row["state"] != old["state"]:
            flags.append("reference_state")
        if row["relation"] != old["relation"]:
            flags.append("reference_relation")
        if _over(row["gain"] / old["gain"] - 1, 0.15):
            flags.append("reference_gain")
        if _over((row["bias"] - old["bias"]) / old["dispersion"], 0.2):
            flags.append("reference_offset")
        if abs(row["lag"] - old["lag"]) > 1:
            flags.append("reference_alignment")


def scan(
    data: Recording | Path | str,
    *,
    max_lag: int = 8,
    prefix: bool = False,
    expect_map: Sequence[int] | None = None,
    against: Audit | dict | str | Path | None = None,
    preview: bool = True,
) -> Audit:
    """Fit on earlier episodes and validate the selected links on later episodes.

    A lag of k pairs action[t] with state[t+k] or the step ending at that state.
    A resolved index is an association, never a causal or physical guarantee.
    """
    if not isinstance(data, Recording):
        data = load(data)
    if expect_map is not None:
        if prefix:
            raise ValueError("Choose prefix or expect_map, not both")
        if (
            len(expect_map) != len(data.action_names)
            or any(type(j) is not int or j < 0 or j >= len(data.state_names) for j in expect_map)
            or len(set(expect_map)) != len(expect_map)
        ):
            raise ValueError("expect_map needs a distinct valid state index for each action")
    d = prepare(data, max_lag)
    with threadpool_limits(limits=1, user_api="blas"):
        ranking = rank(d)
    results, traces = [], []
    share_names = set(data.action_names).intersection(data.state_names)
    for i in range(len(data.action_names)):
        output, plots = _match(
            i, d, ranking, prefix=prefix, common_names=share_names, data=data, preview=preview
        )
        if expect_map is not None and output["state"] != expect_map[i]:
            output["flags"].append("unexpected_state")
        results.append(output)
        traces.append(plots)
    flags = []
    if d.dropped:
        flags.append("short_episodes")
    if d.max_gap is not None and d.max_gap > 2.5:
        flags.append("time_gap")
    report = {
        "schema": SCHEMA,
        "source": data.source,
        "action_names": list(data.action_names),
        "state_names": list(data.state_names),
        "mapping": [m["state"] for m in results],
        "channels": results,
        "flags": flags,
        "pair_scores": ranking.pairs.tolist(),
        "max_lag": d.radius,
        "prefix_test": bool(prefix),
        "expected_map": list(expect_map) if expect_map is not None else None,
        "episode_limit": data.episode_limit,
        "reference_test": against is not None,
        "relations": list(d.kinds),
        "median_period_s": d.seconds,
        "time_spread": d.timing_spread,
        "max_gap_periods": d.max_gap,
        "split": "blocks" if d.single else "episodes",
        "fit": [e.label for e in d.episodes[: d.train_n]],
        "test": [e.label for e in d.episodes[d.train_n :]],
        "skipped": d.dropped,
        "rows": sum(len(e) for e in d.episodes),
    }
    if against is not None:
        if isinstance(against, (str, Path)):
            against = json.loads(Path(against).read_text(encoding="utf-8"))
        _compare(report, against.report if isinstance(against, Audit) else against)
    report["status"] = (
        "unresolved"
        if any(m["unresolved"] for m in results)
        else "review"
        if flags or any(m["flags"] for m in results)
        else "consistent"
    )
    return Audit(report, traces)
