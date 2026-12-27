import json

import numpy as np
import pytest

from actmatch import Recording, scan
from actmatch.demo import example


def fixture(*, n=120, episodes=10, seed=46, kind="value", lag=3, noise=0.001, variable=False):
    """A single coordinate with known sign, delay and linear calibration."""
    rng = np.random.default_rng(seed)
    state = rng.normal(size=(episodes, n))
    time = (
        np.cumsum(rng.uniform(0.008, 0.04, (episodes, n)), axis=1)
        if variable
        else np.broadcast_to((np.arange(n) + 1) / 50, (episodes, n)).copy()
    )
    sample = state if kind == "value" else np.diff(state, prepend=0, axis=1)
    if kind == "rate":
        sample = sample / np.diff(time, prepend=0, axis=1)
    action = np.roll((sample - 0.3) / -2, -lag, axis=1) + rng.normal(0, noise, (episodes, n))
    return action, state, time


def rec(a, x, t=None):
    episodes, n = a.shape
    return Recording(
        a.reshape(-1, 1),
        x.reshape(-1, 1),
        episode=np.repeat(np.arange(episodes), n),
        time=t.ravel() if t is not None else None,
    )


@pytest.mark.parametrize(
    ("kind", "variable"), [("value", False), ("step", False), ("rate", True), ("step", True)]
)
@pytest.mark.parametrize("lag", [-3, 0, 1, 6])
def test_signed_lags_and_relations(kind, variable, lag):
    a, x, t = fixture(kind=kind, lag=lag, variable=variable)
    result = scan(rec(a, x, t))
    assert result.mapping == [0]
    row = result.report["channels"][0]
    assert row["lag"] == lag
    assert row["relation"] == kind
    assert row["gain"] == pytest.approx(-2, abs=0.005)
    assert row["bias"] == pytest.approx(0.3, abs=0.002)
    assert ("state_leads_action" in row["flags"]) == (lag < 0)
    assert result.ok == (lag >= 0)
    assert ("rate" in result.report["relations"]) == variable


def test_constant_clock_velocity_cannot_be_distinguished():
    a, x, t = fixture(kind="rate")
    # A single affine scale can turn a rate into a step at fixed dt.
    result = scan(rec(a, x, t))
    row = result.report["channels"][0]
    assert row["relation"] == "step"
    assert row["gain"] == pytest.approx(-0.04, abs=0.001)
    assert "rate" not in result.report["relations"]


def test_unique_name_conflict():
    d = example(clean=True)
    clean = scan(d)
    assert clean.ok
    assert clean.mapping == [0, 2, 4, 6, 8, 10]
    assert clean.report["channels"][1]["ratio_hint"] == "near π/180"
    assert clean.report["channels"][4]["gain"] == pytest.approx(-1, rel=0.002)
    assert not scan(d, prefix=True).ok
    actions = np.vstack([e.action for e in d.episodes])
    actions[:, [0, 1]] = actions[:, [1, 0]]
    changed = Recording(
        actions,
        np.vstack([e.state for e in d.episodes]),
        episode=np.repeat(np.arange(12), 260),
        action_names=d.action_names,
        state_names=d.state_names,
    )
    b = scan(changed, against=clean)
    assert b.mapping == [2, 0, 4, 6, 8, 10]
    assert {"name_conflict", "reference_state"}.issubset(b.report["channels"][0]["flags"])


def test_stationary_duplicate_unrelated_and_reciprocal_competition():
    a, x, t = fixture()
    data = rec(a, x, t)
    ids = np.repeat(np.arange(len(a)), a.shape[1])
    rng = np.random.default_rng(5)
    for state in (np.zeros_like(x), rng.normal(size=x.shape)):
        assert scan(rec(a, state, t)).mapping == [None]
    assert scan(rec(a * 0, x, t)).mapping == [None]
    assert scan(rec(a, x * 0, t)).mapping == [None]
    twins = Recording(a.reshape(-1, 1), np.column_stack([x.ravel(), -x.ravel()]), episode=ids)
    candidate = scan(twins)
    assert candidate.mapping == [None]
    assert "ambiguous" in candidate.report["channels"][0]["unresolved"]
    double = Recording(np.column_stack([a.ravel(), -a.ravel()]), x.reshape(-1, 1), episode=ids)
    assert scan(double).mapping == [None, None]
    np.testing.assert_allclose(data.episodes[0].state.ravel(), x[0])


def test_single_episode_and_no_boundary_leakage():
    a, x, t = fixture(n=300, episodes=1)
    log = rec(a, x, t)
    result = scan(log)
    assert result.ok and result.report["split"] == "blocks"
    assert result.report["fit"] == ["0 / fit"]
    assert result.report["channels"][0]["lag"] == 3
    for trace in result.traces[0].values():
        assert min(trace["samples"]) == 9


def test_absolute_value_unchanged_by_changing_heldout():
    a, x, t = fixture()
    initial = scan(rec(a, x, t))
    a[7:] *= -1
    changed = scan(rec(a, x, t))
    assert initial.ok and not changed.ok
    assert changed.mapping == [None]
    before = initial.report["channels"][0]
    after = changed.report["channels"][0]
    for field in ["fit_score", "gain", "bias", "lag", "fit_curve", "candidate_state"]:
        assert before[field] == after[field]
    assert "failed_holdout" in after["unresolved"]


def test_no_lag_aliases_from_reset_offsets():
    ids = np.repeat(np.arange(12), 100)
    data = Recording(ids[:, None], ids[:, None], episode=ids)
    assert scan(data).mapping == [None]


def test_demo_finds_arm_swap_and_polarity_flip():
    audit = scan(example())
    events = [
        (m["action"], e["episode"], code)
        for m in audit.report["channels"]
        for e in m["episodes"]
        for code in e["flags"]
    ]
    assert events == [
        (0, "8", "state_changed"),
        (0, "9", "state_changed"),
        (3, "8", "state_changed"),
        (3, "9", "state_changed"),
        (4, "10", "sign_changed"),
    ]
    assert audit.report["status"] == "unresolved"
    assert audit.mapping == [None, 2, 4, None, 8, 10]
    assert audit.report["channels"][0]["episodes"][8]["local"]["state"] == 6
    assert json.loads(json.dumps(audit.report, allow_nan=False)) == audit.report


@pytest.mark.parametrize(
    ("change", "flag"),
    [
        (lambda x: x * -1, "sign_changed"),
        (lambda x: x * 57.3, "gain_changed"),
        (lambda x: x + 1, "offset_changed"),
        (lambda x: np.roll(x, 3), "alignment_changed"),
    ],
)
def test_local_drift_without_poisoning_global_mapping(change, flag):
    a, x, t = fixture()
    a[8] = change(a[8])
    result = scan(rec(a, x, t))
    assert result.mapping == [0]
    assert result.report["status"] == "review"
    assert flag in result.report["channels"][0]["episodes"][8]["flags"]


def test_exact_shifted_copies():
    _, x, t = fixture()
    a = np.roll(x, -1, axis=1)
    report = scan(rec(a, x, t))
    assert not report.ok
    assert report.mapping == [0]
    assert report.report["channels"][0]["lag"] == 1
    assert report.report["channels"][0]["flags"] == ["exact_copy"]


def test_no_temporal_excitation():
    x = np.arange(1000)
    # A ramp can be explained by any lag with a different intercept.
    assert scan(Recording(x[:, None], (2 * x + 1)[:, None])).mapping == [None]


def test_periodic_opposite_sign_alias():
    x = np.sin(np.arange(1000) * np.pi / 5)
    audit = scan(Recording(x[:, None], x[:, None]))
    assert audit.mapping == [None]
    assert "sign_lag_tie" in audit.report["channels"][0]["unresolved"]


def test_nan_report_for_inactive_channel_never_leaks():
    data = Recording(np.zeros((500, 2)), np.ones((500, 3)))
    result = scan(data)
    assert result.mapping == [None, None]
    json.dumps(result.report, allow_nan=False)
    assert not result.ok


def test_reference_drift_and_incompatible_reference():
    a, x, t = fixture()
    base = scan(rec(a, x, t))
    assert scan(rec(a, x, t), against=base).ok
    result = scan(rec(a * 2, x, t), against=base)
    assert not result.ok
    assert "reference_gain" in result.report["channels"][0]["flags"]
    with pytest.raises(ValueError, match="Reference"):
        scan(rec(a, x, t), against=result)
    with pytest.raises(ValueError, match="reference report"):
        scan(rec(a, x, t), against={})


def test_skipped_and_large_gaps_appear_in_status():
    a, x, t = fixture()
    t[-1, 50:] += 4
    a, x, t = a.ravel()[:-100], x.ravel()[:-100], t.ravel()[:-100]
    t[60:120] += 1
    data = Recording(a[:, None], x[:, None], episode=np.arange(len(a)) // 120, time=t)
    audit = scan(data)
    assert audit.report["skipped"] == ["9"]
    assert audit.report["flags"] == ["short_episodes", "time_gap"]
    assert not audit.ok


def test_could_not_observe_full_lag_search():
    a, x, t = fixture(lag=8)
    audit = scan(rec(a, x, t), max_lag=8)
    assert not audit.ok
    assert "at_search_limit" in audit.report["channels"][0]["flags"]


def test_missing_episode_context():
    rng = np.random.default_rng(11)
    for count in (6, 51):
        signal = rng.standard_normal((count, 1))
        with pytest.raises(ValueError, match="at least"):
            scan(Recording(signal, signal))
    with pytest.raises(ValueError, match="max_lag"):
        scan(example(), max_lag=1.5)


def test_changed_sample_clock_and_known_columns():
    a, x, t = fixture()
    initial = scan(rec(a, x, t))
    report = scan(rec(a, x, t * 2), against=initial)
    assert "reference_period" in report.report["flags"]
    assert not scan(rec(a, x, None), against=initial).ok
    assert not scan(rec(a, x, t), against=scan(rec(a, x, None))).ok
    assert scan(rec(a, x, t), expect_map=[0]).ok
    with pytest.raises(ValueError, match="prefix"):
        scan(rec(a, x, t), expect_map=[0], prefix=True)


def test_changed_channel_including_sign_and_gain():
    a, x, t = fixture()
    base = scan(rec(a, x, t))
    shifted = scan(rec(-a * 10 + 2, x, t), against=base)
    assert {"reference_gain", "reference_offset"}.issubset(shifted.report["channels"][0]["flags"])
    stale = scan(rec(np.roll(a, 3, axis=1), x, t), against=base)
    assert "reference_alignment" in stale.report["channels"][0]["flags"]


def test_reference_consistency_and_label_changes():
    data = example(clean=True)
    prior = scan(data)
    broken = prior.report.copy()
    broken["mapping"] = [3, 2, 4, 6, 8, 10]
    with pytest.raises(ValueError, match="reference channel"):
        scan(data, against=broken)
    broken["mapping"] = [None, 2, 4, 6, 8, 10]
    with pytest.raises(ValueError, match="reference layout"):
        scan(data, against=broken)
    broken = prior.report.copy()
    broken["action_names"] = broken["action_names"][::-1]
    changed = scan(data, against=broken)
    assert "changed_action_names" in changed.report["flags"]


def test_extra_action_can_be_unmatched_without_displacing_other_links():
    a, x, t = fixture()
    rng = np.random.default_rng(17)
    data = Recording(
        np.column_stack([rng.normal(size=x.size), a.ravel()]),
        x.reshape(-1, 1),
        episode=np.repeat(np.arange(len(a)), x.shape[1]),
        time=t.ravel(),
    )
    assert scan(data).mapping == [None, 0]


@pytest.mark.parametrize("boundary", [699, 700, 701])
def test_time_gap_survives_single_episode_partition(boundary):
    a = np.random.default_rng(3).normal(size=(1000, 1))
    t = np.arange(1000) * 0.02
    t[boundary:] += 10
    audit = scan(Recording(a, 1.02 * a + 0.001, time=t))
    assert not audit.ok
    assert audit.report["max_gap_periods"] == pytest.approx(501)
    assert "time_gap" in audit.report["flags"]


def test_partial_overlap_in_names_still_checks_named_channels():
    a = np.random.default_rng(3).normal(size=(1000, 2))
    audit = scan(
        Recording(a, 1.02 * a + 0.001, action_names=["L", "R"], state_names=["R", "?"]), prefix=True
    )
    assert "name_conflict" in audit.report["channels"][1]["flags"]
    assert not audit.ok


def test_smooth_alignment_drift_with_large_residual_improvement():
    rng = np.random.default_rng(3)
    t = np.arange(700)
    a = np.cumsum(np.cumsum(rng.normal(size=(12, len(t))), axis=1), axis=1)
    a += np.sin(0.05 * t) * 200 + np.cos(0.12 * t) * 290
    x = 1.01 * a
    x[10] = np.roll(x[10], 4)
    candidate = scan(rec(a, x))
    assert "alignment_changed" in candidate.report["channels"][0]["episodes"][10]["flags"]
    assert not candidate.ok


def test_inclusive_reference_tolerance_boundaries():
    a = np.random.default_rng(112).normal(size=(1000, 1))

    def run(factor, period, base=None):
        return scan(Recording(a, 1.01 * a * factor, time=np.arange(1000) * period), against=base)

    base = run(1, 0.02)
    assert run(0.85, 0.021, base).ok
    assert run(1.15, 0.019, base).ok
    assert not run(0.8499, 0.02, base).ok
    assert not run(1, 0.0211, base).ok


def test_mixed_boolean_numeric_rows_rejected():
    with pytest.raises(ValueError, match="booleans"):
        Recording([[True], [1.3]], [[0.0], [1.0]])
