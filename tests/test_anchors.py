"""Independent reference targets and deliberately changed schemas and signals."""

import hashlib
import json
import warnings

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from actmatch import AnchorMap, Recording, Refused, RoundedCommandWarning, load
from actmatch.cli import main
from actmatch.demo import csv_text, example

INDICES = [6, 0, 3]
WIDTHS = [95, 102, 144, 80, 119]
SCALE = np.array([1.0, -1.0, np.pi / 180])


def log(seed=50, *, fault="", period=0.02, names=None):
    rng = np.random.default_rng(seed)
    a, x, t, labels = [], [], [], []
    for i, n in enumerate(WIDTHS):
        u = rng.standard_normal((n, 4))
        u[:, 3] = i % 2  # Deliberately has no excitation in an episode.
        y = rng.standard_normal((n, 8))
        for j, (pos, lag) in enumerate(zip(INDICES, [3, 1, 4], strict=True)):
            signal = np.roll(u[:, j], lag) + rng.normal(0, 0.003, n)
            y[:, pos] = signal * SCALE[j]
        if fault == "swap":
            y[:, [0, 6]] = y[:, [6, 0]]
        if fault == "reverse":
            y[:, 6] *= -1
        if fault == "scale":
            y[:, 0] *= np.pi / 180
        if fault == "zero":
            y[:, 3] += 0.03
        if fault == "unsupported":
            y[:, 6] *= 2
        if fault == "delay":
            y[:, 6] = np.roll(y[:, 6], 2)
        if fault == "copy":
            y[1:, 0] = -u[:-1, 1]
        if i == 4 and fault in ("float32", "decimal", "tracking"):
            cmd = u[:-1, 1]
            y[1:, 0] = -(cmd.astype(np.float32) if fault == "float32" else cmd.round(3))
            if fault == "tracking":
                y[-1, 0] += 1e-7
        if fault == "inactive":
            u[:, 0] = 0
        if fault == "duplicate" or (fault == "duplicate_last" and i == 4):
            y[:, 7] = -y[:, 0]
        if fault == "change_last" and i == 4:
            y[:, 6] *= -1
        if fault == "split_units" and i == 4:
            y[:, 6] *= 1.18
        a.append(u)
        x.append(y)
        labels.append(np.repeat("run-" + str(i), n))
        time = np.arange(n) * (period or 0.02)
        if fault == "gap" and i == 3:
            time[30:] += 5
        t.append(time)
    return Recording(
        np.vstack(a),
        np.vstack(x),
        episode=np.concatenate(labels),
        time=np.concatenate(t) if period is not None else None,
        state_names=names,
    )


def plan(d):
    return AnchorMap.fit(d, absolute=[3], angular=True)


@pytest.mark.parametrize(("horizon", "stride"), [(1, 1), (16, 3), (79, 80), (80, 10**25)])
def test_current_row_and_unpadded_chunks(horizon, stride, tmp_path):
    recipe = plan(log())
    assert recipe.mapping == (6, 0, 3, None)
    assert recipe.multipliers == (1, -1, 180 / np.pi, None)
    recipe.write(tmp_path / "anchors.json")
    saved = AnchorMap.read(tmp_path / "anchors.json")
    assert saved == recipe
    # Different episodes downstream. Construct the oracle by indexing the
    # original columns, never using the returned map or detected lags.
    fresh = log(4)
    batch = saved.apply(fresh, horizon=horizon, stride=stride)
    expected, chunks, absolute, starts, offset = [], [], [], [], 0
    for ep in fresh.episodes:
        ref = np.zeros_like(ep.action)
        ref[:, :3] = ep.state[:, INDICES] / SCALE
        expected.append(ref)
        for i in range(0, len(ep) - horizon + 1, stride):
            chunks.append(ep.action[i : i + horizon] - ref[i])
            absolute.append(ep.action[i : i + horizon])
            starts.append(i + offset)
        offset += len(ep)
    np.testing.assert_allclose(batch.anchors, np.vstack(expected), atol=1e-13)
    np.testing.assert_allclose(batch.targets, chunks, atol=1e-13)
    np.testing.assert_allclose(batch.restore(), absolute, atol=1e-13)
    np.testing.assert_array_equal(batch.starts, starts)
    np.testing.assert_array_equal(batch.relative_mask, [True, True, True, False])
    np.testing.assert_array_equal(batch.targets[:, :, 3], np.array(absolute)[:, :, 3])
    np.testing.assert_array_equal(batch.time, np.concatenate([e.time for e in fresh.episodes]))
    out = tmp_path / "targets.npz"
    batch.write(out)
    with np.load(out, allow_pickle=False) as content:
        assert str(content["map_digest"]) == saved.digest
        for k, v in vars(batch).items():
            np.testing.assert_array_equal(content[k], v)


@pytest.mark.parametrize(
    "fault",
    [
        "reverse",
        "swap",
        "scale",
        "delay",
        "zero",
        "unsupported",
        "gap",
        "duplicate",
        "duplicate_last",
        "change_last",
        "split_units",
        "inactive",
        "copy",
    ],
)
def test_refuse_conflicts_including_last_episode(fault):
    recipe = plan(log())
    with pytest.raises(Refused):
        recipe.apply(log(fault=fault))


def test_shifted_copy_reversed_or_units_is_not_feedback():
    with pytest.raises(Refused, match="command copy"):
        plan(log(fault="copy"))


@pytest.mark.parametrize(("fault", "operation"), [("float32", "float32"), ("decimal", "3 decimal")])
def test_rounded_command_warns_without_changing_projection(fault, operation):
    data = log(fault=fault)
    message = rf"A1 state\[0\].*{operation}.*lag 1.*118 aligned rows.*run-4"
    with pytest.warns(RoundedCommandWarning, match=message):
        plan(data)
    recipe = plan(log())
    with pytest.warns(RoundedCommandWarning, match=message):
        batch = recipe.apply(data)
    np.testing.assert_array_equal(batch.anchors[-119:, 1], -data.episodes[-1].state[:, 0])


def test_rounded_command_cli_keeps_exporting(tmp_path):
    src = tmp_path / "input.csv"
    src.write_text(csv_text(log(fault="decimal")))
    recipe, batch = tmp_path / "anchors.json", tmp_path / "train.npz"
    with pytest.warns(RoundedCommandWarning):
        assert main(["map", str(src), "--angular", "--absolute", "3", "--out", str(recipe)]) == 0
    with pytest.warns(RoundedCommandWarning):
        assert main(["apply", str(src), "--map", str(recipe), "--out", str(batch)]) == 0
    assert batch.is_file()


def test_close_tracking_is_not_a_rounded_command():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RoundedCommandWarning)
        plan(log()).apply(log(fault="tracking"))


def test_absolute_requires_explicit_choice_and_supported_units():
    with pytest.raises(Refused, match="no_excitation"):
        AnchorMap.fit(log(), angular=True)
    with pytest.raises(Refused, match="unsupported gain"):
        AnchorMap.fit(log(), absolute=[3])
    for absolute in [[3, 3], [-1], [0, 1, 2, 3], [True], [0, 4]]:
        with pytest.raises(ValueError, match="absolute"):
            AnchorMap.fit(log(), absolute=absolute)
    with pytest.raises(Refused, match="absolute positions"):
        x = np.random.default_rng(91).normal(size=(150, 1))
        AnchorMap.fit(Recording(np.diff(x, prepend=0, axis=0), x))


def test_names_and_clock_are_locked(tmp_path):
    recipe = plan(log())
    names = ["wrist", *[f"q{k}" for k in range(7)]]
    with pytest.raises(Refused, match="names"):
        recipe.apply(log(names=names))
    with pytest.raises(Refused, match="period"):
        recipe.apply(log(period=0.022))
    with pytest.raises(Refused, match="timestamp"):
        recipe.apply(log(period=None))
    unclocked = log(period=None)
    targets = plan(unclocked).apply(unclocked)
    targets.write(tmp_path / "x.npz")
    with np.load(tmp_path / "x.npz") as contents:
        assert "time" not in contents
    labels = list(log().state_names)
    labels[0] = log().action_names[0]
    with pytest.raises(Refused, match="name_conflict"):
        plan(log(names=labels))


def test_refuse_arbitrary_recipe_and_existing_files(tmp_path):
    recipe = plan(log())
    path = tmp_path / "map.json"
    recipe.write(path)
    with pytest.raises(FileExistsError):
        recipe.write(path)
    raw = json.loads(path.read_text())
    raw["axes"][0]["state"] = True
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="checksum"):
        AnchorMap.read(path)
    del raw["sha256"]
    payload = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
    raw["sha256"] = hashlib.sha256(payload).hexdigest()
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="Malformed"):
        AnchorMap.read(path)


def test_budget_and_shape(monkeypatch):
    d = log()
    recipe = plan(d)
    for options in [dict(horizon=True), dict(stride=0), dict(horizon=81)]:
        with pytest.raises(ValueError):
            recipe.apply(d, **options)
    monkeypatch.setattr("actmatch.anchors.MAX_TARGET_BYTES", 50)
    with pytest.raises(ValueError, match="stride"):
        recipe.apply(d)


def test_cli_roundtrip_and_no_outputs_on_conflict(tmp_path):
    demo = tmp_path / "demo"
    assert main(["demo", "--training", "--out", str(demo)]) == 0
    assert main(["demo", "--training", "--out", str(demo)]) == 2
    clean = demo / "two-arms.csv"
    draft = str(tmp_path / "map.json")
    output = str(tmp_path / "converted.npz")
    propose = ["map", str(clean), "--absolute", "2,5", "--angular", "--out", draft]
    assert main(propose) == 0
    assert main(propose) == 2
    assert AnchorMap.read(draft) == AnchorMap.read(demo / "anchors.json")
    args = ["--map", draft, "--out", output, "--horizon", "16"]
    bad = tmp_path / "changed.csv"
    bad.write_text(csv_text(example()), encoding="utf-8")
    assert main(["apply", str(bad), *args]) == 3
    assert not (tmp_path / "converted.npz").exists()
    assert main(["apply", str(clean), *args]) == 0
    with np.load(output) as x, np.load(demo / "train.npz") as y:
        for k in x:
            np.testing.assert_array_equal(x[k], y[k])
    assert main(["apply", str(clean), *args]) == 2
    failed = tmp_path / "failed.json"
    assert main(["map", str(bad), "--angular", "--out", str(failed)]) == 3
    assert not failed.exists()


def test_parquet_keeps_projection_options(tmp_path):
    data = example(clean=True)
    vectors = np.vstack([e.state for e in data.episodes])
    table = pa.table(
        {
            "cmd": np.vstack([e.action for e in data.episodes]).tolist(),
            "q": vectors[:, ::2].tolist(),
            "effort": vectors[:, 1::2].tolist(),
            "timestamp": np.concatenate([e.time for e in data.episodes]),
            "episode_index": np.repeat(np.arange(12), 260),
        }
    )
    path = tmp_path / "log.parquet"
    pq.write_table(table, path)
    file = tmp_path / "map.json"
    assert (
        main(
            [
                "map",
                str(path),
                "--action-key",
                "cmd",
                "--state-key",
                "q",
                "--state-key",
                "effort",
                "--interleave",
                "--angular",
                "--out",
                str(file),
            ]
        )
        == 0
    )
    saved = AnchorMap.read(file)
    assert saved.mapping == (0, 2, 4, 6, 8, 10)
    x = saved.apply(path)
    np.testing.assert_array_equal(x.anchors[:, 0], vectors[:, 0])
    np.testing.assert_allclose(x.anchors[:, 1], np.rad2deg(vectors[:, 2]))
    np.testing.assert_array_equal(x.anchors[:, 4], -vectors[:, 8])
    d = load(path, action_key="cmd", state_key=["q", "effort"])
    with pytest.raises(Refused, match="names"):
        saved.apply(d)


def test_html_review_embeds_exact_recipe_without_active_labels(tmp_path):
    labels = [f"joint{i}" for i in range(8)]
    labels[0] = "</script><i>not markup</i>"
    html = tmp_path / "review.html"
    recipe = AnchorMap.fit(log(names=labels), absolute=[3], angular=True, review=html)
    rendered = html.read_text()
    assert labels[0] not in rendered
    prefix = '<script type="application/json" id="payload">'
    payload = json.loads(rendered.split(prefix)[1].split("</script>")[0])
    review = payload["training"]
    assert review["episode"] == "run-0"
    assert review["axes"][1]["state"] == 0
    assert review["axes"][1]["multiplier"] == -1
    assert review["axes"][3]["anchor"] == 0
    assert json.loads(review["recipe"])["sha256"] == recipe.digest
    with pytest.raises(FileExistsError):
        AnchorMap.fit(log(), absolute=[3], angular=True, review=html)


def test_cli_no_colliding_output_or_preview_on_refusal(tmp_path):
    src = tmp_path / "input.csv"
    src.write_text(csv_text(example()))
    out, review = tmp_path / "map.json", tmp_path / "review.html"
    args = ["map", str(src), "--angular", "--out", str(out), "--review"]
    assert main([*args, str(out)]) == 2
    assert main([*args, str(review)]) == 3
    assert not out.exists() and not review.exists()
    src.write_text(csv_text(example(clean=True)))
    assert main([*args, str(review)]) == 0
    assert review.is_file() and out.is_file()


def test_refuse_short_episode_smaller_than_alignment_lag():
    d = log()
    shortened = Recording(
        np.vstack([d.episodes[0].action[:3], *[e.action for e in d.episodes]]),
        np.vstack([d.episodes[0].state[:3], *[e.state for e in d.episodes]]),
        episode=np.repeat(np.arange(6), [3, *WIDTHS]),
    )
    with pytest.raises(Refused, match="short_episodes"):
        plan(shortened)
