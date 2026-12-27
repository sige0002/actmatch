import json
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from actmatch import Recording, load, scan
from actmatch.cli import main
from actmatch.demo import csv_text, example
from actmatch.output import render


@pytest.fixture()
def demo_csv(tmp_path):
    p = tmp_path / "input.csv"
    p.write_text(csv_text(example(clean=True)), encoding="utf-8")
    return p


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ({"state": []}, "nonempty"),
        ({"state": [[None], [None]]}, "numeric"),
        ({"state": [[1], [np.nan]]}, "non-finite"),
        ({"action": [[np.inf], [1]]}, "non-finite"),
        ({"state": [[1]]}, "same number"),
        ({"state": [[False], [True]]}, "numeric"),
        ({"state": [[1e100], [1]]}, "rescale"),
        ({"time": [1]}, "per row"),
        ({"time": [1, 1]}, "increasing"),
        ({"time": [1, -1]}, "increasing"),
        ({"episode": ["a", ""]}, "nonempty"),
        ({"episode": [1.0, 1.5]}, "label"),
        ({"episode": [1]}, "per row"),
        ({"action_names": ["a", "b"]}, "names"),
        ({"state_names": "x"}, "names"),
    ],
)
def test_arrays_reject_malformed_data(bad, message):
    data = {"action": [[1], [2]], "state": [[0], [1]]}
    with pytest.raises(ValueError, match=message):
        Recording(**(data | bad))


def test_immutability_and_missing_labels():
    a = np.arange(16, dtype=float).reshape(8, 2)
    data = Recording(a, a)
    a[:] = 7
    assert data.episodes[0].state[0, 0] == 0
    with pytest.raises(ValueError):
        data.episodes[0].action[0, 0] = 8
    with pytest.raises(ValueError, match="contiguous"):
        Recording(a, a, episode=[0, 1, 0, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="distinct"):
        Recording(a, a, state_names=["x", "x"])


def test_csv_roundtrip_and_limit(demo_csv):
    result = load(demo_csv)
    original = example(clean=True)
    assert result.action_names == original.action_names
    assert result.state_names == original.state_names
    for a, b in zip(result.episodes, original.episodes, strict=True):
        np.testing.assert_array_equal(a.action, b.action)
        np.testing.assert_array_equal(a.state, b.state)
        np.testing.assert_array_equal(a.time, b.time)
    limited = load(demo_csv, max_episodes=3)
    assert [e.label for e in limited.episodes] == ["0", "1", "2"]
    assert scan(limited).report["episode_limit"] == 3


@pytest.mark.parametrize(
    "value",
    [
        "",
        "action.q,state.q,state.q\n1,2,3",
        "action.q,timestamp\n1,2",
        "action.q,state.q\n1,2,3",
        "action.q,state.q\n1,x",
        "action.q,state.q,time,timestamp\n1,2,3,4",
        "action.q,state.q,frame_index\n1,2,3\n1,2,5",
    ],
)
def test_reject_bad_csv(tmp_path, value):
    path = tmp_path / "bad.csv"
    path.write_text(value)
    with pytest.raises(ValueError):
        load(path)


def sample_table():
    d = example(clean=True)
    return pa.table(
        {
            "action": np.vstack([e.action for e in d.episodes]).tolist(),
            "observation.state": np.vstack([e.state for e in d.episodes]).tolist(),
            "episode_index": np.repeat(np.arange(12), 260),
            "timestamp": np.concatenate([e.time for e in d.episodes]),
            "frame_index": np.tile(np.arange(260), 12),
            "ignored.camera": [None] * 3120,
        }
    )


def directory(tmp_path: Path):
    data = tmp_path / "data" / "chunk-000"
    data.mkdir(parents=True)
    meta = tmp_path / "meta"
    meta.mkdir()
    d = example(clean=True)
    (meta / "info.json").write_text(
        json.dumps(
            {
                "features": {
                    "action": {"names": list(d.action_names)},
                    "observation.state": {"names": {"motors": list(d.state_names)}},
                }
            }
        )
    )
    pq.write_table(pa.table({"unrelated": [1]}), meta / "episodes.parquet")
    return data


def test_v3_shards_split_one_episode(tmp_path):
    data = directory(tmp_path)
    table = sample_table()
    pq.write_table(table.slice(0, 300), data / "file-000.parquet")
    pq.write_table(table.slice(300), data / "file-001.parquet")
    d = load(tmp_path)
    assert len(d.episodes) == 12 and len(d.episodes[1]) == 260
    assert d.action_names == example().action_names and d.state_names == example().state_names
    assert scan(d).ok
    two = load(tmp_path, max_episodes=2)
    assert [len(e) for e in two.episodes] == [260, 260]
    thin = load(tmp_path, max_episodes=1)
    assert [len(e) for e in thin.episodes] == [260]


def test_v2_one_file_per_episode(tmp_path):
    data = directory(tmp_path)
    table = sample_table()
    for i in range(12):
        pq.write_table(table.slice(i * 260, 260), data / f"episode_{i:06}.parquet")
    result = scan(load(tmp_path, max_episodes=4))
    assert result.ok and result.report["rows"] == 4 * 260
    assert len(load(tmp_path).episodes) == 12


def test_bad_parquet_columns(tmp_path):
    data = directory(tmp_path)
    pq.write_table(sample_table().drop(["episode_index"]), data / "file-000.parquet")
    pq.write_table(sample_table().drop(["episode_index"]), data / "file-001.parquet")
    with pytest.raises(ValueError, match="episode_index"):
        load(tmp_path)
    with pytest.raises(ValueError, match="Expected"):
        load(tmp_path, state_key="no_such_column")


def test_parquet_null_state(tmp_path):
    path = tmp_path / "missing.parquet"
    pq.write_table(pa.table({"action": [[1], [2]], "observation.state": [[1], [None]]}), path)
    with pytest.raises(ValueError, match="numeric"):
        load(path)


def test_aloha_hdf5(tmp_path):
    for ep in example(clean=True).episodes[:3]:
        with h5py.File(tmp_path / f"{ep.label}.hdf5", "w") as f:
            f["action"] = ep.action
            f["observations/qpos"] = ep.state
    data = load(tmp_path, max_episodes=2)
    assert len(data.episodes) == 2
    assert scan(data).mapping == [0, None, 4, 6, 8, 10]
    assert scan(load(tmp_path)).ok
    assert scan(tmp_path / "0.hdf5").report["split"] == "blocks"


def test_malformed_hdf5(tmp_path):
    with h5py.File(tmp_path / "bad.h5", "w") as f:
        f["action"] = np.ones((100, 2))
    with pytest.raises(ValueError, match="/observations/qpos"):
        load(tmp_path)


@pytest.mark.parametrize("limit", [0, -1, False, 1.5])
def test_bad_limit(demo_csv, limit):
    with pytest.raises(ValueError, match="max_episodes"):
        load(demo_csv, max_episodes=limit)


def test_html_labels_are_escaped_and_sources_are_local():
    d = example(clean=True)
    a = d.episodes[0].action
    label = "</script><input autofocus><x>&"
    r = scan(Recording(a, a, source=label, action_names=[label, *d.action_names[1:]]))
    html = render(r)
    assert label not in html
    assert r"\u003c/script\u003e" in html
    assert "/*ACTMATCH_DATA*/" not in html
    assert "<script src=" not in html
    assert "observed" not in json.dumps(r.report)
    assert "observed" in html


def test_output_lifecycle(tmp_path):
    a = scan(example())
    a.write(tmp_path)
    assert (tmp_path / "report.html").read_text() == render(a)
    assert json.loads((tmp_path / "report.json").read_text()) == a.report
    with pytest.raises(ValueError, match="Cannot write"):
        a.write(tmp_path)
    with pytest.raises(ValueError, match="stale"):
        a.write(tmp_path, overwrite=True, html=False)
    a.write(tmp_path, overwrite=True)


def test_protect_symlinks(tmp_path):
    label = tmp_path / "input.txt"
    label.write_text("unchanged")
    (tmp_path / "report.json").symlink_to(label)
    with pytest.raises(ValueError, match="Cannot write"):
        scan(example()).write(tmp_path, overwrite=True)
    assert label.read_text() == "unchanged"


def test_cli_demo_and_strict_replay(tmp_path, capsys):
    dest = tmp_path / "demo"
    assert main(["demo", "--out", str(dest)]) == 0
    assert (dest / "two-arms.csv").exists()
    assert "Episode 8" in capsys.readouterr().out
    assert main(["demo", "--out", str(dest)]) == 2
    assert (
        main(
            ["scan", str(dest / "two-arms.csv"), "--out", str(tmp_path), "--strict", "--json-only"]
        )
        == 3
    )
    assert not (tmp_path / "report.html").exists()
    assert json.loads((dest / "report.json").read_text()) == json.loads(
        (tmp_path / "report.json").read_text()
    )


def test_cli_expectations(demo_csv, tmp_path):
    folder = tmp_path / "current"
    run = ["scan", str(demo_csv), "--out", str(folder), "--overwrite", "--json-only"]
    assert main(run + ["--expect-map", "0,2,4,6,8,10"]) == 0
    assert main(run + ["--expect-map", "1,2,4,6,8,10"]) == 3
    assert main(run + ["--expect-map", "1,2,4"]) == 2
    assert main(run + ["--expect-map", "x,y,z"]) == 2
    assert main(run + ["--prefix"]) == 3
    assert main(run + ["--max-lag", "-1"]) == 2
    assert main(run + ["--max-lag", "0"]) == 0
    assert main(run + ["--strict"]) == 0
    baseline = folder / "report.json"
    assert main(run + ["--against", str(baseline)]) == 2
    assert (
        main(["scan", str(demo_csv), "--out", str(tmp_path / "again"), "--against", str(baseline)])
        == 0
    )


def test_cli_errors(tmp_path):
    assert main(["scan", str(tmp_path / "missing.csv")]) == 2
    assert main(["scan", str(tmp_path)]) == 2
    target = tmp_path / "junk.png"
    target.write_text("ignored")
    assert main(["scan", str(target)]) == 2


def test_multi_key_projection(tmp_path):
    data = directory(tmp_path)
    table = sample_table()
    paired = table.column("observation.state").to_pylist()
    q, effort = [pa.array([row[i::2] for row in paired]) for i in (0, 1)]
    table = table.drop(["observation.state"]).append_column("effort", effort).append_column("q", q)
    path = data / "file-000.parquet"
    pq.write_table(table, path)
    d = load(path, state_key=["q", "effort"], interleave=True)
    assert d.state_names[:4] == ("q[0]", "effort[0]", "q[1]", "effort[1]")
    assert scan(d).mapping == [0, 2, 4, 6, 8, 10]
    assert scan(load(path, state_key=["q", "effort"])).mapping == list(range(6))
    assert (
        main(
            [
                "scan",
                str(path),
                "--state-key",
                "q",
                "--state-key",
                "effort",
                "--interleave",
                "--out",
                str(tmp_path),
                "--expect-map",
                "0,2,4,6,8,10",
            ]
        )
        == 0
    )
    with pytest.raises(ValueError, match="distinct"):
        load(path, state_key=["q", "q"])
    with pytest.raises(ValueError, match="two"):
        load(path, state_key="q", interleave=True)
