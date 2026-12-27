"""Command-line entry point."""

from __future__ import annotations

import argparse
import csv
import sys
from importlib.metadata import version
from pathlib import Path

from .anchors import AnchorMap, Refused
from .audit import scan
from .data import load
from .demo import csv_text, example
from .output import write


def _arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="actmatch", description="Find which robot action tracks which state column."
    )
    parser.add_argument("--version", action="version", version="%(prog)s " + version("actmatch"))
    sub = parser.add_subparsers(dest="mode", required=True)
    demo = sub.add_parser("demo", help="Scan a synthetic two-arm log with known wiring changes")
    run = sub.add_parser("scan", help="Inspect a LeRobot dataset, CSV, Parquet file or ALOHA HDF5")
    for p in (demo, run):
        p.add_argument("--out", type=Path, default=Path("actmatch-report"), help="Report directory")
        p.add_argument("--overwrite", action="store_true", help="Replace existing report files")
        p.add_argument("--json-only", action="store_true", help="Skip HTML and sampled plots")
    demo.add_argument(
        "--training", action="store_true", help="Use clean data and build a map and training chunks"
    )
    propose = sub.add_parser("map", help="Propose a signed state projection for relative actions")
    propose.add_argument(
        "--absolute", metavar="I,J", help="Keep these zero-based action indices absolute, e.g. 6,13"
    )
    propose.add_argument(
        "--angular", action="store_true", help="Also test exact degree/radian factors"
    )
    propose.add_argument(
        "--review", type=Path, help="New HTML file with an interactive target example"
    )
    propose.add_argument("--out", type=Path, default=Path("anchors.json"), help="New JSON file")
    apply = sub.add_parser("apply", help="Recheck a reviewed map and write training chunks")
    apply.add_argument("source", type=Path, help="Local input file or directory")
    apply.add_argument("--map", required=True, type=Path, help="Reviewed anchors.json")
    apply.add_argument("--out", type=Path, default=Path("train.npz"), help="New NPZ file")
    apply.add_argument("--horizon", type=int, default=1, help="Rows in each full chunk (default 1)")
    apply.add_argument("--stride", type=int, default=1, help="Distance between chunk starts")
    for p in (run, propose):
        p.add_argument("source", type=Path, help="Local input file or directory")
        p.add_argument(
            "--max-lag", type=int, default=8, help="Search ± this many samples (default 8)"
        )
        p.add_argument("--action-key", default="action", help="Vector column for Parquet")
        p.add_argument(
            "--state-key",
            action="append",
            help="Parquet vector key, repeat to stack (default observation.state)",
        )
        p.add_argument(
            "--interleave", action="store_true", help="Interleave equal-width state keys by joint"
        )
    run.add_argument(
        "--max-episodes", type=int, help="Inspect the first N complete episodes in file order"
    )
    run.add_argument("--expect-map", help="Require these state indices, e.g. 0,2,4")
    run.add_argument(
        "--prefix", action="store_true", help="Test same-index value and near-identity transform"
    )
    run.add_argument("--against", type=Path, help="Check against a prior consistent report.json")
    run.add_argument(
        "--strict", action="store_true", help="Exit 3 on unresolved channels or review flags"
    )
    return parser


def _print(report: dict) -> None:
    def clean(item):
        return str(item).encode("unicode_escape").decode("ascii")

    print(f"ActMatch    {report['status'].upper()}    {clean(report['source'])}")
    print(
        f"{report['rows']:,} rows    {len(report['fit'])} fit + {len(report['test'])} test "
        f"{report['split']}    lag ±{report['max_lag']} samples"
    )
    print("Action  State   Kind      Gain       Lag   Test score   Notes")
    for row in report["channels"]:
        i = row["action"]
        j = row["state"]
        state = "?" if j is None else f"S{j}"
        notes = ", ".join([*row["unresolved"], *row["flags"]])
        model = row["relation"] or "—"
        gain = "—" if row["gain"] is None else f"{row['gain']:+.5g}"
        lag = "—" if row["lag"] is None else f"{row['lag']:+d}"
        print(
            f"A{i:<6} {state:<7} {model:<9} {gain:<10} {lag:>3}   {row['test_score']:+.3f}        {notes}".rstrip()
        )
    if report["episode_limit"] is not None:
        print(f"Subset     first {report['episode_limit']} episodes at most")
    print("Index map  " + str(report["mapping"]).replace("None", "?"))
    for code in report["flags"]:
        print(f"Review     {code}")
    by_episode = {}
    for m in report["channels"]:
        for e in m["episodes"]:
            for issue in e["flags"]:
                by_episode.setdefault((e["episode"], issue), []).append(str(m["action"]))
    for (episode, issue), ids in list(by_episode.items())[:8]:
        print(f"Episode {clean(episode)}    {issue}    actions {', '.join(ids)}")
    if len(by_episode) > 8:
        print(f"+ {len(by_episode) - 8} more findings in report.json")


def _projection(plan: AnchorMap, path: Path) -> None:
    print("Review before training. Check the position convention, signs and units.")
    for i, axis in enumerate(plan.axes):
        rule = (
            "absolute (unchanged)"
            if axis is None
            else f"subtract {axis.multiplier:+.10g} × state[{axis.state}] at the chunk start"
        )
        print(f"A{i}  {rule}")
    print("Map       ", path)


def _training(plan: AnchorMap, source, path: Path, horizon: int, stride: int) -> None:
    batch = plan.apply(source, horizon=horizon, stride=stride)
    batch.write(path)
    print(f"Training    {path}    targets {batch.targets.shape}    anchors {batch.anchors.shape}")


def _map_command(args) -> None:
    if args.out.exists() or args.out.is_symlink():
        raise ValueError(f"Choose a new --out path. {args.out} already exists")
    if args.mode == "apply":
        _training(AnchorMap.read(args.map), args.source, args.out, args.horizon, args.stride)
        return
    if args.review is not None and args.review.resolve() == args.out.resolve():
        raise ValueError("Choose distinct paths for --review and --out")
    absolute = [] if args.absolute is None else [int(i) for i in args.absolute.split(",")]
    plan = AnchorMap.fit(
        args.source,
        absolute=absolute,
        angular=args.angular,
        max_lag=args.max_lag,
        state_key=args.state_key or "observation.state",
        action_key=args.action_key,
        interleave=args.interleave,
        review=args.review,
    )
    if args.review:
        print("Preview   ", args.review)
    plan.write(args.out)
    _projection(plan, args.out)


def main(argv=None) -> int:
    args = _arguments().parse_args(argv)
    csv_data = None
    preview = None
    try:
        if args.mode in ("map", "apply"):
            _map_command(args)
            return 0
        if args.mode == "demo":
            if args.training and (args.overwrite or args.out.exists()):
                raise ValueError("The training demo needs a new directory without --overwrite")
            demo = example(clean=args.training)
            result = scan(demo, preview=not args.json_only)
            csv_data = csv_text(demo)
            if args.training:
                plan = AnchorMap.fit(demo, absolute=(2, 5), angular=True)
                preview = plan._preview(demo)
        else:
            if args.against and args.against.resolve() == (args.out / "report.json").resolve():
                raise ValueError("Use a separate output folder to preserve the reference")
            if args.source.is_file() and args.source.resolve() in {
                (args.out / name).resolve() for name in ("report.json", "report.html")
            }:
                raise ValueError("Output would overwrite the input")
            expected = None
            if args.expect_map is not None:
                expected = [int(part) for part in args.expect_map.split(",")]
            data = load(
                args.source,
                state_key=args.state_key or "observation.state",
                interleave=args.interleave,
                action_key=args.action_key,
                max_episodes=args.max_episodes,
            )
            result = scan(
                data,
                max_lag=args.max_lag,
                prefix=args.prefix,
                expect_map=expected,
                against=args.against,
                preview=not args.json_only,
            )
        write(
            result,
            args.out,
            overwrite=args.overwrite,
            html=not args.json_only,
            demo_csv=csv_data,
            training=preview,
        )
        if args.mode == "demo" and args.training:
            source = args.out / "two-arms.csv"
            plan.write(args.out / "anchors.json")
            _projection(plan, args.out / "anchors.json")
            _training(plan, source, args.out / "train.npz", 16, 1)
    except Refused as exc:
        print(f"actmatch: refused export. {exc}", file=sys.stderr)
        return 3
    except (ValueError, TypeError, OSError, csv.Error, OverflowError) as exc:
        print(f"actmatch: {exc}", file=sys.stderr)
        return 2
    _print(result.report)
    print("Report    ", args.out / ("report.json" if args.json_only else "report.html"))
    if (
        args.mode == "scan"
        and (args.strict or args.against or args.prefix or args.expect_map is not None)
        and not result.ok
    ):
        return 3
    return 0
