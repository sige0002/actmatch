"""Command-line entry point."""

from __future__ import annotations

import argparse
import csv
import sys
from importlib.metadata import version
from pathlib import Path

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
    run.add_argument("source", type=Path, help="Local input file or directory")
    run.add_argument(
        "--max-lag", type=int, default=8, help="Search ± this many samples (default 8)"
    )
    run.add_argument("--action-key", default="action", help="Vector column for Parquet")
    run.add_argument(
        "--state-key",
        action="append",
        help="Parquet vector key, repeat to stack (default observation.state)",
    )
    run.add_argument(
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


def main(argv=None) -> int:
    args = _arguments().parse_args(argv)
    csv_data = None
    try:
        if args.mode == "demo":
            demo = example()
            result = scan(demo, preview=not args.json_only)
            csv_data = csv_text(demo)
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
            result, args.out, overwrite=args.overwrite, html=not args.json_only, demo_csv=csv_data
        )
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
