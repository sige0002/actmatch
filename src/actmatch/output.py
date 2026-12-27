"""Export a standalone report. JSON contains aggregate evidence, HTML adds sampled traces."""

from __future__ import annotations

import json
import os
import tempfile
from importlib.resources import files
from pathlib import Path

from .audit import Audit


def _json(value) -> str:
    return json.dumps(value, allow_nan=False, ensure_ascii=True, separators=(",", ":"))


def render(audit: Audit, *, training: dict | None = None) -> str:
    # Keep arbitrary labels inert even in the HTML parser's raw-text state.
    data = _json({"report": audit.report, "traces": audit.traces, "training": training})
    data = data.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    template = files("actmatch").joinpath("report.html").read_text(encoding="utf-8")
    return template.replace("/*ACTMATCH_DATA*/", data)


def write(
    audit: Audit,
    folder: Path,
    *,
    overwrite: bool,
    html: bool,
    demo_csv: str | None = None,
    training: dict | None = None,
) -> None:
    outputs = {"report.json": json.dumps(audit.report, indent=2, allow_nan=False) + "\n"}
    if html:
        outputs["report.html"] = render(audit, training=training)
    if demo_csv is not None:
        outputs["two-arms.csv"] = demo_csv
    if not html and (folder / "report.html").exists():
        raise ValueError("A stale report.html would remain. Choose another --out folder")
    folder.mkdir(exist_ok=True, parents=True)
    for name in outputs:
        target = folder / name
        if target.is_symlink() or (target.exists() and (not overwrite or not target.is_file())):
            raise ValueError(f"Cannot write {target}. Choose another --out or use --overwrite")
    for name, content in outputs.items():
        with tempfile.NamedTemporaryFile(dir=folder, delete=False, mode="w", encoding="utf-8") as f:
            tmp = Path(f.name)
            f.write(content)
        try:
            if overwrite:
                os.replace(tmp, folder / name)
            else:
                os.link(tmp, folder / name)
        finally:
            tmp.unlink(missing_ok=True)
