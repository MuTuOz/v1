"""Label extracted windows from the Kali orchestrator manifest schedule.

Ground truth comes from orchestration timing (what attack ran, when) plus any
target-side confirmation attached to the manifest — never from a model. One
capture (one pcap -> one window CSV) usually spans several back-to-back scenarios
with benign cooldown gaps between them, so a single attack session yields both
attack and benign windows.

Labelling rule (prespecified, conservative):
  * A window [ws, ws+W) gets an attack's (family, subtype) label ONLY if it is
    FULLY inside exactly one attack run (run.start <= ws and run.end >= ws+W).
  * A window that overlaps an attack run but is not fully inside it is a
    transition window -> excluded (excluded_reason=transition).
  * A window fully inside two different runs -> excluded (ambiguous_overlap).
  * A window overlapping no run -> benign (idle traffic) when --benign-when-idle,
    else excluded (idle_unlabeled).

Clocks on the capture host and the Kali host must be UTC/NTP-synced; the window
grid uses origin 0 so windows from different captures share the same 5-second
boundaries. Pass --clock-offset-seconds if a measured capture-vs-Kali offset
must be applied to the manifest timestamps.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from pathlib import Path

from .feature_contract import FEATURES, META_COLUMNS

LABEL_COLUMNS = ["session_id", "label_family", "label_subtype", "source_run_id",
                 "included", "excluded_reason"]


def iso_to_epoch(s: str) -> float:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def load_runs(manifest_paths: list[Path], clock_offset: float) -> list[dict]:
    runs = []
    for mp in manifest_paths:
        m = json.loads(mp.read_text())
        for r in m.get("runs", []):
            if not r.get("executed"):
                continue
            if "start_utc" not in r or "end_utc" not in r:
                continue
            family = r.get("confirmed_family") or r.get("effective_family") or r.get("intended_family")
            subtype = f"{family}_{r['intended_subtype']}"
            runs.append({
                "run_id": r["run_id"],
                "start": iso_to_epoch(r["start_utc"]) + clock_offset,
                "end": iso_to_epoch(r["end_utc"]) + clock_offset,
                "family": family,
                "subtype": subtype,
                "manifest": str(mp),
            })
    return runs


def label_row(ws: float, w: float, runs: list[dict], benign_when_idle: bool):
    end = ws + w
    fully = [r for r in runs if r["start"] <= ws and r["end"] >= end]
    overlapping = [r for r in runs if r["start"] < end and r["end"] > ws]
    if len(fully) == 1 and len(overlapping) == 1:
        r = fully[0]
        return {"label_family": r["family"], "label_subtype": r["subtype"],
                "source_run_id": r["run_id"], "included": True, "excluded_reason": ""}
    if len(fully) > 1:
        return {"label_family": "", "label_subtype": "", "source_run_id": "",
                "included": False, "excluded_reason": "ambiguous_overlap"}
    if overlapping:  # overlaps but not fully inside one -> transition / mixed
        return {"label_family": "", "label_subtype": "", "source_run_id": "",
                "included": False, "excluded_reason": "transition"}
    if benign_when_idle:
        return {"label_family": "benign", "label_subtype": "benign", "source_run_id": "",
                "included": True, "excluded_reason": ""}
    return {"label_family": "", "label_subtype": "", "source_run_id": "",
            "included": False, "excluded_reason": "idle_unlabeled"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows", type=Path, required=True, help="CSV from extract_features")
    ap.add_argument("--manifest", type=Path, action="append", required=True,
                    help="orchestrator manifest.json (repeatable)")
    ap.add_argument("--session-id", required=True, help="unique id for this capture session (used for grouped splits)")
    ap.add_argument("--benign-when-idle", action="store_true", default=True)
    ap.add_argument("--no-benign-when-idle", dest="benign_when_idle", action="store_false")
    ap.add_argument("--clock-offset-seconds", type=float, default=0.0,
                    help="add this to manifest timestamps to match the capture host clock")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    runs = load_runs(a.manifest, a.clock_offset_seconds)
    if not runs:
        raise SystemExit("no executed, timestamped runs found in the manifest(s)")

    rows = list(csv.DictReader(a.windows.open()))
    out_cols = META_COLUMNS + FEATURES + LABEL_COLUMNS
    counts: dict[str, int] = {}
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out_cols)
        w.writeheader()
        for row in rows:
            ws = float(row["window_start_utc"])
            win = float(row["window_seconds"])
            lab = label_row(ws, win, runs, a.benign_when_idle)
            row["session_id"] = a.session_id
            row.update(lab)
            w.writerow(row)
            key = lab["label_subtype"] if lab["included"] else f"EXCLUDED:{lab['excluded_reason']}"
            counts[key] = counts.get(key, 0) + 1
    print(json.dumps({"session_id": a.session_id, "windows": len(rows),
                      "runs": len(runs), "label_counts": dict(sorted(counts.items())),
                      "out": str(a.out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
