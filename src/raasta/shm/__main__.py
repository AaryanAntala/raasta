"""``python -m raasta.shm``: run the bridge monitor on a public test dataset and write the report.

Examples::

    python -m raasta.shm vanersborg --folder data/raw/shm/vanersborg/csv --healthy-until 2023-03-01
    uv run --with h5py python -m raasta.shm route345 --file data/raw/shm/route345/Rt345Bridge.h5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from raasta.shm.evaluate import evaluate_route345, evaluate_vanersborg
from raasta.shm.report import _plain, write_assessment


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m raasta.shm", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="dataset", required=True)
    v = sub.add_parser("vanersborg", help="Vänersborg bascule bridge (strain during openings)")
    v.add_argument("--folder", type=Path, required=True, help="folder of the dataset's CSV files")
    v.add_argument(
        "--healthy-until",
        default="2023-03-01",
        help="openings before this date (UTC) are the healthy period",
    )
    r = sub.add_parser("route345", help="Route 345 road bridge (vibration during vehicle passes)")
    r.add_argument("--file", type=Path, required=True, help="Rt345Bridge.h5")
    for p in (v, r):
        p.add_argument(
            "--out", type=Path, default=None, help="output folder (default: data/shm/<dataset>)"
        )
    args = ap.parse_args(argv)

    if args.dataset == "vanersborg":
        ev = evaluate_vanersborg(args.folder, args.healthy_until)
    else:
        ev = evaluate_route345(args.file)
    out = args.out or Path("data") / "shm" / args.dataset
    csv_path, json_path = write_assessment(ev.assessment, out, ev.metrics, name=args.dataset)
    print(json.dumps(_plain(ev.metrics), indent=2, ensure_ascii=False))
    for a in ev.assessment.alarms:
        print(f"ALARM {a['time']}: {a['explanation']}. {a['inspect']}")
    for f in ev.assessment.sensor_faults:
        print(
            f"SENSOR FAULT {f['sensor']}: {f['reason']} (from {f['first_time']}, {f['events']} events)"
        )
    for w in ev.assessment.detectability.get("warnings", []):
        print(f"LIMIT: {w}")
    print(f"wrote {csv_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
