"""Before/after check of a sign detector on the boxes a person judged (8 October 2026 audit).

For each judged traffic_sign box (right / wrong) the detector is run on the same blurred frame; the box counts as kept if a
detection of at least ``--conf`` overlaps it (IoU >= 0.5). A better detector keeps the right boxes and loses the wrong ones.
This is a proxy on 62 boxes, not a precision measurement: it cannot see new false boxes the detector adds elsewhere.

    uv run python scripts/sign_proxy_check.py --weights data/weights/signs/signs_rfdetr_m_v1.onnx --conf 0.25 0.35 0.5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

AUDITS = {  # corridor -> (audited run, human audit csv column source is metrics file; csv given by --csv-dir)
    "nh48_delhi_manesar": ("20261003T140805Z-dee56d67", "audit.csv"),
    "nh352_rohtak_20260311": ("20261005T111102Z-a02766ba", "audit (1).csv"),
}


def iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def judged_boxes(data: Path, csv_dir: Path) -> pd.DataFrame:
    """Judged sign boxes with coordinates, found in the corridor's raw detections by image id and score."""
    out = []
    for corridor, (run, csv) in AUDITS.items():
        a = pd.read_csv(csv_dir / csv, dtype=str).fillna("")
        a = a[(a["class_name"] == "traffic_sign") & a["verdict"].isin(["tp", "fp"])].copy()
        a["score"] = a["score"].astype(float)
        raw = pd.read_parquet(data / "gpu" / corridor / "detections_raw.parquet")
        raw = raw[(raw["model"] == "B") & (raw["class_name"] == "traffic_sign")]
        for r in a.itertuples():
            hit = raw[(raw["image_id"] == r.image_id) & ((raw["score"] - r.score).abs() < 6e-4)]
            if hit.empty:
                continue
            h = hit.iloc[0]
            out.append({"corridor": corridor, "run": run, "image_id": r.image_id, "verdict": r.verdict,
                        "box": (h.x1, h.y1, h.x2, h.y2)})  # fmt: skip
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--weights", type=Path, required=True, help="RF-DETR ONNX export of a sign detector"
    )
    ap.add_argument("--conf", type=float, nargs="+", default=[0.25])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--csv-dir", type=Path, default=Path.home() / "Downloads")
    a = ap.parse_args()
    import cv2
    import onnxruntime as ort

    from raasta.models.rfdetr_onnx import RfdetrOnnxDetector, slot_classes

    session = ort.InferenceSession(str(a.weights), providers=["CPUExecutionProvider"])
    model = RfdetrOnnxDetector("B", a.weights, slot_classes(session), "proxy", default_conf=min(a.conf), max_det=300,
                               session=session)  # fmt: skip
    boxes = judged_boxes(a.data, a.csv_dir)
    print(
        f"{len(boxes)} judged sign boxes matched ({(boxes['verdict'] == 'tp').sum()} right, {(boxes['verdict'] == 'fp').sum()} wrong)"
    )
    best: list[dict[str, float]] = []
    for r in boxes.itertuples():
        path = a.data / "runs" / r.run / "S02_blur" / "images_blurred" / f"{r.image_id}.jpg"
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        found = model.predict_arrays([img], [r.image_id], {"traffic_sign": min(a.conf)})[0]
        dets = [(d.box_xyxy, d.score) for d in found if d.class_name == "traffic_sign"]
        best.append(
            {
                c: max([s for d, s in dets if iou(d, r.box) >= 0.5 and s >= c], default=0.0)
                for c in a.conf
            }
        )
    for c in a.conf:
        kept = pd.Series([b[c] > 0 for b in best])
        right, wrong = boxes["verdict"] == "tp", boxes["verdict"] == "fp"
        print(json.dumps({"conf": c, "right_kept": f"{int((kept & right).sum())}/{int(right.sum())}",
                          "wrong_kept": f"{int((kept & wrong).sum())}/{int(wrong.sum())}"}))  # fmt: skip


if __name__ == "__main__":
    main()
