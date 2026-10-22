"""Run the demo of the features added on feature/works-verification, from the inputs in this folder.

    uv run --with pillow python demo/run_demo.py           # about 5 minutes on a laptop, no GPU needed
    uv run --with pillow python demo/run_demo.py --full    # also switches lamps off along the drive (about 15 min more)

Writes ``demo/outputs/``: ``summary.md`` (every number below, with what it means), ``summary.json``, the
verification tables, the bridge alarm reports and pictures of the tunnel results. Nothing outside ``demo/`` is read
except the code and ``configs/``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"


# --------------------------------------------------------------------------------------------
# 1. works verification
# --------------------------------------------------------------------------------------------
def works_verification() -> dict[str, Any]:
    from raasta.core.config import default_config_dir, load_config
    from raasta.verify.check import verify_works
    from raasta.verify.config import VerifyConfig
    from raasta.verify.report import write_report
    from raasta.verify.simulate import score, simulate
    from raasta.verify.survey import load_survey
    from raasta.verify.works import works_from_claims, works_from_interventions

    inp = HERE / "works_verification" / "inputs"
    out = OUT / "works_verification"
    cfg = load_config(default_config_dir(), inp / "corridors")
    vcfg = VerifyConfig.from_config(cfg)
    aug = load_survey(inp / "nh48_aug2025_run", cfg)
    mar = load_survey(inp / "nh48_mar2026_run", cfg)
    res: dict[str, Any] = {}

    # a. simulated works on the real survey: the right answer is known
    sims = []
    for seed in (7, 11, 23):
        before, claims, truth = simulate(aug, seed)
        v = verify_works(works_from_claims(claims, before, vcfg), before, aug, vcfg)
        s = score(v.table, truth)
        sims.append({"seed": seed, **{k: s[k] for k in ("claims", "judged", "right", "not_assessable")},
                     "wrong": len(s["wrong"])})  # fmt: skip
        if seed == 7:
            claims.assign(answer=claims["work_id"].map(truth)).to_csv(
                out_dir(out) / "simulated_claims.csv", index=False
            )
            v.table.to_csv(out / "simulated_verdicts.csv", index=False)
            res["simulated_table"] = s["table"]
    res["simulated"] = sims

    # b. a survey compared with itself: nothing was done, so nothing may be "done"
    # (loaded twice: the verifier reads one object passed as both as "no earlier survey", judging the road as it is)
    again = load_survey(inp / "nh48_aug2025_run", cfg)
    v = verify_works(works_from_interventions(aug, None, "standard", vcfg), aug, again, vcfg)
    res["nothing_done"] = v.summary["by_verdict"]

    # c. the real pair: NH-48 August 2025 (GoPro) and March 2026 (another camera, partly another stretch)
    v = verify_works(works_from_interventions(aug, None, "standard", vcfg), aug, mar, vcfg)
    write_report(v, out / "nh48_aug2025__mar2026")
    res["real_pair"] = {"by_verdict": v.summary["by_verdict"], "warnings": v.warnings,
                        "done": v.table.loc[v.table["verdict"] == "done", ["work_id", "treatment_code", "reason"]]
                        .to_dict("records")}  # fmt: skip
    return res


def out_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------------------------
# 2. bridge monitoring
# --------------------------------------------------------------------------------------------
def bridge_monitoring() -> dict[str, Any]:
    from raasta.shm.evaluate import evaluate_route345, evaluate_vanersborg
    from raasta.shm.report import write_assessment

    inp = HERE / "bridge_monitoring" / "inputs"
    out = out_dir(OUT / "bridge_monitoring")
    v = evaluate_vanersborg(table=pd.read_parquet(inp / "vanersborg_features.parquet"))
    write_assessment(v.assessment, out, v.metrics, name="vanersborg")
    places = json.loads((inp / "route345_places.json").read_text(encoding="utf-8"))
    prepared = (
        pd.read_parquet(inp / "route345_features.parquet"),
        places["locations"],
        places["states"],
    )
    r = evaluate_route345(prepared=prepared)
    write_assessment(r.assessment, out, r.metrics, name="route345")
    first = v.assessment.alarms[0] if v.assessment.alarms else {}
    return {
        "vanersborg": {
            k: v.metrics[k]
            for k in (
                "healthy_test_openings",
                "healthy_test_flagged",
                "false_alarms",
                "detected",
                "first_alarm",
                "hours_from_fracture_to_alarm",
                "alarm_sensors",
                "sensor_faults",
            )
        }
        | {
            "alarm_text": first.get("explanation", ""),
            "sensors_set_aside": list(v.metrics["sensors_set_aside"]),
        },
        "route345": {
            "healthy_flagged": r.metrics["healthy_flagged"],
            "healthy_tests": r.metrics["healthy_tests"],
            "damage_states_alarmed": r.metrics["damage_states_alarmed"],
            "states": [
                {k: s[k] for k in ("state", "damage", "flagged", "tests", "alarm")}
                for s in r.metrics["states"]
            ],
        },
    }


# --------------------------------------------------------------------------------------------
# 3. tunnel lighting
# --------------------------------------------------------------------------------------------
def tunnel_lighting(full: bool) -> dict[str, Any]:
    from PIL import Image

    from raasta.tunnel.baselines import spot_boxes
    from raasta.tunnel.config import TunnelConfig
    from raasta.tunnel.drive import analyse_drive, combine
    from raasta.tunnel.evaluate import evaluate, read_detections, read_labels
    from raasta.tunnel.gaps import Seen, image_gaps
    from raasta.tunnel.lamps import lit_lamps
    from raasta.tunnel.lights import _glare_mask, luminance

    cfg = TunnelConfig()
    test = HERE / "tunnel_lighting" / "inputs" / "test_set"
    out = out_dir(OUT / "tunnel_lighting")
    labels = read_labels(test / "labels.json")
    index = [json.loads(line) for line in (test / "tunnel_images.jsonl").open(encoding="utf-8")]
    groups = {r["id"]: r["tunnel"] for r in index}
    cams = json.loads((test / "cameras.json").read_text(encoding="utf-8"))
    raw = read_detections(test / "detections_rfdetr.jsonl")
    images = {
        r["id"]: np.asarray(Image.open(test / "images" / f"{r['id']}.jpg").convert("RGB"))
        for r in index
    }

    # a. lamps found, against the hand-checked marks
    lit = {i: lit_lamps(raw[i], images[i], cfg) for i in raw}
    methods = {
        "Trained detector + lit-lamp checks": {
            i: [[*k.box, k.score] for k in v] for i, v in lit.items()
        },
        "Mapillary's own street-light boxes": read_detections(test / "detections_mapillary.jsonl"),
        "Trained detector alone (score >= 0.2)": {
            i: [b for b in v if b[4] >= 0.2] for i, v in raw.items()
        },
        "Bright spots (score >= 0.99)": {
            i: [b for b in spot_boxes(images[i], cfg, 0.65) if b[4] >= 0.99] for i in images
        },
    }
    scores = {}
    for name, det in methods.items():
        e = evaluate(det, labels, groups, [0.0])
        b = e["best"]
        scores[name] = {"lamps": b.lamps, "found": b.found, "false_alarms": b.alarms,
                        "recall": round(b.recall, 3), "precision": round(b.precision, 3), "f1": round(b.f1, 3)}  # fmt: skip

    # b. lamps out in single photos: on these photos every marked lamp is lit, so a gap on a lit lamp is false
    marks = json.loads((test / "labels.json").read_text(encoding="utf-8"))
    per_photo = {"photos": 0, "usable": 0, "gaps_reported": 0, "on_a_lit_lamp": 0}
    for iid, m in marks.items():
        if iid.startswith("_") or cams[iid]["camera_type"] not in ("spherical", "perspective"):
            continue
        rgb = images[iid]
        h, w = rgb.shape[:2]
        focal = (
            cams[iid]["camera_parameters"][0] if cams[iid]["camera_type"] == "perspective" else None
        )
        res = image_gaps([Seen(k.u, k.v, k.sigma_px) for k in lit[iid]], cams[iid]["camera_type"], w, h, focal, cfg,
                         _glare_mask(rgb, cfg), luminance(rgb))  # fmt: skip
        per_photo["photos"] += 1
        per_photo["usable"] += res.usable
        for r in res.rows:
            for pu, pv in r.missing_at:
                per_photo["gaps_reported"] += 1
                per_photo["on_a_lit_lamp"] += any(
                    s == "lit" and np.hypot(x - pu, y - pv) < max(15, 0.015 * w)
                    for x, y, s in m["lamps"]
                )

    # c. a whole drive: Eidet tunnel, 225 photos about 3.5 m apart
    drive_dir = HERE / "tunnel_lighting" / "inputs" / "drive_eidet"
    photos = analyse_drive(
        drive_dir, cfg
    )  # two passes: the vanishing direction pooled over neighbouring photos
    rep = combine(photos, cfg)
    drive_res = {"photos": rep.photos, "usable": rep.usable, "spacing_m": round(rep.spacing_m, 2),
                 "lamps_lit": rep.lamps_lit, "measured_m": round(rep.measured_m), "lamps_out": len(rep.lamps_out),
                 "single_photo_suspects": len(rep.suspects), "notes": rep.notes,
                 "length_m": round(max(ph.at_m for ph in photos)), "lamps_at": rep.lamps_at,
                 "measured_spans": rep.measured_spans,
                 "out_at": [round(lo.at_m, 1) for lo in rep.lamps_out],
                 "suspects_at": [round(lo.at_m, 1) for lo in rep.suspects]}  # fmt: skip
    switch = HERE / "tunnel_lighting" / "switch_off_results.json"
    if full:
        from raasta.tunnel.drive import switch_off_test

        sw = switch_off_test(drive_dir, cfg, n_targets=15)
        switch.write_text(json.dumps(sw, indent=1), encoding="utf-8")
    drive_res["switch_off"] = (
        json.loads(switch.read_text(encoding="utf-8")) if switch.exists() else None
    )

    _pictures(
        out,
        test,
        index,
        lit,
        methods["Mapillary's own street-light boxes"],
        marks,
        drive_dir,
        photos,
    )
    return {"lamps": scores, "single_photos": per_photo, "drive": drive_res}


def _pictures(out: Path, test: Path, index, lit, mapillary, marks, drive_dir: Path, photos) -> None:
    """A few annotated photos: green, lamps found (lit-lamp checks); yellow, Mapillary's boxes; white dots, hand
    marks. And one drive photo with its row of lamps."""
    from PIL import Image, ImageDraw

    pick = ["1715745849729811", "750568253755362", "1421778339831795", "2292750038329223"]
    for iid in pick:
        if iid not in lit:
            continue
        img = Image.open(test / "images" / f"{iid}.jpg").convert("RGB")
        d = ImageDraw.Draw(img)
        for b in mapillary.get(iid, []):
            d.rectangle(b[:4], outline=(255, 220, 0), width=3)
        for k in lit[iid]:
            d.rectangle(k.box, outline=(0, 230, 90), width=4)
        for x, y, s in marks[iid]["lamps"]:
            d.ellipse(
                [x - 4, y - 4, x + 4, y + 4], fill=(255, 255, 255) if s == "lit" else (255, 60, 60)
            )
        img.thumbnail((1600, 1600))
        img.save(out / f"lamps_{iid}.jpg", quality=88)
    for ph in photos[60:]:
        if ph.row is not None and len(ph.row.lamps) >= 6:
            img = Image.open(drive_dir / "images" / f"{ph.id}.jpg").convert("RGB")
            d = ImageDraw.Draw(img)
            for j, i in enumerate(ph.row.lamps):
                k = ph.lamps[i]
                d.ellipse([k.u - 12, k.v - 12, k.u + 12, k.v + 12], outline=(0, 230, 255), width=4)
                d.text((k.u + 14, k.v - 8), str(j + 1), fill=(0, 230, 255))
            img.thumbnail((1600, 1600))
            img.save(out / f"drive_row_{ph.id}.jpg", quality=88)
            break


# --------------------------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------------------------
def write_summary(r: dict[str, Any]) -> None:
    w = r["works_verification"]
    b = r["bridge_monitoring"]
    t = r["tunnel_lighting"]
    lines = [
        "# Demo results",
        "",
        f"Run {time.strftime('%Y-%m-%d %H:%M')}. Explained in `demo/README.md`.",
        "",
    ]
    lines += [
        "## 1. Works verification",
        "",
        "Simulated works on the real NH-48 survey (right answer known):",
        "",
        "| draw | claims | judged | right | wrong | not assessable |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| seed {s['seed']} | {s['claims']} | {s['judged']} | {s['right']} | {s['wrong']} | {s['not_assessable']} |"
        for s in w["simulated"]
    ]
    lines += [
        "",
        f"Survey compared with itself (nothing done): {w['nothing_done']}",
        "",
        f"Real pair August 2025 to March 2026: {w['real_pair']['by_verdict']}",
        "",
    ]
    lines += [f"- warning: {x}" for x in w["real_pair"]["warnings"]]
    lines += [f"- done: {d['treatment_code']}: {d['reason']}" for d in w["real_pair"]["done"]]
    v, rt = b["vanersborg"], b["route345"]
    lines += ["", "## 2. Bridge monitoring", "",
              f"Vänersborg: {v['healthy_test_openings']} healthy openings tested, {v['false_alarms']} false alarms "
              f"({v['healthy_test_flagged']} single openings flagged, none twice in a row). Crack detected: "
              f"{v['detected']}, {v['hours_from_fracture_to_alarm']} h after it formed, at {', '.join(v['alarm_sensors'] or [])}.",
              "", f"Alarm: {v['alarm_text']}", "",
              f"Sensor faults: {v['sensor_faults']}; set aside as erratic: {v['sensors_set_aside']}", "",
              f"Route 345: healthy tests flagged {rt['healthy_flagged']} of {rt['healthy_tests']}; damage cases alarmed "
              f"{rt['damage_states_alarmed']} of {len(rt['states'])}.", ""]  # fmt: skip
    lines += [
        f"- {s['state']}: {s['damage']} | flagged {s['flagged']} of {s['tests']} | alarm {s['alarm']}"
        for s in rt["states"]
    ]
    lines += [
        "",
        "## 3. Tunnel lighting",
        "",
        "Lamps found on 69 hand-checked photos (355 lit lamps, 12 tunnels):",
        "",
        "| method | found | false alarms | recall | precision | F1 |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {n} | {s['found']}/{s['lamps']} | {s['false_alarms']} | {s['recall']} | {s['precision']} | {s['f1']} |"
        for n, s in t["lamps"].items()
    ]
    sp, dr = t["single_photos"], t["drive"]
    lines += ["", f"Lamps out, single photos: {sp['usable']} of {sp['photos']} photos usable, {sp['gaps_reported']} "
              f"missing lamps reported, {sp['on_a_lit_lamp']} of them on a lamp that is lit.", "",
              f"Eidet drive: {dr['photos']} photos ({dr['usable']} usable), lamp spacing {dr['spacing_m']} m, "
              f"{dr['lamps_lit']} lit lamps over {dr['measured_m']} m, {dr['lamps_out']} lamps reported out, "
              f"{dr['single_photo_suspects']} single-photo calls set aside."]  # fmt: skip
    if dr.get("switch_off"):
        s = dr["switch_off"]
        lines += ["", f"Lamps switched off along the drive: found {s['found']} of {s['targets']}; other lamps "
                  f"wrongly reported out: {s['others']}."]  # fmt: skip
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--full", action="store_true", help="also switch lamps off along the drive (slow)"
    )
    ap.add_argument("--only", choices=["works", "bridge", "tunnel"], help="run one part")
    a = ap.parse_args()
    out_dir(OUT)
    r: dict[str, Any] = {}
    prev = OUT / "summary.json"
    if a.only and prev.exists():
        r = json.loads(prev.read_text(encoding="utf-8"))
    parts = {"works": ("works_verification", works_verification), "bridge": ("bridge_monitoring", bridge_monitoring),
             "tunnel": ("tunnel_lighting", lambda: tunnel_lighting(a.full))}  # fmt: skip
    for key, (name, fn) in parts.items():
        if a.only and a.only != key:
            continue
        t0 = time.time()
        print(f"{name} ...", flush=True)
        r[name] = fn()
        print(f"{name} done in {time.time() - t0:.0f} s", flush=True)
    if all(k in r for k in ("works_verification", "bridge_monitoring", "tunnel_lighting")):
        write_summary(r)
        print(f"wrote {OUT / 'summary.md'}")
    else:
        (OUT / "summary.json").write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
