"""Video ingestion (ADR-018), supplementary detectors and the vehicle mask (ADR-017), upload API."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from raasta.core.config import Config, SupplementEntry, VehicleMask, default_config_dir, load_config
from raasta.models.registry import blind_classes, detector_roles
from raasta.stages.s03_detect import mask_vehicles, merge_supplements
from raasta.training.convert.common import ImageRecord
from raasta.training.convert.open_sets import dedupe, rod_files_to_fetch
from raasta.video import (
    Fix,
    VideoError,
    focal_normalised,
    haversine_m,
    listing,
    plan_frames,
    read_track,
)


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


# ------------------------------------------------------------------ track and frame plan
GPX = """<?xml version="1.0"?><gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>
<trkpt lat="28.40000" lon="77.00000"><time>2025-08-08T03:00:00Z</time></trkpt>
<trkpt lat="28.40000" lon="77.00100"><time>2025-08-08T03:00:10Z</time></trkpt>
<trkpt lat="28.40000" lon="77.00200"><time>2025-08-08T03:00:20Z</time></trkpt>
<trkpt lat="28.40000" lon="77.00300"><time>2025-08-08T03:00:30Z</time></trkpt>
</trkseg></trk></gpx>"""


def test_read_gpx_and_csv(tmp_path: Path) -> None:
    g = tmp_path / "t.gpx"
    g.write_text(GPX)
    fixes = read_track(g)
    assert len(fixes) == 4 and fixes[1].lon == pytest.approx(77.001)
    assert fixes[1].t - fixes[0].t == pytest.approx(10.0)
    c = tmp_path / "t.csv"
    c.write_text("Time,Latitude,Longitude\n1754622000,28.4,77.0\n1754622010,28.4,77.001\n")
    assert [f.lon for f in read_track(c)] == [77.0, 77.001]


def test_track_without_times_is_refused(tmp_path: Path) -> None:
    g = tmp_path / "t.gpx"
    g.write_text(
        '<gpx><trk><trkseg><trkpt lat="1" lon="2"/><trkpt lat="1" lon="3"/></trkseg></trk></gpx>'
    )
    with pytest.raises(VideoError, match="timed"):
        read_track(g)


def track_line(n: int = 31, speed_ms: float = 10.0) -> list[Fix]:
    """Due east along a parallel at ``speed_ms``, one fix per second."""
    m_per_deg = (
        haversine_m(np.array([28.4]), np.array([77.0]), np.array([28.4]), np.array([77.001]))[0]
        / 0.001
    )
    return [Fix(1000.0 + k, 28.4, 77.0 + k * speed_ms / m_per_deg) for k in range(n)]


def test_plan_takes_one_frame_per_step_with_eastward_heading() -> None:
    track = track_line()
    plan = plan_frames(track, fps=30.0, n_frames=30 * 30, start_t=1000.0, step_m=5.0)
    gaps = np.diff(plan["dist_m"].to_numpy())
    assert (
        gaps.min() >= 5.0 - 1e-6 and gaps.max() < 5.0 + 10.0 / 30 + 1e-6
    )  # never closer than a step
    assert plan["heading_deg"].between(89.0, 91.0).all()
    assert len(plan) == pytest.approx(300 / 5, abs=2)  # 300 m at 5 m


def test_plan_skips_standstill_and_needs_overlap() -> None:
    still = [Fix(1000.0 + k, 28.4, 77.0) for k in range(30)]
    with pytest.raises(VideoError, match="minimum speed"):
        plan_frames(still, fps=30.0, n_frames=900, start_t=1000.0)
    with pytest.raises(VideoError, match="do not overlap"):
        plan_frames(track_line(), fps=30.0, n_frames=300, start_t=5000.0)


def test_plan_uses_the_clock_offset() -> None:
    track = track_line()
    a = plan_frames(track, fps=10.0, n_frames=100, start_t=1000.0, step_m=5.0)
    b = plan_frames(
        track, fps=10.0, n_frames=100, start_t=1010.0, step_m=5.0
    )  # the video starts 10 s later
    assert b["lon"].iloc[0] > a["lon"].iloc[0]  # ... so its first frame is further east


def test_listing_matches_the_mapillary_columns_and_intrinsics() -> None:
    plan = plan_frames(track_line(), fps=10.0, n_frames=300, start_t=1000.0, step_m=5.0)
    ids = [f"v_{k}" for k in range(len(plan))]
    lst = listing(plan, ids, {"width": 1920, "height": 1080}, "seq", hfov_deg=90.0)
    from raasta.video import LISTING_COLUMNS

    assert list(lst.columns) == LISTING_COLUMNS
    f = lst["camera_parameters"].iloc[0][0]
    assert f * 1920 == pytest.approx(960.0)  # 90 degrees: focal = half the width
    assert focal_normalised(90.0, 1080, 1920) == pytest.approx(540.0 / 1920)


# ------------------------------------------------------------------ supplements and vehicle mask
def with_supplements(cfg: Config, untrained: list[str] | None = None) -> Config:
    """The config plus a test supplement ``surface`` of Model A (ravelling and patch) with an ONNX export."""
    a = cfg.models.registry["A"]
    sup = SupplementEntry(
        **{
            **a.model_dump(),
            "onnx_weights": "s.onnx",
            "onnx_sha256": "0" * 64,
            "adds_to": "A",
            "classes": ["ravelling", "patch"],
            "untrained_classes": untrained or [],
        }
    )
    models = cfg.models.model_copy(
        update={"supplements": {**cfg.models.supplements, "surface": sup}}
    )
    return cfg.model_copy(update={"models": models})


def trained(cfg: Config) -> Config:
    """The project's supplements as if each had its ONNX export (they are trained after the code is in place)."""
    sups = {
        n: s.model_copy(update={"onnx_weights": f"{n}.onnx", "onnx_sha256": "0" * 64})
        for n, s in cfg.models.supplements.items()
    }
    return cfg.model_copy(update={"models": cfg.models.model_copy(update={"supplements": sups})})


def test_supplement_covers_its_classes(cfg: Config) -> None:
    c = with_supplements(cfg)
    roles = detector_roles(c)
    assert roles[:2] == ["A", "B"] and "surface" in roles  # every supplement with an ONNX export runs
    blind = blind_classes(c, "mapillary")
    assert "ravelling" not in blind and "patch" not in blind and "edge_break" in blind
    # without such a supplement, Model A's untrained classes stay blind
    assert {"ravelling", "patch"} <= blind_classes(cfg, "mapillary")


def test_supplement_classes_must_belong_to_the_parent(cfg: Config) -> None:
    from pydantic import ValidationError

    a = cfg.models.registry["A"]
    with pytest.raises(ValidationError):
        SupplementEntry(**{**a.model_dump(), "adds_to": "A", "classes": []})


def det_rows(
    rows: list[tuple[str, str, int, float, tuple[float, float, float, float]]],
) -> pd.DataFrame:
    return pd.DataFrame([
        {"det_id": f"d{k}", "image_id": "img", "model": m, "class_name": c, "class_id": i, "score": s,
         "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3], "raw_id": f"r{k}"}
        for k, (m, c, i, s, b) in enumerate(rows)
    ])  # fmt: skip


def test_merge_supplements_replaces_the_parent_classes(cfg: Config) -> None:
    c = with_supplements(cfg)
    det = det_rows([
        ("A", "pothole", 0, 0.9, (0, 0, 10, 10)),
        ("A", "ravelling", 4, 0.3, (0, 0, 10, 10)),   # the parent never learnt this class: dropped
        ("surface", "ravelling", 0, 0.7, (5, 5, 20, 20)),
        ("surface", "patch", 1, 0.6, (5, 5, 20, 20)),
    ])  # fmt: skip
    out = merge_supplements(det, c)
    ids = c.taxonomy.model_a.ids()
    assert sorted(out["class_name"]) == ["patch", "pothole", "ravelling"]
    assert set(out["model"]) == {"A"}
    assert out.set_index("class_name")["class_id"].to_dict() == {
        "pothole": 0,
        "ravelling": ids["ravelling"],
        "patch": ids["patch"],
    }
    assert out.loc[out["class_name"] == "ravelling", "score"].item() == 0.7


def test_vehicle_mask_drops_boxes_inside_vehicles() -> None:
    vm = VehicleMask(
        onnx_weights="v.onnx", onnx_sha256="0" * 64, imgsz=576, licence_tier="production",
        classes=["bus", "truck"], conf=0.4, min_inside=0.6, roles=["A", "B"],
    )  # fmt: skip
    det = det_rows([
        ("A", "pothole", 0, 0.8, (110, 410, 150, 440)),   # on the lorry's tyre: inside
        ("A", "pothole", 0, 0.8, (500, 600, 540, 640)),   # on the road
        ("B", "traffic_sign", 0, 0.8, (180, 210, 220, 250)),  # rear triangle of the bus
    ])  # fmt: skip
    veh = pd.DataFrame([
        {"image_id": "img", "class_name": "truck", "score": 0.9, "x1": 100, "y1": 300, "x2": 300, "y2": 450},
        {"image_id": "img", "class_name": "bus", "score": 0.3, "x1": 150, "y1": 150, "x2": 400, "y2": 300},  # below conf
    ])  # fmt: skip
    kept, n = mask_vehicles(det, veh, vm)
    assert n == 1 and list(kept["x1"]) == [500, 180]
    veh.loc[1, "score"] = 0.9
    kept, n = mask_vehicles(det, veh, vm)
    assert n == 2 and list(kept["x1"]) == [500]


# ------------------------------------------------------------------ converters
def test_dedupe_keeps_the_newer_subset_and_groups_near_duplicates(tmp_path: Path) -> None:
    recs = [
        ImageRecord(k, tmp_path / f"{k}.jpg", 10, 10, k, s)
        for k, s in (("a1", "ws_v1"), ("a2", "ws_v2"), ("b1", "ws_v1"), ("b2", "ws_v1"))
    ]
    hashes = {"a1": "h1", "a2": "h1", "b1": "h2", "b2": "h2"}
    kept, n = dedupe(recs, hash_of=lambda p: hashes[p.stem])
    assert n == 1 and [r.key for r in kept] == ["a2", "b1", "b2"]
    assert kept[1].group == kept[2].group  # within-subset near-duplicates share a split


def test_rod_selection_takes_every_guard_rail_image() -> None:
    texts = {
        f"train/labels/{k}.txt": ("13 0.5 0.5 0.1 0.1\n" if k % 4 == 0 else "2 0.5 0.5 0.1 0.1\n")
        for k in range(40)
    }
    picked = rod_files_to_fetch(texts, guard_rail_id=13, background_every=10)
    pos = [p for p in texts if texts[p].startswith("13")]
    assert set(pos) <= set(picked) and len(picked) == len(pos) + 3


# ------------------------------------------------------------------ upload API
def test_uploads_are_off_unless_allowed(cfg: Config, tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from raasta.api.app import create_app

    client = TestClient(create_app(tmp_path, cfg, []))
    assert client.get("/uploads/config").json()["allowed"] is False
    r = client.post(
        "/uploads",
        files={"video": ("a.mp4", b"x"), "track": ("a.gpx", b"x")},
        data={"name": "Test road"},
    )
    assert r.status_code == 403


def test_upload_checks_types_and_starts_one_worker(
    cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from raasta.api import uploads
    from raasta.api.app import create_app

    started: list[list[str]] = []

    class FakeProc:
        def __init__(self, cmd: list[str], **kw: object) -> None:
            started.append(cmd)

        def poll(self) -> None:  # still running
            return None

    monkeypatch.setattr(uploads.subprocess, "Popen", FakeProc)
    client = TestClient(create_app(tmp_path, cfg, [], allow_uploads=True, max_upload_mb=1))
    bad = client.post(
        "/uploads",
        files={"video": ("a.exe", b"x"), "track": ("a.gpx", b"x")},
        data={"name": "Test road"},
    )
    assert bad.status_code == 400
    big = client.post(
        "/uploads",
        files={"video": ("a.mp4", b"x" * (2 << 20)), "track": ("a.gpx", b"x")},
        data={"name": "Test road"},
    )
    assert big.status_code == 413
    ok = client.post("/uploads", files={"video": ("../../evil.mp4", b"video"), "track": ("t.gpx", GPX.encode())},
                     data={"name": "SH 12 test", "road_ref": "SH 12", "hfov_deg": "100"})  # fmt: skip
    assert ok.status_code == 202, ok.text
    job = ok.json()
    cmd = started[0]
    assert Path(cmd[cmd.index("--video") + 1]).parts[-2:] == (
        job["id"],
        "video.mp4",
    )  # the client's file name is never used
    assert cmd[cmd.index("--ref") + 1] == "SH 12" and "--delete-inputs" in cmd
    busy = client.post(
        "/uploads",
        files={"video": ("a.mp4", b"v"), "track": ("a.gpx", b"x")},
        data={"name": "Another road"},
    )
    assert busy.status_code == 409
    st = client.get(f"/uploads/{job['id']}").json()
    assert st["state"] == "queued" and st["name"] == "SH 12 test"
    (tmp_path / "uploads" / job["id"] / "status.json").write_text(
        json.dumps({"state": "failed", "steps": {}, "error": "bad track"})
    )
    assert client.get(f"/uploads/{job['id']}").json()["error"] == "bad track"
    assert client.get("/uploads/not-a-job").status_code == 404


def test_weak_supplement_classes_are_dropped(cfg: Config) -> None:
    c = with_supplements(cfg, untrained=["ravelling", "patch"])
    det = det_rows([
        ("surface", "ravelling", 0, 0.9, (0, 0, 10, 10)),  # configured as untrained in the surface model
        ("surface", "patch", 1, 0.6, (5, 5, 20, 20)),  # also switched off
        ("delineator", "delineator", 0, 0.7, (5, 5, 9, 30)),
    ])  # fmt: skip
    out = merge_supplements(det, c)
    assert list(out["class_name"]) == ["delineator"] and list(out["model"]) == ["B"]


def test_longest_run_bridges_short_gaps() -> None:
    from raasta.sources.osm import longest_run

    flags = [False, True, True, False, True, True, True, False, False, False, False, True]
    assert longest_run(flags, max_gap=1) == (1, 6)  # one missing fix under a flyover is bridged
    assert longest_run(flags, max_gap=0) == (4, 6)
    assert longest_run([False, False], max_gap=3) is None


def test_ingest_frames_places_each_frame_at_its_time_and_keeps_bytes(tmp_path: Path) -> None:
    import cv2

    from raasta.video import ingest_frames

    track = track_line(n=31, speed_ms=10.0)
    gpx = tmp_path / "t.gpx"
    pts = "".join(
        f'<trkpt lat="{f.lat}" lon="{f.lon}"><time>{pd.Timestamp(f.t, unit="s", tz="UTC").isoformat()}</time></trkpt>'
        for f in track
    )
    gpx.write_text(f"<gpx><trk><trkseg>{pts}</trkseg></trk></gpx>")
    (tmp_path / "img").mkdir()
    rows = ["file,time"]
    for k in range(5):
        cv2.imwrite(
            str(tmp_path / "img" / f"clip-a_{k:04d}.jpg"), np.full((40, 80, 3), k * 40, np.uint8)
        )
        rows.append(f"img/clip-a_{k:04d}.jpg,{1005 + 2 * k}")
    rows.append("img/clip-a_0000.jpg,5000")  # outside the track: ignored
    (tmp_path / "frames.csv").write_text("\n".join(rows))
    m = ingest_frames(tmp_path / "frames.csv", gpx, "c1", tmp_path / "data", hfov_deg=90.0)
    lst = pd.read_parquet(tmp_path / "data" / "raw" / "video" / "c1" / "listing.parquet")
    assert m["n_frames"] == 5 and list(lst["image_id"]) == [f"clip-a_{k:04d}" for k in range(5)]
    assert lst["heading_deg"].between(89, 91).all() and m["frame_size"] == [80, 40]
    assert np.diff(lst["lon"].to_numpy()).min() > 0  # later frames further east
    src = (tmp_path / "img" / "clip-a_0002.jpg").read_bytes()
    assert (
        tmp_path / "data" / "raw" / "video" / "c1" / "frames" / "clip-a_0002.jpg"
    ).read_bytes() == src


def test_supplement_switched_off_for_an_imagery_kind() -> None:
    c = trained(load_config(default_config_dir()))
    s = c.models.supplements["delineator"]
    assert "video_gpx" in s.skip_imagery
    det = pd.DataFrame({
        "model": ["delineator", "B"], "class_name": ["delineator", "traffic_sign"], "class_id": [0, 0],
    })  # fmt: skip
    assert list(merge_supplements(det, c, "video_gpx")["class_name"]) == ["traffic_sign"]
    assert "delineator" in set(merge_supplements(det, c, "mapillary")["class_name"])
    assert "delineator" in blind_classes(c, "video_gpx")
    assert "delineator" not in blind_classes(c, "mapillary")


def test_skipping_unused_supplements_changes_no_box(cfg: Config) -> None:
    """On dashcam video the delineator detector runs for nothing (every box it makes is dropped); not running it must
    give exactly the boxes S03 reports when it does run, including the parent's own delineator boxes it suppresses."""
    from raasta.models.registry import skippable_supplements

    cfg = trained(cfg)
    skip = skippable_supplements(cfg, "video_gpx")
    assert skip == {"delineator"}  # markings and barrier are used on video
    parent = [
        ("B", "traffic_sign", 0, 0.8, (0, 0, 10, 10)),
        (
            "B",
            "delineator",
            3,
            0.9,
            (30, 0, 34, 40),
        ),  # Model B's own: the delineator supplement suppresses it
        ("A", "pothole", 0, 0.7, (5, 5, 20, 20)),
        ("barrier", "crash_barrier", 0, 0.6, (50, 50, 90, 70)),
    ]
    dropped_anyway = [("delineator", "delineator", 0, 0.7, (5, 5, 9, 30))]
    full = merge_supplements(det_rows(parent + dropped_anyway), cfg, "video_gpx")
    fast = merge_supplements(det_rows(parent), cfg, "video_gpx", skip)
    cols = ["model", "class_name", "class_id", "score", "x1", "y1", "x2", "y2"]
    key = ["model", "class_name", "x1"]
    a = full.sort_values(key)[cols].reset_index(drop=True)
    b = fast.sort_values(key)[cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    assert "delineator" not in set(b["class_name"])
    # without the skipped set, the suppression of the parent's delineator would be lost: that is what it guards
    assert "delineator" in set(merge_supplements(det_rows(parent), cfg, "video_gpx")["class_name"])
