"""Real-mode ingest (task B4): map-matching, 5 m bins, preference order, fallbacks and the output tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString

from raasta.core import geo
from raasta.core.config import Config, default_config_dir, load_config
from raasta.ingest import (
    build_tables,
    choose_frames,
    intrinsics,
    is_night,
    pixel_stats,
    select_candidates,
)
from raasta.sources.mapillary import COLUMNS

LAT = 28.45


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config(default_config_dir())


def road() -> tuple[LineString, object]:
    crs = geo.metric_crs(77.0, LAT)
    ox, oy = (float(v) for v in geo.lonlat_to_xy(crs, 77.0, LAT))
    return LineString([(ox, oy), (ox + 200.0, oy)]), crs  # 200 m eastbound


def listing(crs: object, rows: list[dict]) -> pd.DataFrame:  # type: ignore[type-arg]
    ox, oy = (float(v) for v in geo.lonlat_to_xy(crs, 77.0, LAT))  # type: ignore[arg-type]
    out = []
    for k, r in enumerate(rows):
        lon, lat = geo.xy_to_lonlat(crs, ox + r.get("ch", 0.0), oy + r.get("off", 0.0))  # type: ignore[arg-type]
        out.append({
            "image_id": r.get("id", f"i{k}"), "lon": float(lon), "lat": float(lat), "position_is_computed": True,
            "heading_deg": r.get("heading", 90.0), "captured_at": pd.Timestamp(r.get("t", "2025-08-08 04:00"), tz="UTC"),
            "camera_type": r.get("camera", "perspective"), "camera_parameters": [0.53, 0.01, 0.007], "sequence_id": "s",
            "width": 1920, "height": 1080, "make": "GoPro", "model": "HERO13", "quality_score": r.get("q"), "thumb_url": f"u{k}",
        })  # fmt: skip
    return pd.DataFrame(out, columns=COLUMNS)


def test_reasons_bins_and_preference(cfg: Config) -> None:
    line, crs = road()
    df = select_candidates(
        listing(crs, [
            {"id": "old_in_bin2", "ch": 11.0, "t": "2024-01-01"},
            {"id": "new_in_bin2", "ch": 12.0, "t": "2025-08-08"},
            {"id": "far", "ch": 50.0, "off": 25.0},
            {"id": "sideways", "ch": 60.0, "heading": 0.0},
            {"id": "fisheye", "ch": 70.0, "camera": "fisheye"},
            {"id": "ancient", "ch": 80.0, "t": "2019-05-01"},
            {"id": "backward", "ch": 90.0, "heading": 270.0},
            {"id": "past_the_end", "ch": 260.0, "off": 3.0},
            {"id": "better_quality", "ch": 101.0, "q": 0.9},
            {"id": "worse_quality", "ch": 102.0, "q": 0.2},
        ]),
        line, crs, cfg,
    )  # fmt: skip
    by = df.set_index("image_id")
    assert (
        by.loc["far", "reason"] == "too_far_from_road"
        and by.loc["sideways", "reason"] == "heading_off_road"
    )
    assert by.loc["fisheye", "reason"] == "camera_type" and by.loc["ancient", "reason"] == "too_old"
    assert by.loc["past_the_end", "reason"] == "beyond_corridor_end"
    assert (
        by.loc["backward", "direction"] == "backward" and by.loc["backward", "reason"] is None
    )  # the other carriageway's view is kept
    assert by.loc["new_in_bin2", "bin_id"] == by.loc["old_in_bin2", "bin_id"] == 2
    assert (by.loc["new_in_bin2", "rank"], by.loc["old_in_bin2", "rank"]) == (0, 1)  # newest first
    assert (by.loc["better_quality", "rank"], by.loc["worse_quality", "rank"]) == (
        0,
        1,
    )  # then quality
    assert by.loc["far", "rank"] == -1


def test_choose_frames_falls_back_when_blurred_or_failed(cfg: Config, tmp_path: Path) -> None:
    line, crs = road()
    cands = select_candidates(
        listing(crs, [
            {"id": "a0", "ch": 1.0, "t": "2025-08-09"}, {"id": "a1", "ch": 2.0, "t": "2025-08-08"},  # bin 0: a0 blurred -> a1
            {"id": "b0", "ch": 6.0, "t": "2025-08-09"}, {"id": "b1", "ch": 7.0, "t": "2025-08-08"},  # bin 1: b0 fails -> b1
            {"id": "c0", "ch": 11.0, "t": "2025-08-09"}, {"id": "c1", "ch": 12.0, "t": "2025-08-08"},  # bin 2: c0 good
        ]),
        line, crs, cfg,
    )  # fmt: skip
    asked: list[list[str]] = []

    def download(ids: list[str]) -> dict[str, Path]:
        asked.append(sorted(ids))
        return {i: tmp_path / f"{i}.jpg" for i in ids if i != "b0"}

    def stats(p: Path) -> tuple[float, float, int, int]:
        return (5.0 if p.stem == "a0" else 300.0), 120.0, 1920, 1080

    df, kept = choose_frames(cands, download, cfg, stats)
    assert asked == [["a0", "b0", "c0"], ["a1", "b1"]]  # the second pass only tries bins still open
    assert set(kept) == {"a1", "b1", "c0"}
    reasons = df.set_index("image_id")["reason"]
    assert (reasons["a0"], reasons["b0"], reasons["c1"]) == (
        "blurred",
        "download_failed",
        "bin_duplicate",
    )


def test_intrinsics_use_the_larger_side() -> None:
    fx, fy, cx, cy, k1, k2 = intrinsics([0.53, 0.012, 0.007], 1920, 1080)
    assert (
        fx == fy == pytest.approx(0.53 * 1920)
        and (cx, cy) == (960.0, 540.0)
        and (k1, k2) == (0.012, 0.007)
    )
    hfov = 2 * np.degrees(np.arctan(960 / fx))
    assert 85 < hfov < 90  # a GoPro linear view, as seen in the corridor frames
    assert intrinsics(None, 1920, 1080) == (None,) * 6 and intrinsics([0.0], 10, 10)[0] is None


def test_night_flag(cfg: Config) -> None:
    assert not is_night(pd.Timestamp("2025-08-08 04:00", tz="UTC"), 130.0, cfg)  # 09:30 IST, bright
    assert is_night(pd.Timestamp("2025-08-08 16:00", tz="UTC"), 130.0, cfg)  # 21:30 IST
    assert is_night(
        pd.Timestamp("2025-08-08 04:00", tz="UTC"), 20.0, cfg
    )  # daytime but very dark (tunnel)


def test_pixel_stats_tell_sharp_from_blurred(tmp_path: Path) -> None:
    import cv2

    rng = np.random.default_rng(0)
    sharp = (rng.random((540, 960)) * 255).astype(np.uint8)
    cv2.imwrite(str(tmp_path / "s.png"), sharp)
    cv2.imwrite(str(tmp_path / "b.png"), cv2.GaussianBlur(sharp, (31, 31), 10))
    s, b = pixel_stats(tmp_path / "s.png"), pixel_stats(tmp_path / "b.png")
    assert s[0] > 100 * b[0] and s[2:] == (960, 540)
    with pytest.raises(OSError):
        pixel_stats(tmp_path / "missing.png")


def test_tables_follow_the_contracts(cfg: Config, tmp_path: Path) -> None:
    from raasta.core.artefacts import write_artefact

    line, crs = road()
    cands = select_candidates(
        listing(
            crs,
            [
                {"id": "x", "ch": 3.0},
                {"id": "y", "ch": 4.0, "t": "2024-01-01"},
                {"id": "z", "ch": 50.0, "off": 30.0},
            ],
        ),
        line,
        crs,
        cfg,
    )
    df, kept = choose_frames(
        cands,
        lambda ids: {i: tmp_path / f"{i}.jpg" for i in ids},
        cfg,
        lambda p: (300.0, 120.0, 1920, 1080),
    )
    images, qc = build_tables(df, kept, lambda i: "f" * 64, cfg)
    assert list(qc.set_index("image_id")["keep"].items()) == [
        ("x", True),
        ("y", False),
        ("z", False),
    ]
    assert qc.set_index("image_id").loc["z", "reason"] == "too_far_from_road"
    assert (
        images.set_index("image_id").loc["x", "local_path"].endswith("x.jpg")
        and images.set_index("image_id").loc["y", "sha256"] == ""
    )
    write_artefact("images", images, tmp_path / "a")  # both tables pass contract validation
    write_artefact("images_qc", qc, tmp_path / "a")
