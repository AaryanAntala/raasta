"""Works verification on hand-built surveys of a straight road: every verdict rule and its boundaries."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString

from raasta.core.contracts import CRS_WGS84
from raasta.verify import VerifyConfig, verify_works
from raasta.verify.align import place, relative_direction
from raasta.verify.check import ALREADY, DONE, NA, NOT_DONE, PARTLY, Verification
from raasta.verify.measure import rails
from tests.verify.road import Road, true_lonlat, work, works

VCFG = VerifyConfig()


def check(
    rows: list[dict] | dict,
    before: Road | None,
    after: Road,
    vcfg: VerifyConfig = VCFG,
) -> Verification:
    """Verify works placed on ``before`` (or on ``after`` itself when there is no earlier survey)."""
    ws = works(*rows) if isinstance(rows, list) else works(rows)
    a = after.build()
    ref = before.build() if before is not None else a
    return verify_works(ws, ref, a, vcfg)


def one(rows: dict, before: Road | None, after: Road, vcfg: VerifyConfig = VCFG) -> pd.Series:
    t = check(rows, before, after, vcfg).table
    assert len(t) == 1
    return t.iloc[0]


def later(**kw: object) -> Road:
    return Road("after", captured="2026-06-01", **kw)  # type: ignore[arg-type]


def earlier(**kw: object) -> Road:
    return Road("before", captured="2026-01-10", **kw)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------
# placing works on another survey
# --------------------------------------------------------------------------------------------
def test_direction_same_opposite_and_no_overlap() -> None:
    ref = earlier().build()
    assert relative_direction(ref, ref, VCFG) == "same"
    assert relative_direction(ref, later(start=300, end=1500).build(), VCFG) == "same"
    assert relative_direction(ref, later(reverse=True).build(), VCFG) == "opposite"
    assert relative_direction(ref, later(lateral=100).build(), VCFG) == "no_overlap"
    # a short survey of the same road still has a direction
    assert relative_direction(ref, later(start=0, end=40).build(), VCFG) == "same"
    assert relative_direction(ref, later(start=0, end=40, reverse=True).build(), VCFG) == "opposite"


def test_a_road_that_only_crosses_has_no_direction() -> None:
    crossing = later().build()
    north_south = LineString([true_lonlat(500, 500), true_lonlat(500, -500)])
    crossing.centreline = crossing.centreline.set_geometry([north_south], crs=CRS_WGS84)
    assert relative_direction(earlier().build(), crossing, VCFG) == "no_overlap"
    r = verify_works(works(work("SIGN_INSTALL", 480, 540)), earlier().build(), crossing).table.iloc[
        0
    ]
    assert r["verdict"] == NA and "does not follow this road" in r["reason"]


def test_place_uses_the_other_surveys_chainage() -> None:
    other = later(start=300, end=1500).build()
    ws = works(
        work("SIGN_INSTALL", 480, 540), work("SIGN_INSTALL", 1200, 1200), work("SIGN_INSTALL", 2000)
    )
    p = place(ws, other, VCFG)
    assert (
        p[0].on_road
        and p[0].ch_from_m == pytest.approx(180, abs=0.01)
        and p[0].ch_to_m == pytest.approx(240, abs=0.01)
    )
    assert p[1].on_road and p[1].ch_from_m == pytest.approx(900, abs=0.01)
    assert not p[2].on_road and p[2].offset_m == pytest.approx(500, abs=0.5)  # 500 m past the end


def test_shifted_start_and_slightly_different_centreline() -> None:
    w = work("SIGN_INSTALL", 480, 540, side="L", sign_type="curve_left")
    after = later(start=300, end=1500, lateral=5.0).add(
        "traffic_sign", 520, "L", sign_type="curve_left"
    )
    r = one(w, None, after)
    assert r["verdict"] == DONE
    assert r["ch_from_m"] == pytest.approx(180, abs=0.05) and r["ch_to_m"] == pytest.approx(
        240, abs=0.05
    )


def test_work_off_the_later_road_is_not_assessable() -> None:
    w = work("SIGN_INSTALL", 1200, 1260, side="L", sign_type="curve_left")
    res = check(w, earlier(end=2000), later(end=1000))
    r = res.table.iloc[0]
    assert r["verdict"] == NA and "260 m from the road" in r["reason"]  # the far end of the window
    assert any("off the road" in m for m in res.warnings)


def test_opposite_direction_survey_compares_nothing() -> None:
    w = [
        work("SIGN_INSTALL", 180, 240, side="L", sign_type="curve_left"),
        work("POTHOLE_PATCH", 200, 300, qty=1),
    ]
    after = later(reverse=True).add("traffic_sign", 200, "L", sign_type="curve_left")
    res = check(w, earlier(), after)
    assert (res.table["verdict"] == NA).all()
    assert res.summary["direction"] == "opposite"
    assert any("opposite direction" in m for m in res.warnings)


def test_survey_of_another_road_compares_nothing() -> None:
    res = check(work("SIGN_INSTALL", 180, 240), earlier(), later(lateral=100))
    assert res.table.iloc[0]["verdict"] == NA and res.summary["direction"] == "no_overlap"


def test_date_warning_only_when_later_survey_is_not_later() -> None:
    w = work("SIGN_INSTALL", 180, 240)
    assert not any("not after" in m for m in check(w, earlier(), later()).warnings)
    early = Road("after", captured="2025-12-01")
    assert any("not after" in m for m in check(w, earlier(), early).warnings)


def test_claims_on_the_later_survey_have_no_baseline() -> None:
    w = work("SIGN_INSTALL", 180, 240, side="L", sign_type="curve_left")
    r = one(w, None, later().add("traffic_sign", 200, "L", sign_type="curve_left"))
    assert r["verdict"] == DONE and pd.isna(r["baseline_count"])


# --------------------------------------------------------------------------------------------
# counted assets (signs, chevrons, delineators)
# --------------------------------------------------------------------------------------------
def sign_work(**kw: object) -> dict:
    return work("SIGN_INSTALL", 180, 240, side="L", sign_type="curve_left", **kw)  # type: ignore[arg-type]


def test_sign_installed() -> None:
    r = one(sign_work(), earlier(), later().add("traffic_sign", 200, "L", sign_type="curve_left"))
    assert r["verdict"] == DONE and r["measured_count"] == 1 and r["baseline_count"] == 0
    assert r["evidence_image_ids"] == ["after_best0000"]


@pytest.mark.parametrize(
    ("side", "sign_type", "t"),
    [
        ("R", "curve_left", 200),
        ("L", "curve_right", 200),
        ("L", "curve_left", 164.9),
        ("L", "curve_left", 255.1),
    ],
)
def test_sign_not_counted_on_wrong_side_type_or_outside_tolerance(
    side: str, sign_type: str, t: float
) -> None:
    r = one(sign_work(), earlier(), later().add("traffic_sign", t, side, sign_type=sign_type))
    assert r["verdict"] == NOT_DONE and r["measured_count"] == 0
    assert len(r["evidence_image_ids"]) > 0  # photos of the empty place


@pytest.mark.parametrize("t", [165.0, 255.0])
def test_sign_counted_at_the_tolerance_edge(t: float) -> None:
    r = one(sign_work(), earlier(), later().add("traffic_sign", t, "L", sign_type="curve_left"))
    assert r["verdict"] == DONE


def test_untyped_signs_make_a_typed_check_not_assessable() -> None:
    r = one(sign_work(), earlier(), later().add("traffic_sign", 200, "L"))
    assert r["verdict"] == NA and "carry no type" in r["reason"]
    # with no sign at all the place is simply empty
    r = one(sign_work(), earlier(), later().add("traffic_sign", 700, "L"))
    assert r["verdict"] == NOT_DONE


def test_untyped_work_counts_any_sign() -> None:
    w = work("SIGN_INSTALL", 180, 240, side="L")
    assert (
        one(w, earlier(), later().add("traffic_sign", 200, "L", sign_type="speed_limit"))["verdict"]
        == DONE
    )


def test_coverage_gate() -> None:
    w = work("SIGN_INSTALL", 300, 400, side="L")
    r = one(w, earlier(), later().gap(280, 400))
    assert r["verdict"] == NA and "photographed" in r["reason"] and r["coverage"] == 0.0
    # images up to 295 see to 315, from 345 they see from 348: 67 of 100 m
    r = one(w, earlier(), later().gap(300, 340), VerifyConfig(min_coverage=0.67))
    assert r["verdict"] == NOT_DONE and r["coverage"] == pytest.approx(0.67)
    r = one(w, earlier(), later().gap(300, 340), VerifyConfig(min_coverage=0.6701))
    assert r["verdict"] == NA


def test_blind_class_is_not_assessable() -> None:
    w = work("DELINEATOR_SET", 400, 520, qty=4, side="L")
    after = later(blind=frozenset({"delineator"})).add("delineator", 450, "L")
    r = one(w, earlier(), after)
    assert r["verdict"] == NA and "cannot see delineators" in r["reason"]


def test_backward_work_needs_backward_images() -> None:
    w = work("SIGN_INSTALL", 200, 260, side="R", sign_type="curve_left", direction="backward")
    after = later().add("traffic_sign", 230, "R", sign_type="curve_left")
    assert one(w, earlier(), after)["verdict"] == NA
    after.backward_images(100, 400)
    assert one(w, earlier(), after)["verdict"] == DONE


def chevrons(road: Road, n: int) -> Road:
    for i in range(n):
        road.add("traffic_sign", 400 + 20 * i, "L", sign_type="chevron")
    return road


@pytest.mark.parametrize(
    ("n_before", "n_after", "verdict"),
    [(0, 6, DONE), (0, 7, DONE), (0, 4, PARTLY), (2, 4, PARTLY), (4, 4, NOT_DONE), (4, 3, NOT_DONE),
     (0, 0, NOT_DONE), (6, 6, ALREADY), (6, 2, NOT_DONE)],
)  # fmt: skip
def test_chevron_counts(n_before: int, n_after: int, verdict: str) -> None:
    w = work("CHEVRON_SET", 380, 520, qty=6, side="L", sign_type="chevron")
    r = one(w, chevrons(earlier(), n_before), chevrons(later(), n_after))
    assert r["verdict"] == verdict, r["reason"]
    # a work is credited with at most what it claims
    assert r["measured_count"] == min(n_after, 6) and r["baseline_count"] == min(n_before, 6)


# --------------------------------------------------------------------------------------------
# condition (replace, repair)
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("before_cond", "after_cond", "verdict"),
    [("faded", "ok", DONE), ("faded", "faded", NOT_DONE), ("faded", "damaged", NOT_DONE), ("faded", None, NA),
     ("ok", "ok", ALREADY), (None, "ok", DONE)],
)  # fmt: skip
def test_sign_replacement(before_cond: str | None, after_cond: str | None, verdict: str) -> None:
    w = work("SIGN_REPLACE", 1290, side="L", sign_type="school_ahead")
    b = earlier(end=2000).add(
        "traffic_sign", 1290, "L", sign_type="school_ahead", condition=before_cond
    )
    a = later(end=2000).add(
        "traffic_sign", 1292, "L", sign_type="school_ahead", condition=after_cond
    )
    r = one(w, b, a)
    assert r["verdict"] == verdict, r["reason"]


def test_replaced_sign_missing_is_not_done() -> None:
    w = work("SIGN_REPLACE", 1290, side="L", sign_type="school_ahead")
    b = earlier(end=2000).add(
        "traffic_sign", 1290, "L", sign_type="school_ahead", condition="faded"
    )
    r = one(w, b, later(end=2000))
    assert r["verdict"] == NOT_DONE and "No school ahead sign" in r["reason"]


def test_barrier_repair_reports_worst_condition() -> None:
    w = work("BARRIER_REPAIR", 1675, 1700, qty=25, side="L")
    a = later(end=2000)
    for t, c in ((1676, "ok"), (1686, "damaged"), (1696, "ok")):
        a.add("crash_barrier", t, "L", condition=c)
    r = one(w, earlier(end=2000), a)
    assert r["verdict"] == NOT_DONE and "still damaged" in r["reason"]


# --------------------------------------------------------------------------------------------
# length (barrier installation)
# --------------------------------------------------------------------------------------------
def test_rails_merge_close_observations() -> None:
    assert rails(np.array([]), 25) == []
    assert rails(np.array([10.0]), 25) == [(10.0, 10.0)]
    assert rails(np.array([30.0, 10.0, 35.0, 60.0, 86.0]), 25) == [(10.0, 60.0), (86.0, 86.0)]
    assert rails(np.array([0.0, 25.0, 50.0]), 25) == [
        (0.0, 50.0)
    ]  # exactly the gap: still one rail


def barrier(road: Road, ts: list[float], side: str = "L") -> Road:
    for t in ts:
        road.add("crash_barrier", t, side, condition="ok")
    return road


def test_barrier_at_bridge_approach() -> None:
    w = work("BARRIER_INSTALL", 1675, 1700, qty=25, side="L")
    r = one(w, earlier(end=2000), barrier(later(end=2000), [1676, 1686, 1696]))
    assert r["verdict"] == DONE
    assert r["measured_lo"] == pytest.approx(23.0) and r["measured_hi"] == pytest.approx(25.0)
    assert r["measured_unit"] == "m" and r["measured_count"] == 3


@pytest.mark.parametrize(
    ("ts", "side", "verdict"),
    [([1500], "L", PARTLY), ([], "L", NOT_DONE), ([1460, 1480, 1500, 1520, 1540], "R", NOT_DONE),
     (list(range(1450, 1551, 10)), "L", DONE)],
)  # fmt: skip
def test_barrier_lengths(ts: list[float], side: str, verdict: str) -> None:
    w = work("BARRIER_INSTALL", 1450, 1550, qty=100, side="L")
    r = one(w, earlier(end=2000), barrier(later(end=2000), ts, side))
    assert r["verdict"] == verdict, r["reason"]


def test_barrier_target_scales_with_coverage() -> None:
    w = work("BARRIER_INSTALL", 1000, 1100, qty=100, side="L")
    seen = [1000, 1010, 1020, *range(1060, 1101, 10)]
    r = one(w, earlier(end=2000), barrier(later(end=2000).gap(1010, 1050), seen))
    # rails 1000-1020 and 1060-1100: at least 22 + 42 m; 67 % of the stretch photographed
    assert r["coverage"] == pytest.approx(0.67)
    assert r["measured_lo"] == pytest.approx(64.0) and r["measured_hi"] == pytest.approx(85.0)
    assert r["verdict"] == DONE and "67% of the stretch was photographed" in r["reason"]
    # the same barrier with every metre photographed is short of 80 m
    r = one(w, earlier(end=2000), barrier(later(end=2000), seen))
    assert r["verdict"] == PARTLY


def test_barrier_claim_at_one_chainage_is_centred() -> None:
    w = work("BARRIER_INSTALL", 1500, qty=40, side="L")
    r = one(w, earlier(end=2000), barrier(later(end=2000), list(range(1480, 1521, 10))))
    assert r["ch_from_m"] == pytest.approx(1480, abs=0.01) and r["ch_to_m"] == pytest.approx(
        1520, abs=0.01
    )
    assert r["verdict"] == DONE and r["measured_lo"] == pytest.approx(40.0)


def test_barrier_already_there_before() -> None:
    w = work("BARRIER_INSTALL", 1675, 1700, qty=25, side="L")
    ts = [1676, 1686, 1696]
    r = one(w, barrier(earlier(end=2000), ts), barrier(later(end=2000), ts))
    assert r["verdict"] == ALREADY
    r = one(w, barrier(earlier(end=2000), [1690]), barrier(later(end=2000), [1690]))
    assert r["verdict"] == NOT_DONE and "no more than" in r["reason"]


def test_barrier_measure_invariants_on_random_layouts() -> None:
    rng = np.random.default_rng(7)
    for _ in range(60):
        lo = float(rng.uniform(100, 1700))
        length = float(rng.uniform(5, 250))
        ts = sorted(
            rng.uniform(lo - 60, lo + length + 60, size=int(rng.integers(0, 15))).round(1).tolist()
        )
        r = one(
            work("BARRIER_INSTALL", lo, lo + length, qty=length, side="L"),
            None,
            barrier(Road("after", end=2000), ts),
        )
        assert 0.0 <= r["measured_lo"] <= r["measured_hi"] <= length + 1e-6
        more = one(
            work("BARRIER_INSTALL", lo, lo + length, qty=length, side="L"),
            None,
            barrier(Road("after", end=2000), [*ts, lo + length / 2]),
        )
        assert (
            more["measured_lo"] >= r["measured_lo"] - 1e-6
            and more["measured_hi"] >= r["measured_hi"] - 1e-6
        )


# --------------------------------------------------------------------------------------------
# remaining defects (markings, potholes)
# --------------------------------------------------------------------------------------------
def faded(road: Road, lengths: list[float | None]) -> Road:
    for i, m in enumerate(lengths):
        road.add("marking_faded", 110 + 10 * i, "C", along_m=m)
    return road


@pytest.mark.parametrize(
    ("before", "after", "verdict"),
    [([5.0, 5.0], [], DONE), ([5.0, 5.0], [1.0], DONE), ([5.0, 5.0], [1.5], PARTLY), ([5.0, 5.0], [5.0], PARTLY),
     ([5.0, 5.0], [5.0, 4.0], NOT_DONE), ([5.0, 5.0], [5.0, 5.0], NOT_DONE), ([], [], ALREADY)],
)  # fmt: skip
def test_marking_repaint(before: list[float], after: list[float], verdict: str) -> None:
    w = work("MARKING_REPAINT", 100, 200, qty=10)
    r = one(w, faded(earlier(), before), faded(later(), after))
    assert r["verdict"] == verdict, r["reason"]
    if verdict in (DONE, ALREADY):
        assert "missing altogether are not detected" in r["reason"]


def test_marking_without_measured_length_counts_two_metres() -> None:
    w = work("MARKING_REPAINT", 100, 200, qty=10)
    r = one(w, None, faded(later(), [None, 3.0]))
    assert r["measured_qty"] == pytest.approx(5.0) and r["measured_count"] == 2


def test_marking_at_one_chainage_uses_the_tolerance() -> None:
    w = work("MARKING_REPAINT", 130, qty=2)
    r = one(w, None, faded(later(), [2.0, 2.0, 2.0, 2.0, 2.0]))  # at 110 .. 150: 115-145 is inside
    assert r["measured_count"] == 3


def potholes(road: Road, extents: list[float | None]) -> Road:
    for i, e in enumerate(extents):
        road.add("pothole", 230 + 5 * i, "C", extent_m2=e)
    return road


def test_pothole_patching() -> None:
    w = work("POTHOLE_PATCH", 200, 300, qty=1.5)
    quarter = np.pi / 4  # an extent of pi/4 m2 is a 1 m2 box
    r = one(w, potholes(earlier(), [quarter, quarter / 2]), potholes(later(), []))
    assert r["verdict"] == DONE
    r = one(w, potholes(earlier(), [quarter, quarter / 2]), potholes(later(), [quarter / 2]))
    assert r["verdict"] == PARTLY and r["measured_qty"] == pytest.approx(
        0.5
    )  # any pothole left: not done-done
    r = one(
        w, potholes(earlier(), [quarter, quarter / 2]), potholes(later(), [quarter, quarter / 2])
    )
    assert r["verdict"] == NOT_DONE
    r = one(w, None, potholes(later(), [None]))
    assert r["measured_qty"] == pytest.approx(0.36) and r["verdict"] == PARTLY


def test_pothole_seen_with_zero_area_is_not_patched() -> None:
    # found on NH-48: two real potholes have extent 0 (outline not projected); summing areas read them as patched
    w = work("POTHOLE_PATCH", 200, 300, qty=0.6)
    r = one(w, potholes(earlier(), [0.0]), potholes(later(), [0.0]))
    assert r["verdict"] != DONE and r["measured_qty"] > 0


# --------------------------------------------------------------------------------------------
# surface works
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("after", "verdict"),
    [({"cracking": 0.2, "cracking_lo": 0.1, "cracking_hi": 0.3}, DONE),
     ({"cracking": 4.0, "cracking_lo": 3.0, "cracking_hi": 5.0}, PARTLY),
     ({"cracking": 8.0, "cracking_lo": 6.0, "cracking_hi": 10.0}, NOT_DONE),
     ({"cracking": 9.0, "cracking_lo": 7.0, "cracking_hi": 11.0}, NOT_DONE),
     ({"cracking": 0.2, "cracking_lo": 0.1, "cracking_hi": 0.3, "potholes": 0.5}, PARTLY)],
)  # fmt: skip
def test_renewal(after: dict, verdict: str) -> None:
    w = work("RENEWAL_BC_30_40", 300, 400, qty=700)
    b = earlier().set_distress(300, cracking=8.0, cracking_lo=6.0, cracking_hi=10.0)
    r = one(w, b, later().set_distress(300, **after))
    assert r["verdict"] == verdict, r["reason"]
    assert r["measured_unit"] == "% cracked"


def test_surface_that_was_already_clean_cannot_be_judged() -> None:
    w = work("MICRO_SURF", 300, 400, qty=700)
    b = earlier().set_distress(300, cracking=0.5, cracking_lo=0.4, cracking_hi=0.6)
    r = one(w, b, later())
    assert r["verdict"] == NA and "too little" in r["reason"]


def test_surface_not_assessable_cases() -> None:
    w = work("RENEWAL_BC_30_40", 300, 400, qty=700)
    b = earlier().set_distress(300, cracking=8.0, cracking_lo=6.0, cracking_hi=10.0)
    r = one(w, b, later().set_distress(300, assessable=False))
    assert r["verdict"] == NA and "photographed" in r["reason"]
    r = one(
        w, b, later().set_distress(300, cracking=None)
    )  # a night survey: segments imaged, cracking not judged
    assert r["verdict"] == NA and "Cracking cannot be judged" in r["reason"]


def test_surface_window_over_two_segments_is_overlap_weighted() -> None:
    w = work("MICRO_SURF", 350, 450, qty=700)
    a = later().set_distress(300, cracking=10.0, cracking_lo=8.0, cracking_hi=12.0)
    r = one(w, None, a)
    assert r["measured_qty"] == pytest.approx(5.0) and r["measured_lo"] == pytest.approx(4.0)
    assert r["measured_hi"] == pytest.approx(6.0)


def test_surface_window_at_a_point_uses_its_segment() -> None:
    w = work("MICRO_SURF", 350, qty=700)
    r = one(w, None, later().set_distress(300, cracking=3.0))
    assert r["measured_qty"] == pytest.approx(3.0) and r["coverage"] == pytest.approx(1.0)


# --------------------------------------------------------------------------------------------
# drains, unchecked works
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("side", "after_states", "verdict"),
    [(None, {}, DONE), ("L", {"L": "drain_blocked"}, NOT_DONE),
     (None, {"R": "drain_blocked"}, PARTLY), (None, {"L": "not_visible"}, NA), (None, {"L": "absent"}, NA),
     ("L", {"R": "drain_blocked"}, DONE), (None, {"L": "drain_blocked", "R": "drain_blocked"}, NOT_DONE),
     (None, {"L": "no_drain_visible", "R": "not_visible"}, NA)],
)  # fmt: skip
def test_drain_clearing(side: str | None, after_states: dict, verdict: str) -> None:
    w = work("DRAIN_CLEAR", 500, 600, qty=100, side=side)
    b = earlier().drain(500, "L", "drain_blocked")
    a = later()
    for s, st in after_states.items():
        a.drain(500, s, st)
    r = one(w, b, a)
    assert r["verdict"] == verdict, r["reason"]


def test_drain_already_clear() -> None:
    r = one(work("DRAIN_CLEAR", 500, 600, qty=100, side="L"), earlier(), later())
    assert r["verdict"] == ALREADY


def test_unchecked_works() -> None:
    res = check(
        [work("CRACK_SEAL", 300, 400, qty=1), work("TRAFFIC_MANAGEMENT", 300, 400, qty=1)],
        earlier(),
        later(),
    )
    assert (res.table["verdict"] == NA).all()
    assert "Sealed cracks" in res.table.iloc[0]["reason"]
    assert "cannot be checked" in res.table.iloc[1]["reason"]


# --------------------------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------------------------
def test_summary_counts_and_amounts() -> None:
    rows = [
        work("SIGN_INSTALL", 180, 240, side="L", amount=5000),
        work("SIGN_INSTALL", 580, 640, side="L", amount=3000),
        work("CRACK_SEAL", 300, 400, amount=None),
    ]
    res = check(rows, earlier(), later().add("traffic_sign", 200, "L"))
    s = res.summary
    assert s["works"] == 3
    assert s["by_verdict"] == {DONE: 1, PARTLY: 0, NOT_DONE: 1, ALREADY: 0, NA: 1}
    assert s["amount_inr_by_verdict"][DONE] == 5000 and s["amount_inr_by_verdict"][NOT_DONE] == 3000
    assert s["amount_inr_by_verdict"][NA] == 0
    assert s["by_treatment"]["SIGN_INSTALL"] == {DONE: 1, NOT_DONE: 1}
    assert list(res.table["work_id"]) == ["w1", "w2", "w3"]


# --------------------------------------------------------------------------------------------
# one sign cannot confirm two works
# --------------------------------------------------------------------------------------------
def test_one_sign_confirms_one_claim() -> None:
    rows = [
        work("SIGN_INSTALL", 200, side="L", work_id="a"),
        work("SIGN_INSTALL", 205, side="L", work_id="b"),
    ]
    t = check(rows, earlier(), later().add("traffic_sign", 203, "L", sign_type="speed_limit")).table
    assert list(t["verdict"]) == [DONE, NOT_DONE]
    assert "1 more seen here is counted for other works" in t.iloc[1]["reason"]
    # with a second sign both are done
    t = check(
        rows, earlier(), later().add("traffic_sign", 203, "L").add("traffic_sign", 206, "L")
    ).table
    assert list(t["verdict"]) == [DONE, DONE]
    assert set(t["evidence_image_ids"].map(tuple)) == {("after_best0000",), ("after_best0001",)}


def test_typed_claims_take_their_sign_before_untyped_ones() -> None:
    rows = [
        work("SIGN_INSTALL", 200, side="L", work_id="any"),
        work("SIGN_INSTALL", 200, side="L", sign_type="curve_left", work_id="curve"),
    ]
    t = check(
        rows, earlier(), later().add("traffic_sign", 200, "L", sign_type="curve_left")
    ).table.set_index("work_id")
    assert t.loc["curve", "verdict"] == DONE and t.loc["any", "verdict"] == NOT_DONE


def test_chevrons_shared_between_overlapping_works() -> None:
    rows = [
        work("CHEVRON_SET", 380, 480, qty=3, side="L", sign_type="chevron", work_id="a"),
        work("CHEVRON_SET", 420, 520, qty=3, side="L", sign_type="chevron", work_id="b"),
    ]
    t = check(rows, earlier(), chevrons(later(), 6)).table
    assert list(t["verdict"]) == [DONE, DONE] and list(t["measured_count"]) == [3, 3]
    t = check(rows, earlier(), chevrons(later(), 4)).table  # chevrons at 400, 420, 440, 460
    assert sorted(t["measured_count"]) == [1, 3] and sorted(t["verdict"]) == [DONE, PARTLY]


def test_replacement_judges_the_nearest_sign() -> None:
    w = work("SIGN_REPLACE", 1290, side="L", sign_type="school_ahead")
    a = later(end=2000).add("traffic_sign", 1291, "L", sign_type="school_ahead", condition="ok")
    a.add("traffic_sign", 1302, "L", sign_type="school_ahead", condition="faded")
    assert one(w, None, a)["verdict"] == DONE


def test_overlapping_barrier_claims_are_flagged() -> None:
    rows = [
        work("BARRIER_INSTALL", 1500, 1620, qty=120, side="R", work_id="B-2"),
        work("BARRIER_INSTALL", 1580, 1700, qty=120, side="R", work_id="B-3"),
        work("BARRIER_INSTALL", 1580, 1700, qty=120, side="L", work_id="B-4"),
    ]
    res = check(rows, earlier(end=2000), barrier(later(end=2000), list(range(1500, 1701, 10)), "R"))
    assert res.warnings == [
        "Barrier works B-2 and B-3 overlap by 40 m on the same side: the same barrier is counted for both."
    ]


# --------------------------------------------------------------------------------------------
# lessons from the NH-48 test (GoPro, Aug 2025, against a dashcam, Mar 2026)
# --------------------------------------------------------------------------------------------
def camera_pair() -> tuple[Road, Road]:
    b = earlier(camera="GoPro HERO13 Black, 1920x1080").set_distress(
        300, cracking=4.0, cracking_lo=3.0, cracking_hi=5.0
    )
    b.add("pothole", 230, "C", extent_m2=0.5)
    a = later(camera="video, 1920x994").add("traffic_sign", 200, "L", sign_type="curve_left")
    return b, a


def test_crack_and_pothole_works_are_not_judged_across_cameras() -> None:
    b, a = camera_pair()
    rows = [
        work("MICRO_SURF", 300, 400, qty=700, work_id="surface"),
        work("POTHOLE_PATCH", 200, 300, qty=1, work_id="pothole"),
        work("SIGN_INSTALL", 180, 240, side="L", sign_type="curve_left", work_id="sign"),
    ]
    res = check(rows, b, a)
    t = res.table.set_index("work_id")
    assert t.loc["surface", "verdict"] == NA and "different cameras" in t.loc["surface", "reason"]
    assert t.loc["pothole", "verdict"] == NA
    assert t.loc["sign", "verdict"] == DONE  # signs and barriers are still compared
    assert any("2 works on cracks, potholes or markings were not judged" in m for m in res.warnings)
    # the switch for a deliberate comparison
    t = check(rows, b, a, VerifyConfig(compare_across_cameras=True)).table.set_index("work_id")
    assert t.loc["surface", "verdict"] == DONE and t.loc["pothole", "verdict"] == DONE


def test_unknown_camera_is_compared_with_a_warning() -> None:
    b, a = camera_pair()
    a.camera = None
    res = check(work("MICRO_SURF", 300, 400, qty=700), b, a)
    assert res.table.iloc[0]["verdict"] == DONE
    assert any("camera of one survey is not recorded" in m for m in res.warnings)


def test_new_asset_where_the_earlier_survey_saw_none_asks_for_its_photos() -> None:
    w = work("BARRIER_INSTALL", 1675, 1700, qty=25, side="L")
    r = one(w, earlier(end=2000), barrier(later(end=2000), [1676, 1686, 1696]))
    assert r["verdict"] == DONE and "check its photos first" in r["reason"]
    r = one(sign_work(), earlier(), later().add("traffic_sign", 200, "L", sign_type="curve_left"))
    assert "check its photos first" in r["reason"]
    # not when the earlier survey saw some (the work added to them) or when there is no earlier survey
    r = one(
        work("CHEVRON_SET", 380, 520, qty=6, side="L", sign_type="chevron"),
        chevrons(earlier(), 2),
        chevrons(later(), 6),
    )
    assert r["verdict"] == DONE and "check its photos" not in r["reason"]
    r = one(sign_work(), None, later().add("traffic_sign", 200, "L", sign_type="curve_left"))
    assert "check its photos" not in r["reason"]
