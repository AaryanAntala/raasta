"""Reading a contractor's claims file: every input problem is reported, nothing is dropped silently."""

from __future__ import annotations

import pandas as pd
import pytest

from raasta.verify import VerifyConfig, verify_works, works_from_claims
from raasta.verify.works import WORK_COLUMNS, normalise_code
from tests.verify.road import Road, true_lonlat

VCFG = VerifyConfig()
REF = Road("ref", end=2000).build()


def claims(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows))


def row(**kw: object) -> dict:
    base: dict[str, object] = {
        "work_id": "B-1",
        "treatment_code": "SIGN_INSTALL",
        "qty": "1",
        "ch_from_m": "200",
    }
    base.update(kw)
    return base


@pytest.mark.parametrize(
    ("raw", "code"),
    [("SIGN_INSTALL", "SIGN_INSTALL"), (" sign install ", "SIGN_INSTALL"), ("barrier-install", "BARRIER_INSTALL"),
     ("Micro  Surf", "MICRO_SURF"), ("", "")],
)  # fmt: skip
def test_codes_ignore_case_and_spacing(raw: str, code: str) -> None:
    assert normalise_code(raw) == code


def test_a_valid_file() -> None:
    w = works_from_claims(
        claims(
            row(
                work_id="B-1",
                treatment_code="sign install",
                side="left",
                sign_type="curve_left",
                amount_inr="Rs 5,126",
            ),
            row(
                work_id="B-2",
                treatment_code="BARRIER_INSTALL",
                qty="120",
                ch_from_m="1,620",
                ch_to_m="1500",
                side="R",
                amount_inr="1,23,456",
            ),
            row(
                work_id="B-3",
                treatment_code="MARKING_REPAINT",
                qty="80",
                ch_from_m="300",
                ch_to_m="380",
                side="",
            ),
        ),
        REF,
        VCFG,
    )
    assert list(w.columns) == WORK_COLUMNS and list(w["work_id"]) == ["B-1", "B-2", "B-3"]
    b1, b2, b3 = (w.iloc[i] for i in range(3))
    assert b1["treatment_code"] == "SIGN_INSTALL" and b1["side"] == "L" and b1["unit"] == "each"
    assert b1["amount_inr"] == 5126 and b2["amount_inr"] == 123456  # Indian digit grouping
    assert b2["ref_ch_from_m"] == 1500 and b2["ref_ch_to_m"] == 1620  # given the other way round
    assert b2["side"] == "R" and b2["claimed_qty"] == 120 and b2["unit"] == "m"
    assert (
        pd.isna(b3["side"])
        and pd.isna(b3["amount_inr"])
        and b3["description"] == "Repaint faded markings (thermoplastic)"
    )
    lon, lat = true_lonlat(1500)
    assert b2["lon_from"] == pytest.approx(lon, abs=1e-7) and b2["lat_from"] == pytest.approx(
        lat, abs=1e-7
    )


def test_chainage_offset() -> None:
    w = works_from_claims(claims(row(ch_from_m="12200")), REF, VCFG, chainage_offset_m=12000)
    assert w.iloc[0]["ref_ch_from_m"] == 200
    with pytest.raises(ValueError, match="outside the surveyed road"):
        works_from_claims(claims(row(ch_from_m="200")), REF, VCFG, chainage_offset_m=12000)


def test_positions_instead_of_chainage() -> None:
    lon0, lat0 = true_lonlat(700, -4.0)
    lon1, lat1 = true_lonlat(640, -4.0)
    w = works_from_claims(
        claims(
            {
                "work_id": "P-1",
                "treatment_code": "BARRIER_INSTALL",
                "qty": "60",
                "lon_from": str(lon0),
                "lat_from": str(lat0),
                "lon_to": str(lon1),
                "lat_to": str(lat1),
                "side": "L",
            }
        ),
        REF,
        VCFG,
    )
    r = w.iloc[0]
    assert r["ref_ch_from_m"] == pytest.approx(640, abs=0.01) and r["ref_ch_to_m"] == pytest.approx(
        700, abs=0.01
    )
    assert r["lon_from"] == pytest.approx(lon1)  # ordered along the road


def test_position_far_from_the_road_is_rejected() -> None:
    lon, lat = true_lonlat(700, 300)
    with pytest.raises(ValueError, match="300 m from the surveyed road"):
        works_from_claims(
            claims(
                {
                    "work_id": "P-1",
                    "treatment_code": "SIGN_INSTALL",
                    "qty": "1",
                    "lon_from": lon,
                    "lat_from": lat,
                }
            ),
            REF,
            VCFG,
        )


def test_every_problem_is_reported_at_once() -> None:
    bad = claims(
        row(work_id="A", qty="0"),
        row(work_id="A", qty="1"),
        row(work_id="C", treatment_code="SIGN INSTAL"),
        row(work_id="D", treatment_code="BARRIER_INSTALL", unit="each", qty="10"),
        row(work_id="E", side="median"),
        row(work_id="F", direction="sideways"),
        row(work_id="G", ch_from_m="9999"),
        row(work_id="H", ch_from_m=""),
        row(work_id="", qty="1"),
        row(work_id="I", qty="lots"),
        row(work_id="J", amount_inr="five lakh"),
    )
    with pytest.raises(ValueError) as e:
        works_from_claims(bad, REF, VCFG)
    msg = str(e.value)
    for needle in (
        "row 2 (A): qty must be a positive number",
        "row 3: work_id 'A' repeated",
        "row 4 (C): unknown treatment_code 'SIGN_INSTAL'",
        "row 5 (D): unit 'each' does not match BARRIER_INSTALL (m)",
        "row 6 (E): side must be L, R or empty",
        "row 7 (F): direction must be forward or backward",
        "row 8 (G): chainage 9999-9999 m is outside the surveyed road",
        "row 9 (H): no chainage and no position",
        "row 10: empty work_id",
        "row 11 (I): qty must be a positive number",
        "row 12 (J): amount_inr 'five lakh' is not a number",
    ):
        assert needle in msg, needle


def test_missing_columns() -> None:
    with pytest.raises(ValueError, match="missing column 'qty'"):
        works_from_claims(
            pd.DataFrame([{"work_id": "A", "treatment_code": "SIGN_INSTALL", "ch_from_m": 1}]),
            REF,
            VCFG,
        )
    with pytest.raises(ValueError, match="missing a place"):
        works_from_claims(
            pd.DataFrame([{"work_id": "A", "treatment_code": "SIGN_INSTALL", "qty": 1}]), REF, VCFG
        )


def test_column_names_ignore_case_and_spaces() -> None:
    df = pd.DataFrame(
        [{" Work_ID ": "A", "Treatment_Code": "SIGN_INSTALL", "QTY": "1", "CH_FROM_M": "200"}]
    )
    assert works_from_claims(df, REF, VCFG).iloc[0]["work_id"] == "A"


def test_unknown_codes_when_allowed_are_kept_as_not_assessable() -> None:
    w = works_from_claims(
        claims(row(treatment_code="TRAFFIC_MANAGEMENT", unit="LS")),
        REF,
        VCFG,
        allow_unknown_codes=True,
    )
    assert w.iloc[0]["unit"] == "LS"
    r = verify_works(w, REF, REF, VCFG).table.iloc[0]
    assert r["verdict"] == "not_assessable"


def test_claims_through_to_verdicts() -> None:
    after = Road("after", end=2000, captured="2026-06-01")
    after.add("traffic_sign", 205, "L", sign_type="curve_left")
    for t in range(1500, 1621, 10):
        after.add("crash_barrier", t, "R", condition="ok")
    w = works_from_claims(
        claims(
            row(work_id="B-1", side="L", sign_type="curve_left"),
            row(
                work_id="B-2",
                treatment_code="BARRIER_INSTALL",
                qty="120",
                ch_from_m="1500",
                ch_to_m="1620",
                side="R",
            ),
            row(
                work_id="B-3",
                treatment_code="BARRIER_INSTALL",
                qty="120",
                ch_from_m="1500",
                ch_to_m="1620",
                side="L",
            ),
        ),
        REF,
        VCFG,
    )
    t = verify_works(w, REF, after.build(), VCFG).table.set_index("work_id")
    assert t.loc["B-1", "verdict"] == "done"
    assert t.loc["B-2", "verdict"] == "done"
    assert t.loc["B-3", "verdict"] == "not_done"
