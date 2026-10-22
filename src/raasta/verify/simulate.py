"""Check the verifier on a real survey with simulated works whose answer is known.

There is no real re-survey after real works yet. This takes a finished real survey as the re-survey, and builds an
"earlier" survey from it with some works undone: signs and stretches of barrier removed, potholes added. Claims are
then made for those works (the right answer is ``done``) and for works at places where nothing changed (the right
answer is ``not_done``). Everything else, from detections, coverage and chainage to the matching windows, is the
real survey's.

What it shows: whether the verdict logic reaches the right answer on real detections. What it does not show: how a
second drive, with its own detection misses and GPS offsets, changes verdicts. That needs a real re-drive.

    python -m raasta.verify.simulate --run <run folder or id> [--seed 7] [--out folder]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from raasta.verify.check import verify_works
from raasta.verify.config import VerifyConfig
from raasta.verify.survey import Survey, load_survey
from raasta.verify.works import works_from_claims


def _assessable(survey: Survey, ch: float) -> bool:
    s = survey.segments
    hit = s[(s["ch_start_m"] <= ch) & (s["ch_end_m"] > ch)]
    return bool(len(hit)) and bool(hit["assessable"].iloc[0])


def simulate(
    after: Survey, seed: int = 7, n: int = 10
) -> tuple[Survey, pd.DataFrame, dict[str, str]]:
    """An earlier survey with works undone, the claims, and the right verdict of each claim."""
    rng = np.random.default_rng(seed)
    obs = after.observations.copy()
    drop: set[str] = set()
    claims: list[dict[str, object]] = []
    truth: dict[str, str] = {}

    def claim(
        code: str, qty: float, lo: float, hi: float | None, side: str, answer: str, **extra: object
    ) -> None:
        wid = f"{code.lower()}_{len(claims) + 1:03d}"
        claims.append({"work_id": wid, "treatment_code": code, "qty": qty, "ch_from_m": round(lo, 1),
                       "ch_to_m": "" if hi is None else round(hi, 1), "side": side, **extra})  # fmt: skip
        truth[wid] = answer

    # signs installed: real signs (isolated from others of their type and side) removed from the earlier survey
    signs = obs[(obs["class_name"] == "traffic_sign") & obs["sign_type"].notna()]
    order = rng.permutation(len(signs))
    taken = 0
    for k in order:
        s = signs.iloc[k]
        same = signs[(signs["side"] == s["side"]) & (signs["sign_type"] == s["sign_type"])]
        if (np.abs(same["chainage_m"] - s["chainage_m"]) < 40).sum() > 1 or not _assessable(
            after, s["chainage_m"]
        ):
            continue
        drop.add(str(s["obs_id"]))
        claim(
            "SIGN_INSTALL",
            1,
            float(s["chainage_m"]),
            None,
            str(s["side"]),
            "done",
            sign_type=s["sign_type"],
        )
        taken += 1
        if taken == n:
            break
    # signs claimed where there is none, in either survey
    tried = 0
    while (
        sum(v == "not_done" and k.startswith("sign") for k, v in truth.items()) < n and tried < 5000
    ):
        tried += 1
        ch = float(
            rng.uniform(after.segments["ch_start_m"].min(), after.segments["ch_end_m"].max())
        )
        if not _assessable(after, ch) or (np.abs(signs["chainage_m"] - ch) < 60).any():
            continue
        claim(
            "SIGN_INSTALL",
            1,
            ch,
            None,
            str(rng.choice(["L", "R"])),
            "not_done",
            sign_type="speed_limit",
        )

    # barrier installed: stretches of 50 m of real barrier removed from the earlier survey
    bar = obs[obs["class_name"] == "crash_barrier"]
    found = 0
    for k in rng.permutation(len(bar)):
        b = bar.iloc[k]
        lo, hi, side = float(b["chainage_m"]), float(b["chainage_m"]) + 50.0, str(b["side"])
        here = bar[
            (bar["side"] == side) & (bar["chainage_m"] >= lo - 30) & (bar["chainage_m"] <= hi + 30)
        ]
        steps = np.diff(np.sort(here["chainage_m"].to_numpy()))
        if (
            len(here) < 6
            or (len(steps) and steps.max() > 20)
            or not all(_assessable(after, c) for c in (lo, hi))
        ):
            continue  # want continuous barrier over the stretch and 30 m either side
        if any(
            abs(lo - float(str(c["ch_from_m"]))) < 150
            for c in claims
            if c["treatment_code"] == "BARRIER_INSTALL"
        ):
            continue
        inside = bar[
            (bar["side"] == side) & (bar["chainage_m"] >= lo - 10) & (bar["chainage_m"] <= hi + 10)
        ]
        drop.update(inside["obs_id"].astype(str))
        claim("BARRIER_INSTALL", 50, lo, hi, side, "done")
        found += 1
        if found == n // 2:
            break
    # barrier claimed where there is none on that side
    tried = 0
    while (
        sum(v == "not_done" and k.startswith("barrier") for k, v in truth.items()) < n // 2
        and tried < 5000
    ):
        tried += 1
        lo = float(
            rng.uniform(after.segments["ch_start_m"].min(), after.segments["ch_end_m"].max() - 60)
        )
        side = str(rng.choice(["L", "R"]))
        near = bar[
            (bar["side"] == side) & (bar["chainage_m"] > lo - 60) & (bar["chainage_m"] < lo + 110)
        ]
        if len(near) or not all(_assessable(after, c) for c in (lo, lo + 50)):
            continue
        claim("BARRIER_INSTALL", 50, lo, lo + 50, side, "not_done")

    # potholes patched: potholes added to the earlier survey where the real survey has none
    pot = obs[obs["class_name"] == "pothole"]
    template = pot.iloc[0] if len(pot) else obs[obs["kind"] == "distress"].iloc[0]
    added: list[pd.Series] = []
    tried = 0
    while len(added) < n // 2 and tried < 5000:
        tried += 1
        ch = float(
            rng.uniform(after.segments["ch_start_m"].min(), after.segments["ch_end_m"].max())
        )
        if not _assessable(after, ch) or (np.abs(pot["chainage_m"] - ch) < 50).any():
            continue
        row = template.copy()
        row["obs_id"], row["class_name"], row["chainage_m"] = (
            f"sim_pothole_{len(added)}",
            "pothole",
            ch,
        )
        row["extent_m2"] = row["extent_lo_m2"] = row["extent_hi_m2"] = 0.6
        added.append(row)
        claim("POTHOLE_PATCH", 0.6, ch, None, "", "done")
    # potholes claimed patched where the real survey still shows them
    for _, p in pot.iterrows():
        if _assessable(after, float(p["chainage_m"])):
            claim("POTHOLE_PATCH", 0.6, float(p["chainage_m"]), None, "", "not_done")

    before_obs = pd.concat(
        [obs[~obs["obs_id"].astype(str).isin(drop)], pd.DataFrame(added)], ignore_index=True
    )
    if hasattr(after.observations, "crs"):
        import geopandas as gpd

        before_obs = gpd.GeoDataFrame(before_obs, geometry="geometry", crs=after.observations.crs)
    shift = pd.Timedelta(days=200)
    before = dataclasses.replace(
        after,
        name=f"{after.name}-simulated-earlier",
        observations=before_obs,
        captured_from=None if after.captured_from is None else after.captured_from - shift,
        captured_to=None if after.captured_to is None else after.captured_to - shift,
    )
    return before, pd.DataFrame(claims), truth


def score(result_works: pd.DataFrame, truth: dict[str, str]) -> dict[str, Any]:
    """Verdicts against the right answers: a confusion table per work type, and the wrong verdicts listed."""
    df = result_works[["work_id", "treatment_code", "verdict"]].copy()
    df["answer"] = df["work_id"].map(truth)
    table = df.groupby(["treatment_code", "answer", "verdict"]).size().rename("works").reset_index()
    wrong = df[(df["verdict"] != df["answer"]) & (df["verdict"] != "not_assessable")]
    judged = df[df["verdict"] != "not_assessable"]
    return {
        "claims": len(df),
        "judged": len(judged),
        "right": int((judged["verdict"] == judged["answer"]).sum()),
        "wrong": wrong.to_dict("records"),
        "not_assessable": int((df["verdict"] == "not_assessable").sum()),
        "table": table.to_dict("records"),
    }


def main(argv: list[str] | None = None) -> int:
    from raasta.core.config import default_config_dir, load_config
    from raasta.core.paths import data_dir
    from raasta.verify.__main__ import _run_dir

    ap = argparse.ArgumentParser(prog="python -m raasta.verify.simulate")
    ap.add_argument("--run", required=True, help="a finished real survey (folder or run id)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument(
        "--n",
        type=int,
        default=10,
        help="sign claims of each answer; half as many barrier and pothole",
    )
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    data = data_dir(None)
    cfg = load_config(default_config_dir(), data / "corridors")
    after = load_survey(_run_dir(a.run, data), cfg)
    vcfg = VerifyConfig.from_config(cfg)
    before, claims, truth = simulate(after, a.seed, a.n)
    works = works_from_claims(claims, before, vcfg)
    result = verify_works(works, before, after, vcfg)
    s = score(result.table, truth)
    out = a.out or data / "verification" / f"simulated_{after.name}"
    out.mkdir(parents=True, exist_ok=True)
    claims.assign(answer=claims["work_id"].map(truth)).to_csv(
        out / "claims_with_answers.csv", index=False
    )
    result.table.to_csv(out / "verdicts.csv", index=False)
    (out / "score.json").write_text(json.dumps(s, indent=1, default=str), encoding="utf-8")
    print(f"{s['claims']} claims, {s['judged']} judged: {s['right']} right, {len(s['wrong'])} wrong, "
          f"{s['not_assessable']} not assessable")  # fmt: skip
    for r in s["table"]:
        print(
            f"  {r['treatment_code']:16s} answer {r['answer']:9s} -> {r['verdict']:15s} {r['works']}"
        )
    for w in s["wrong"]:
        print("  WRONG:", w)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
