"""Learning normal behaviour from a healthy period and flagging events that depart from it.

Steps
-----
1. **Factors.** Each gauge's opening signature becomes one *load factor* per direction (raise, lower): the
   least-squares ratio of this event's strain changes to the healthy median signature, over the angle bands where
   the gauge carries load. 1.00 is usual; 1.05 carries 5 % more. Vibration features (shape per sensor, frequency)
   are factors as they are.
2. **Robust z.** Median and spread (1.4826 x median absolute deviation, with a floor) over the healthy period.
3. **Common patterns removed.** Healthy events share bridge-wide variations: on Vänersborg some openings load
   SG9, SG10 and their neighbours all a few per cent more (wind, counterweight balance, friction). The main
   patterns of the healthy period (principal components explaining ``common_mode_var`` of its variation) are
   projected out; what is left is a change that does not follow them, such as load moving from one member to
   another. This is the usual way monitoring separates damage from environmental and operational variation.
4. **Sensor score.** The residual of each factor in units of its spread on healthy events left out one at a time;
   for gauges, the smaller of the two directions (a changed member changes both, a pause or gust one of them).
   Before this, a sensor unusual in more than ``max_unusual_share`` of the healthy events on its own readings is
   set aside as erratic, so its jumps cannot become a pattern of their own.
5. **Threshold from the healthy period only:** ``threshold_margin`` x the ``threshold_quantile`` of the scores
   healthy events reach when left out (a quantile, not the maximum: a healthy period always holds a few odd
   events), never below ``threshold``. Sensors unusual too often within the healthy period are set aside.
6. **Alarm** when the *same* sensor is unusual in ``persist`` events in a row.
7. **Sensor faults** (a flat or mostly missing channel, found per record in ``features``) are left out of the
   structural assessment and reported on their own: a dead sensor is a maintenance job, not damage.

The monitor never reads ``state``; that column is only carried through for evaluation.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from raasta.shm.config import ShmConfig
from raasta.shm.features import feature_group, feature_unit

ID_COLUMNS = (
    "record_id",
    "event",
    "time",
    "duration_s",
    "max_angle_deg",
    "temperature",
    "state",
    "rest_angle_deg",
    "reference",
    "faults",
)


def feature_columns(table: pd.DataFrame) -> list[str]:
    return [c for c in table.columns if c not in ID_COLUMNS]


def _mad_scale(x: pd.DataFrame | np.ndarray, axis: int = 0) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    with warnings.catch_warnings():  # all-missing columns give NaN, handled by the callers
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(a, axis=axis, keepdims=True)
        return np.asarray(1.4826 * np.nanmedian(np.abs(a - med), axis=axis))


# --------------------------------------------------------------------------------------------
# factors
# --------------------------------------------------------------------------------------------
@dataclass
class Factors:
    values: pd.DataFrame  # event x factor
    unit: dict[str, str]  # factor -> sensor
    direction: dict[str, str]  # factor -> raise / lower / ""
    signature_median: (
        pd.Series
    )  # healthy median of the strain signature features (for explanations)


def factors(table: pd.DataFrame, healthy: pd.Series, cfg: ShmConfig) -> Factors:
    feats = feature_columns(table)
    med = table.loc[healthy, feats].astype(float).median()
    out: dict[str, pd.Series] = {}
    unit: dict[str, str] = {}
    direction: dict[str, str] = {}
    groups: dict[tuple[str, str], list[str]] = {}
    for c in feats:
        if feature_group(c) == "strain":
            _, g, d, _ = c.split("|")
            groups.setdefault((g, d), []).append(c)
    for (g, d), cols in groups.items():
        use = [c for c in cols if abs(med.get(c, np.nan)) >= cfg.min_load]
        if len(use) < cfg.min_bands:
            continue
        x = table[use].astype(float).to_numpy()
        m = med[use].to_numpy()
        have = np.isfinite(x)
        num = np.sum(np.where(have, x * m, 0.0), axis=1)
        den = np.sum(np.where(have, m * m, 0.0), axis=1)
        enough = have.sum(axis=1) >= cfg.min_bands
        gain = np.full(len(x), np.nan)
        gain[enough] = num[enough] / den[enough]
        name = f"load|{g}|{d}"
        out[name] = pd.Series(gain, index=table.index)
        unit[name], direction[name] = g, d
    for c in feats:
        if feature_group(c) in ("shape", "freq", "trans"):
            out[c] = table[c].astype(float)
            unit[c] = feature_unit(c) if feature_group(c) != "freq" else "frequency"
            direction[c] = ""
    return Factors(pd.DataFrame(out, index=table.index), unit, direction, med)


# --------------------------------------------------------------------------------------------
# assessment
# --------------------------------------------------------------------------------------------
@dataclass
class Assessment:
    events: pd.DataFrame  # identity columns, score, unusual, alarm, top sensors, explanation
    alarms: list[dict[str, Any]] = field(default_factory=list)
    sensor_scores: pd.DataFrame = field(default_factory=pd.DataFrame)  # event x sensor
    #: sensors set aside, with the reason
    set_aside: dict[str, str] = field(default_factory=dict)
    threshold: float = 0.0  # the threshold used (from the healthy period)
    common_modes: int = 0  # healthy patterns removed
    common_mode_share: float = 0.0  # share of the healthy variation they explain
    #: sensors that faulted (flat, missing): first time seen, how many events, why
    sensor_faults: list[dict[str, Any]] = field(default_factory=list)
    #: what the healthy period lets the monitor see: sessions, span, smallest detectable change per sensor,
    #: warnings when it is too narrow (see ``detectability``)
    detectability: dict[str, Any] = field(default_factory=dict)
    #: covariates corrected for, and how
    adjusted_for: dict[str, str] = field(default_factory=dict)


def _residuals(train: np.ndarray, x: np.ndarray, k: int) -> np.ndarray:
    mu = np.median(train, axis=0)
    d: np.ndarray = x - mu
    if k == 0:
        return d
    _, _, vt = np.linalg.svd(train - mu, full_matrices=False)
    p = vt[:k].T
    out: np.ndarray = d - d @ p @ p.T
    return out


def _contributions(
    train: np.ndarray,
    x: np.ndarray,
    k: int,
    columns: list[str],
    unit: dict[str, str],
    sensors: list[str],
) -> pd.DataFrame:
    """Reconstruction-based contribution of each sensor to each event's residual (Alcala and Qin, 2009): how
    much of the residual disappears when only that sensor's factors may take any value. It names the member a
    single-member change came from, where the size of the leftover per sensor can name a correlated neighbour.
    Divided by the sensor's number of factors so sensors with more factors are not favoured."""
    mu = np.median(train, axis=0)
    p = x.shape[1]
    if k:
        _, _, vt = np.linalg.svd(train - mu, full_matrices=False)
        proj = np.eye(p) - vt[:k].T @ vt[:k]
    else:
        proj = np.eye(p)
    r = (x - mu) @ proj  # residual of each event (proj is symmetric)
    out = {}
    for s in sensors:
        idx = [j for j, c in enumerate(columns) if unit[c] == s]
        if not idx:
            continue
        a = np.linalg.pinv(proj[np.ix_(idx, idx)])
        b = r[:, idx]
        out[s] = np.einsum("ij,jk,ik->i", b, a, b) / len(idx)
    return pd.DataFrame(out)


def _n_modes(train: np.ndarray, cfg: ShmConfig) -> tuple[int, float]:
    kmax = max(0, min(cfg.max_common_modes, train.shape[0] - 3, train.shape[1] - 1))
    if kmax == 0:
        return 0, 0.0
    s = np.linalg.svd(train - np.median(train, axis=0), compute_uv=False)
    if not np.any(s > 0):
        return 0, 0.0
    share = np.cumsum(s**2) / np.sum(s**2)
    k = int(min(kmax, np.searchsorted(share, cfg.common_mode_var) + 1))
    return k, float(share[k - 1])


def _sensor_table(z: pd.DataFrame, unit: dict[str, str], direction: dict[str, str]) -> pd.DataFrame:
    """|z| per factor -> per sensor: the strongest factor within each direction of movement (frequency bands of
    one neighbour ratio count separately), then the weaker of the directions, so a gauge must have changed both
    while the leaf rose and while it fell."""
    a = z.abs()
    by: dict[str, dict[str, list[str]]] = {}
    for c in a.columns:
        by.setdefault(unit[c], {}).setdefault(direction.get(c, ""), []).append(c)
    out = {}
    for u, dirs in by.items():
        per = pd.concat([a[cols].max(axis=1, skipna=True) for cols in dirs.values()], axis=1)
        out[u] = per.min(axis=1, skipna=True)
    return pd.DataFrame(out, index=z.index)


def _explain(
    i: int,
    sensors: list[str],
    table: pd.DataFrame,
    f: Factors,
    fmed: pd.Series,
    units: dict[str, str],
) -> str:
    parts = []
    for s in sensors:
        cols = [c for c in fmed.index if f.unit[c] == s]
        if not cols:
            continue
        group = feature_group(cols[0])
        if group == "load":
            pct = {f.direction[c]: f.values.loc[i, c] / fmed[c] - 1.0 for c in cols if fmed[c]}
            pct = {d: v for d, v in pct.items() if np.isfinite(v)}
            sig = [c for c in feature_columns(table) if c.startswith(f"strain|{s}|")]
            diff = pd.Series(
                table.loc[i, sig].astype(float).to_numpy() - f.signature_median[sig].to_numpy(),
                index=sig,
            ).dropna()
            span, amount = "", ""
            if len(diff) and diff.abs().max() > 0:
                big = diff[diff.abs() >= 0.5 * diff.abs().max()]
                angles = sorted({int(c.split("|")[3]) for c in big.index})
                span = f" at {angles[0]}-{angles[-1] + 5}° of opening"
                amount = f", {big.median():+.0f} {units.get(s, '')}".rstrip()
            mean = float(np.mean(list(pct.values()))) if pct else 0.0
            each = ", ".join(f"{v:+.1%} {d}" for d, v in sorted(pct.items()))
            parts.append(
                f"{s} carries {'more' if mean > 0 else 'less'} load{span}{amount} ({each})"
            )
        elif group == "shape":
            c = cols[0]
            rel = f.values.loc[i, c] / fmed[c] - 1.0 if fmed[c] else float("nan")
            parts.append(
                f"{s} moves {abs(rel):.0%} {'more' if rel > 0 else 'less'} in the main vibration"
            )
        elif group == "freq":
            c = cols[0]
            parts.append(
                f"the main vibration frequency moved by {f.values.loc[i, c] - fmed[c]:+.2f} Hz"
            )
        elif group == "trans":
            a, b = s.split("~")
            ch = max(cols, key=lambda c: abs(f.values.loc[i, c] - fmed[c]))
            rel = 10 ** (f.values.loc[i, ch] - fmed[ch]) - 1.0
            band = ch.split("|")[2]
            parts.append(
                f"{a} vibrates {abs(rel):.0%} {'more' if rel > 0 else 'less'} relative to {b} ({band} Hz)"
            )
    return "; ".join(parts)


def assess(
    table: pd.DataFrame,
    healthy: pd.Series,
    cfg: ShmConfig | None = None,
    units: dict[str, str] | None = None,
    locations: dict[str, str] | None = None,
    covariates: list[str] | None = None,
) -> Assessment:
    """Score every event of ``table`` against the events marked ``healthy`` (a boolean Series on its index).

    ``covariates`` are columns of ``table`` that change the response without damage: a number (air
    temperature) is removed by a robust straight line learnt on the healthy events; a category (vehicle class,
    lane, test truck position) is compared within its own category, so like is compared with like. A category
    the healthy period has too few events of cannot be judged.

    Healthy events are scored left out of the healthy period, so their scores are honest; false alarms are
    still best judged on healthy events after that period.
    """
    cfg = cfg or ShmConfig()
    units = units or {}
    locations = locations or {}
    table = table.reset_index(drop=True)
    healthy = pd.Series(np.asarray(healthy, dtype=bool), index=table.index)
    if healthy.sum() < cfg.min_baseline_events:
        raise ValueError(
            f"a healthy period of at least {cfg.min_baseline_events} events is needed, got {int(healthy.sum())}"
        )
    f = factors(
        table.drop(columns=[c for c in covariates or [] if c not in ID_COLUMNS]), healthy, cfg
    )
    vals = f.values
    vals = vals.loc[:, vals[healthy].notna().sum() >= cfg.min_baseline_events]
    vals, adjusted = _adjust(vals, table, healthy, covariates or [], cfg)
    fmed = vals[healthy].median()
    floors = np.array([cfg.abs_floor.get(feature_group(c), 0.0) for c in vals.columns])
    fscale = pd.Series(
        np.maximum(np.nan_to_num(_mad_scale(vals[healthy])), floors), index=vals.columns
    )
    zf = (vals - fmed) / fscale

    # a sensor that jumps about within the healthy period itself is unreliable: set it aside before the common
    # patterns are learnt, or its jumps become a "pattern" of their own and hide it
    set_aside: dict[str, str] = {}
    own = _sensor_table(zf, f.unit, f.direction)
    for s in own.columns:
        h = own.loc[healthy, s].dropna()
        frac = float((h >= cfg.threshold).mean()) if len(h) else 1.0
        if len(h) < cfg.min_baseline_events:
            set_aside[s] = f"too little data in the healthy period ({len(h)} events)"
        elif frac > cfg.max_unusual_share:
            set_aside[s] = (
                f"erratic: unusual in {frac:.0%} of the healthy period's own events; check the sensor"
            )
    keep = [c for c in vals.columns if f.unit[c] not in set_aside]
    vals, fmed, zf, fscale = vals[keep], fmed[keep], zf[keep], fscale[keep]
    x = zf.fillna(0.0).to_numpy()
    hidx = np.flatnonzero(healthy.to_numpy())
    # patterns are learnt on values capped at +-pattern_clip, so one extreme healthy event cannot claim a pattern
    train = np.clip(x[hidx], -cfg.pattern_clip, cfg.pattern_clip)
    k, share = _n_modes(train, cfg)
    r = _residuals(train, x, k)
    loo = np.vstack(
        [
            _residuals(np.delete(train, j, axis=0), x[hidx[j] : hidx[j] + 1], k)[0]
            for j in range(len(hidx))
        ]
    )
    r[hidx] = loo
    rscale = pd.Series(
        np.maximum(np.nan_to_num(_mad_scale(loo)), cfg.residual_floor), index=vals.columns
    )
    zr = pd.DataFrame(r / rscale.to_numpy(), index=table.index, columns=vals.columns).where(
        vals.notna()
    )
    sensors = _sensor_table(zr, f.unit, f.direction)
    # and one still unusual too often once the common patterns are removed (healthy events left out)
    for s in list(sensors.columns):
        frac = float((sensors.loc[healthy, s].dropna() >= cfg.threshold).mean())
        if frac > cfg.max_unusual_share:
            set_aside[s] = (
                f"erratic: unusual in {frac:.0%} of the healthy period's own events after the common patterns "
                "are removed; check the sensor"
            )
    sensors = sensors.drop(columns=[s for s in set_aside if s in sensors.columns])
    hs = sensors.loc[healthy].max(axis=1, skipna=True).dropna()
    healthy_q = float(np.quantile(hs, cfg.threshold_quantile)) if len(hs) else 0.0
    threshold = max(cfg.threshold, cfg.threshold_margin * healthy_q)
    flagged = sensors >= threshold
    score = sensors.max(axis=1, skipna=True)
    unusual = flagged.any(axis=1)

    order = list(table.sort_values(["time", "event"]).index)
    streak = pd.Series(0, index=sensors.columns)
    alarm = pd.Series(False, index=table.index)
    hot_at: dict[int, list[str]] = {}
    for i in order:
        streak = (streak + 1).where(flagged.loc[i], 0)
        hot = [s for s in sensors.columns if streak[s] >= cfg.persist]
        alarm[i] = bool(hot)
        if hot:
            hot_at[i] = sorted(hot, key=lambda s: -sensors.loc[i, s])

    events = table[[c for c in ID_COLUMNS if c in table.columns]].copy()
    events["baseline"] = healthy
    events["score"] = score.round(2)
    events["unusual"] = unusual
    events["alarm"] = alarm
    # naming: which sensors explain the event, by reconstruction (removing the healthy patterns moves part of a
    # one-member change onto the members it is correlated with, so the largest leftover can name the wrong one)
    contrib = _contributions(train, x, k, list(vals.columns), f.unit, list(sensors.columns))
    tops, texts = [], []
    for i in table.index:
        if unusual[i]:
            ranked = contrib.loc[i].dropna().sort_values(ascending=False)
            top = float(ranked.iloc[0]) if len(ranked) else 0.0
            names = [s for s, v in ranked.items() if v >= cfg.name_share * top][: cfg.top_sensors]
        else:
            names = list(sensors.loc[i].dropna().sort_values(ascending=False).index[:1])
        tops.append(",".join(names))
        texts.append(_explain(i, names, table, f, fmed, units) if unusual[i] else "")
    events["top_sensors"] = tops
    events["explanation"] = texts

    alarms: list[dict[str, Any]] = []
    previous = False
    for n, i in enumerate(order):
        if alarm[i] and not previous:
            named = [s for s in tops[i].split(",") if s][: cfg.top_sensors]
            where = sorted({locations[s] for s in named if locations.get(s)})
            rest = order[n:]
            alarms.append(
                {
                    "time": table.loc[i, "time"],
                    "record_id": table.loc[i, "record_id"],
                    "event": int(table.loc[i, "event"]),
                    "sensors": named,  # the members that explain the change (reconstruction)
                    "flagged_sensors": hot_at[i],  # the sensors unusual in persist events in a row
                    "explanation": _explain(i, named, table, f, fmed, units),
                    "inspect": f"Inspect the members at {', '.join(named)}"
                    + (f" ({'; '.join(where)})" if where else "")
                    + ".",
                    "events_in_alarm": int(
                        next((m for m, j in enumerate(rest) if not alarm[j]), len(rest))
                    ),
                }
            )
        previous = bool(alarm[i])
    report = detectability(
        table, healthy, zr, fscale * rscale, f, threshold, sensors.columns, cfg, covariates or []
    )
    return Assessment(
        events,
        alarms,
        sensors,
        set_aside,
        round(threshold, 2),
        k,
        round(share, 3),
        _faults(table, order),
        report,
        adjusted,
    )


# --------------------------------------------------------------------------------------------
# covariates
# --------------------------------------------------------------------------------------------
def _adjust(
    vals: pd.DataFrame,
    table: pd.DataFrame,
    healthy: pd.Series,
    covariates: list[str],
    cfg: ShmConfig,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Remove what the covariates explain, learnt on the healthy events only."""
    from scipy.stats import theilslopes

    vals = vals.copy()
    done: dict[str, str] = {}
    for cov in covariates:
        if cov not in table.columns:
            raise KeyError(f"covariate {cov!r} is not a column of the event table")
        c = table[cov]
        if pd.api.types.is_numeric_dtype(c):
            ch = c[healthy]
            ok = ch.notna()
            if ok.sum() < cfg.min_baseline_events or float(ch[ok].std()) == 0.0:
                done[cov] = "not corrected: too few healthy events with a value, or no spread"
                continue
            ref = float(ch[ok].median())
            for col in vals.columns:
                y = vals.loc[healthy, col]
                m = ok & y.notna()
                if m.sum() >= cfg.min_baseline_events:
                    slope = float(theilslopes(y[m].to_numpy(), ch[m].to_numpy())[0])
                    vals[col] = vals[col] - slope * (c.astype(float).fillna(ref) - ref)
            done[cov] = f"straight line learnt over {ch[ok].min():.1f} to {ch[ok].max():.1f}"
        else:
            groups = c.astype(str)
            centre = vals[healthy].median()
            judged = []
            for g in groups.unique():
                rows = groups == g
                n = int((rows & healthy).sum())
                if n >= cfg.min_baseline_events:
                    vals.loc[rows] = vals.loc[rows] - (vals[rows & healthy].median() - centre)
                    judged.append(g)
                else:
                    vals.loc[rows] = np.nan  # no healthy reference for this category: cannot judge
            done[cov] = f"compared within each of: {', '.join(sorted(judged)) or 'none'}"
    return vals, done


# --------------------------------------------------------------------------------------------
# what the monitor can see
# --------------------------------------------------------------------------------------------
def _sessions(times: pd.Series, gap_h: float) -> np.ndarray:
    t = pd.to_datetime(times).sort_values()
    new = t.diff() > pd.Timedelta(hours=gap_h)
    return new.cumsum().reindex(times.index).to_numpy()


def _describe(group: str, value: float) -> str:
    if group == "load":
        return f"{value:.1%} change in the load it carries"
    if group == "trans":
        return f"{10**value - 1:.0%} change in how strongly it vibrates against its neighbour"
    if group == "shape":
        return f"{value:.3f} change in its share of the main vibration shape"
    if group == "freq":
        return f"{value:.2f} Hz change in the main frequency"
    return f"{value:.3g}"


def detectability(
    table: pd.DataFrame,
    healthy: pd.Series,
    zr: pd.DataFrame,
    step: pd.Series,
    f: Factors,
    threshold: float,
    sensors: pd.Index,
    cfg: ShmConfig,
    covariates: list[str],
) -> dict[str, Any]:
    """What the healthy period lets the monitor see, and where it is blind.

    ``step`` is one unit of residual score in each factor's own units, so ``threshold x step`` is the smallest
    change of that factor that can raise a flag; for a sensor the best factor within each direction, and the
    worst direction (both must change)."""
    out: dict[str, Any] = {"healthy_events": int(healthy.sum()), "warnings": []}
    warn: list[str] = out["warnings"]
    if "time" in table.columns:
        t = table.loc[healthy, "time"]
        sess = _sessions(t, cfg.session_gap_h)
        n_sess = len(np.unique(sess))
        span_h = (pd.to_datetime(t).max() - pd.to_datetime(t).min()).total_seconds() / 3600
        out.update(healthy_sessions=n_sess, healthy_span_hours=round(span_h, 1))
        if n_sess < cfg.min_sessions:
            warn.append(
                f"The healthy period has only {n_sess} session(s) over {span_h:.1f} h: how much a healthy bridge "
                f"varies from one day or one load to the next is barely known (at least {cfg.min_sessions} wanted)."
            )
        if n_sess >= 2:
            labels = pd.Series(sess, index=t.index)
            med = zr.loc[healthy].groupby(labels).median()
            spread = (med.max() - med.min()).abs()
            # per sensor, as the monitor scores it
            gap = _sensor_table(spread.to_frame().T, f.unit, f.direction).iloc[0]
            gap = gap[[s for s in gap.index if s in sensors]]
            over = gap[gap >= threshold].sort_values(ascending=False)
            out["session_difference_max"] = round(float(gap.max()), 1) if len(gap) else None
            if len(over):
                warn.append(
                    f"Healthy sessions differ from each other by more than the alarm threshold at {len(over)} "
                    f"sensor(s) ({', '.join(over.index[:5])}): a change of that size there cannot be told from "
                    "normal variation."
                )
    if "temperature" in table.columns and table["temperature"].notna().any():
        temp = table.loc[healthy, "temperature"].dropna()
        if len(temp):
            span = float(temp.max() - temp.min())
            out["healthy_temperature_c"] = [
                round(float(temp.min()), 1),
                round(float(temp.max()), 1),
            ]
            if span < cfg.min_temperature_span_c:
                warn.append(
                    f"The healthy period covers only {span:.0f} °C of air temperature; behaviour in other "
                    "weather is unknown."
                )
            outside = table.loc[~healthy, "temperature"]
            n_out = int(((outside < temp.min() - 2) | (outside > temp.max() + 2)).sum())
            if n_out:
                warn.append(
                    f"{n_out} event(s) happened more than 2 °C outside the healthy temperature range."
                )
    per: dict[str, str] = {}
    smallest: dict[str, float] = {}
    for s in sensors:
        cols = [c for c in step.index if f.unit[c] == s]
        if not cols:
            continue
        by_dir: dict[str, float] = {}
        for c in cols:
            d = f.direction.get(c, "")
            by_dir[d] = min(by_dir.get(d, np.inf), threshold * float(step[c]))
        v = max(by_dir.values())
        smallest[s] = v
        per[s] = _describe(feature_group(cols[0]), v)
    out["smallest_detectable_change"] = per
    out["covariates"] = covariates
    return out


def _faults(table: pd.DataFrame, order: list[int]) -> list[dict[str, Any]]:
    """One notice per faulty sensor: when it was first seen, in how many events, and why."""
    if "faults" not in table.columns:
        return []
    seen: dict[str, dict[str, Any]] = {}
    for i in order:
        text = table.loc[i, "faults"]
        if not isinstance(text, str) or not text:
            continue
        for item in text.split("; "):
            name, _, why = item.partition(": ")
            f = seen.setdefault(
                name,
                {"sensor": name, "first_time": table.loc[i, "time"], "events": 0, "reason": why},
            )
            f["events"] += 1
    return list(seen.values())
