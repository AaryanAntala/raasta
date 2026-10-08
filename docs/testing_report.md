# Raasta PoC: testing report

Status as of 8 October 2026. Every number below can be regenerated from the repository: `make check` for the software tests, `metrics/*_public.json` for the public benchmarks, and `raasta eval sample` / `raasta eval audit` for the field audit (`metrics/field_audit.json`). Public-benchmark numbers and field numbers are always kept apart.

## 1. Software tests

`make check` runs ruff, ruff-format, mypy (strict) and pytest: **738 tests pass**. They cover the following:

- **Fixture corridor.** A synthetic 2 km corridor with known ground truth runs every stage end to end. Projected extents must match the truth within 2 %, and the ratings, findings and plans are compared with golden files.
- **Hand-calculated checks.** The IRC:82 rating, the HDM-4 forecast, the safety benefit, costs and the optimiser (checked against brute force on small cases).
- **API.**
  - The API contract, and that no internal tag (`status`, `source`, `licence_tier`, `rule_status`) appears in any response.
  - The tamper-evident review log and per-session isolation.
  - Sign-off is refused until every critical finding has a decision.
  - Upload limits, and that only blurred images are ever served.
- **Video ingestion.** GPS-track parsing, frame planning and road identification from OpenStreetMap.
- **Detector plumbing.**
  - Supplementary detectors, including switching a detector off for a camera type.
  - The vehicle mask.
  - The near-limit trimming of ground boxes.
  - The API and database packages never import a detector library.

## 2. Detectors on public test sets (other cameras, other countries)

| Model | Data (licence) | Per-class AP50 on the test split |
|---|---|---|
| A v3 (pavement, **in use**) | RDD2022 street-level countries plus SVRDD (both CC BY 4.0) | pothole 0.49, alligator 0.65, longitudinal 0.45, transverse 0.31 (India test split); patch 0.62 on SVRDD's held-out district (patch is not used, see ADR-022) |
| A v2 (previous) | RDD2022, all street-level countries (CC BY 4.0) | pothole 0.51, alligator 0.67, longitudinal 0.48, transverse 0.21 (India test split) |
| B (signs, faded markings) | MTSD + RDD2022 (`poc` tier) | faded marking 0.58 |
| Delineator supplement | AHRV, Austrian motorway roadworks (CC BY 4.0) | 0.85 |
| Surface supplement | Attain (CC BY 4.0) | patch 0.52, ravelling 0.07: **both switched off** after the field check (patch 0 of 8 right on NH-48) |
| Classifier C (sign type) | MTSD crops | macro F1 0.92; T-junction weakest at 0.56 |

## 3a. Human audit (8 October): the numbers to trust

A member of the team (Aaryan Antalam) judged random samples from the two largest corridors, looking at each photo, with the
review pages from `raasta eval sample` and `raasta eval findings`. Results are in `metrics/field_audit_human.json` and
`metrics/field_findings.json`. Samples are 16 boxes per class at most, so every share has a wide range
(`ci95` in the files). Not judged: 1 box on each corridor and 2 findings were left blank and are counted as unclear.

**Detector boxes: right / (right + wrong)**

| Class | NH-352 (dashcam) | NH-48 (Mapillary) |
|---|---|---|
| Crash barrier | 16 / 16 | 15 / 15 |
| Alligator crack | 16 / 16 | 8 / 15 |
| Transverse crack | 15 / 16 | 0 / 0 (1 unclear) |
| Pothole | 8 / 8 | 7 / 11 |
| Longitudinal crack | 11 / 15 | 5 / 15 |
| Traffic sign | 8 / 15 | 6 / 16 |
| Faded marking | 9 / 16 | not in this sample |
| Delineator | off on dashcam | 14 / 16 |
| Patch (switched off) | 1 / 2 | 2 / 14 |

**These are lower than my earlier AI-assisted checks in several places**, for example signs on NH-48 (6 of 16 against my
13 of 14) and faded markings on NH-352 (9 of 16 against my 11 of 11). The AI-assisted numbers below (section 3) were too
optimistic and are kept only for the record. Signs and faded markings are the weak spots; the barrier and the
crack and pothole detectors on NH-352 are good; patches on NH-48 are mostly wrong, which is why patching stays off.

**Missing-asset findings on NH-352 (48 findings: 40 gaps and 8 "present" results)**

| | Judged | Right (asset really absent) | Asset was there (detector missed it) | Rule should not apply | Unclear |
|---|---|---|---|---|---|
| All gap findings | 40 | **23 (62%, range 46 to 76%)** | 7 | 7 | 3 |
| Critical | 6 | 4 | 0 | 1 | 1 |
| Major | 3 | 2 | 1 | 0 | 0 |
| Advisory | 31 | 17 | 6 | 6 | 2 |

By rule: curve warning sign 4 right of 6; chevrons 2 of 3; edge and centre markings 6 of 8; junction sign 7 of 15 (6 were
not needed; the reason was not recorded); barrier at a bridge approach 3 of 7 (the barrier was there in 4).
Of the 8 results saying an asset is present, all 8 were right. **So about 6 in 10 "missing" findings are real; the rest
are detector misses or rules that fire where they should not.** On NH-48 (Mapillary imagery) the same audit gave **9 of 23 gap findings right (41%)**: 8 were detector misses, 5 should not have applied, 1 unclear; curve-warning-sign findings were right 0 of 4 and all 8 "present" results were right. Findings are weaker on NH-48 (distant, low-resolution frames). For "faded"
markings the question "is the asset there" fits poorly, so those rows are the least reliable.

**What this changes:** the missing-asset findings must stay proposals for an engineer to check (they are), the junction-sign
rule over-fires and should be narrowed, and the barrier-at-bridge finding needs a better barrier detector.

## 3. Field precision audit (our corridors): earlier AI-assisted checks

**Method.**
- For each corridor's latest run, up to 16 random boxes per class are cut from the blurred frames onto contact sheets.
- Each box is judged right (`tp`), wrong (`fp`) or unclear.
- Precision = right ÷ (right + wrong), with a Wilson 95 % interval.

**Who judged.** The AI assistant judged these sheets. That is **not an independent check**, so the numbers are indicative until a person repeats the audit. The same command records a person's verdicts.

**Not measured: recall.** Recall (what the detectors miss) needs fully labelled frames and has **not** been measured.

**Held-out design.**
- The two NH-48 corridors were used to set the score thresholds: alligator and transverse 0.30, delineator 0.40.
- NH-352 (Rohtak, a different 30 km drive) was not used for any setting, so it is the fair test.

| Class | NH-48 Mapillary (tuning) | NH-48 dashcam (tuning) | **NH-352 dashcam (held out)** |
|---|---|---|---|
| Traffic sign | 13 / 14 | 11 / 12 | **7 / 11** (billboards, the dashcam's watermark) |
| Faded marking | – | – | **11 / 11** |
| Alligator crack | 5 / 9 | 6 / 10 | **12 / 13** |
| Longitudinal crack | 3 / 8 (tyre skid marks) | 12 / 13 | **9 / 12** (windscreen reflections) |
| Transverse crack | 0 / 2 | – | **5 / 6** |
| Pothole | 10 / 12 | 0 / 0 (2 unclear) | **0 / 2** (too few to judge) |
| Delineator | 7 / 12 | 0 / 13 | **0 / 12** |

Counts are right / (right + wrong). Unclear boxes are left out, and their numbers are in `metrics/field_audit.json`.

**Crash barriers (added 7 October, ADR-021)**: a detector trained on Mapillary's own segmentation of other Indian highways. Field audit: **NH-352 16 of 16 right, NH-48 dashcam 15 of 16 right** (one doubtful); boxes are loose. The barrier rules now give findings (NH-352: 13 missing, 13 present at bridge approaches), still provisional and subject to review. **Ravelling and edge break** (Attain, second model) were 0 of 11 and 0 of 3 right on NH-352 and are switched off. **Night drive** (NH-48, 20:30): signs 8 of 10 clear verdicts right; everything else not assessable.

**Changes made because of the audit:**
1. The delineator detector is switched off for dashcam video (`skip_imagery: [video_gpx]`), because on those cameras it finds poles, pylons and kerbs. On video corridors, delineator requirements are reported as *not assessable*.
2. Thresholds were raised where wrong boxes scored lower than right ones.
3. A filter for boxes that recur at a fixed position was tested and rejected. On NH-48 it would have removed 721 real distant signs.

## 4. Geometry checks on the dashcam corridors

The ThirdEye corridors (CP Plus camera, 1920×994 frames) were first set up with a guessed 118° field of view. Measured on three NH-352 frames:
- Lane width (3.5 m) gives a camera height of about 1.32 m.
- The IRC:35 3 m lane dashes give a focal length of about 950 px, which is a field of view near 90°.
- The lane lines meet at row 495, against 468 from the automatic estimate.

With the corrected values, crack boxes project 3–5 m ahead instead of 1.6 m.

Boxes running off the bottom of the frame are now trimmed at the 3 m near limit instead of dropped. Before the fix, all but 17 of NH-352's 590 pavement boxes were discarded as "too near". Now all 590 are measured.

A diagonal box could give a negative ground width; it is now floored at zero.

## 4b. Performance (measured 7 October on a laptop; GPU figures on a Kaggle T4)

| Step | NH-352, 30.2 km, 1,548 frames |
|---|---|
| Frame ingest and quality checks (S01) | 39 s |
| Privacy blur (S02, reads the GPU job's boxes) | 71 s |
| Detection on the GPU (all detectors, vehicle mask, sign classifier) | about 310 s (0.2 s per frame) |
| All analysis stages after detection (geometry, projection, rating, forecast, findings, works) | 5.2 s of compute, budget 120 s |
| Full-corridor optimisation of the works plans (S15) | 24 s, budget 30 s |
| Analysis of an uploaded video on a laptop CPU, end to end | about 6 minutes per km |

API response times through the test client over the real runs, median / 95th percentile in milliseconds: segments
113 / 151 (NH-352), 93 / 115 (NH-48); findings 39 / 64 and 31 / 32; works 29 / 36 and 17 / 19; at-risk and frontier 3 / 3.
A live plan for a given budget solves in under a quarter of a second at these sizes.

## 4c. Results by lighting (sign precision, random samples judged by eye, AI-assisted)

| Lighting | Corridor | Signs right of those judged right or wrong |
|---|---|---|
| Day | NH-48 Mapillary | 13 of 14 |
| Day | NH-48 dashcam | 11 of 12 |
| Day | NH-352 dashcam | 7 of 11 |
| Night | NH-48 dashcam, 20:30 | 8 of 10 |

Pavement, barriers, markings and delineators are not assessed at night. Disaggregation by road class, camera make and
weather needs more labelled frames than we have.

## 5. Inputs checked against published sources

| Input | Source |
|---|---|
| Rainfall | ERA5 1995–2024 via Open-Meteo, at the corridor midpoint. NH-48: 653 mm/yr, MMP 54 mm/month. |
| Crash baseline | MoRTH *Road Accidents in India 2022* and Year End Review 2022: 0.42 NH deaths per km-year, about 1.41 fatal + serious per km-year (national average). |
| GDP per capita | MoSPI provisional estimates 2024-25: ₹2,34,859. |
| Unit rates | 9 of 14 transcribed with item numbers from the Tamil Nadu Highways SoR 2024-25 and the MCGM Road Works SoR 2023. The Bihar RCD SoR 2024 is not online. Five rates remain placeholders. |

## 6. End-to-end results (latest runs)

| Corridor | Length | Stretches rated | Bands | Asset findings to review | Road-surface findings |
|---|---|---|---|---|---|
| NH-48 Delhi–Manesar (Mapillary, Aug 2025) | 24.9 km | 147 of 249 | 145 Good, 2 Fair | 23 (4 critical, 10 major, 9 advisory) | 35 (2 critical, 8 major, 25 advisory) |
| NH-48 dashcam (17 Mar 2026) | 4.7 km | 40 of 47 | 40 Good | 2 advisory | 4 (2 major, 2 advisory) |
| NH-352 Rohtak dashcam (11 Mar 2026) | 30.2 km | 303 of 303 | 298 Good, 5 Fair | 48 (6 critical, 3 major, 39 advisory) | 65 (15 major, 50 advisory) |
| NH-48 night drive (17 Mar 2026, 20:30) | 5.3 km | not rated (night: signs only) | – | 2 sign findings | none (damage is not assessed at night) |

Road-surface findings are new on 8 October: one per 100 m stretch with measured cracking of 1 % or more, and one per pothole, with severity from the IRC:82 Table 5.1 bands. The Review, Map, Km sections and exports all list them.

Model A v3 field audit on NH-352 (AI-assisted): alligator cracks 10 clearly right, 6 doubtful, none clearly wrong; transverse cracks 9 right, 3 wrong, 4 doubtful (concrete slab joints and lane edges are the errors). Barrier v2: NH-352 16 of 16 right, NH-48 dashcam 15 of 16.

The sign-off flow was exercised in a browser on NH-352:
1. The 6 critical findings were decided.
2. A ₹10.3 lakh plan was signed.
3. The signed works report printed to PDF with the plan's fingerprint and the review-log hash.

## 7. Known limits

- **Recall is not measured.** A whole-frame check judged 16 random frames on each of NH-352 and NH-48 (Mapillary) by eye (`metrics/field_recall.json`). No frame showed visible distress that had no box, but both roads are mostly in good condition and fine far-field cracks cannot be judged at that scale, so the sample cannot show whether cracking is missed. NH-352: 2 frames with distress, both boxed; 13 clean; 1 with a box on a lane line. NH-48: 0 frames with visible distress. Ratings of "Good" look plausible for these roads, but are not confirmed.
- **Rating covers two of four parameters.** Only cracking and potholes are rated. Ravelling and patching are *not assessable*.
- **Not built:** severity grading, asset condition (damaged or obscured), drainage state, patching, ravelling and edge break (trained, failed the field audit), road studs, and retroreflectivity (the night pass only measures relative sign brightness).
- **Junction rule.** Cross-road junctions were removed from the rule on 8 October after the human audit (right 1 of 6 against 8 of 10 for side roads); residential streets were removed earlier. Side-road findings still need an engineer's judgement.
- **Sign detector.** About half of the sign boxes are not real signs (shop boards, billboards, vehicle rears). A wide-box filter removes some; a retrained detector was not finished in time.
- **Rating is lenient by construction.** IRC:82 calls cracking under 5 % of the surface Good, so most stretches rate Good and most road-surface findings are advisory.
- **One direction only.** The imagery covers one direction of travel.
- **Privacy blur on dashcam corridors.** It uses whole-body COCO person and vehicle boxes; EgoBlur is not available.
