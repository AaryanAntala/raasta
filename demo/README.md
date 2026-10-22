# Raasta: demo of the added features

Three features built on `feature/works-verification` as separate modules. None of them changes the existing road
pipeline, API or web app. This folder has the inputs to run all three on a laptop, with no GPU and no downloads.

```bash
uv run --with pillow python demo/run_demo.py            # about 5 minutes
uv run --with pillow python demo/run_demo.py --full     # also switches lamps off along a tunnel drive (+15 min)
```

Results go to `demo/outputs/`: `summary.md` has every number below, and the folder also holds the verdict tables,
bridge alarm reports and annotated tunnel photos.

**In the web app:** the results also have their own pages, under "Works verification" (`#/verify`), "Bridge
monitoring (sensors)" (`#/monitor`) and "Tunnel lighting" (`#/tunnel`). They read static files in
`web/public/features/`, so they work wherever the app is served, with no API route. Each page also has a "Try it"
panel that runs the feature on the visitor's own input through the API: two surveys and a claims CSV, a sensor table,
or a tunnel photo or video (samples are one click away). After a new demo run, refresh the static files:

```bash
uv run python demo/export_web.py
cd web && npm run dev          # then open http://localhost:5173/#/verify
```

| Feature | Problem statement item | Status | Headline result (our internal testing) |
|---|---|---|---|
| [Works verification](#1-works-verification) | construction and maintenance works | **works** | 120 of 120 simulated works on a real survey judged right; 0 false "done" when nothing was done |
| [Bridge monitoring](#2-bridge-structural-health-monitoring) | structural health monitoring of bridges | **works** | real crack found 18 h after it formed, 0 false alarms; 5 of 6 imposed damages found on a road bridge |
| [Tunnel lighting](#3-tunnel-lighting-audit) | tunnel inspection | **works** | lamp detection F1 0.78 against 0.72 for Mapillary's own detector; on a full tunnel drive 0 lamps wrongly reported out, and 14 of 15 lamps switched off found |

Bridge crack detection from photos is a teammate's module and is not in this folder.

---

## 1. Works verification

**What it does.** Was the work on a plan or a contractor's bill actually done? It compares the survey before the
works with a re-survey after, at each work's place. Each work gets a verdict (`done`, `partly_done`, `not_done`,
`already_present` or `not_assessable`) with what was measured and the photos behind it. Code:
`src/raasta/verify/`. Details: `docs/works_verification.md`.

**Inputs here:** the result tables of two real NH-48 surveys (frames left out, 2.4 MB):
- `nh48_aug2025_run`: GoPro, 24.9 km, 526 signs, 757 barrier detections, 7 potholes;
- `nh48_mar2026_run`: another camera, a partly different stretch.

**Results:**

| Test | Result |
|---|---|
| **Simulated works on the real survey.** The August survey is the "after". The "before" is the same survey with real signs and 50 m barrier stretches removed and potholes added. Claims are made for those works (answer: done) and for places where nothing changed (answer: not done). | **120 of 120 right** over three random draws: 30 signs installed, 30 claimed but missing, 15 barrier stretches each way, 15 potholes patched, 15 still there. None left unassessed. |
| **Nothing was done**: the survey compared with itself | **0 "done"** of 152 works: 65 not done, 87 not assessable |
| **The real pair**, August 2025 to March 2026 | 1 done, 151 not assessable. 121 works lie off the road the March drive followed. The two cameras differ, so 15 crack, pothole and marking works were not compared. The one "done" (25 m of barrier) carries the warning to check the earlier photos first. |

**Bug found by this test and fixed:** two of the seven real potholes have a measured area of 0 m² (their outline
could not be projected). Summing areas read them as patched. A pothole seen without a usable area now counts as
one standard pothole (`tests/verify/test_verify_checks.py::test_pothole_seen_with_zero_area_is_not_patched`).

**What is not proven yet.** In the simulation the "before" and "after" share the same detections. A real re-drive
adds its own detection misses and GPS offsets, so the 120 of 120 is the logic's accuracy, not field accuracy.
Proving it needs a re-drive of a surveyed road, with the same camera, after known works.

**Datasets and models.** NH-48 surveys: our own GoPro drive (August 2025) and dashcam video (March 2026). The
detections come from the existing pipeline's models (see `docs/licences.md`); the verifier itself is rules, with
no model of its own.

---

## 2. Bridge structural health monitoring

**What it does.** It reads a bridge's sensors (strain gauges, accelerometers, inclinometer, temperature) and
learns how the bridge carries load while healthy. When the load path changes it raises an alarm naming the
sensors and members, and it reports dead or erratic sensors separately. Code: `src/raasta/shm/`. Details:
`docs/bridge_monitoring.md`.

**Inputs here:** per-event feature tables of two public datasets (0.7 MB, made from 3.8 GB of raw recordings by
`src/raasta/shm/evaluate.py`):
- **Vänersborg Bridge**, Sweden: 64 openings, 16 strain gauges. A crack formed in a counterweight truss member on
  9 March 2023, confirmed by inspection. Zenodo 8300495, CC BY 4.0.
- **Route 345 Bridge**, New York: 30 accelerometers, 25 tests, 2 healthy states and 6 imposed damages. Zenodo
  13737790, CC BY 4.0.

**Results:**

| | Result |
|---|---|
| Vänersborg, healthy openings after training | 28 openings, **0 false alarms**. 5 single openings flagged, none twice in a row, which an alarm needs. |
| Vänersborg, the crack | **Alarm 17.9 h after the crack formed** (third opening after it), naming **SG10 and SG9, the gauges by the cracked member**: "SG10 carries less load at 50-75° of opening, -21 µm/m (-6.6 %); SG9 carries more load, +23 µm/m (+5.0 %)" |
| Vänersborg, sensors | SG12 reported as a fault (no output in 41 of 64 openings); SG11 and SG13 set aside as erratic |
| Route 345, healthy tests | **0 of 6 flagged** |
| Route 345, damage | **5 of 6 damage cases alarmed** (16 of 19 damaged tests flagged). Missed: the smallest damage, 4 of 6 bolts out of one cross-beam. Placement is weaker: 2 of 5 alarms point at the right member, 3 of 5 within one sensor section. |

**What is not proven yet.** One real crack and one set of imposed damages, from one day of healthy data on Route
345. The method was shaped on these datasets: each change was justified by physics or was a logic error fixed,
but the numbers are still optimistic. An Indian bridge needs weeks of healthy data across seasons
(`docs/bridge_monitoring.md` lists what to install and record).

**Models.** None trained: robust statistics (median and MAD scores, principal components of healthy behaviour,
reconstruction-based sensor attribution). Datasets as above; KW51 (Belgium) was rejected as non-commercial.

---

## 3. Tunnel lighting audit

**What it does.** From drive photos through a tunnel it finds the lamps and which are lit, and finds lamps that are
out along the tunnel. Code: `src/raasta/tunnel/`. Details: `docs/tunnel_lighting.md`.

**How:**
1. **Lamp detector:** RF-DETR Small (Apache-2.0), fine-tuned on 10,000 Open Images photos of street lights, lamps
   and light bulbs. That's 38,204 boxes drawn by people (boxes CC BY 4.0, photos CC BY 2.0, checked per photo).
   Trained for 10 epochs on an RTX 5060 laptop, about 8 min per epoch.
2. **Lit-lamp checks:** a lit lamp has a bright core in its box, and boxes on the same bright point are one lamp.
   This removes the poles, tree trunks and double boxes the detector picks up, because Open Images draws street
   lights with their posts.
3. **Lamps out in a photo, whatever the camera's tilt:** in the plane of the camera and a straight row of lamps,
   cot(angle from the vanishing direction) grows evenly with distance. So evenly spaced lamps give evenly spaced
   values, and a double step is a lamp missing. Before a lamp is called out, the place where it should be is looked
   at: a bright core there is a lit lamp the detector missed.
4. **Along the drive:** each photo measures only its nearest 4 or 5 lamps precisely.
   - The vanishing direction is pooled over neighbouring photos, since the camera is fixed to the car, and each
     photo is refitted with it fixed.
   - Photos are placed along the tunnel by their GPS positions, and the lamp spacing in metres comes from how far
     the lamps shift between photos.
   - A lamp is reported out only when at least 2 photos call it missing at the same place, and at least half of the
     photos that measured that place do.

**Inputs here:**
- `test_set`: 75 Mapillary photos from 14 Norwegian tunnels. 69 are usable, from 12 tunnels, with **355 lit lamps
  marked by hand and checked by the team**. Unlit marks are not scored: too dark to be sure.
- `drive_eidet`: one complete daylight drive through Eidet tunnel, 225 photos about 3.5 m apart.
- The detector's boxes for both, made on a GPU (`notebooks/gpu/tunnel_lamps.py`). The trained weights (127 MB) are
  not in git.

**Results:**

| Lamps found (355 hand-checked lit lamps) | Recall | Precision | F1 |
|---|---|---|---|
| **Trained detector + lit-lamp checks** | **0.79** | **0.76** | **0.78** |
| Mapillary's own street-light detector | 0.63 | 0.82 | 0.72 |
| Trained detector alone | 0.79 | 0.51 | 0.62 |
| Bright spots only | 0.65 | 0.14 | 0.23 |

The checks' two settings (score threshold, merge distance) were chosen on half the tunnels and scored on the other
half. Over five splits, held-out F1 was 0.76-0.77.

| Lamps out | Result |
|---|---|
| Single photos, all lamps lit (test set) | 35 of 68 photos usable; 5 missing lamps called, none on a lit lamp (one comes from a row that mixed ceiling lamps with a lit emergency cabinet, the others are unverified) |
| Whole drive, Eidet tunnel, all lamps lit | 207 of 225 photos usable, lamp spacing 6.2 m, 132 lamps over 806 m: **0 lamps reported out**; 2 single-photo calls set aside |
| Lamps switched off along the drive | **14 of 15 found at the right place** (missing in 2 to 6 photos each), **0 other lamps wrongly reported** |

**How we got here (and what failed).** The first version placed lamps in 3-D from the camera's assumed level
mounting. On real photos it was wrong: dashcams and phones are tilted a few degrees. Only 11 of 68 photos were
usable, and most gaps it reported were in the wrong place. The tilt-free version above replaced it. Calling lamps
out from single photos alone found about 1 in 3 dark lamps, because a photo measures only 4 or 5 lamps precisely.
That is why calls are combined along the drive. Combining photos first found 1 of 15 switched-off lamps,
because each photo's own vanishing direction could absorb a lamp out next to the nearest lamp. Pooling the vanishing
direction over neighbouring photos raised that to 14 of 15.

**What is not proven yet.** No tunnel in the test data had a lamp really out (the 19 unlit marks are unsure), so
lamps out are tested by switching real lamps off in the photos. Curved tunnels are not judged (rows must be
straight), and the drive check needs photos closer together than the lamp spacing, which video gives.

---

## Licences and credits

| What | Licence | Credit |
|---|---|---|
| Mapillary photos (tunnel test set and drive) | CC BY-SA 4.0 | contributors per photo in `tunnel_lighting/inputs/ATTRIBUTION.csv` |
| Open Images V7 (detector training) | boxes CC BY 4.0, photos CC BY 2.0 | Google; per-photo authors in `data/raw/lamps/openimages/ATTRIBUTION.csv` (not in git) |
| Vänersborg Bridge data | CC BY 4.0 | Leander et al., Data in Brief 51:109729 (2023), Zenodo 8300495 |
| Route 345 Bridge data | CC BY 4.0 | Whelan, Gangone, Janoyan, Zenodo 13737790 |
| RF-DETR (`rfdetr` 1.11.2, Small) | Apache-2.0 | Roboflow |
| PyTorch, NumPy, SciPy, pandas, Pillow | BSD / MIT-style | |

Everything used is commercially permissive. Non-commercial sources we found and left out: Objects365, BDD100K,
KW51, Mapillary Vistas (for these features).

## Files

```
demo/
  run_demo.py                     runs everything below, writes outputs/
  works_verification/inputs/      two NH-48 survey result tables, the March corridor's settings
  bridge_monitoring/inputs/       Vänersborg and Route 345 feature tables
  tunnel_lighting/inputs/         test_set/ (75 photos, hand marks, detections), drive_eidet/ (225 photos), credits
  tunnel_lighting/switch_off_results.json   result of --full (kept so the quick run can report it)
  outputs/                        written by run_demo.py
```
