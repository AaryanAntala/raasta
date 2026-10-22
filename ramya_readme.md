# Ramya's notes: the three features, in plain words

What I built on top of Raasta's road survey, what each demo feeds in, what comes out, and why it is done that way.
Numbers are from our own testing (22 October 2026).

---

## Running it

```bash
uv run --with pillow python demo/run_demo.py     # about 5 minutes on a laptop, no GPU, no internet
uv run python demo/export_web.py                 # refresh the data the web pages show
cd web && npm run dev                            # open http://localhost:5173 → sidebar: Works verification, Bridge monitoring, Tunnel lighting
```

The results land in `demo/outputs/summary.md`. All inputs are already in the `demo/` folder.

### Using the pages on your own inputs
Each page has a "Try it" panel at the top, then "How well it works: our tests" below. For the live panels the API
must run too (`uv run raasta api serve`, then `npm run dev` in `web/`). Nothing runs until you press the button.

- **Works verification:** pick the survey before and the survey after, choose what to check (every planned work, a
  stored plan, or a contractor's claims CSV, with a downloadable template), press "Verify the works". Filter by
  verdict and type; click a row or a map dot to see the before and after photos side by side with the boxes, then
  Accept or Reject. The CSV download includes your decisions.
- **Bridge monitoring:** upload a sensor CSV or click a sample, choose the healthy period (the table's column, the
  first N rows, two dates, or drag across the chart), press "Analyse". Click an event to see which sensors moved;
  the heat map shows every sensor over time. CSV downloads of the scores.
- **Tunnel lighting:** a photo (or a sample) → "Analyse photo" → a zoomable viewer with layers you can switch off:
  lit lamps green, fittings not lit orange, the row cyan, missing lamps red. A video (or the sample drive) → "Start
  the analysis" → progress bar with time left and Cancel → the drive strip, a slider over every frame with its
  detections, and buttons that jump to each lamp out. Your recent videos stay listed in your browser.

---

## 1. Works verification

### What it does
A road agency pays contractors for works: new signs, crash barrier, patched potholes, resurfacing. This feature checks
whether the work was actually done. It compares a survey from **before** the works with a survey **after**, at the
exact place of each work. Each work gets a verdict:

| Verdict | Meaning |
|---|---|
| done | the after-survey shows what the work should have produced |
| partly done | some of it, e.g. 3 of 5 chevron signs |
| not done | the place was photographed and nothing changed |
| already there before | the before-survey already had it, so this can't prove new work |
| can't tell | not photographed, a different camera, or our detectors can't see that kind of work |

It never says "not done" when it simply can't see. That matters, because a wrong "not done" accuses a contractor.

### The demo

**Test 1: simulated works on a real road.**
- **Input:** our real NH-48 survey (24.9 km, GoPro, August 2025) as the "after". As the "before", the same survey
  with some real signs and barrier stretches deleted and some potholes added. Then a list of claimed works: some at
  the places we changed (right answer: done) and some where nothing changed (right answer: not done).
- **Output:** a verdict for every claim, compared with the right answer. **120 of 120 right** over three random sets
  of 40 claims.
- **Why done this way:** we don't have a real road surveyed before and after real works. Building the "before"
  from a real survey means we know the right answer, while everything else is real: detections, GPS, photo coverage.
- **Caveat:** before and after share the same detections, so this tests the logic, not field accuracy.

**Test 2: nothing was done.**
- **Input:** the same survey as both before and after.
- **Output:** **0 works called "done"** out of 152 (65 not done, 87 can't tell).
- **Why:** this is the most important safety check. It must never invent work that didn't happen.

**Test 3: a real re-survey.**
- **Input:** August 2025 GoPro survey → March 2026 dashcam survey of NH-48.
- **Output:** 1 done, 151 can't tell. The March drive mostly covered a different stretch with a different camera, and
  the tool says exactly that. The one "done" is 25 m of barrier, with a note to check the earlier photos first.
- **Why it's in the demo:** it shows honest behaviour on messy real data.

**Bug this testing found:** potholes with a measured size of 0 m² were read as "patched". Fixed.

---

## 2. Bridge monitoring (sensors)

### What it does
Some bridges have sensors bolted on: strain gauges measure how much each member stretches, accelerometers measure
vibration. This feature first learns how the bridge carries load while healthy. It then raises an alarm when the
pattern changes, and says which sensors changed and which members to inspect. Dead or faulty sensors are reported
separately, so a broken sensor isn't mistaken for a broken bridge.

This is different from my friend's bridge crack feature, which looks at photos. This one reads sensor data.

### The demo

**Vänersborg Bridge, Sweden** (public data, CC BY 4.0).
- **Input:** recordings of 64 bridge openings (it's a lifting bridge) from 16 strain gauges, February to March 2023.
  A real crack formed on 9 March 2023 and was confirmed by inspectors.
- **Output:** the 28 healthy openings after learning gave **0 false alarms**. The crack gave an **alarm 18 hours after
  it formed**, naming gauges SG10 and SG9, which sit next to the cracked member: "SG10 carries 6.6 % less load,
  SG9 carries 5 % more; inspect the counterweight truss". It also reported SG12 as dead, and SG11 and SG13 as erratic.
- **Why this dataset:** it's one of very few public datasets with a real crack confirmed by inspection, and the
  licence allows commercial use.

**Route 345 Bridge, USA** (public data, CC BY 4.0).
- **Input:** 30 accelerometers on a road bridge, tested under traffic. Two healthy states, then six damages added one
  after another by researchers (a bearing lifted, bolts removed).
- **Output:** **5 of 6 damages found, 0 of 6 healthy tests flagged.** It missed the smallest damage (4 of 6 bolts
  removed). It points at the right place less often (2 to 3 of 5).
- **Why:** a different bridge type and sensor type, with known damage, to show it isn't tuned to one bridge.

**Why the demo uses small "feature tables" instead of raw data:** the raw recordings are 3.8 GB. The demo uses
the 0.7 MB summary of each event, made from that raw data, and gives the same results.

---

## 3. Tunnel lighting

### What it does
From ordinary drive photos through a tunnel, it:
1. **finds the lamps** and checks they're lit;
2. **finds lamps that are out**, by noticing a missing lamp in the regular row.

No special camera or setup is needed.

### How, simply
- **Finding lamps:** a small AI detector (RF-DETR, Apache-2.0 licence) trained on 10,000 public photos of street
  lights and lamps (Open Images, licence checked photo by photo). Two simple checks clean it up: a lit lamp has a
  bright core, and two boxes on one bright spot are one lamp. The raw detector also boxes poles and tree trunks,
  because the training photos draw street lights with their poles.
- **Spotting a missing lamp:** lamps are evenly spaced along the tunnel. Seen from the car they get closer together
  in the photo, but in a way that a simple angle formula undoes, whatever the camera's tilt. So the gaps should be
  even, and a double gap means a lamp is missing. Before calling a lamp out, it looks at that spot in the photo: if
  it's bright, the lamp is lit and the detector just missed it.
- **Using the whole drive:** one photo only measures its nearest 4 or 5 lamps well. While driving, each lamp is seen
  up close in several photos. A lamp is reported out only when at least 2 photos, and at least half of those that
  measured that spot, agree.

### The demo

**Test 1: finding lamps.**
- **Input:** 69 Mapillary photos from 12 Norwegian tunnels, with 355 lit lamps marked by hand (by Claude, then
  checked by me).
- **Output:** our method finds **79 % of lamps, F1 0.78**. Mapillary's own detector finds 63 %, F1 0.72.
- **Why Norway:** India has very few tunnel photos on Mapillary (about 100). Norway has over 10,000 inside 40 tunnels,
  with many drives through the same tunnel.

**Test 2: a whole drive with all lamps lit.**
- **Input:** 225 photos about 3.5 m apart, one drive through Eidet tunnel.
- **Output:** 132 lamps placed over 806 m, about 6.2 m apart, and **0 lamps wrongly reported out**.

**Test 3: lamps switched off.**
- **Input:** the same drive, with 15 real lamps erased from every photo they appear in (painted over with the tunnel
  wall), as if they were out.
- **Output:** **14 of 15 found at the right place, 0 other lamps wrongly reported.**
- **Why this way:** none of our tunnel photos had a lamp that was really out, so we made realistic ones from real
  photos.

**How it got there:** the first version assumed a perfectly level camera and failed on real photos. Dashcams are
tilted. The tilt-free version found only 1 of 15 at first. Sharing the tunnel's direction between neighbouring
photos took it to 14 of 15.

### Limits
- Curved tunnel sections aren't judged.
- The drive check needs photos closer together than the lamps, which video gives.
- No real dead lamp was available to test on.

---

## Where things are

| What | Where |
|---|---|
| Code | `src/raasta/verify/`, `src/raasta/shm/`, `src/raasta/tunnel/` |
| Tests | `tests/verify/`, `tests/shm/`, `tests/tunnel/` |
| Demo (inputs, runner, results) | `demo/` (its `README.md` is the formal version of this note) |
| Web pages | `web/src/views/VerificationView.tsx`, `MonitoringView.tsx`, `TunnelView.tsx` |
| Detailed docs | `docs/works_verification.md`, `docs/bridge_monitoring.md`, `docs/tunnel_lighting.md` |
| Training the lamp detector | `notebooks/gpu/run_tunnel_lamps.bat` (RTX laptop) |
| Trained lamp model | `data/weights/lamps/` (not in git, 127 MB) |

## Licences (all commercially usable)
- **Bridge data:** Vänersborg and Route 345, CC BY 4.0.
- **Lamp detector training:** Open Images, boxes CC BY 4.0, photos CC BY 2.0.
- **Tunnel photos:** Mapillary, CC BY-SA 4.0, credited per photo.
- **Detector:** RF-DETR Small, Apache-2.0.
- **Rejected because non-commercial:** KW51 bridge data, Objects365, BDD100K.

## Questions judges may ask
- **"How do you know it works without real before/after works?"** The simulated test uses a real survey with known
  changes, plus the "nothing done" check, which must give zero.
- **"Why sensors and not only photos for bridges?"** Photos show surface cracks. Sensors catch changes in how load is
  carried, often before cracks are visible. The two are complementary, with my friend's crack detector doing photos.
- **"Does the tunnel work in India?"** The method doesn't depend on the country. It was tested in Norway because that
  is where the public tunnel photos are. Indian tunnel video from our own dashcams would work the same way.
