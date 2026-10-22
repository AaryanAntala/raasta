# Raasta

Road condition, safety-asset compliance and budget planning from street-level imagery, built for the Rodic InfraAI
Innovation Challenge 2026 (Theme 02: AI for Roads, Bridges & Tunnels) by the Vorpix Technologies team: Aaryan Antalam, Unnath, Ramya and Krishna.

From street-level photos of a highway Raasta produces: damage and roadside assets placed on the road by chainage, an
IRC:82-2015 condition rating per 100 m, a deterioration forecast with uncertainty (HDM-4 relationships), checks of
what IRC:67 and IRC:119 require at each curve, junction, school and bridge against what the imagery shows, costed
works, and the best programme for a budget. An engineer accepts or rejects every item; nothing is decided by the
model alone. Where the imagery cannot tell, the output says "not assessable" instead of guessing.

**Status: proof of concept.** The pipeline runs end to end on a 25 km stretch of NH-48 (Gurugram to Manesar) from
Mapillary imagery and on three real dashcam drives (NH-352 Rohtak, 30 km; NH-48 by day and by night). A dashcam video
and its GPS track can be added in the application, which finds the road, cuts and blurs the frames and runs the same
analysis. Detector precision on our own corridors has been checked on random samples (`metrics/field_audit.json`,
`docs/testing_report.md`); a team member judged random samples and findings by eye (8 October), and `raasta eval sample`
writes the page for repeating it. Recall is not measured. What works, what failed and what is not built is in
`docs/testing_report.md` and `docs/decisions.md` (ADR-017 to ADR-022). Submission documents are in `docs/submission/`.

## Works verification, bridge monitoring, tunnel lighting
Three further features, each a separate module with its own tests. `demo/` runs all three on a laptop from inputs in
the repository (`uv run --with pillow python demo/run_demo.py`), and the web app has a page for each. The numbers
below come from our own testing; `demo/README.md` explains each test and what it does not prove.
- **Works verification** (`src/raasta/verify/`): was the work on a plan or a contractor's bill actually done? It
  compares the survey before with a re-survey after, at each work's place.
  - On the real NH-48 survey, with simulated works whose answer is known: 120 of 120 verdicts right.
  - The survey compared with itself (nothing done): 0 works called done.
- **Bridge monitoring** (`src/raasta/shm/`): strain and vibration sensors. It learns how a bridge carries load while
  healthy and alarms when that changes, naming the sensors.
  - A real crack on the Vänersborg Bridge, Sweden: found 18 h after it formed, at the gauges next to the cracked
    member, with 0 false alarms.
  - Route 345 Bridge, USA: 5 of 6 imposed damages found, 0 of 6 healthy tests flagged.
- **Tunnel lighting** (`src/raasta/tunnel/`): lamps and lamps out, from drive photos, whatever the camera's tilt.
  - Lamps found: F1 0.78 on 355 hand-checked lamps from 12 tunnels; Mapillary's own detector gets 0.72.
  - On a full drive through Eidet tunnel: 0 lamps wrongly reported out, and 14 of 15 lamps switched off in the photos
    found at the right place.

## Layout
- `src/raasta/`: the pipeline (`stages/` S01-S18), sources (Mapillary, OpenStreetMap), models, forecast, rules,
  economics, optimiser, reporting, the API (`api/`) and its data access (`db/`).
- `web/`: the web app (React, Vite, MapLibre).
- `src/raasta/verify/`, `src/raasta/shm/`, `src/raasta/tunnel/`: works verification, bridge monitoring, tunnel
  lighting; `demo/` runs them on the inputs it holds.
- `configs/`: every threshold and rate, each with its source.
- `notebooks/kaggle/`, `notebooks/aws/`: GPU jobs (training, detection).
- `docs/`: decisions, progress, testing report, licences, hosting runbook, OpenAPI schema, `submission/` (dataset note, privacy, video script, slides outline).

## Quick start
```bash
make setup                      # Python 3.11 with uv, API + video extras, dev tools
make check                      # lint, types, tests
uv run raasta run --corridor synthetic          # whole pipeline on the synthetic test road
uv run raasta api serve                          # API on http://127.0.0.1:8000
(cd web && npm ci && npm run dev)                # web app on http://localhost:5173
```
**The trained models and the finished results are not in git** (about 1.3 GB). Without them the app starts but "Previous
results" is empty and an uploaded video cannot be analysed. Get `raasta-data.zip` from the team (see `DATASETS.md`) and
unzip it in the repository folder, so that `data/weights`, `data/runs` and `data/corridors` exist:
```bash
unzip -o raasta-data.zip     # fills data/weights (ONNX models), data/runs (finished results), data/corridors
```
Start the API from the repository folder (it also finds `data/` when started from `web/`). Copy `.env.example` to `.env`
for tokens, only if you need Mapillary. Data, model weights and tokens are never committed.

## Data and licences
Imagery © Mapillary contributors (CC BY-SA 4.0); faces and number plates are blurred and only blurred copies are
served. Road data © OpenStreetMap contributors (ODbL). Every model (RF-DETR, DINOv2, EgoBlur; all Apache-2.0) and every
training dataset allows commercial use; see `docs/licences.md`. Bridge monitoring uses the Vänersborg Bridge and
Route 345 Bridge datasets (CC BY 4.0); the tunnel lamp detector (RF-DETR Small, Apache-2.0) is trained on Open Images
V7 (boxes CC BY 4.0, photos CC BY 2.0) and tested on Mapillary photos (CC BY-SA 4.0).
