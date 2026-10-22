# Raasta: documentation (form item 10)

Raasta turns a dashcam or street-level drive into a ranked, costed, evidence-backed and signed-off road works list. It was built
for the Rodic InfraAI Innovation Challenge 2026 (Theme 02, AI for Roads, Bridges and Tunnels) as a road-network module for the kind
of work Rodic's Visual Monitoring and Defect Management agents do. Live application: https://34-233-204-218.sslip.io

## 1. Approach
1. **See.** Detectors find cracks, potholes, signs, crash barriers, delineators and faded markings in every frame.
2. **Place.** Each detection is projected onto the road by chainage using the camera geometry and the OpenStreetMap centreline, and
   several views of one object are merged.
3. **Judge.** The IRC:82-2015 Table 5.1 bands rate every 100 m (cracking and potholes). Road-surface findings carry that band as
   their severity. IRC:67 and IRC:119 rules say what each curve, junction, school and bridge must have; the system compares this with
   what it saw and reports what is **absent**, or says "not assessable" when it cannot see.
4. **Forecast.** A 3, 6 and 12-month deterioration forecast uses published HDM-4 relationships with stated assumptions and an
   uncertainty range. It is deliberately not a learned model.
5. **Decide.** Candidate works are costed from published schedules of rates; an exact optimiser (CP-SAT) chooses the programme for a
   budget and reports the cost of waiting for what it does not fund. A pre-monsoon scenario is included.
6. **Sign.** An engineer accepts, corrects or rejects each finding; a plan can be signed only when every critical finding has a
   decision. Decisions go to a hash-chained log. Reports and CSV exports (findings, register, segments, km sections, work orders) are
   produced from the same data.

Nothing is approved or denied by the model alone. Where imagery cannot tell, the output says so.

## 2. Implementation
- **Pipeline:** stages S01 to S18 (`src/raasta/stages/`), each with typed inputs and outputs (`docs/contracts.md`) and content-hash caching,
  so a change in one rule re-runs only what depends on it.
- **Detectors:** YOLOv8 models (PyTorch, ONNX Runtime on CPU in the hosted app): Model A (cracks, potholes), Model B (signs, faded
  markings), Classifier C (16 IRC sign types), a crash-barrier model and a delineator model. Training data and licences are in the
  dataset note and `docs/datasets_trained_on.md`. Every model sits behind a registry with a licence tier so it can be swapped.
- **Back end:** Python 3.11, FastAPI, GeoPandas, Shapely, OR-Tools. **Front end:** React, Vite, MapLibre.
- **Video ingestion:** a video and its GPX track are cut into frames, matched to the road from the GPS alone, blurred, and run
  through the same pipeline on a CPU.
- **Quality:** 738 automated tests (unit, golden-file, brute-force checks of the optimiser, API contract tests), strict typing and
  linting in CI.
- **Hosting:** one small AWS server, Caddy for HTTPS; see `docs/runbook_hosting.md`.

## 3. Tools and APIs
- **External data:** Mapillary (imagery and its detections, CC BY-SA 4.0), OpenStreetMap through Overpass (road geometry, ODbL),
  Open-Meteo / ERA5 (rainfall, CC BY 4.0). No paid or login-gated service is needed to run the application.
- **Our API:** a REST API with an OpenAPI description. Interactive documentation is served by the live application at
  `/docs`; the schema is `docs/openapi.json`. Main routes: `/corridors`, `/corridors/{id}/segments`, `/findings`, `/sections`,
  `/register`, `/plans`, `/works`, `/monsoon`, `/changes`, `POST /plan` (solve a plan for a budget), `POST /reviews` and
  `POST /signoff` (decisions and sign-off, with `/audit-log`), and CSV exports under `/export/`. `POST /uploads` adds a video.

## 4. Data privacy and compliance
Faces, number plates and bodies are blurred before any image is stored for viewing, only blurred frames are ever served, uploaded
videos are deleted after the frames are cut, there are no accounts or trackers, and reviewer names stay in the browser session.
The design follows the Digital Personal Data Protection Act, 2023: purpose limitation, data minimisation and no profiling of
individuals. Full page: [privacy and compliance](privacy_compliance.md). Licences and attributions of every dataset and open-source
component are listed in [licences](licences.md); datasets are described in the [dataset note](dataset_note.md).

## 5. What it does not do yet
Ravelling, patching, edge break, drainage state and whether a sign or barrier is damaged or obscured are not assessed (crash barriers are detected, so presence and absence are judged, but not condition); recall is not measured;
the sign detector is the weakest part (about half of its boxes are not real signs); costs use the Bihar RCD Schedule of Rates (2021 and 2023 editions, older than today's prices) for most items,
with four placeholders for items the schedule does not list. The [testing report](testing_report.md) lists every measured number and every limit.

## 6. Team
Raasta was built by the Vorpix Technologies team: Aaryan Antalam, Unnath, Ramya and Krishna.
