# Raasta

Road condition, safety-asset compliance and budget planning from street-level imagery, built for the Rodic InfraAI
Innovation Challenge 2026 (Theme 02: AI for Roads, Bridges & Tunnels).

From street-level photos of a highway Raasta produces: damage and roadside assets placed on the road by chainage, an
IRC:82-2015 condition rating per 100 m, a deterioration forecast with uncertainty (HDM-4 relationships), checks of
what IRC:67 and IRC:119 require at each curve, junction, school and bridge against what the imagery shows, costed
works, and the best programme for a budget. An engineer accepts or rejects every item; nothing is decided by the
model alone. Where the imagery cannot tell, the output says "not assessable" instead of guessing.

**Status: proof of concept.** The pipeline runs end to end on a 25 km stretch of NH-48 (Gurugram to Manesar) from
Mapillary imagery. Detector accuracy on that corridor has not been measured yet (it needs hand-labelled frames), and
several engineering values are placeholders listed by `raasta config audit`. See `docs/decisions.md` for what was
decided and why, and what is known not to work.

## Layout
- `src/raasta/`: the pipeline (`stages/` S01-S18), sources (Mapillary, OpenStreetMap), models, forecast, rules,
  economics, optimiser, reporting, the API (`api/`) and its data access (`db/`).
- `web/`: the web app (React, Vite, MapLibre).
- `configs/`: every threshold and rate, each with its source.
- `notebooks/kaggle/`: GPU jobs (training, detection).
- `docs/`: decisions, progress, hosting runbook, OpenAPI schema.

## Quick start
```bash
make setup                      # Python 3.11 with uv, API extra, dev tools
make check                      # lint, types, tests
uv run raasta run --corridor synthetic          # whole pipeline on the synthetic test road
uv run raasta api serve                          # API on http://127.0.0.1:8000
(cd web && npm ci && npm run dev)                # web app on http://localhost:5173
```
Copy `.env.example` to `.env` for tokens. Data, model weights and tokens are never committed.

## Data and licences
Imagery © Mapillary contributors (CC BY-SA 4.0); faces and number plates are blurred and only blurred copies are
served. Road data © OpenStreetMap contributors (ODbL). The proof-of-concept detectors use Ultralytics YOLO (AGPL-3.0)
and non-commercial training data (MTSD); the production path that replaces them is described in the project plan.
