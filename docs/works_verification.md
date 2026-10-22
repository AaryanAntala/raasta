# Works verification

Was the work on a plan or a contractor's bill actually done? `src/raasta/verify/` compares an earlier survey
(where the works were planned) with a later re-survey of the same road and gives each work a verdict, with what
was measured and the photos behind it. It is a separate module: it only reads finished runs, changes no pipeline
stage, contract or API route, and writes its report to its own folder.

## Verdicts
| Verdict | Meaning |
|---|---|
| `done` | the later survey shows what the work should have produced |
| `partly_done` | some of it: fewer signs or less barrier than claimed, some defects left |
| `not_done` | the place was photographed and nothing changed, or the defect is still there |
| `already_present` | the earlier survey already showed it, so the survey cannot show the work was done |
| `not_assessable` | the later survey cannot tell (see below); never reported as "not done" |

As with findings, a verdict is a proposal; the engineer decides.

## Running it
```bash
uv run python -m raasta.verify --before <run id> --after <run id> --plan plan_standard_150140
uv run python -m raasta.verify --before <run id> --after <run id> --claims bill.csv --chainage-offset 12000
uv run python -m raasta.verify --before <run id> --after <run id> --all-works
```
Output: `data/verification/<before>__<after>/work_verification.csv` and `.json` (summary, warnings, one row per work).
From Python: `load_survey`, `works_from_plan` / `works_from_claims`, `verify_works`, `write_report`.

**Claims file** (one row per item): `work_id`, `treatment_code` (as in `configs/treatments.yaml`; case and spaces do
not matter), `qty`, and a place: `ch_from_m` (optional `ch_to_m`) or `lon_from`/`lat_from` (optional
`lon_to`/`lat_to`). Optional: `side` (L/R), `sign_type`, `amount_inr` (`1,23,456` and `Rs` are fine), `unit`,
`direction`. `--chainage-offset` is the project chainage at the start of the earlier run. Every problem in the file
is reported at once and nothing is verified until the file is clean.

## How each work is checked
| Works | Check | Today |
|---|---|---|
| `SIGN_INSTALL`, `CHEVRON_SET` | signs of the right type and side in the requirement window (± 15 m) | works where Classifier C types signs |
| `DELINEATOR_SET` | delineators counted in the window | delineator detector is unreliable; off for dashcam |
| `SIGN_REPLACE`, `BARRIER_REPAIR` | condition of the nearest asset | not assessable until Model D (condition) has weights |
| `BARRIER_INSTALL` | metres of barrier along the stretch, as a range | works (barrier detector is good) |
| `MARKING_REPAINT` | faded markings left | works; missing markings are not detected |
| `POTHOLE_PATCH` | potholes left (m²) | works |
| `MICRO_SURF`, `RENEWAL_BC_30_40`, `INVESTIGATE_STRENGTHEN` | cracking per cent now against before | not assessable where cracking was under 1 % before |
| `DRAIN_CLEAR` | drain state per side | not assessable until Model E (drainage) has weights |
| `CRACK_SEAL` | none | sealed cracks look like cracks |
| `EDGE_REPAIR` | edge break left | not assessable while edge break is switched off |

Guards against false verdicts:
- Places less than 60 % photographed are not assessable.
- So are classes the detectors cannot see.
- Two surveys driven in opposite directions are not compared.
- Each sign or delineator confirms only one claim.
- Overlapping barrier claims raise a warning.
- A later survey that is not after the earlier one raises a warning.

Values taken from the pipeline config: matching tolerance, coverage gate, camera range, barrier unit and pothole
box. The rest of `VerifyConfig` is a placeholder until a re-survey with known works has been audited:
- the 80 % length share
- the 10 % residual for markings
- 1 % cracking for a new surface
- 20 m off-road distance
- 25 m barrier gap

## What testing still needs
A re-drive of a corridor we already processed (NH-352 or NH-48 dashcam), after real works or with a hand-made list
of what changed, so the verdicts can be audited the way the detectors were.

## In the app

The "Works verification" page (`#/verify`, `POST /verify`) runs this on any two analysed roads, including one added
from the visitor's own dashcam video under "Analyse a new road". It checks every planned work of the earlier survey,
one stored budget plan, or an uploaded claims CSV (the format above; a template is downloadable on the page).
- **Results:** the verdict table, filtered by verdict and by type of work, and a map of the reference road with each
  work as a dot coloured by its verdict.
- **Each work** (a click on its row or its dot) opens the photos before and after side by side, with the detector's
  boxes for that kind of work drawn bold, the quantities claimed, before and after, and Accept / Reject buttons.
- **Decisions** are kept in the browser and added to the CSV download of all works.

## Wiring it into the application later
The pipeline DAG runs one corridor survey at a time, while verification compares two runs. It fits next to
`reporting/change.py` rather than as a stage:
- **API:** `POST /verification` with `before`, `after` and either `plan_id` or an uploaded claims CSV. It returns the
  JSON of `write_report`. Evidence images are served by the existing image route of each run.
- **Web app:** a "Verification" view with claimed against measured and before/after photos side by side. Accept or
  reject goes through the existing review log.
- **Exports:** the CSV is ready as it is.
