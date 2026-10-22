# Raasta: commercial-ready rebuild plan

21 October 2026 (revised: only data we can download today, no labelling, no approvals to wait for)

## Why we are doing this

We want to sell Raasta as our own product, and today three things stop us. We will replace them without making the app worse.

- **MTSD** (Mapillary Traffic Sign Dataset) is non-commercial (CC BY-NC-SA 4.0). Our sign detector (Model B) and sign-type
  classifier (Classifier C) are trained on it.
- **Mapillary Vistas** has research-only terms. Our crash-barrier model is partly trained on it.
- **Ultralytics YOLOv8** is AGPL-3.0, and so are its COCO starting weights. Every detector we have is built with it.
  Selling under AGPL means publishing our source code or buying an Ultralytics licence.

**Rules for this plan:**

- Only data we can download today, with no approval or access request to wait for.
- No labelling by the team.
- No vision-language models (VLMs).
- The new app must be at least as accurate and close to as fast as today.

## Raasta in brief

Raasta turns a dashcam or street-photo drive of a highway into a costed, engineer-approved list of road works. The
engineer accepts or rejects every item; the model never decides alone.

| # | Step | What it does | Tech used today |
|---|---|---|---|
| 1 | Bring in the video | 1 frame per second, each matched to the road from GPS | OpenCV, GPX parsing, OpenStreetMap (Overpass) |
| 2 | Privacy blur | Blurs people and vehicles before anything is stored | COCO YOLOv8s person/vehicle detector |
| 3 | Find things | Detectors run on every frame (models table below) | PyTorch + Ultralytics for training (Kaggle, AWS); ONNX Runtime on CPU in the app |
| 4 | Place on the road | Puts each find at its km point (chainage); merges repeat sightings | Camera geometry, GeoPandas, Shapely, PyProj |
| 5 | Grade every 100 m | Condition band from cracks and potholes | IRC:82-2015, as a rule file |
| 6 | Check safety rules | Lists signs, barriers, markings the codes require but the photos do not show | IRC:67 / IRC:119 rules in YAML + rule engine |
| 7 | Forecast wear | 3, 6, 12-month condition with a range | HDM-4 formulas, Monte Carlo (NumPy, SciPy), ERA5 rainfall from the Copernicus Climate Data Store |
| 8 | Cost and plan | Prices repairs; picks the best set for a budget | State Schedules of Rates; Google OR-Tools CP-SAT |
| 9 | Review and sign-off | Engineer decisions in a tamper-evident log | FastAPI, hash-chained log |
| 10 | Web app | Map, strip chart, review queue, budget planner, video upload | React 19, Vite, TypeScript, MapLibre |
| 11 | Storage and hosting | Results saved as files; one cloud server | Parquet / GeoParquet, Docker, AWS, Caddy |

Only steps 2 and 3 change in this plan. The rest already uses commercial-friendly open-source libraries (MIT, BSD, Apache).

## What we use today

Three of the six models in use rest on data we cannot sell with, and all six are built on Ultralytics (AGPL). Every model
is YOLOv8s, started from Ultralytics' COCO weights.

| Model | Finds | Trained on | Data OK to sell? | Audit, 8 Oct (NH-352 / NH-48) |
|---|---|---|---|---|
| Model A v3 | Potholes, 3 crack types | RDD2022 + SVRDD | Yes (CC BY 4.0) | Good on dashcam, weaker on Mapillary |
| Model B v1 | Traffic signs, faded markings | MTSD + RDD2022 India | **No** (MTSD) | Signs 8/15 and 6/16; markings 9/16 |
| Classifier C v1 | 16 IRC sign types | MTSD sign crops | **No** (MTSD) | Macro F1 0.92 on MTSD test |
| Barrier v2 | Crash barriers | Mapillary Vistas + Mapillary detections in India | **No** (Vistas) | 16/16 and 15/15 |
| Delineator | Roadside posts (Mapillary only) | AHRV | Yes (CC BY 4.0) | 14/16 on NH-48; off for dashcam |
| Vehicle mask | Cars, trucks, people | COCO, unchanged | Weights are AGPL | — |

## The new plan: model and data for each job

Every model is Apache 2.0. Every dataset downloads today without asking anyone.

| Job | New model | Training data (all downloadable today) | Data licence |
|---|---|---|---|
| Potholes and cracks | RF-DETR Small or Medium, detection | RDD2022 + SVRDD (exactly what Model A uses today) | CC BY 4.0 |
| Traffic signs | RF-DETR Medium, detection, higher input resolution | Mapillary's own sign detections on Indian roads (converter already in the repo: `training/convert/mapillary_signs.py`) + DORIE signs | CC BY-SA 4.0 + CC BY 4.0 |
| Sign type (16 IRC types) | DINOv2-Small + a trained classification layer | Sign crops from Mapillary map features on Indian roads, each already tagged with its sign type + synthetic crops made from free Indian sign drawings | CC BY-SA 4.0 + public domain / CC0 / GODL |
| Crash barriers | RF-DETR Small, detection | Mapillary's barrier detections in India (the 2,212 images we already have, more on request from the API) + DORIE guardrails. Vistas dropped. | CC BY-SA 4.0 + CC BY 4.0 |
| Faded markings | RF-DETR Small, detection | RDD2022 India class D44 (what Model B uses today for markings) | CC BY 4.0 |
| Delineator posts | RF-DETR Nano or Small, detection | AHRV + DORIE | CC BY 4.0 |
| Vehicle and person mask | RF-DETR Nano, COCO weights as is | None needed | Weights Apache 2.0 |
| Face and plate blur | Meta EgoBlur (face + plate) | None needed | Weights Apache 2.0 |

How each data source works without labelling:

- **Mapillary detections:** Mapillary's own AI has already marked signs and barriers in every image it holds. We fetch
  those marks through the free API and train on them. The repo already does this for barriers
  (`raasta data mapillary-distill`).
- **Mapillary map features:** for each traffic sign it has mapped, Mapillary gives the sign type (for example
  `warning--curve-left--g1`) and the images it was seen in. This uses the same naming as MTSD, so our existing mapping to
  the 16 IRC types can be reused.
- **Synthetic sign crops:** Indian road sign drawings on Wikimedia Commons are pasted onto real road frames, with blur,
  lighting and angle changes. The label comes free because we know which sign we pasted. Only drawings marked public
  domain, CC0 or GODL are used; CC BY-SA drawings are skipped.
- **Downloads with no approval:** RDD2022 (figshare), SVRDD, DORIE and AHRV (Zenodo).

**Dropped from the earlier plan** (they needed access requests or labelling): DriveIndia, KRID, and our own labels on the
ThirdEye footage.

### About RF-DETR

- **Who made it:** Roboflow, first released in March 2025. The paper was accepted at ICLR 2026.
- **What it is:** a box-drawing detector like YOLO, built on a transformer with Meta's DINOv2 (Apache 2.0) inside. It is
  designed to be fine-tuned on new data.
- **Licence by size:** Nano, Small, Medium, Large detection and all segmentation sizes are Apache 2.0. **Do not use** the
  XL, 2XL, Atto, Femto or Pico detection sizes: they come under Roboflow's PML licence, which needs a paid plan to
  self-host.

COCO scores from Roboflow, on an NVIDIA T4 GPU:

| Size | COCO AP50:95 | ms per image | Parameters |
|---|---|---|---|
| Nano | 48.4 | 2.3 | 30.5 M |
| Small | 53.0 | 3.5 | 32.1 M |
| Medium | 54.7 | 4.4 | 33.7 M |
| Large | 56.5 | 6.8 | 33.9 M |
| YOLOv8s (today, for reference) | about 44.9 | not measured the same way | about 11 M |

**Speed risk:** our app runs models on a CPU. One public benchmark had RF-DETR Small at about half the speed of YOLOv8s on
CPU (13.9 against 26.3 images per second). Ways to close the gap:

- Use Nano where it is enough.
- Shrink models to INT8 in ONNX.
- Process fewer frames per km.
- Rent a GPU for video jobs.

**Backup if RF-DETR is too slow:** D-FINE or DEIM (Apache 2.0, about 10 M parameters, about 48–49 COCO AP for the small
size).

**Avoid:**

- All Ultralytics models (YOLOv5, v8, 11, 12 and their RT-DETR): AGPL.
- YOLOv7 and YOLOv9: GPL.
- YOLO-NAS: weights are non-commercial.
- RF-DETR XL, 2XL, Atto, Femto, Pico: Roboflow PML.
- DINOv3 (and DEIMv2's larger sizes, which use it): custom licence.

## Trade-offs of skipping labelling

- **Signs and barriers are trained on Mapillary's machine labels, not human labels.** The new models learn Mapillary's
  mistakes. Mapillary's labels also miss small, distant signs, so our sign detector may miss them too.
- **CC BY-SA is the main licence for signs and barriers.** Commercial use is allowed. The condition is to credit Mapillary
  and share any copy of the training data we hand out under the same licence. Whether trained model weights count as such
  a copy is not settled, so a legal check is advised. The weights are never sold separately.
- **Biggest accuracy risk: signs.** MTSD had about 29k human-drawn sign boxes; machine labels are noisier. Today's sign
  detector is already weak (about half its boxes are not signs), and Indian-road labels may make up for some of that.
  We will know after the first test.
- **Lowest risk: potholes, cracks, markings, delineators.** Same data as today on a stronger model, so they should match
  or beat today's results.

## How we prove it is as good (no new labelling needed)

A new model replaces an old one only if it matches or beats it on accuracy and stays within 1.5× of its CPU speed.

| Check | How | Pass when |
|---|---|---|
| Public test accuracy | Same test splits as today, e.g. Model A on the RDD2022 India test (pothole AP50 0.49, alligator 0.65, longitudinal 0.45, transverse 0.31) | Equal or better per class |
| Replay of the 8 October audit | The boxes a person already judged right or wrong (`metrics/field_audit_human.json`) become a small answer key | The new model finds at least as many of the "right" boxes and fewer of the "wrong" ones |
| Old model vs new, side by side | Run both on NH-352 and NH-48 and compare counts per class and per 100 m | No class collapses or explodes without a reason we can see |
| Speed | Minutes per km on the same laptop and the same server (today about 6 min per km on a laptop) | At most 1.5× today before speed-ups; equal after them |
| Held-out roads | NH-352 and the dashcam drives stay out of training and tuning | Always |

An optional one-hour spot check with `raasta eval sample` is advised once the new models look good. It is judging samples,
not labelling, and it does not block anything.

## What we need now (all doable today)

- [ ] Share `raasta-data.zip` (current weights, runs, corridors) and unzip it in the repo folder. The current models are
      the baseline to beat.
- [ ] Kaggle API key at `~/.kaggle/kaggle.json` (kaggle.com → Settings → Create New Token). Never paste keys in chat or
      docs.
- [ ] Mapillary token in `.env` as `MAPILLARY_TOKEN` (free at mapillary.com/dashboard/developers, instant).
- [ ] EgoBlur: accept the terms on the [Project Aria EgoBlur page](https://projectaria.com/tools/egoblur) and download the
      face and plate model files into `data/weights/egoblur/`.
- [ ] Downloads into `data/raw/` (Claude can do these): RDD2022 (13 GB,
      [direct link](https://ndownloader.figshare.com/files/38030910)), SVRDD (Zenodo 10100129), DORIE (5.5 GB,
      [Zenodo](https://zenodo.org/records/17277466)), AHRV (Zenodo 22914618).

## Next steps

The first contest, RF-DETR Small against today's Model A, tells us whether the plan holds before we change anything else.

1. Write an RF-DETR training script next to the existing Kaggle jobs, and a DORIE converter.
2. **Contest 1:** RF-DETR Small against Model A v3 on the RDD2022 India test split, measuring accuracy and CPU speed.
3. If it wins, build the sign data: Mapillary sign detections and map-feature crops on Indian roads, plus the synthetic
   crops. Train the sign detector and the sign-type classifier, then run the audit replay.
4. Barriers, markings, delineators, vehicle mask and EgoBlur, one at a time, each through the same checks.
5. Update `configs/models.yaml`, `DATASETS.md` and `docs/licences.md`, then remove Ultralytics from the code.

This plan reads the published licence terms; it is not legal advice. Get a legal review before selling.

## Sources

- [RF-DETR on GitHub](https://github.com/roboflow/rf-detr) (licences, benchmark table) and
  [paper, arXiv 2511.09554](https://arxiv.org/abs/2511.09554)
- [CPU and ONNX benchmarks (opendetect)](https://opendetect.readthedocs.io/en/latest/guides/benchmarks.html)
- [D-FINE and DEIM comparison](https://playground.roboflow.com/models/compare/d-fine-vs-deim),
  [DINOv3 licence](https://ai.meta.com/resources/models-and-libraries/dinov3-license)
- [EgoBlur](https://projectaria.com/tools/egoblur), [EgoBlur on Hugging Face](https://huggingface.co/projectaria/EgoBlur)
- [Mapillary licences (CC BY-SA)](https://help.mapillary.com/hc/en-us/articles/115001770409),
  [Mapillary API FAQ](https://mapillary.com/developer/api-documentation/faq),
  [What is an object detection (Mapillary)](https://help.mapillary.com/hc/en-us/articles/115000967191)
- [DORIE on Zenodo](https://zenodo.org/records/17277466), [RDD2022 on figshare](https://figshare.com/articles/dataset/21431547)
- Indian road sign drawings: Wikimedia Commons (licence per file; e.g.
  [Indian Road Sign II-1](https://wiki.openstreetmap.org/wiki/File:Indian_Road_Sign_II-1.svg))
- Repository: `docs/licences.md`, `docs/datasets_trained_on.md`, `docs/testing_report.md`, `configs/models.yaml`,
  `src/raasta/training/convert/mapillary_signs.py`, `src/raasta/training/convert/mapillary_distill.py`

## Status (22 October 2026)

Done in the code:

- Ultralytics is removed from the app, the dependencies (`uv.lock`), the Kaggle jobs and the tests. The app runs only
  RF-DETR ONNX detectors (`models/rfdetr_onnx.py`), the DINOv2 sign-type classifier (`models/dinov2_classifier.py`)
  and EgoBlur (`models/egoblur.py`). `configs/models.yaml` accepts only these backends, and every entry is
  `licence_tier: production`.
- EgoBlur Gen2 blurs faces and plates in every frame, on the GPU job and in uploaded videos (no more whole-person
  COCO blur). It cannot be exported to ONNX (Meta ships it as a scripted Detectron2 model), so it runs as TorchScript.
- Model B now detects signs only; faded markings, crash barriers and delineators each have their own detector.
- Training data built: Model A (RDD2022 + SVRDD, as before), markings (RDD2022 D44, six countries), delineators
  (AHRV + DORIE), signs and barriers (Mapillary detections on 23 Indian highway areas + DORIE), sign types (Mapillary
  map-feature crops + synthetic crops from public-domain Indian sign drawings).
- `scripts/train_commercial.py` trains every model, writes it into `models.yaml` (`raasta train register`: files,
  sha256, validation best-F1 thresholds) and judges it against the retired model (`raasta eval contest`, reports in
  `metrics/contest_*.json`). The vehicle mask is chosen between RF-DETR Nano, Small and Medium on COCO val2017.

Results are recorded in `metrics/contest_*.json` as each model finishes. Mapillary's API returned no data for one
account's tokens (searches empty, images "missing permissions") while another account's token worked; the cause was
not found.
