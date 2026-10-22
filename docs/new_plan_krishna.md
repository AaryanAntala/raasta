# Raasta: commercial-ready rebuild plan

21 October 2026

## Why we are doing this

We want to sell Raasta as our own product, and today three things stop us. We will replace them without making the app worse.

- **MTSD** (Mapillary Traffic Sign Dataset) is non-commercial (CC BY-NC-SA 4.0). Our sign detector (Model B) and sign-type
  classifier (Classifier C) are trained on it.
- **Mapillary Vistas** has research-only terms. Our crash-barrier model is partly trained on it.
- **Ultralytics YOLOv8** is AGPL-3.0, and so are its COCO starting weights. Every detector we have is built with it.
  Selling under AGPL means publishing our source code or buying an Ultralytics licence.

**The bar:** the new app must be at least as accurate and close to as fast as today, measured the same way (see "How we
prove it is as good"). No vision-language models (VLMs) in this plan.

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
| 7 | Forecast wear | 3, 6, 12-month condition with a range | HDM-4 formulas, Monte Carlo (NumPy, SciPy), ERA5 rainfall via Open-Meteo |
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

Other data in the app:

- **Test roads:** ThirdEye Labs dashcam drives (CC BY 4.0) and Mapillary imagery (CC BY-SA 4.0).
- **Map and weather:** OpenStreetMap (ODbL) and ERA5 rainfall (CC BY 4.0).
- **Costs and statistics:** Tamil Nadu and Mumbai Schedules of Rates, MoRTH, MoSPI (public documents).

None of these block a sale.

## New models

We replace every YOLO model with Apache 2.0 models: **RF-DETR** for detection and outlines, **DINOv2** for sign types,
**EgoBlur** for privacy blur.

| Job | New model | Licence | Why |
|---|---|---|---|
| Potholes and cracks | RF-DETR Small or Medium, detection | Apache 2.0 | Best accuracy for its speed among detectors we can sell |
| Traffic signs | RF-DETR Medium, detection, higher input resolution | Apache 2.0 | Signs are small and far; we train at 960 px today |
| Sign type (16 IRC types) | DINOv2-Small + a trained classification layer | Apache 2.0 | Strong with a few thousand labelled crops |
| Crash barriers | RF-DETR Seg Small or Medium, segmentation | Apache 2.0 | Barriers are long and thin, so outlines fit better than boxes; gives barrier length |
| Faded markings | RF-DETR Seg, segmentation | Apache 2.0 | Same reason as barriers |
| Delineator posts | RF-DETR Nano or Small, detection | Apache 2.0 | Small, simple objects |
| Vehicle and person mask | RF-DETR Nano, COCO weights as is | Apache 2.0 | Already knows cars, trucks, buses, people; no training |
| Face and plate blur | Meta EgoBlur Gen2 | Apache 2.0 | Built for faces and plates; run it in the video job |
| Training and running | PyTorch, `rfdetr` package, ONNX Runtime | BSD, Apache, MIT | Replaces Ultralytics completely |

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

### Backup and avoid list

- **Backup if RF-DETR is too slow:** D-FINE or DEIM (Apache 2.0, about 10 M parameters, about 48–49 COCO AP for the small
  size). DEIMv2 in its small sizes only; its larger sizes use DINOv3, which has a custom licence.
- **Avoid:**
    - All Ultralytics models (YOLOv5, v8, 11, 12 and their RT-DETR): AGPL.
    - YOLOv7 and YOLOv9: GPL.
    - YOLO-NAS: weights are non-commercial.
    - RF-DETR XL, 2XL, Atto, Femto, Pico: Roboflow PML.
    - DINOv3: custom licence.

## Datasets for each job

Open data already covers potholes, cracks and delineators. For Indian signs, sign types, barriers and markings, **our own
labels on the ThirdEye dashcam footage** will be the main data; the open sets below add to it.

Licence key:

- **Yes** = commercial use allowed; only a credit line is needed (CC BY 4.0, MIT, Apache).
- **Check** = commercial use allowed, but there is an extra condition, or something we could not confirm.
- **No** = do not use.

| Job | Dataset | What it gives | OK to sell? |
|---|---|---|---|
| Potholes, cracks | [RDD2022](https://figshare.com/articles/dataset/21431547) | About 38k damage photos, 6 countries incl. India | Yes |
| Potholes, cracks | SVRDD (Zenodo 10100129) | 8,000 Beijing street-view photos | Yes |
| Potholes, cracks | [DriveIndia](https://arxiv.org/html/2507.19912v1) (IIT Hyderabad) | 67k Indian photos with a pothole class | Check: CC BY 4.0 per the paper; download link broken |
| Potholes, cracks | [QR4Change](https://data.mendeley.com/datasets/zndzygc3p3/2) | About 1,000 Pune pothole photos | Yes; check whether it has boxes |
| Traffic signs | DriveIndia | Traffic sign, route board, traffic light classes | Check (as above) |
| Traffic signs | [DORIE](https://zenodo.org/records/17277466) | Spanish motorway; 4 sign groups | Yes |
| Traffic signs | [KRID](https://doi.org/10.3390/data10030036) | Korean roads; signs and 33 other assets | Check: AI Hub may limit downloads outside Korea |
| Traffic signs | Our labels on ThirdEye frames | Indian highways, our camera type | Yes |
| Sign type | Our labelled sign crops from ThirdEye | 16 IRC types (main source) | Yes |
| Sign type | DORIE sign crops | Similar shapes, different sign set | Yes (helps only a little) |
| Sign type | [Indian Traffic VQA](https://data.mendeley.com/datasets/yx4ctywpys/1) | 1,085 Andhra Pradesh sign photos, question-answer labels | Yes; needs relabelling |
| Crash barriers | DORIE | 1,635 guardrails (boxes) | Yes |
| Crash barriers | KRID | Korean guardrails, some outlines | Check (access) |
| Crash barriers | Mapillary detections (our 2,212 images) | Barrier outlines on Indian highways | Check: CC BY-SA, share-alike; use as extra data only |
| Crash barriers | Our outlines on ThirdEye frames | W-beam, concrete, median barriers | Yes |
| Faded markings | RDD2022 class D44 | 869 India images | Yes |
| Faded markings | [CeyMo](https://github.com/oshadajay/CeyMo) | 2,887 Sri Lankan road-marking photos with outlines | Check: repo is MIT; confirm the data download |
| Faded markings | Our outlines on ThirdEye frames | Indian edge and centre lines | Yes |
| Delineators | AHRV (Zenodo 22914618) | Austrian motorway roadworks | Yes |
| Delineators | DORIE | 1,896 delineators, 477 bollards | Yes |
| Vehicle mask | None; RF-DETR COCO weights | Cars, trucks, buses, people | Yes |
| Face and plate blur | None; EgoBlur weights | Faces and plates | Yes |

**Do not use:**

- **For training:** MTSD, Mapillary Vistas, BDD100K, Cityscapes, IDD, TT100K and GTSRB (non-commercial or no clear licence).
- **IRTSD and the Indian Traffic Sign Benchmark:** IEEE DataPort subscription, no open licence.
- **Indistreet2K25:** embargoed until 2030.
- **The Hugging Face "Indian-Traffic-Sign-Classification" set:** image source unknown.
- **Roboflow Universe sets:** any set whose image source cannot be traced.

**Labelling estimate:** a first batch of 3–5k sign boxes, 2–3k sign crops and 1–2k barrier and marking outlines. Tool:
CVAT (MIT, free).

## How we prove it is as good

A new model replaces an old one only if it matches or beats it on accuracy and stays within 1.5× of its CPU speed. This is a
proposal for the team to agree.

| Check | How | Pass when |
|---|---|---|
| Public test accuracy | Same test splits as today, e.g. Model A on the RDD2022 India test (pothole AP50 0.49, alligator 0.65, longitudinal 0.45, transverse 0.31) | Equal or better per class |
| Field accuracy | Repeat the 8 October human audit (`raasta eval sample`, `raasta eval findings`) on NH-352 and NH-48 | Equal or better per class and for missing-asset findings (today 62% on NH-352, 41% on NH-48) |
| Speed | Minutes per km on the same laptop and the same server (today about 6 min per km on a laptop) | At most 1.5× today before speed-ups; equal after them |
| Held-out roads | NH-352 and the dashcam drives stay out of training and tuning | Always |

The swap is contained: every model loads through one registry (`configs/models.yaml`) and runs as ONNX in the app. Only
training scripts and output parsing change.

## What we need now

The first three items block all work; the rest can follow in parallel. Please put your name next to what you pick up.

**Blocking**

- [ ] Share `raasta-data.zip` (current weights, runs, corridors) and unzip it in the repo folder on the training machine.
      The current models are the baseline to beat.
- [ ] Set up GPU access for training. Kaggle first (free): API key at `~/.kaggle/kaggle.json`. AWS later if needed
      (`aws configure`). Never paste keys in chat or docs.
- [ ] Download RDD2022 (13 GB, [direct link](https://ndownloader.figshare.com/files/38030910)) and DORIE (5.5 GB,
      [Zenodo](https://zenodo.org/records/17277466)) into `data/raw/`.

**Start now (they take time)**

- [ ] DriveIndia: contact TiHAN, IIT Hyderabad, for access, and get their terms of use in writing.
- [ ] KRID: check whether Korea's AI Hub allows downloads from India.
- [ ] CeyMo: confirm that the dataset download is under the same MIT licence as the code.
- [ ] Legal check of the "Check" items in the datasets table, and of the Mapillary share-alike question.

**Decisions**

- [ ] Who labels the Indian data (1–2 people, a few days for the first batch)?
- [ ] Agree the pass bar in "How we prove it is as good".

## Next steps

The first contest, RF-DETR Small against today's Model A, tells us whether the plan holds before we change anything else.

1. Write the DORIE converter and an RF-DETR training script next to the existing Kaggle jobs.
2. Run RF-DETR Small against Model A v3 on the RDD2022 India test split, measuring accuracy and CPU speed.
3. If it wins, repeat model by model: signs, barriers, markings, delineators, vehicle mask, then the sign-type classifier
   and EgoBlur.
4. Set up CVAT and pre-select ThirdEye frames for labelling while steps 1–3 run.
5. Update `configs/models.yaml`, `DATASETS.md` and `docs/licences.md`, then remove Ultralytics from the code.

This plan reads the published licence terms; it is not legal advice. Get a legal review before selling.

## Sources

- [RF-DETR on GitHub](https://github.com/roboflow/rf-detr) (licences, benchmark table) and
  [paper, arXiv 2511.09554](https://arxiv.org/abs/2511.09554)
- [CPU and ONNX benchmarks (opendetect)](https://opendetect.readthedocs.io/en/latest/guides/benchmarks.html)
- [D-FINE and DEIM comparison](https://playground.roboflow.com/models/compare/d-fine-vs-deim),
  [DEIMv2 paper](https://www.alphaxiv.org/abs/2509.20787.md),
  [DINOv3 licence](https://ai.meta.com/resources/models-and-libraries/dinov3-license)
- [EgoBlur](https://projectaria.com/tools/egoblur)
- [DORIE on Zenodo](https://zenodo.org/records/17277466), [DriveIndia paper](https://arxiv.org/html/2507.19912v1),
  [KRID paper](https://doi.org/10.3390/data10030036), [CeyMo](https://github.com/oshadajay/CeyMo)
- [QR4Change](https://data.mendeley.com/datasets/zndzygc3p3/2),
  [Indian Traffic VQA](https://data.mendeley.com/datasets/yx4ctywpys/1),
  [Indistreet2K25](https://data.mendeley.com/datasets/s5hm86nyn6/1)
- [IRTSD on IEEE DataPort](https://ieee-dataport.org/documents/irtsd-datasetv1-indian-road-traffic-sign-detection-dataset),
  [BDD100K licence](https://docs.voxel51.com/dataset_zoo/datasets/bdd100k.html)
- Repository: `docs/licences.md`, `docs/datasets_trained_on.md`, `docs/testing_report.md`, `configs/models.yaml`
