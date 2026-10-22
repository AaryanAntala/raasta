# New models: results (commercial rebuild, 22 October 2026)

Every model the application runs is now licensed for commercial use and trained only on commercially usable data.
The Ultralytics YOLO models (AGPL-3.0) and the non-commercial datasets (MTSD, Mapillary Vistas) are gone.
Sources of every number below: `data/weights/<model>/<run>_metrics.json`, `metrics/contest_model_a.json`,
`metrics/contest_vehicle_mask_nano.json`.

## Headline

| Job | Old model | New model | Old score | New score |
|---|---|---|---|---|
| Potholes and cracks | YOLOv8s (Model A v3) | **RF-DETR Small** | India test AP50 **0.456** | India test AP50 **0.534** (+17%) |
| | | | All-countries test AP50 0.586 | All-countries test AP50 **0.653** (+11%) |
| Sign type (16 IRC types) | YOLOv8s-cls, MTSD | **DINOv2-Small + linear layer** | accuracy **0.81**, macro F1 0.81 | accuracy **0.95**, macro F1 **0.85** |
| Vehicle mask | YOLOv8s COCO, 960 px | **RF-DETR Nano COCO**, 384 px | vehicle AP50 0.709, 142 ms/frame | vehicle AP50 **0.756**, **84 ms**/frame |
| Faded markings | part of YOLOv8s Model B (MTSD + RDD) | **RF-DETR Small**, own detector | (not compared) | test AP50 **0.821** |
| Traffic signs | part of YOLOv8s Model B (MTSD) | **RF-DETR Medium** | (not comparable: MTSD is non-commercial) | test AP50 0.430 (held-out areas) |
| Crash barriers | YOLOv8s (Vistas + Mapillary) | **RF-DETR Small** | (not compared) | test AP50 0.563, precision 0.85 at best F1 |
| Delineator posts | YOLOv8s (AHRV) | **RF-DETR Small** | (not compared) | test AP50 **0.705**, precision 0.89 at best F1 |
| Faces and plates | none (COCO person/vehicle box blur) | **Meta EgoBlur Gen2** | | runs on every frame |

Old and new were scored on the same images, by the same code (`training/evaluate.py`, COCO-style AP with
pycocotools), as the app runs them (ONNX Runtime).

## Licences in one line each

- **Models:** RF-DETR Nano/Small/Medium (Roboflow, Apache-2.0), DINOv2 (Meta, Apache-2.0), EgoBlur Gen2 (Meta,
  Apache-2.0).
- **Training data:** RDD2022, SVRDD, DORIE, AHRV (CC BY 4.0); Mapillary detections, images and map features (CC BY-SA
  4.0, credit "© Mapillary contributors"); Indian road-sign drawings from Wikimedia Commons (public domain / CC0 only).
- **Refused by the code:** RF-DETR XL/2XL (PML licence), any non-Apache model, YOLO (AGPL).

Full list: `docs/licences.md`.

## Model A: potholes and cracks (RF-DETR Small, 640 px)

Data: RDD2022 street-level countries (India, Japan, Czech Republic, Norway, United States, China MotorBike) plus SVRDD
(Beijing street view), the same data as Model A v3: 24,481 train / 4,432 val / 3,362 test images. Trained 24 epochs
(early stopping; best at epoch 13).

**Against Model A v3 on the same test images (AP50):**

| Class | India test: old | India test: new | All countries: old | All countries: new |
|---|---|---|---|---|
| Pothole | 0.491 | **0.541** | 0.514 | **0.594** |
| Alligator crack | **0.625** | 0.592 | 0.659 | **0.687** |
| Longitudinal crack | 0.456 | **0.477** | 0.595 | **0.650** |
| Transverse crack | 0.253 | **0.525** | 0.564 | **0.643** |
| Patch | | | 0.597 | **0.690** |
| **Overall** | 0.456 | **0.534** | 0.586 | **0.653** |

Better on 8 of 9 comparisons; India alligator crack is 0.03 lower. The India test split (352 images, 696 boxes) is the
benchmark every Model A version has been reported on. Transverse crack has only 7 boxes there, so its India number is
noisy.

Thresholds (best F1 on validation): pothole 0.32, alligator 0.34, longitudinal 0.36, transverse 0.37.

## Model B: traffic signs (RF-DETR Medium, 1024 px)

Data: Mapillary's own sign detections on 23 Indian highway areas (whole areas per split) plus DORIE: 1,954 train /
1,088 val / 571 test images, 1,250 / 524 / 304 sign boxes. Advertisement, shop, direction and information boards are
left unlabelled on purpose (the 8 October human audit found they were most of the wrong sign boxes).

| Split | AP50 | AP50:95 | Precision / recall at best F1 |
|---|---|---|---|
| Validation | 0.687 | 0.503 | 0.70 / 0.63 |
| Test (unseen areas) | 0.430 | 0.217 | 0.54 / 0.41 |

The weakest model: the labels are Mapillary's machine detections, not human boxes, and it trained for 6 epochs to meet
the deadline. It improves with a longer run (`uv run python scripts/train_commercial.py --only signs` with more epochs)
and more Mapillary areas.

## Classifier C: sign type (DINOv2-Small, last 4 blocks fine-tuned, 224 px)

Data: square crops of the signs Mapillary has mapped on Indian highways (split by physical sign, about 1,640 real
crops) plus 4,500 synthetic crops (15 types x 300) made from 149 public-domain Indian sign drawings pasted on road
frames. Synthetic crops are training only; validation and test are real crops.

**Against the old YOLOv8s-cls on the same real test crops:** accuracy 0.81 -> **0.95**, macro F1 0.81 -> **0.85**.

| Split | Crops | Accuracy | Macro F1 |
|---|---|---|---|
| Validation | 220 | 0.959 | 0.909 |
| Test | 207 | 0.947 | 0.845 |

Per type on test (F1): chevron 1.00, informatory 0.97, speed limit 0.96, curve right 0.93, other warning 0.92, other
regulatory 0.83, school ahead 1.00 (2 crops), cross road 1.00 (2), side road 0.00 (2). Rare types (hairpin, reverse
bend, level crossing, narrow bridge, series of bends, T-junction) have no real test crops yet: they are learned from
synthetic crops only.

## Faded markings (RF-DETR Small, 640 px)

Data: RDD2022 class D44 (faded line) from the six street-level countries, with 10% images of intact roads: 3,647 /
458 / 427 images. Its India test images are exactly the faded-line test split of the old Model B.

| Split | AP50 | AP50:95 | Precision / recall at best F1 |
|---|---|---|---|
| Validation | 0.849 | 0.532 | 0.82 / 0.80 |
| Test | **0.821** | 0.493 | 0.78 / 0.80 |

## Crash barriers (RF-DETR Small, 640 px)

Data: Mapillary's barrier detections (guard rail, concrete block, median barrier) on the same Indian highway areas
plus DORIE guardrails: 1,954 / 1,088 / 571 images, 2,596 / 1,730 / 958 boxes. Mapillary Vistas (research-only) is no
longer used.

| Split | AP50 | AP50:95 | Precision / recall at best F1 |
|---|---|---|---|
| Validation | 0.540 | 0.369 | 0.85 / 0.47 |
| Test | 0.563 | 0.391 | **0.85** / 0.52 |

Barriers are long and thin, so box-overlap scores run lower than for compact objects; precision is high.

## Delineator posts (RF-DETR Small, 1024 px)

Data: AHRV and DORIE delineators, 15% background images: 968 / 207 / 285 images, 1,921 / 444 / 544 posts. Used on
Mapillary imagery only (on dashcam video, poles and pylons fooled the old model).

| Split | AP50 | AP50:95 | Precision / recall at best F1 |
|---|---|---|---|
| Validation | 0.658 | 0.320 | 0.89 / 0.58 |
| Test | **0.705** | 0.363 | **0.89** / 0.62 |

## Vehicle mask (RF-DETR Nano, COCO weights, 384 px)

Not trained by us. Removes damage and sign boxes that lie on vehicles. Scored on 2,000 COCO val2017 images against the
old YOLOv8s at 960 px:

| Class | Old AP50 | New AP50 |
|---|---|---|
| Car | **0.708** | 0.682 |
| Bus | 0.848 | **0.861** |
| Truck | 0.493 | **0.603** |
| Motorcycle | 0.809 | **0.885** |
| Bicycle | **0.607** | 0.598 |
| Train | 0.792 | **0.906** |
| **Overall** | 0.709 | **0.756** |
| **CPU per frame** | 142 ms | **84 ms** |

## Face and licence-plate blur (Meta EgoBlur Gen2)

Replaces the old whole-body blur of people and vehicles. Two detectors (faces, plates) blur every frame before any
model sees it or any image is stored, on the GPU job and on uploaded videos. Thresholds are deliberately low (0.2)
because a missed face costs more than a blurred patch of road. On Meta's test images it finds both faces (score 1.00)
and the plate (0.99).

## End-to-end check

30 real NH-48 frames through the app's frame pipeline with every model loaded from `configs/models.yaml`: 86 seconds,
32 face/plate boxes blurred, 167 vehicles found, boxes from all five detectors, all 62 sign boxes typed. The full test
suite passes.

## Things to say if asked

- **Speed:** on a CPU, Model A takes about 388 ms per frame against 71 ms for the old YOLO model (measured while
  training was also running on the machine). On a GPU this does not matter. Next step: INT8 quantisation of the ONNX
  export, or RF-DETR Nano for Model A.
- **Signs:** trained on Mapillary's machine labels, so they inherit its misses on small, distant signs; held-out test
  AP50 is 0.43. A longer training run and more areas are the next improvement.
- **Short schedules:** signs, barriers and delineators were trained for 6 to 10 epochs to meet the deadline. Longer
  runs overnight would improve them; the command is the same (`scripts/train_commercial.py`).
- **Pretrained weights:** the detectors start from RF-DETR's COCO-pretrained weights (Apache-2.0). Treating trained
  weights as separate from their training images is industry practice but not settled law; include it in the legal
  review.
- **How "AP50" is computed:** COCO-style average precision at 50% box overlap, pycocotools, up to 300 boxes per image,
  every class with ground truth counted, same code for old and new models.

## Reproducing

    uv run raasta data model-a                 # Model A data
    uv run raasta data commercial              # markings, delineators, DORIE signs and guardrails
    uv run raasta data mapillary-collect       # Mapillary images, detections, sign crops (needs MAPILLARY_TOKEN)
    uv run python scripts/train_commercial.py  # train every model and write it into configs/models.yaml
