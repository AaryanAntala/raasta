# What each model was trained on (and what it was not)

Last updated 22 October 2026 (commercial rebuild). Counts are from the dataset manifests (`manifest.json` next to each
dataset under `data/datasets/`). Every model and every training dataset below allows commercial use
(`docs/licences.md`); validation and test splits are never trained on.

## Models in use

| Model | Finds | Trained on (train / val / test images) | Base weights |
|---|---|---|---|
| **A** (RF-DETR Small, 640 px) | potholes, alligator, longitudinal and transverse cracks (patch learned but not field-checked) | RDD2022 street-level countries (India, Japan, Czech Republic, Norway, United States, China MotorBike) plus SVRDD (Beijing street view): 24,481 / 4,432 / 3,362. The India test split (352 images, 696 boxes) is the benchmark every Model A version is reported on | RF-DETR COCO (Apache-2.0) |
| **B** (RF-DETR Medium, 1024 px) | traffic signs | Mapillary's own sign detections on 23 areas of Indian highways (whole areas per split) plus DORIE (official splits): 1,954 / 1,088 / 571, with 1,250 / 524 / 304 sign boxes. Advertisement, shop, direction and information boards are left unlabelled on purpose (the 8 October audit found them to be most wrong sign boxes) | RF-DETR COCO |
| **Markings** (RF-DETR Small, 640 px) | faded lane markings | RDD2022 class D44 from the six street-level countries with 10% background images: 3,647 / 458 / 427 (4,038 / 535 / 484 boxes). Its India test images are exactly the faded-line test split of the retired Model B | RF-DETR COCO |
| **Barrier** (RF-DETR Small, 640 px) | crash barriers (guard rail, concrete block, median barrier) | Mapillary's own detections on the same Indian highway areas plus DORIE guardrails: 1,954 / 1,088 / 571 (2,596 / 1,730 / 958 boxes) | RF-DETR COCO |
| **Delineator** (RF-DETR Small, 1024 px; Mapillary imagery only) | delineator posts | AHRV and DORIE delineators with 15% background images: 968 / 207 / 285 (1,921 / 444 / 544 boxes) | RF-DETR COCO |
| **Classifier C** (DINOv2-Small + linear layer, 224 px) | the type of each sign (16 IRC types) | square crops of the traffic signs Mapillary has mapped on the same areas (split by sign, about 1,640 crops) plus synthetic crops from public-domain Indian sign drawings pasted on road frames (training only) | DINOv2 (Apache-2.0) |
| **Vehicle mask** | cars, buses, lorries, two-wheelers (to drop boxes lying on vehicles) | not trained by us: RF-DETR's released COCO weights | COCO |
| **EgoBlur Gen2** | faces and licence plates (blurred before anything is stored or served) | not trained by us: Meta's released weights | |

## Retired (October 2026)
The YOLOv8 models (Ultralytics, AGPL-3.0): Model A v3, Model B v1 (MTSD signs, non-commercial), Classifier C v1 (MTSD
crops), Barrier v2 (partly Mapillary Vistas, research terms), the AHRV delineator, the Attain surface and wear models
(switched off after the field check) and the YOLOv8s vehicle mask. Their ONNX exports are kept only to score them
against their replacements (`training/incumbent.py`, `metrics/contest_*.json`).

## Not used for training at all (evaluation and demonstration only)
- NH-48 Delhi to Manesar Mapillary imagery, NH-352 Rohtak, NH-48 Gurugram day and night dashcam drives (ThirdEye Labs, CC BY 4.0). No detector was trained on NH-352 or the dashcam drives; they are the held-out field checks.

## Not machine-learned
The rating (IRC:82), forecast (HDM-4 relationships), compliance rules (IRC:67, IRC:119), costs and the optimiser use no training data. Their inputs come from ERA5 rainfall, MoRTH and MoSPI statistics and the Tamil Nadu and Mumbai schedules of rates.

## Tried and rejected
YOLO-World, OWLv2 and CLIP (zero-shot, not good enough); Pavdistress (top-down imagery); Roboflow Federico II, "road-safety-ai-guard-rails" and "guardrail" sets (aerial, misaligned boxes, mosaics); PaveSync (shared folder empty); Mapillary Vistas v2.0 zip (downloaded, not used); IDD (not obtained, no barrier class in its detection sets).
