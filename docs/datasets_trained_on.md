# What each model was trained on (and what it was not)

Last updated 7 October 2026. Counts are as recorded in the dataset manifests and metrics files; "about" marks a figure I did
not re-derive.

## Models in use

| Model | Finds | Trained on | Base weights |
|---|---|---|---|
| **A v3** (in use) | potholes, alligator, longitudinal and transverse cracks (patch is learned but switched off) | RDD2022 street-level countries (India 7,706 labelled images, Japan, Czech Republic, Norway, United States, China MotorBike; CC BY 4.0) **plus** SVRDD (Zenodo 10100129, 8,000 Baidu street-view images of Beijing, CC BY 4.0). 24,481 train / 4,432 val / 3,362 test images. | COCO YOLOv8s |
| **B v1** | traffic signs, faded markings | MTSD subset (6,000 train, 600 val, 600 test images, 29,341 sign boxes; CC BY-NC-SA 4.0) plus RDD2022 India faded-line images (691 / 95 / 83 images, 838 boxes) | COCO YOLOv8s |
| **Classifier C v1** | the type of each sign (16 IRC types) | 128 px crops cut from MTSD boxes whose category maps to an IRC sign type (5,571 test crops) | YOLOv8s-cls |
| **Barrier v2** | crash barriers (guard rail, concrete block, median barrier) | Mapillary Vistas, the smaller release (7,000 training and 1,500 validation images sampled, guard-rail and catch-basin masks turned into boxes) **plus** Mapillary's own segmentation of 14 areas of Indian highways (2,212 images, 3,493 boxes; CC BY-SA 4.0) | COCO YOLOv8s |
| **Delineator** (Mapillary imagery only) | delineator posts | AHRV, Austrian motorway roadworks (CC BY 4.0) | COCO YOLOv8s |
| **Vehicle mask** | cars, buses, lorries (to drop boxes on vehicles, and to blur dashcam frames) | not trained by us: pretrained COCO YOLOv8s | COCO |

## Trained but switched off (failed the field check)
- **Wear model** (ravelling, edge break): Attain pavement distress (Mendeley, CC BY 4.0), raveling plus weathering and lane/shoulder drop-off.
- **Surface model** (patch): Attain.
- **Patch inside Model A v3**: SVRDD patch classes; only 2 detections on NH-352, too few to trust.

## Not used for training at all (evaluation and demonstration only)
- NH-48 Delhi to Manesar Mapillary imagery, NH-352 Rohtak, NH-48 Gurugram day and night dashcam drives (ThirdEye Labs, CC BY 4.0). No detector was trained on NH-352 or the dashcam drives; they are the held-out field checks.

## Not machine-learned
The rating (IRC:82), forecast (HDM-4 relationships), compliance rules (IRC:67, IRC:119), costs and the optimiser use no training data. Their inputs come from ERA5 rainfall, MoRTH and MoSPI statistics and the Tamil Nadu and Mumbai schedules of rates.

## Tried and rejected
YOLO-World, OWLv2 and CLIP (zero-shot, not good enough); Pavdistress (top-down imagery); Roboflow Federico II, "road-safety-ai-guard-rails" and "guardrail" sets (aerial, misaligned boxes, mosaics); PaveSync (shared folder empty); Mapillary Vistas v2.0 zip (downloaded, not used); IDD (not obtained, no barrier class in its detection sets).
