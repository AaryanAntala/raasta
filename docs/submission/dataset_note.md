# Dataset note (form item 8)

Raasta is evaluated on real roads and trained on open datasets. No dataset was supplied by Rodic. Every source below is
public; the licence column is what the publisher states.

## Corridors the application analyses (the data it is demonstrated on)

| Corridor | What it is | Size | Source and licence |
|---|---|---|---|
| NH-48 Delhi to Manesar | Mapillary street-level images, one direction, 8 Aug 2025 | 24.9 km, 2,514 frames, 249 stretches of 100 m | Mapillary contributors, CC BY-SA 4.0; road geometry © OpenStreetMap contributors, ODbL. Mapillary's own face and plate blur is kept. |
| NH-352 Rohtak (dashcam) | A real drive, 11 Mar 2026, forward camera, GPS track | 30.2 km, 1,548 frames, 303 stretches | ThirdEye Labs, Indian Road Driving Dataset, CC BY 4.0 |
| NH-48 Gurugram (dashcam, day) | 17 Mar 2026, about 9:40 | 4.7 km, 336 frames, 47 stretches | same |
| NH-48 Gurugram (dashcam, night) | 17 Mar 2026, about 20:30; the night-pass demonstration | 5.3 km, 239 frames | same |

Key features: forward-facing colour frames at 1920 px width (Mapillary 1920 x 1080; dashcam 1920 x 994), each with a
GPS position and heading, a capture time and, for Mapillary, camera parameters. Dashcam frames are one per second
(about 15 m apart at highway speed) and are placed on the road from the GPS track. Every person and vehicle in the
dashcam frames is blurred before anything is stored for viewing.

Other corridors can be added in the application by uploading a dashcam video and its GPS track (switched on in the
public demo; a long video takes a while on its small server).

## Datasets used to train or check the detectors

| Use | Dataset | Size used | Licence |
|---|---|---|---|
| Pavement damage (Model A) | RDD2022, street-level countries (India, Japan, Czech, Norway, United States, China MotorBike) | tens of thousands of images (India alone 7,706 labelled; exact counts in the dataset manifest) | CC BY 4.0 |
| Cracks, potholes, patches (Model A v3, if adopted) | SVRDD, Baidu street view of Beijing | 8,000 images, about 20,000 boxes | CC BY 4.0 |
| Signs | Mapillary Traffic Sign Dataset (MTSD) subset | 6,000 train, 600 val images | CC BY-NC-SA 4.0 (non-commercial, tier `poc`) |
| Sign types (Classifier C) | sign crops cut from MTSD boxes whose category maps to an IRC sign type | 16 sign types; 5,571 test crops | CC BY-NC-SA 4.0 (tier `poc`) |
| Faded markings | RDD2022 India, class D44 | 869 images | CC BY 4.0 |
| Delineator posts | AHRV (Austrian highway roadworks) | train/val/test as published | CC BY 4.0 |
| Crash barriers | Mapillary's own segmentation of Indian highway images (distilled labels), plus Mapillary Vistas if used | 2,212 images, 3,493 boxes | CC BY-SA 4.0 (Vistas: research terms, see `docs/licences.md`) |
| Ravelling, edge break (tried, switched off) | Attain pavement distress | 315 train images | CC BY 4.0 |

Public-benchmark numbers and numbers on our own corridors are always reported separately (`docs/testing_report.md`).
The held-out evaluation corridors (NH-352 and the NH-48 dashcam drives) were never used to train a detector.

## Inputs to the forecast and the economics

| Input | Source |
|---|---|
| Mean monthly rainfall | ERA5 reanalysis daily precipitation, 1995 to 2024, via the Open-Meteo archive |
| Crash baseline | MoRTH, Road Accidents in India 2022 and Year End Review 2022 |
| GDP per capita | MoSPI provisional estimates 2024-25 |
| Unit rates | Tamil Nadu Highways Schedule of Rates 2024-25 and Mumbai MCGM Road Works Schedule of Rates 2023 (the Bihar RCD schedule is not published online) |
| Deterioration and rating rules | IRC:82-2015, IRC:67, IRC:SP:84, HDM-4 equations as cited in `configs/` |

Every threshold in `configs/` carries its source and whether it is verified or provisional.
