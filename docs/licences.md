# Licences, attribution and open-source components

**Original work.** The pipeline, rules, forecast, economics, API, web application and evaluation tools in this
repository were written by the Vorpix Technologies team (Aaryan Antalam, Unnath, Ramya and Krishna). Third-party data,
models and software are listed below and are used under their stated licences.

**Commercial use.** Every model the application runs, and every dataset those models were trained on, is licensed
for commercial use (commercial rebuild, October 2026). Each model carries `licence_tier: production` in
`configs/models.yaml`, and a test (`tests/unit/test_models.py`) fails if one does not. This page reads the published
licence terms; it is not legal advice. Get a legal review before selling.

## Models

| Model | What it does | Model licence | Pretrained from | Trained on |
|---|---|---|---|---|
| Model A | potholes, cracks | Apache-2.0 (RF-DETR Small, Roboflow) | RF-DETR COCO weights (Apache-2.0) | RDD2022, SVRDD |
| Model B | traffic signs | Apache-2.0 (RF-DETR Medium) | RF-DETR COCO weights | Mapillary detections on Indian highways, DORIE |
| Markings detector | faded lane markings | Apache-2.0 (RF-DETR Small) | RF-DETR COCO weights | RDD2022 (D44) |
| Barrier detector | crash barriers | Apache-2.0 (RF-DETR Small) | RF-DETR COCO weights | Mapillary detections on Indian highways, DORIE |
| Delineator detector | roadside posts | Apache-2.0 (RF-DETR Small) | RF-DETR COCO weights | AHRV, DORIE |
| Classifier C | sign type (16 IRC types) | Apache-2.0 (DINOv2-Small, Meta) + our linear layer | DINOv2 (Apache-2.0) | Mapillary map-feature crops, synthetic crops from public-domain sign drawings |
| Vehicle mask | vehicles under detections | Apache-2.0 (RF-DETR) | released COCO weights, used as is | none (COCO pretraining by Roboflow) |
| Face and plate blur | privacy | Apache-2.0 (EgoBlur Gen2, Meta) | released weights, used as is | none |
| Tunnel lamp detector | tunnel lamps | Apache-2.0 (RF-DETR Small) | RF-DETR COCO weights | Open Images V7 (Street light, Lamp, Light bulb boxes) |

RF-DETR sizes XL and 2XL (and Atto, Femto, Pico) are under Roboflow's PML licence and are refused by the training code
(`training/train_rfdetr.py` checks the licence of every model it loads). Ultralytics YOLO (AGPL-3.0) is no longer used:
the retired YOLOv8 exports are read only by `training/incumbent.py` to score them against their replacements.

## Data and attribution

| Source | Licence | Where it appears |
|---|---|---|
| Mapillary imagery, detections and map features | CC BY-SA 4.0, © Mapillary contributors | NH-48 corridor imagery; sign, barrier and sign-type training data. The credit "© Mapillary contributors, CC BY-SA" is shown with Mapillary imagery |
| RDD2022 | CC BY 4.0 | Model A, markings detector |
| SVRDD | CC BY 4.0 | Model A |
| DORIE | CC BY 4.0 | sign, barrier and delineator detectors |
| AHRV (Austrian Highway Roadworks Views) | CC BY 4.0 | delineator detector |
| Indian road-sign drawings, Wikimedia Commons | public domain or CC0 (each file checked; `data/cache/sign_templates/templates.json` lists title, licence and page) | synthetic sign-type crops |
| COCO 2017 (annotations CC BY 4.0) | evaluation only | vehicle-mask contest; never trained on by us |
| ThirdEye Labs Indian Road Driving Dataset | CC BY 4.0 | dashcam corridors (credit shown in the application) |
| OpenStreetMap | ODbL, © OpenStreetMap contributors | road geometry, junctions, bridges |
| ERA5 (Copernicus) via Open-Meteo | CC BY 4.0 | rainfall |
| MoRTH, MoSPI, state Schedules of Rates | public government documents | crash baseline, GDP, unit rates |
| OpenFreeMap / OpenMapTiles | ODbL / CC BY 4.0 | basemap |
| Open Images V7 (Google) | boxes CC BY 4.0; photos CC BY 2.0, checked per photo (authors in `ATTRIBUTION.csv` with the data) | tunnel lamp detector training |
| Mapillary photos of Norwegian road tunnels | CC BY-SA 4.0, © Mapillary contributors (per photo in `demo/tunnel_lighting/inputs/ATTRIBUTION.csv`) | tunnel lighting test set and drive |
| Vänersborg Bridge monitoring data (Leander et al., Data in Brief 51:109729, Zenodo 8300495) | CC BY 4.0 | bridge monitoring tests and demo |
| Route 345 Bridge data (Whelan, Gangone, Janoyan; Zenodo 13737790) | CC BY 4.0 | bridge monitoring tests and demo |

No longer used: MTSD (CC BY-NC-SA 4.0, non-commercial) and Mapillary Vistas (research terms). Mapillary detections
are model output, not human labels; the share-alike term of CC BY-SA applies to the data, and the attribution above
is kept wherever it is used.

## Open-source software

| Component | Licence | Note |
|---|---|---|
| RF-DETR (`rfdetr`) | Apache-2.0 | training and ONNX export of the detectors |
| DINOv2 (`transformers`, `facebook/dinov2-small`) | Apache-2.0 | sign-type classifier backbone |
| EgoBlur Gen2 | Apache-2.0 | face and licence-plate blur (TorchScript) |
| PyTorch, torchvision | BSD-3-Clause | training; EgoBlur at run time |
| ONNX, ONNX Runtime | Apache-2.0 / MIT | every detector and the classifier at run time |
| pycocotools | BSD-2-Clause | evaluation |
| FastAPI, Uvicorn, Pydantic, slowapi | MIT / BSD | API |
| React, Vite, TypeScript, MapLibre GL JS | MIT / BSD | web application |
| GeoPandas, Shapely, PyProj, SciPy, pandas, NumPy, Pillow | BSD / HPND | geometry, numerics, images |
| Google OR-Tools | Apache-2.0 | budget optimisation |
| OpenCV | Apache-2.0 | frames, blur |

## Standards referenced
IRC:82-2015 (ratings), IRC:67 (signs), IRC:35 (markings), IRC:79 (delineators), HDM-4 (deterioration), as cited per
value in `configs/`. These are cited, not reproduced.
