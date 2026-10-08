# Licences, attribution and open-source components (form item 12)

**Original work.** The pipeline, rules, forecast, economics, API, web application and evaluation tools in this
repository were written by the Vorpix Technologies team (Aaryan Antalam, Unnath, Ramya and Krishna) for this challenge. Third-party data and software are listed
below and are used under their stated licences.

## Data and attribution

| Source | Licence | Where it appears |
|---|---|---|
| Mapillary imagery and detections | CC BY-SA 4.0, © Mapillary contributors | NH-48 corridor, barrier training labels (tier `poc`) |
| OpenStreetMap | ODbL, © OpenStreetMap contributors | road geometry, junctions, bridges |
| ThirdEye Labs Indian Road Driving Dataset | CC BY 4.0 | dashcam corridors (credit shown in the application) |
| RDD2022 | CC BY 4.0 | Model A and faded-marking training |
| SVRDD | CC BY 4.0 | Model A v3 (if adopted) |
| AHRV (Austrian Highway Roadworks Views) | CC BY 4.0 | delineator detector |
| Attain pavement distress | CC BY 4.0 | ravelling and edge-break experiments (switched off) |
| MTSD (Mapillary Traffic Sign Dataset) | CC BY-NC-SA 4.0, non-commercial | sign detector, tier `poc`: to be replaced before any commercial use |
| Mapillary Vistas (if used) | research, non-commercial terms | barrier detector, tier `poc` |
| ERA5 (Copernicus) via Open-Meteo | CC BY 4.0 | rainfall |
| MoRTH, MoSPI, state Schedules of Rates | public government documents | crash baseline, GDP, unit rates |
| OpenFreeMap / OpenMapTiles | ODbL / CC BY 4.0 | basemap |

Each model carries a `licence_tier` (`production` or `poc`) in `configs/models.yaml`. The tier is internal and is not
shown in the application. Datasets with non-commercial terms are `poc`: fine for this demonstration, to be replaced
before a commercial deployment.

## Open-source software

| Component | Licence | Note |
|---|---|---|
| Ultralytics YOLOv8 | AGPL-3.0 | used for training and for inference on the GPU job; the hosted image uses ONNX Runtime and contains no Ultralytics code. RF-DETR (Apache-2.0) is the planned replacement for any distribution of the detector. |
| PyTorch, ONNX Runtime | BSD / MIT | |
| FastAPI, Uvicorn, Pydantic, slowapi | MIT / BSD | API |
| React, Vite, TypeScript, MapLibre GL JS | MIT / BSD | web application |
| GeoPandas, Shapely, PyProj, SciPy, pandas, NumPy | BSD | geometry and numerics |
| Google OR-Tools | Apache-2.0 | budget optimisation |
| OpenCV | Apache-2.0 | frames, blur |
| Open-Meteo client calls | CC BY 4.0 data | rainfall |

Pretrained weights: Ultralytics COCO YOLOv8s (AGPL-3.0). All trained weights are produced from the datasets above.

## Standards referenced
IRC:82-2015 (ratings), IRC:67 (signs), IRC:35 (markings), IRC:79 (delineators), HDM-4 (deterioration), as cited per
value in `configs/`. These are cited, not reproduced.
