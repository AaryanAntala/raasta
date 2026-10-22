# Datasets: where to get them and what they are used for

**To run the app you need none of these.** You need the trained weights and finished results (`data/weights`, `data/runs`,
`data/corridors`, not in git: ask the team for the folder). The datasets below are only for retraining or re-checking.
Data, weights and tokens are never committed. Every training dataset here allows commercial use (`docs/licences.md`).

## Training data
| Dataset | Get it | Used for |
|---|---|---|
| RDD2022 (official, 13 GB) | https://figshare.com/articles/dataset/21431547 · direct: https://ndownloader.figshare.com/files/38030910 | Model A (potholes, cracks) and the faded-marking detector (class D44). CC BY 4.0. Unpack to `data/raw/rdd2022/countries/<country>` |
| SVRDD (Beijing street view) | https://zenodo.org/records/10100129 (`SVRDD_YOLO.zip`) | Model A: more cracks, potholes, patches. CC BY 4.0. Class ids: 0 longitudinal crack, 1 transverse crack, 2 alligator, 3 pothole, 4 manhole cover (dropped), 5 and 6 patches |
| DORIE (Austrian roads) | https://zenodo.org/records/17277466 | signs, guardrails and delineators. CC BY 4.0. Unpack to `data/raw/dorie/DORIE` |
| AHRV (Austrian roadworks) | https://zenodo.org/records/22914618 (`ahrv_dataset_v100.zip`) | delineator detector. CC BY 4.0 |
| Mapillary detections, images and map features | the Mapillary API (free token in `.env` as `MAPILLARY_TOKEN`): `uv run raasta data mapillary-collect` | traffic signs and crash barriers on Indian highways (Mapillary's own detections as labels) and sign-type crops (mapped signs). CC BY-SA 4.0 |
| Indian road-sign drawings | Wikimedia Commons, fetched by `training/convert/synthetic_signs.py` | synthetic sign-type crops. Public domain or CC0 files only |

Building the training sets:

    uv run raasta data model-a                 # Model A: RDD2022 street-level countries + SVRDD, and the India test split
    uv run raasta data commercial              # markings, delineator, DORIE signs and guardrails
    uv run raasta data mapillary-collect       # Mapillary images, detections, sign-type crops (network)
    uv run raasta data mapillary-build --class traffic_sign --out data/datasets/commercial_v1/mly_signs
    uv run raasta data mapillary-build --class crash_barrier --out data/datasets/commercial_v1/mly_barrier
    uv run python scripts/train_commercial.py  # train, register and judge every model

## Evaluation data (never trained on)
| Dataset | Get it | Used for |
|---|---|---|
| COCO 2017 validation | http://images.cocodataset.org/zips/val2017.zip and `annotations_trainval2017.zip` | choosing the vehicle-mask model. Annotations CC BY 4.0 |
| ThirdEye Labs Indian Road Driving Dataset | https://huggingface.co/datasets/thirdeyelabs/indian-road-dataset (open copy: https://huggingface.co/datasets/addu1209/indian-road-dataset) | the NH-352 and NH-48 dashcam drives and the night drive; the held-out field checks. CC BY 4.0. 208 GB in all: take only the shards you need |
| `Raasta/demo_inputs/` (3 drives as video + GPX) | shared by the team (about 580 MB) | upload in the app's "Add a video" |
| NH-48 Mapillary imagery | the Mapillary API, from the corridor file in `configs/corridors/` | the 25 km NH-48 corridor |

## Inputs fetched at run time (no download)
Road geometry from OpenStreetMap (Overpass) and rainfall from ERA5 in the Copernicus Climate Data Store (CC BY 4.0; needs a free account that has accepted the licence of `reanalysis-era5-single-levels-timeseries`, token in `.env` as `CDSAPI_KEY`): the code fetches and caches them.

## Costs and statistics
Tamil Nadu Highways Schedule of Rates 2024-25 (https://www.tnhighways.net/pdf/SOR_2024_25.pdf), Mumbai MCGM Road Works 2023
(https://www.mcgm.gov.in/irj/go/km/docs/documents/Unified%20Schedule%20of%20Rates/Road%20and%20Traffic/ROADS%20USOR%202023.pdf),
MoSPI GDP press note (https://www.mospi.gov.in/sites/default/files/press_release/NAD_PR_30may2025.pdf), MoRTH Road Accidents in India 2022
(https://www.pib.gov.in/PressReleaseIframePage.aspx?PRID=1973295): unit rates, GDP per capita and the crash baseline in `configs/`.

No longer used (non-commercial terms): MTSD and Mapillary Vistas. Which model used what, with counts:
`docs/datasets_trained_on.md`. Licences: `docs/licences.md`.
