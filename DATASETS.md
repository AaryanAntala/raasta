# Datasets: where to get them and what they are used for

**To run the app you need none of these.** You need the trained weights and finished results (`data/weights`, `data/runs`,
`data/corridors`, about 1.5 GB, not in git: ask the team for the folder). The datasets below are only for retraining or
re-checking. Data, weights and tokens are never committed.

## Training data
| Dataset | Get it | Used for |
|---|---|---|
| RDD2022 (official, 13 GB) | https://figshare.com/articles/dataset/21431547 · direct: https://ndownloader.figshare.com/files/38030910 | Model A: potholes, cracks; faded markings for Model B. CC BY 4.0 |
| RDD2022 India only | https://www.kaggle.com/datasets/hafsaesam/rdd2022-india | the India split used for the first models and the India test numbers |
| SVRDD (Beijing street view) | https://zenodo.org/records/10100129 (`SVRDD_YOLO.zip`) | Model A v3: more cracks, potholes, patches. CC BY 4.0. Class ids: 0 longitudinal crack, 1 transverse crack, 2 alligator, 3 pothole, 4 manhole cover, 5 and 6 patches |
| MTSD, Mapillary signs | https://www.kaggle.com/datasets/senyakirilovich/mtsd4rfdetr (original https://www.mapillary.com/dataset/trafficsign) | Model B (signs) and Classifier C (sign type). CC BY-NC-SA 4.0, non-commercial |
| AHRV (Austrian roadworks) | https://zenodo.org/records/22914618 (`ahrv_dataset_v100.zip`) | delineator detector. CC BY 4.0 |
| Mapillary Vistas | register at https://www.mapillary.com/dataset/vistas | crash-barrier detector (guard rails). Research terms; each person registers for their own link |
| Mapillary's own detections | the Mapillary API (needs a free token): `uv run raasta data mapillary-distill` | crash-barrier labels from Indian highways (2,212 images). CC BY-SA 4.0 |
| Attain (Tehran) | https://data.mendeley.com/datasets/nykrzdm74f/1 | ravelling and edge-break models, both switched off after the field check. CC BY 4.0 |

## Evaluation and demonstration data (never trained on)
| Dataset | Get it | Used for |
|---|---|---|
| ThirdEye Labs Indian Road Driving Dataset | https://huggingface.co/datasets/thirdeyelabs/indian-road-dataset (open copy: https://huggingface.co/datasets/addu1209/indian-road-dataset) | the NH-352 and NH-48 dashcam drives and the night drive; the held-out field checks. CC BY 4.0. 208 GB in all: take only the shards you need |
| `Raasta/demo_inputs/` (3 drives as video + GPX) | shared by the team (about 580 MB) | upload in the app's "Add a video" |
| NH-48 Mapillary imagery | the Mapillary API, from the corridor file in `configs/corridors/` | the 25 km NH-48 corridor |

## Inputs fetched at run time (no download)
Road geometry from OpenStreetMap (Overpass) and rainfall from the Open-Meteo archive (ERA5): the code fetches and caches them.

## Costs and statistics
Tamil Nadu Highways Schedule of Rates 2024-25 (https://www.tnhighways.net/pdf/SOR_2024_25.pdf), Mumbai MCGM Road Works 2023
(https://www.mcgm.gov.in/irj/go/km/docs/documents/Unified%20Schedule%20of%20Rates/Road%20and%20Traffic/ROADS%20USOR%202023.pdf),
MoSPI GDP press note (https://www.mospi.gov.in/sites/default/files/press_release/NAD_PR_30may2025.pdf), MoRTH Road Accidents in India 2022
(https://www.pib.gov.in/PressReleaseIframePage.aspx?PRID=1973295): unit rates, GDP per capita and the crash baseline in `configs/`.

Which model used what, with counts: `docs/datasets_trained_on.md`. Licences: `docs/licences.md`.
