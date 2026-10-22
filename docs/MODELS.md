# Models: which weight files the code needs, and where to put them

Weights are never in git (`.gitignore`: `*.pt`, `*.onnx`, `*.pth`, `data/weights/*`). Put each file at the path shown
under `data/weights/` in the repo root. The paths and SHA-256 hashes below are the ones in `configs/models.yaml`, so
check each file against its hash before use. Code: `src/raasta/models/registry.py`.

Who trained what (from the commit history on `main`):
- **Krishna Sai**: the commercial rebuild (RF-DETR detectors, DINOv2 classifier, the training scripts in
  `src/raasta/training/`).
- **Aaryan Antala**: the video pipeline, the AWS and Kaggle job scripts, and the labelled data conversions.
- **Unnath Chittimalla**: the bridge-crack demo model (below).

Ask them directly for the trained files if you don't have them. The hosting location is not recorded in the repo.

## Road pipeline (commercial rebuild, `configs/models.yaml`)

| Config key | File under `data/weights/` | Backend | Finds | Training data licence |
|---|---|---|---|---|
| `registry.A` | `model_a_rfdetr_s/model_a_rfdetr_s_v1.pth` and `.onnx` | RF-DETR Small | potholes, cracks | RDD2022 + SVRDD, CC BY 4.0 |
| `registry.B` | `signs/signs_rfdetr_m_v1.pth` and `.onnx` | RF-DETR Medium | traffic signs | Mapillary detections (CC BY-SA 4.0) + DORIE (CC BY 4.0) |
| `registry.C` | `classifier_c/classifier_c_dinov2_v1.pth` and `.onnx` | DINOv2 Small + linear | sign type (16 IRC types) | Mapillary crops + synthetic crops |
| `supplements.markings` | `markings/markings_rfdetr_s_v1.pth` and `.onnx` | RF-DETR Small | faded lane markings | RDD2022 D44, CC BY 4.0 |
| `supplements.barrier` | `barrier/barrier_rfdetr_s_v1.pth` and `.onnx` | RF-DETR Small | crash barriers | Mapillary (CC BY-SA 4.0) + DORIE (CC BY 4.0) |
| `supplements.delineator` | `delineator/delineator_rfdetr_s_v1.pth` and `.onnx` | RF-DETR Small | roadside posts | AHRV + DORIE (CC BY 4.0) |
| `vehicle_mask` | `coco/rf-detr-nano.pth` and `coco/rfdetr_nano_coco_384.onnx` | RF-DETR Nano | vehicles (used for blur and to remove boxes on vehicles) | Roboflow COCO weights, Apache 2.0 |
| `blur.face` | `egoblur/ego_blur_face_gen2.jit` | EgoBlur Gen2 | faces | **needs the founder's request form** |
| `blur.plate` | `egoblur/ego_blur_lp_gen2.jit` | EgoBlur Gen2 | number plates | **needs the founder's request form** |

Classifiers D (sign condition) and E (drainage) have no weights yet: there is no commercially usable training data.

SHA-256 values (first 12 characters): A `bc033c0c7fd9`, B `0217a821c680`, C `ab4475f04a42`, markings `268fc7ed627d`,
barrier `ba87d0673e0f`, delineator `d0e4835496de`, vehicle mask `d8d6b9ee57d4`, EgoBlur face `2ba183ff74a6`, plate
`1d6b3fc37fce`. The `.onnx` hashes are in `configs/models.yaml`.

## Bridge and tunnel demo (separate model, not in the road pipeline)

- **`data/weights/bridge_crack.onnx`** (about 98 MB): a U-Net with ResNet-34 encoder, trained by Unnath on the public
  set `alphaca/gaissian_atc_opendata_bridge_crack_x1.5` (Hugging Face). It is a prototype on visible cracking only.
  Used by `src/raasta/models/bridge_crack.py` and `src/raasta/api/bridge.py`. The page is `#/bridge`.
- Not in any team archive yet. Ask Unnath for the file.
- The EfficientNet-B0 retrain (Apache-2.0 encoder) is in `data/raw/bridge_crack/demo_effb0/` on Unnath's machine, and
  it is not wired into the app.

## Older YOLO weights (superseded)

The earlier YOLOv8 models (`model_a_v3`, `model_b`, `classifier_c/out`, `supplements/*.pt`, `coco/yolov8s`) are no
longer in `configs/models.yaml`. The commercial rebuild replaced them because of AGPL and non-commercial data. They
remain in `weights.zip` for comparison only.

## Checking the set

```
uv run raasta api serve      # starts without weights; the road pipeline and video uploads need the files above
uv run raasta eval summary   # per-model metrics from metrics/*.json
```
