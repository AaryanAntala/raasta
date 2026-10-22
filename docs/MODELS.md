# Models: what each file is, where it comes from, how to get it

Weights are never in git (`.gitignore`: `*.pt`, `*.onnx`, `data/weights/*`). They come from the team's archives:

- `raasta-data.zip`: `data/weights`, `data/runs` (four finished results), `data/corridors`. Unzip in the repo root.
- `weights.zip`: model subfolders (`model_a_v3`, `model_b/out`, `classifier_c/out`, `supplements`, and others). Unzip into `data/`, so the files land in `data/weights/`.
- `demo_inputs.zip`: dashcam videos with GPS tracks, unzip into `data/demo_inputs/`. See `data/demo_inputs/README.txt`.

Check every weight against the SHA-256 in `configs/models.yaml` (`sha256` and `onnx_sha256`) before using it.

## Models in the pipeline (`configs/models.yaml`)

| Role | Files | What it finds | Trained on | Licence of data |
|---|---|---|---|---|
| A (pavement) | `model_a_v3/model_a_v3.pt`, `.onnx` | potholes, alligator, longitudinal and transverse cracks | RDD2022 (street-level countries) + SVRDD | CC BY 4.0 |
| B (signs, lines) | `model_b/out/model_b_v1.pt`, `.onnx` | traffic signs, faded markings | MTSD + RDD2022 (D44) | **MTSD is CC BY-NC-SA: not for sale** |
| C (sign type) | `classifier_c/out/classifier_c_v1.pt`, `.onnx` | 16 IRC sign types from crops | MTSD sign crops | **MTSD: not for sale** |
| Surface supplement | `supplements/supp_surface_v1.pt`, `.onnx` | patch (ravelling switched off) | Attain (CC BY 4.0) | CC BY 4.0 |
| Wear supplement | `supplements/supp_wear_v1.pt`, `.onnx` | ravelling, edge break | Attain | CC BY 4.0 |
| Delineator supplement | `supplements/supp_delineator_v1.pt`, `.onnx` | roadside delineators | AHRV (CC BY 4.0) | CC BY 4.0 |
| Barrier v2 | `supplements/barrier_v2.pt`, `.onnx` | crash barriers | Mapillary Vistas + Mapillary segmentation | **Vistas: research terms** |
| Vehicle mask | `coco/yolov8s.pt`, `.onnx` | cars, trucks, people (for blurring) | COCO starting weights | Ultralytics AGPL-3.0 |

Every detector is YOLOv8s from Ultralytics, which is AGPL-3.0. The commercial plan (`docs/new_plan_krishna.md`) replaces it.

Current status: Classifiers D (sign condition) and E (drainage) have no weights (`weights: null`). They need human labels first.

## Demo-only model (not in the pipeline, not in any archive)

- **`data/weights/bridge_crack.onnx`** (98 MB, SHA-256 starts `d1e40f40`). A U-Net with ResNet-34 encoder, trained by us on 8 Oct 2026 on `alphaca/gaissian_atc_opendata_bridge_crack_x1.5` (Hugging Face, 760 train and 180 validation images, no licence on the card). Validation F1 0.58, IoU 0.41; the checkpoint was picked on the validation images, so this is optimistic.
- Source: `data/raw/bridge_crack/demo/model.pt` (PyTorch) → exported to ONNX by the script in the session scratchpad. Metrics in `data/raw/bridge_crack/demo/metrics.json`.
- Used by `src/raasta/models/bridge_crack.py` (inference) and `src/raasta/api/bridge.py` (`/bridge/analyse`). Not used by the road pipeline.
- **Not on any team archive yet.** It must be shared separately. Presented only as a surrogate: not Indian data, visible cracks only.
- A retrain with an Apache-2.0 encoder (timm EfficientNet-B0) was started on 22 Oct; its result, if any, is in `data/raw/bridge_crack/demo_effb0/metrics.json`, and it is not in the repo.

## Other files in the archive

- `weights/zeroshot/yolov8s-worldv2.pt`: an open-vocabulary YOLO-World checkpoint kept for experiments, not in the pipeline.
- `weights/model_a_v2/`, `weights/model_a/`, `weights/sign_v2/`, `weights/classifier_c/weights/`: earlier versions and starting weights, kept for comparison. `model_a_v3` is the one in use.

## Checking a setup

```
uv run raasta api serve          # the API starts even without weights, but video uploads cannot run
uv run raasta eval summary       # metrics per model, from metrics/*.json
```

If `data/weights` is missing a file, the registry refuses to load that model and says which one.
