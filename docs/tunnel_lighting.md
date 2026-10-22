# Tunnel lighting audit: lamp detector

Finds tunnel lamps in survey images, says which are lit, and gives a measured accuracy on real tunnel images.
Code: `src/raasta/tunnel/` (dataset, evaluate, baselines, review) and `notebooks/gpu/tunnel_lamps.py` (training and
detection, GPU side). This is a separate module and changes no existing code.

## Data and licences

Only commercially permissive data and weights are used.

| What | Source | Licence | Use |
|---|---|---|---|
| Lamp boxes drawn by people | Open Images V7: Street light, Lamp, Light bulb (group boxes left out) | annotations CC BY 4.0 | training |
| Images for those boxes | Open Images V7 (Flickr) | CC BY 2.0, checked per image | training; credits in `data/raw/lamps/openimages/ATTRIBUTION.csv` |
| Tunnel test images | Mapillary, 12 Norwegian road tunnels | CC BY-SA 4.0 | testing only |
| Detector | RF-DETR Small (`rfdetr` 1.11.2) | Apache-2.0 | trained model (the PML-licensed Plus models are not used) |

Training set: 10,000 Open Images images (9,500 train, 500 validation), 38,204 lamp boxes. Open Images has 12,806
images with these classes; all are listed as CC BY 2.0.

## Test set: lamps marked by hand

75 daylight images from 14 tunnels, spread over different drives. 6 were left out (car interiors, a dual-fisheye
frame, privacy blur over the tunnel); the reasons are kept in `labels.json` under `_excluded`. 69 images remain, from
12 tunnels, with **374 lamps (355 lit, 19 unlit)**.

- Each lamp is one point at the centre of its fixture, marked lit or unlit. A point is quicker to mark and to check
  than a box, and the audit needs each lamp found and judged, not its outline.
- Far down the tunnel, lamps merge into one line. Those areas are marked "ignore": a detection there is neither a hit
  nor a false alarm. Portals and the camera car's own lights are marked the same way.
- The marks were made by Claude (AI) from zoomed views with a pixel grid, then checked by the team on
  `data/raw/lamps/tunnels/review.html` (22 Oct 2026): every lit mark and ignore area was confirmed.
- Unlit lamps are too dark to see reliably, so their 19 marks are not scored: each is an ignore area. The audit finds
  unlit lamps as gaps in a regular row of lit ones, confirmed across repeat drives, not by seeing the dark fixture.
  Scores below are over the **355 lit lamps**.

Matching (`raasta.tunnel.evaluate`): a box finds a lamp when the lamp's point is inside it, with the box grown by
15 % of its size, or 4 px for small boxes. Each lamp is found once and each box finds at most one lamp, highest score
first. A second box on the same lamp is a false alarm.

## Results on the tunnel test set (355 lit lamps, 69 images, 12 tunnels)

| Method | Recall | Precision | F1 |
|---|---|---|---|
| **Trained detector + lit-lamp checks** (`raasta.tunnel.lamps`) | **0.79** | **0.75** | **0.77** |
| Mapillary's own street-light boxes | 0.63 | 0.82 | 0.72 |
| Trained detector alone, best score threshold | 0.79 | 0.51 | 0.62 |
| Bright compact spots (`find_spots`), best threshold | 0.65 | 0.14 | 0.23 |

- **The detector:** RF-DETR Small, trained for 10 epochs on Open Images (stopped by hand; validation mAP@50 0.56 after
  epoch 1, 0.585 after epoch 10), on an RTX 5060 laptop GPU at about 8 minutes per epoch.
- **Alone, it finds more lamps than Mapillary (79 % against 63 %) but half its boxes are wrong.** Open Images draws
  street lights with their posts, so it boxes poles and tree trunks. It also boxes one lamp several times, and its
  scores on tunnel images run low.
- **Two checks fix most of that** (`raasta.tunnel.lamps.lit_lamps`). A lit lamp must have a bright core (3 pixels at
  luminance 200 or above in its box). Boxes whose brightest pixels are within 10 px are one lamp, keeping the best
  score. Each lamp is placed at its brightest pixel.
- **The settings were not tuned on the scored images.** The score threshold (0.175) and the merge distance (10 px)
  were chosen on half the tunnels and scored on the other half, then the halves swapped. Over five random splits,
  held-out F1 was 0.76–0.77, the same as the table.
- **What it does not do:** Mapillary is still more precise (82 % against 75 %). Mapillary's boxes exist only for
  Mapillary imagery, so for our own dashcam surveys the detector is the only option. Unlit lamps are not scored (see
  above).

## Training (GPU machine)

```
uv venv .venv-gpu && .venv-gpu\Scripts\activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # RTX 50 series needs CUDA 12.8+
uv pip install "rfdetr[train]==1.11.2"
python notebooks/gpu/tunnel_lamps.py train      # data/raw/lamps/openimages/coco -> data/weights/lamps
python notebooks/gpu/tunnel_lamps.py detect     # tunnel images -> data/raw/lamps/tunnels/detections_rfdetr.jsonl
```

On Windows, `notebooks/gpu/run_tunnel_lamps.bat` does all of this in one go. If training is stopped with Ctrl+C,
detect uses `checkpoint_best_ema.pth`, and `train --resume data/weights/lamps/last.ckpt` continues it.

Then score it on any machine:

```
python -m raasta.tunnel.evaluate data/raw/lamps/tunnels/detections_rfdetr.jsonl \
    data/raw/lamps/tunnels/detections_mapillary.jsonl data/raw/lamps/tunnels/detections_spots.jsonl
```

Detection runs on 512 px tiles over the upper 65 % of each image, since tunnel lamps are small in a 2048 px frame.

## Rebuilding the data

```
python -m raasta.tunnel.dataset openimages     # needs train_boxes.csv and train_images_meta.csv from Open Images
python -m raasta.tunnel.dataset tunnels        # needs MAPILLARY_TOKEN in .env
python -m raasta.tunnel.baselines              # Mapillary and bright-spot detections for comparison
python -m raasta.tunnel.review                 # writes review.html for checking the hand marks
```

At integration, add the Open Images row to `docs/licences.md`.
