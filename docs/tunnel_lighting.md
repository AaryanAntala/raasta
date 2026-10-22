# Tunnel lighting audit: lamps found, lamps out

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
| **Trained detector + lit-lamp checks** (`raasta.tunnel.lamps`) | **0.79** | **0.76** | **0.78** |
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

## Lamps out

Code: `raasta.tunnel.gaps` (one photo) and `raasta.tunnel.drive` (a whole drive).
Tests: `tests/tunnel/test_gaps.py`, `tests/tunnel/test_drive.py`.

**One photo, whatever the camera's tilt.** A straight row of lamps and the camera lie in one plane. In that plane,
a lamp seen at angle alpha from the row's vanishing direction has cot(alpha) = distance along the row / distance of
the row from the camera. So evenly spaced lamps give evenly spaced cot(alpha), whatever the camera's tilt, roll or
height. Only the mapping from pixel to direction is needed: a 360° image, or the focal length that Mapillary gives
for ordinary photos.
- **Calling a lamp out:** a step of about twice the usual one is a lamp missing.
- **Looking before calling:** before a lamp is called out, the place where it should be is looked at. A bright
  core there is a lit lamp the detector missed.
- **What gets left out:** lights below eye level (emergency cabinets, reflectors, headlights), two detections on
  one two-tube fitting, glare at portals, and curved rows.

**A whole drive.** One photo measures only its nearest 4 or 5 lamps precisely enough. Driving on, each lamp passes
through that zone in several photos.
- **Vanishing direction:** it is pooled over neighbouring photos, since the camera is fixed to the car, and each
  photo is refitted with it fixed.
- **Placing calls along the tunnel:** each call is placed at the photo's position plus its distance ahead, in lamp
  spacings. The spacing in metres comes from how far the lamps shift between consecutive photos.
- **Reporting:** a lamp is reported out only when at least 2 photos call it missing at the same place, and at
  least half of the photos that measured that place do.

| Test | Result |
|---|---|
| Single photos of the test set (all marked lamps lit) | 35 of 68 photos usable; 5 missing lamps called, none on a lit lamp. One comes from a row that mixed ceiling lamps with a lit emergency cabinet; the others are unverified. |
| **Eidet tunnel, a complete daylight drive** (225 photos about 3.5 m apart, every lamp lit) | 207 photos usable, lamp spacing 6.2 m, 132 lamps over 806 m. **0 lamps reported out**; 2 single-photo calls set aside. |
| **The same drive with 15 real lamps switched off** (removed from every photo and painted out in the image) | **14 of 15 found at the right place** (missing in 2 to 6 photos each), **0 other lamps wrongly reported** |

**How we got here.** The first version (`lights.analyse`) placed lamps in 3-D from a camera assumed level.
- On real photos it failed: only 11 of 68 were usable, and most gaps were in the wrong place, because dashcams and
  phones are tilted a few degrees.
- The tilt-free version fixed placement. On single photos it found only about 1 in 3 lamps switched off, since a
  photo measures so few lamps.
- Combining photos along the drive gave 1 of 15 at first: each photo's own vanishing direction could absorb a lamp
  out next to the nearest lamp.
- Pooling the vanishing direction over neighbouring photos gave 14 of 15.

**Limits.**
- No tunnel in our data had a lamp really out, so lamps out are tested by switching real lamps off in the photos.
- The drive check needs photos closer together than the lamp spacing, which video gives. Many Mapillary drives
  are about 20 m apart, too far for it.
- Curved stretches are not judged.

## In the app: any photo or video

The "Tunnel lighting" page (`#/tunnel`) takes the visitor's own input.
- **Photo** (`POST /tunnel/photo`, about 3 to 10 s on a CPU): lamps found and lit, the row of lamps, and lamps
  missing from it, drawn on the photo.
  - A 2:1 photo is treated as 360°.
  - For other photos, the focal length comes from the EXIF (35 mm equivalent) or from the field of view given (90°
    by default). A wrong focal length scales the evenly spaced values but keeps them evenly spaced, so it doesn't
    move a missing lamp.
- **Video** (`POST /tunnel/video`, then `GET /tunnel/jobs/{id}`): a frame every 3.5 m at the average speed given,
  then the drive check. Lamps out are reported by time in the video (exact) and distance (as exact as the speed).
  GPS is usually lost inside tunnels, so no track is asked for. About 2 to 4 s per frame on a CPU; one video at a
  time; at most 600 frames.
- **What the page shows and lets you do:**
  - nothing runs until "Analyse photo" or "Start the analysis" is pressed; three sample photos and a 40 s sample
    drive (Eidet tunnel, Mapillary CC BY-SA) can be tried with one click;
  - a full-size viewer with zoom and layers that switch on and off: lit lamps (green), fittings seen but not lit
    (orange dashed: a lamp box with no bright core, to check by eye), the row of lamps near to far (cyan, numbered)
    and lamps missing from it (red crosses);
  - for a video: a progress bar with the time left and a Cancel button; the drive strip (lamps placed, the stretch
    judged, lamps out); a frame scrubber over every analysed frame with its detections; buttons that jump from a lamp
    out to its frame; and the recent videos sent from this browser (`GET /tunnel/jobs?ids=...` lists only the ids a
    browser holds, never other visitors' jobs);
  - CSV downloads: the boxes of a photo, the lamps out of a video and the per-frame counts.
- **Model:** `data/weights/lamps/lamps_rfdetr_s.onnx` (the trained RF-DETR exported with the team's exporter,
  `training/train_rfdetr.export_onnx`). It is run by `python -m raasta.models.tunnel_lamps` in a separate process,
  like the bridge-crack demo. `raasta api pack` copies it into the hosted data.
- **Check:** on the 355 hand-checked lamps the ONNX model scores the same as the PyTorch one (F1 0.78).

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
