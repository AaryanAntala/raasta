# Making Raasta's detections better: what, why, and in what order

Written 2026-10-04 after Models A and B v1 and the first look at the NH-48 frames. Each item says what it fixes, the
evidence we have, the cost, and how we will know it worked. **We cannot measure any of them on NH-48 until a small part
of the corridor is labelled by hand**, so labelling comes first; everything else is ordered by expected gain per hour.

## 0. A labelled field set (prerequisite)
- **What:** label about 300 frames of NH-48 by hand, starting from the models' own boxes (pre-labels) so the work is
  correcting, not drawing: the 4 km held-out stretch (test only) plus a training pool from the rest.
- **Why:** today's numbers come from RDD and MTSD photos taken with other cameras. Our frames are a GoPro behind a windscreen
  with a bonnet in view, glare and reflections; nothing says how the models do on them.
- **Cost:** founder time, about 3 to 5 hours for 300 frames with pre-labels. **Measure:** per-class precision and recall on
  the held-out stretch, the number every later item is judged by.

## 1. Look at the road at full resolution (no new labels needed)
- **What:** the road surface occupies only rows ~655 to ~870 of a 1,080 px frame. At 640 px inference the whole frame
  shrinks 3x and a crack a few pixels wide disappears. Run Model A on the road band only (crop rows ~620 to ~900 at full
  width) and on overlapping tiles at native resolution (sliced inference, as in SAHI), then merge boxes.
- **Evidence:** the GPU job already runs Model A at both 640 and 1,280 px so the two can be compared on the same frames.
- **Cost:** small (code plus one GPU job). **Measure:** recall on the field set at a fixed precision.

## 2. Confirm with several views
- **What:** frames are 10 m apart and each sees 3 to 20 m ahead, so every spot of road appears in 2 to 3 frames. A real
  pothole is detected in consecutive frames at the same chainage; a reflection or a shadow usually is not. Require two
  views for a distress or asset observation, or raise its confidence when it has them (S05 already groups views).
- **Cost:** small (analytics only). **Measure:** precision on the field set; count of single-view observations dropped.

## 3. Train Model A on all of RDD2022, then specialise on India and the field set
- **What:** India has only 68 transverse-crack boxes; RDD2022 has about 47,000 images over six countries. Train on all of
  them (India oversampled), a larger model (YOLOv8m or YOLO11m) for longer, then fine-tune on India plus the field pool.
- **Cost:** one long Kaggle session (9 to 12 GPU hours of the weekly 30). **Measure:** public test per class, then field.

## 4. Field classes nobody has published: ravelling, patches, edge break, crash barriers, delineators
- **What:** NH-48 frames show long concrete crash barriers with black and white paint, delineator posts and patched
  asphalt. Pre-label them with an open-vocabulary detector (Grounding DINO or OWLv2, licences to check) and the founder
  confirms; then train Model B v2 and Model A v2 with those classes.
- **Cost:** a GPU job plus founder review. **Measure:** field recall for each new class (pilot-grade until a few hundred
  instances exist).

## 5. Sign types and asset condition (Classifiers C and D)
- **What:** the compliance check needs to know which sign it sees (curve, junction, school ...). MTSD's 401 categories
  already map to our IRC sign types (`training/convert/mtsd.py`); train a crop classifier on MTSD crops, then add the
  field crops. Asset condition (faded, damaged) needs field crops.
- **Cost:** one GPU job for C; founder review for D. **Measure:** macro-F1 on field crops.

## 6. Operating points per class
- **What:** today every class uses a 0.25 score threshold. Choose per-class thresholds on the field validation split:
  recall of at least 0.85 for potholes and the safety assets (a missed barrier costs more than a false one), precision
  reported. The GPU job keeps every box above 0.05, so this needs no GPU.
- **Cost:** small, once item 0 exists. **Measure:** the recall target met, precision stated.

## 7. Camera and image clean-up
- Bonnet and horizon: done (ADR-015). Next: per-frame pitch on grades (flyovers move the horizon by ~35 px), lens
  distortion (small for this camera), and a list of windscreen-reflection false positives used as hard negatives in the
  next training round.

## 8. Not worth it now
- Test-time augmentation (a point or two of AP for 2x compute), a different detector family (RF-DETR stays the
  production licence path, not an accuracy bet), night models (the corridor has no night frames).
