# Feature status: what exists, how it was checked, what is wrong

Checked 7 October 2026. "AI-assisted" means I (the AI assistant) looked at random samples; no human ground truth exists yet.

| Feature | What it does | How it was checked | Honest status |
|---|---|---|---|
| Video and GPS ingestion | cuts frames, finds the road from GPS, blurs people and vehicles | worked end to end on 4 drives and a test upload | works; slow on a laptop (about 6 min per km) |
| Crack and pothole detection | Model A v3 | public test split; AI-assisted samples on 3 corridors | alligator and longitudinal good, transverse about 75% right, potholes too rare to judge (6 in 30 km). **Recall unmeasured.** |
| Sign detection and type | Model B + Classifier C | AI-assisted samples: 7/11 to 13/14 right by day, 8/10 by night | useful; billboards and watermarks are false signs |
| Barrier detection | Barrier v2 | AI-assisted: 16/16 and 15/16 | good |
| Faded marking detection | Model B | AI-assisted: 11/11 on one corridor | works, 18 found in 30 km |
| Delineators | AHRV model | 0/25 right on dashcam, 7/12 on Mapillary | off for dashcam; unreliable |
| Placement on the road (chainage) | projection from the camera | synthetic test within 2%; camera geometry measured by eye on dashcams | position error in metres **never measured against ground truth** |
| IRC:82 rating per 100 m | composite of cracking and potholes only | unit tests against hand calculations | arithmetic verified; **not compared with a manual rating**. Ravelling and patching are not assessed. Almost every stretch is "Good". |
| Forecast 3, 6, 12 months | HDM-4 relationships, Monte Carlo | unit tests; sensitivity | **no real time series to validate against.** Inputs are partly priors. |
| Missing-asset findings | IRC rules vs detections | the rules are tested on the synthetic road | **precision and recall of the findings were never measured.** A "missing" can be a missed detection. |
| Works plan and optimiser | selects works for a budget | brute-force comparison in tests | arithmetic verified; unit rates borrowed from other states |
| Review, sign-off, audit log | engineer decisions, hash chain | tests and browser test | works |
| Register (new today) | every detection with chainage, size, photo | browser test | works; no severity grade |
| Change detection, night pass | two surveys; night signs | tests; one pair of surveys | demonstration only |
| Severity grade, asset condition (damaged, obscured), drainage state, studs, ravelling, patching, edge break, median openings, approved sign plan comparison, retroreflectivity | promised in parts | not built or failed | **not available** |
