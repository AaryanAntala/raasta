# Feature status: what exists, how it was checked, what is wrong

Checked 8 October 2026. A person judged random samples of detections and of NH-352 findings (see `docs/testing_report.md` 3a); where no human audit is named, "AI-assisted" means the AI assistant looked at samples, which was optimistic.

| Feature | What it does | How it was checked | Honest status |
|---|---|---|---|
| Video and GPS ingestion | cuts frames, finds the road from GPS, blurs faces and number plates (EgoBlur Gen2) | worked end to end on 4 drives and a test upload | works; slow on a laptop (about 6 min per km) |
| Crack and pothole detection | Model A v3 | public test split; AI-assisted samples on 3 corridors | alligator and longitudinal good, transverse about 75% right, potholes too rare to judge (6 in 30 km). **Recall unmeasured.** |
| Sign detection and type | Model B + Classifier C | **human audit:** 8 of 15 right on NH-352, 6 of 16 on NH-48; AI-assisted by night 8/10 | weak: about half the boxes are not real signs (on NH-352 I saw billboards and the camera watermark) |
| Barrier detection | Barrier v2 | **human audit:** 16/16 on NH-352, 15 of 16 on NH-48 (one unsure); presence only, not condition | good |
| Faded marking detection | Model B | **human audit:** 9 of 16 right on NH-352 | weak; 18 found in 30 km |
| Delineators | AHRV model | 0/25 right on dashcam, 7/12 on Mapillary | off for dashcam; unreliable |
| Placement on the road (chainage) | projection from the camera | synthetic test within 2%; camera geometry measured by eye on dashcams | position error in metres **never measured against ground truth** |
| IRC:82 rating per 100 m | composite of cracking and potholes only | unit tests against hand calculations | arithmetic verified; **not compared with a manual rating**. Ravelling and patching are not assessed. Almost every stretch is "Good". |
| Forecast 3, 6, 12 months | HDM-4 relationships, Monte Carlo | unit tests; sensitivity | **no real time series to validate against.** Inputs are partly priors. |
| Missing-asset findings | IRC rules vs detections | **human audit on NH-352:** 23 of 40 right (62%); 7 were detector misses, 7 the rule should not have applied | about 6 in 10 are real; junction-sign rule over-fires; **on NH-48: 9 of 23 right (41%)**; recall unmeasured. Cross-road junction findings were dropped (1 of 6 right) |
| Works plan and optimiser | selects works for a budget | brute-force comparison in tests | arithmetic verified; unit rates borrowed from other states |
| Review, sign-off, audit log | engineer decisions, hash chain | tests and browser test | works |
| Register (new today) | every detection with chainage, size, photo | browser test | works; no severity grade |
| Change detection, night pass | two surveys; night signs | tests; one pair of surveys | demonstration only |
| Severity grade, asset condition (damaged, obscured), drainage state, studs, ravelling, patching, edge break, median openings, approved sign plan comparison, retroreflectivity | promised in parts | not built or failed | **not available** |
