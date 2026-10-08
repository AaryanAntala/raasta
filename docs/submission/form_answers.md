# Submission form, items 7 to 12: ready to paste

(Items 1 to 6 of the form were not shared with me; fill those yourself.)

## 7. URL of the hosted live application and UI (open access, no login)
https://34-233-204-218.sslip.io

Open the "Previous results" list on the start screen and pick NH-352 Rohtak. No login or account is needed. (The server is a small
AWS machine; if the page is slow on the very first load, wait a few seconds and refresh.)

## 8. Short description of the dataset(s): source, size, key features (plain text for the box)
Raasta uses only open datasets; no data was supplied by Rodic. DEMONSTRATION DATA: (1) NH-48 Delhi to Manesar, 24.9 km, 2,514 Mapillary street-level frames from August 2025 (CC BY-SA 4.0); (2) three real dashcam drives from the ThirdEye Labs Indian Road Driving Dataset (CC BY 4.0): NH-352 Rohtak, 30.2 km, 1,548 frames; NH-48 Gurugram by day, 4.7 km, 336 frames; and the same road by night, 5.3 km, 239 frames. Frames are forward-facing, 1920 px wide, each with GPS position, heading and capture time; road geometry comes from OpenStreetMap (ODbL). Together this is about 65 km of Indian highway in daylight and darkness, at dashcam and Mapillary camera quality. TRAINING DATA: RDD2022 (six countries, including 7,706 labelled Indian images, CC BY 4.0) and SVRDD (8,000 Beijing street-view images, CC BY 4.0) for cracks and potholes; a 6,000-image subset of the Mapillary Traffic Sign Dataset (29,341 sign boxes, non-commercial, proof-of-concept use only) for signs and 16 IRC sign types; Mapillary's own segmentation of 2,212 Indian highway images (3,493 boxes) for crash barriers; AHRV (Austrian highway roadworks, CC BY 4.0) for delineator posts. The demonstration corridors were never used for training, so results on them are an honest field test. Rainfall comes from ERA5 via Open-Meteo, and unit costs from published state Schedules of Rates. Full table with licences and counts: https://34-233-204-218.sslip.io/pages/dataset-note.html

## 9. Open-access link to the testing report
https://34-233-204-218.sslip.io/pages/testing-report.html
(software tests, detector accuracy on public benchmarks and, separately, on our own corridors from a human audit, geometry checks,
performance, end-to-end results and known limits)

## 10. Open-access link to documentation (approach, implementation, tools/APIs, data-privacy compliance)
https://34-233-204-218.sslip.io/pages/documentation.html
(data-privacy compliance page: https://34-233-204-218.sslip.io/pages/privacy-and-compliance.html;
interactive API documentation: https://34-233-204-218.sslip.io/docs)

## 11. Video (YouTube or Vimeo, view permission, under 5 minutes)
Record it from `docs/submission/video_script.md` (about 4 min 40 s). Upload as **Unlisted** or Public, title
"Raasta: from a dashcam drive to a signed road-works plan (Rodic InfraAI Challenge 2026)", and paste the link here. Check in a private
window that it plays without signing in, and that the length shown is under 5:00.

## 12. Confirm original work and acknowledge open-source components
"We confirm that Raasta is the original work of Vorpix Technologies (Aaryan Antalam, Unnath, Ramya and Krishna), created for the Rodic InfraAI Innovation Challenge 2026. Its
pipeline, rules, forecast, economics, optimiser, API and web application were written by our team, with AI coding assistance (Claude
Code). Third-party data, models and software are used under their stated licences and are acknowledged in the licences page
(https://34-233-204-218.sslip.io/pages/licences.html): Mapillary, OpenStreetMap, ThirdEye Labs, RDD2022, SVRDD, AHRV, MTSD
(non-commercial, proof-of-concept use only) and others; open-source software including Ultralytics YOLOv8 (AGPL-3.0), PyTorch, ONNX
Runtime, FastAPI, React, MapLibre, GeoPandas, OpenCV and Google OR-Tools. No code or model from another challenge entrant was used."

**Check before you tick this:** you must be able to stand behind "original work" and "no code from another entrant"; I can't verify
the second. The AI-assistance sentence is true, so I left it in; remove it only if the form says that is not allowed.
