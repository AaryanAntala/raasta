# Data privacy and responsible use (form item 10)

Raasta is built so that it can be shown to, and used by, a road authority without handling personal data. This is a
design description, not legal advice; the Digital Personal Data Protection Act, 2023 applies to whoever deploys it.

## What personal data could appear, and what is done about it
- **Faces, number plates and bodies in street-level images.** Mapillary imagery arrives with Mapillary's own face and
  plate blur, which is kept. Dashcam frames have no source blur, so every person and vehicle found by a COCO detector
  (score 0.2 and above, deliberately low) is blurred whole before anything is stored for viewing. The blur is logged per
  frame with the engine used. A purpose-built face and plate blur (EgoBlur) was not available and is not used.
- **Only blurred frames are ever served.** The application serves blurred copies; raw frames stay in the data folder
  of the operator and are never exposed by any endpoint (this is tested).
- **Uploaded videos and GPS tracks** are deleted once frames are cut (the analysis runs with `--delete-inputs`); only blurred frames and the results are kept. Uploads are switched on in the public demo, and **the result of an upload is listed for every visitor**, so visitors should upload only footage they are content to share. The operator can delete a result by removing its folder.
- **Reviewer names** typed in the review screens are kept in the browser session and in a per-session audit log in
  memory; nothing is written to a database, and no account or login exists.
- **No tracking.** No cookies other than a session cookie for the audit log, no analytics, no third-party scripts
  other than map tiles from OpenFreeMap.

## Purposes and limits
- Data is used only to assess road condition and roadside assets. No individual is identified, followed or scored.
- Public datasets are used under their licences (`docs/licences.md`); the authors are credited in the application.

## Responsible AI built into the design
- **The system never approves or denies anything by itself.** Every finding and every work in the plan is a proposal
  with its evidence photos and rule citation; an engineer accepts, corrects or rejects it, and a plan can be signed
  only after every critical finding has a decision. Each decision is written to a hash-chained log that detects
  tampering.
- **It says what it cannot see.** Where a detector cannot judge a thing (ravelling, patching, drainage state,
  pavement at night, signs' condition) the result is "not assessable", never a guess and never "fine".
- **Claims are bounded and tested.** Accuracy is reported per class with intervals, on public benchmarks and on our
  own corridors separately, and the checks that were made by an AI assistant rather than a person are labelled as such
  (`docs/testing_report.md`).
- **Low confidence goes to a human.** Findings carry a confidence; unclear stretches go to the re-survey list.
- **Separate reporting.** Results are kept apart by corridor, camera and lighting (the night drive is a capability
  demonstration and says so). A full disaggregation by road class, weather and camera needs more labelled data than we
  have yet and is listed as next work.

## Retention and security notes for a real deployment
Keep raw frames on the operator's storage with access control; serve only blurred copies; delete uploads after
processing; add authentication in front of the review and sign-off functions (the open demo has none by design).
