# Demo video script (under 5 minutes, form item 11)

**One line:** a dashcam drive goes in; a ranked, costed, evidence-backed, signed-off works list comes out. Raasta is the road-network
module for Rodic's Visual Monitoring and Defect Management agents (NSV drives in, NCR-style register and audit trail out).

**Weighting.** The PoC is scored Technical Solutioning 40, Unique Value 15, Responsible AI 15, Team 15, Execution and Presentation 15.
Screen time follows that: about 2:00 on the pipeline (40%), 0:40 each on value, responsible AI and execution, 0:30 on team and close.
About 620 spoken words; read slowly. Use the **NH-352 Rohtak** result (30.2 km, 1,548 frames, 303 rated stretches), our best-audited
corridor. Re-check every number on screen before recording; all were read from the result on 8 October.

---

## 1. Ingestion: from a video to a road (0:00 to 0:35) · Technical, Execution
*Screen: blank start screen. Click "Add a video"; show the video and GPX fields; then open NH-352 from "Previous results".*

"A drive is all we ask for: a dashcam video and its GPS track. Raasta cuts a frame every few metres, finds the road in OpenStreetMap from
the GPS alone, blurs faces and number plates before anything is shown, and checks every frame for sharpness. No survey vehicle, no
calibration visit. A 30 km drive takes minutes per kilometre on a plain CPU; here is the finished one."

## 2. Detection: what is wrong with the road (0:35 to 1:20) · Technical
*Screen: Corridor map coloured by IRC:82 band; open "Review findings", filter Major; open one cracking finding and one pothole.*

"Each frame goes through detectors for cracks, potholes, signs, barriers and faded markings. The crack and pothole model is a YOLO network
trained on about 24 thousand road images from six countries plus Beijing street-view; the sign model on 29 thousand sign boxes; barriers
on Mapillary's own labels of Indian highways. Every detection is placed on the road by its position, merged with other views of the same object,
and turned into an IRC:82 rating for each 100 metres. On NH-352 298 stretches rate Good and five Fair; we say so. Cracking
and potholes also become findings with photos and the code band that made them major."

## 3. Compliance and "what is absent" (1:20 to 1:55) · Technical, Unique value
*Screen: Review, filter Critical; open the km 10.29 curve warning sign; Accept one, Correct one with a note.*

"Detectors only find what is there. The rules from IRC:67 and IRC:119 say what should be there: a curve sign before a sharp curve, a
barrier at a bridge approach. Raasta compares the two and reports what is missing, citing the clause. Where it cannot see, it says not
assessable, never fine. The system proposes; the engineer decides, and every decision is saved with name and time."

## 4. Where to go first, and what it costs (1:55 to 2:40) · Unique value, Technical
*Screen: Km sections (worst block first); then Plan works: move the budget slider; show cost of waiting; click pre-monsoon.*

"The Km sections page ranks five-kilometre blocks, worst first, so a team knows where to go; with Rodic's package list a block becomes a
contractor scorecard. Then the money: an exact optimiser picks the works that give the most benefit for the budget, shows the saving as
a range, and what waiting a quarter costs for whatever is not funded. A forecast at three, six and twelve months, built from
published HDM-4 relationships, not a black box, drives it. Switch to the pre-monsoon plan and it changes."

## 5. Sign-off and audit trail (2:40 to 3:05) · Responsible AI, Execution
*Screen: Sign off this plan; Reports; the audit log.*

"Sign-off produces a report with the plan's fingerprint, and each step lands in a hash-chained log, so nobody can quietly change history.
The same data leaves as CSV and an API: findings, register, sections, work orders."

## 6. Trust: our own audit, misses included (3:05 to 3:50) · Responsible AI
*Screen: About, the human-audit tables.*

"We checked ourselves. A team member judged random samples by eye. On NH-352 barriers were right 16 of 16, alligator cracks 16 of 16,
potholes 8 of 8; signs only 8 of 15, faded markings 9 of 16. Of 40 missing-asset findings 23 were right, so they stay proposals. We
hide nothing: this page also lists what we cannot do yet. Faces and plates are blurred, data handling follows the DPDP Act, and where a
threshold is not yet verified we mark it internally and never present it as code."

## 7. More data makes it better (3:50 to 4:25) · Unique value, Technical
*Screen: Review queue with decisions; About, the model list.*

"Here is why this is a platform and not a demo. Every Accept, Correct or Reject an engineer makes is a labelled example. Signs and markings
are our weakest classes because we trained on public data from other countries; a few hundred of Rodic's own survey frames, and the
decisions already being made, would lift them. Every model sits behind a registry, so a better detector drops in without touching the
rating, the rules, the optimiser or the audit trail."

## 8. Close (4:25 to 4:50) · Team, Presentation
*Screen: the live URL; team names.*

"Built by [names and roles] at Vorpix Technologies: 738 automated tests, a documented API, and the whole thing runs
at [URL]. Complementary to Rodic's own detection work: it adds the what-is-absent check, the forecast, the budget decision and the
audit trail. Thank you."

---

## Feature weighting (what to show, what to name in one breath, what to skip)
| Tier | Features | Why |
|---|---|---|
| Show (about 70% of time) | Video ingestion, IRC:82 rating map, distress and missing-asset findings with photos and clause, Accept/Correct/Reject, Km sections, budget optimiser with cost of waiting, sign-off with audit log, human-audit page | Technical 40 and Unique value 15 live here |
| Name in one sentence | 3/6/12-month forecast with range, pre-monsoon plan, privacy blur, night drive (signs only), Changes between two surveys, register and CSV/API exports, Strip chart | Breadth without losing the thread |
| Skip | Settings, per-class model metrics on public sets, re-survey list, per-segment panels | Not needed in five minutes |

## Likely questions (answer plainly)
- *How accurate is it?* "On our own checks cracks, potholes and barriers are strong on NH-352; signs and faded markings are about half, which is why findings are proposals. The numbers are on the About page."
- *Why not just Rodic's detection?* "We use the same kind of detector; the value is the layer on top: what is absent, the forecast, the budget and the audit trail."
- *Licences?* "Models are tagged by training-data licence; some use non-commercial datasets and are for the challenge only; the registry swaps them."
- *Is the forecast learned?* "No, deliberately: HDM-4 relationships with stated assumptions and a range."

## Before recording
- Hard refresh; start from the blank start screen in a private window; open Review, Plan and Km sections once so nothing loads slowly on camera.
- Do not run an upload to the end; show the form and a finished result.
- Never show `.env`, tokens, or the Kaggle and AWS consoles.
- If sign v2 is adopted before recording, change the sign line in section 6 to the new numbers.
