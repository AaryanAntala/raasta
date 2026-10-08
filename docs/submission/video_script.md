# Raasta demo video: complete shooting script (form item 11, under 5 minutes)

**How to use this.** Every beat starts with **GO TO**, naming the exact place to click, so you can record straight through in order.
*Italics* are what is on screen. "Quoted text" is what you say. 645 spoken words: **4 min 36 s of speech**, about **4 min 46 s** finished once you add the
title card and pauses. The ingestion footage is sped up to run under the section 3 voice-over, so it costs no extra time.

**The brief asks for:** business problem, potential impact, methodology, the PoC, the outcome, other relevant points. Each is tagged
below. **Scoring weights:** Technical Solutioning 40, Unique Value 15, Responsible AI 15, Team 15, Execution 15.

**Every number here is live on the NH-352 result.** Check it on screen before recording; if a number differs, say what is on screen.

---

## 1 · COLD OPEN (0:00 – 0:20) · hook
**GO TO: no app yet.** A montage, about one second each: a dashcam frame, detection boxes appearing on it, the corridor map in red and
green, the budget slider moving, then the word **Raasta**. Music up, then under the voice.

*On screen: montage, then the title card.*

> "Somewhere on a highway right now, a curve has no warning sign. A crack is becoming a pothole. Nobody knows until someone is hurt.
> Raasta finds it first. **One drive in** — what's wrong, what's missing, what fails next, and what to fix with your budget."

**Hold two seconds of silence on the title card.** Confidence reads as pace.

---

## 2 · THE PROBLEM (0:20 – 0:40) · business problem + impact
**GO TO: the app's Start screen** — the blank one with "Analyse a new road" and "Previous results". Do not open a result yet.

*On screen: the Start screen. Optionally overlay each figure as you say it.*

> "India recorded one lakh seventy-seven thousand road deaths in 2024; over a third on National Highways, two percent of the network.
> Crash audits keep finding what was *missing* — a sign, a marking, a barrier. And surveys cost crores, so roads are repaired only
> after they fail."

---

## 3 · INGESTION (0:40 – 1:05) · the PoC, step 1
**GO TO: sidebar → "Analyse a new road".** Choose `nh352_rohtak_issues_clip_4min.mp4` and `nh352_rohtak_dashcam_2026-03-11.gpx`, type
the name "NH-352 issues demo", leave field of view at 90, press the button. Record the progress list, then **speed it up about 40× in
the editor** with a small "sped up" label.

*On screen: the upload form, then the lines ticking — cutting frames · finding the road in OpenStreetMap · placing frames on the road ·
blurring people and vehicles · finding damage · finding signs and barriers · analysis.*

> "The entire input: a dashcam video and its GPS track. No survey vehicle. Raasta cuts a frame every few metres, works out which road
> you drove from OpenStreetMap, and blurs every face and number plate before anything is stored. Four minutes of driving, sped up."

---

## 4 · THE CONDITION MAP (1:05 – 1:26) · methodology
**GO TO: Start → "Previous results" → "NH-352 Rohtak dashcam drive, 11 Mar 2026".** You land on the **Corridor** tab. Let the map draw,
then pan slowly along the coloured line.

*On screen: 30.2 km coloured by IRC:82 band, with the strip along the bottom.*

> "The finished run of that road: thirty kilometres, fifteen hundred frames. Every hundred metres is rated under IRC:82, the Indian
> code, from the crack and pothole area measured. Two hundred and ninety-eight stretches rate Good, five Fair. The road is in decent
> shape, and the system says so."

---

## 5 · HOW IT SEES, AND WHAT WE TRAINED (1:26 – 1:58) · methodology, the detectors
**GO TO: sidebar → "Register: distress & assets".** Scroll the table a little, open one row's photo, and let the box on the photo show.
*If you have two spare seconds, cut to "About & method" → "Detector evaluation (public datasets)" and show the table.*

*On screen: the register — 1,207 rows, each with chainage, size, confidence and a photograph with its box.*

> "Under the hood these are YOLO object detectors, started from COCO and trained on open data. Cracks and potholes: about
> twenty-four thousand road images from six countries, plus Beijing street view. Signs: twenty-nine thousand boxes from Mapillary's
> sign dataset, and a second classifier that names sixteen Indian sign types. Barriers: Mapillary's own labels of Indian highways.
> Every box is projected onto the road, merged with other views of the same object, and placed by chainage."

---

## 6 · FINDINGS, AND THE MISSING SIGN (1:58 – 2:24) · unique value
**GO TO: sidebar → "Review findings" → filter "Critical".** Click the curve warning sign at km 10.29 and let the photos load.

*On screen: the finding, its evidence photos, the IRC clause, the chainage.*

> "Detection is the easy half. What *should* be here, and isn't? The IRC codes say what every curve, junction and bridge requires;
> Raasta checks that against what the camera saw. Six critical findings — each a sharp curve with no warning sign. And the engineer
> isn't asked to trust a score: they see the clause, the photograph, and the chainage."

---

## 7 · THE REFUSAL (2:24 – 2:41) · Responsible AI — **do not cut this**
**GO TO: still in "Review findings"** — clear the filter and scroll to any finding marked "not assessable".

*On screen: a "not assessable" finding.*

> "Now watch what it does when it can't see. It doesn't guess. It says **not assessable**, and puts that stretch on the re-survey
> list. A system that only ever shows you what worked isn't one you can hand a budget to."

---

## 8 · WHAT FAILS NEXT (2:41 – 2:57) · unique value
**GO TO: Corridor tab → click the stretch at km 8.7** (or any stretch the panel flags as at risk). The forecast chart opens in the side
panel.

*On screen: the rating now, and the 3, 6 and 12-month fan with its range.*

> "And it looks forward. This stretch rates one point eight today; in twelve months, one point three — past the point where
> resurfacing stops being optional. HDM-4 relationships, as a range. That's the blind spot in current practice."

---

## 9 · WHERE TO GO FIRST (2:57 – 3:09) · the PoC
**GO TO: sidebar → "Km sections: where to go first".** Point at the first row.

*On screen: five-kilometre blocks ranked worst first.*

> "Which answers what a project director actually asks: where do I send a team on Monday? Kilometre ten to fifteen — three critical
> missing assets and sixty-six lakh of candidate works."

---

## 10 · THE BUDGET DECISION (3:09 – 3:36) · the PoC, the outcome
**GO TO: sidebar → "Plan works".** Set the budget to **25 lakh** and let it solve. Scroll down to "If the rest waits".

*On screen: the works chosen, the benefit range, the deferred list.*

> "Then the decision. Enter what you have — twenty-five lakh — and an exact optimiser picks the works with the most benefit: a
> hundred and seventeen works, forty-two assets fixed, seven kilometres treated. Benefit about one point eight crore, as a range,
> because an honest estimate has one. Two hundred and eight items deferred, each with its cost of waiting."

---

## 11 · SIGN-OFF AND AUDIT TRAIL (3:36 – 3:55) · Responsible AI
**GO TO: "Review findings"** — Accept one finding, Correct another with a short note. **Then sidebar → "Reports & sign-off" → "Sign off
this plan".** Show the audit log panel.

*On screen: the two decisions, then the signed report with its fingerprint, then the hash-chained log.*

> "Nothing here is decided by a model. The engineer accepts, corrects or rejects every finding, saved with their name and the time.
> A plan can only be signed once every critical finding has one — and every step goes into a tamper-evident hash chain."

---

## 12 · HOW WELL IT WORKS, HONESTLY (3:55 – 4:19) · outcome, Responsible AI
**GO TO: sidebar → "About & method"**, scroll to "Detector precision on our corridors, checked by a person".

*On screen: the human audit tables, then the limitations list below them.*

> "We checked ourselves by eye, and published it. Barriers sixteen of sixteen. Alligator cracking, sixteen of sixteen. Potholes,
> eight of eight. Signs and faded markings: about half — our weakest class. Of forty missing-asset findings, twenty-three were right,
> so they stay proposals. On public test images the crack and pothole model scores about point four eight mean average precision; the
> field audit is the number we trust."

---

## 13 · THE CLOSE (4:19 – 4:45) · impact, path to MVP, team
**GO TO: Start screen.** Caption the live URL on screen and hold it. Team names at the end.

*On screen: the Start screen, the URL caption, then the team card.*

> "All of this, from **one drive**. Every engineer decision is a labelled example, so using Raasta is how Raasta improves. On patrol
> vehicles already covering the network, it's near-zero marginal cost. The link is live, no login — upload your own road. Raasta, by
> [names and roles], Vorpix Technologies."

**Last frame: the URL alone, held three seconds, in silence.**

---

# Reference

## Mention in one line only, if you have spare seconds
Strip chart · Survey & monsoon (drainage before the rains, and the re-survey list) · Changes between surveys (compare two drives of the
same road) · the night drive (signs only, recognised automatically) · 739 automated tests · OpenAPI docs at `/docs`.
**If you run over 5:00, cut in this order:** last two sentences of section 5 → section 9 → section 8.

## The four moments that make this memorable
1. **The refusal** (7) — almost nobody demonstrates their system declining to answer. Worth more than a perfect number.
2. **The invitation** (13) — "upload your own road" is a confidence signal no slide can fake, and uploads really are on.
3. **The clause, not the score** (6) — the difference between a detection demo and something usable in a contract.
4. **The flywheel** (13) — turns the weakest part of the demo into the strongest part of the roadmap.

**Refrain:** say "one drive" at the open and at the close. Repetition is what people quote back.

## Delivery
- Numbers slowly; adjectives never. "Twenty-three of forty" lands. "Incredibly accurate" invites doubt.
- Never apologise on camera. Say "this is where we are weakest, and here is the fix".
- Say "we" for the team and "the engineer" for the user — never "the user".
- Keep every claim checkable: judges can open the app and the testing report while scoring.

## Preparation and shot list
1. Open the hosted app in a **private window**, zoom to 125%, hard refresh.
2. Visit Corridor, Review, Km sections, Plan and About once first, so nothing loads slowly on camera.
3. Record the ingestion run first (about 25 minutes for the 4-minute clip), then everything else on the **full NH-352 result**.
4. Never show `.env`, tokens, or the Kaggle and AWS consoles.
5. Record audio separately if you can; capture at 1080p; move the cursor slowly.

## Publishing (form item 11)
YouTube, **Unlisted or Public**, title: "Raasta: from a dashcam drive to a signed road-works plan (Rodic InfraAI Challenge 2026)".
Check in a private window that it plays without signing in and shows a duration under 5:00.
