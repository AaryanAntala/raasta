# Raasta demo video: complete shooting script (form item 11, under 5 minutes)

**How to use this.** Every beat starts with **GO TO**, naming the exact place to click, so you can record straight through in order.
*Italics* are what is on screen. "Quoted text" is what you say. About 600 spoken words, which is 4 min 20 s at a calm pace, plus about
30 seconds of sped-up ingestion: **roughly 4 min 50 s**.

**The brief asks for:** business problem, potential impact, methodology, the PoC, the outcome, other relevant points. Each is tagged
below. **Scoring weights:** Technical Solutioning 40, Unique Value 15, Responsible AI 15, Team 15, Execution 15.

**Every number here is live on the NH-352 result.** Check it on screen before recording; if a number differs, say what is on screen.

---

## 1 · COLD OPEN (0:00 – 0:15) · hook
**GO TO: no app yet.** A montage, about one second each: a dashcam frame, detection boxes appearing on it, the corridor map in red and
green, the budget slider moving, then the word **Raasta**. Music up, then under the voice.

*On screen: montage, then the title card.*

> "Somewhere on a highway right now, a curve has no warning sign. A crack is turning into a pothole. And nobody will know until
> someone is hurt, or the road has failed. We built Raasta to find it first. **One drive in** — what is wrong, what is missing, what
> fails next, and exactly what to fix with the money you actually have, out."

**Hold two seconds of silence on the title card.** Confidence reads as pace.

---

## 2 · THE PROBLEM (0:15 – 0:40) · business problem + impact
**GO TO: the app's Start screen** — the blank one with "Analyse a new road" and "Previous results". Do not open a result yet.

*On screen: the Start screen. Optionally overlay each figure as you say it.*

> "India recorded one lakh seventy-seven thousand road deaths in 2024. More than a third were on National Highways, which are about
> two percent of the network. Crash audits keep finding the same cause: not a pothole, but something *missing* — a curve sign, a
> marking, a barrier. Meanwhile condition is surveyed every few months by vehicles costing crores, so roads get repaired after they
> fail, at several times the cost of fixing them in time."

---

## 3 · INGESTION (0:40 – 1:15) · the PoC, step 1
**GO TO: sidebar → "Analyse a new road".** Choose `nh352_rohtak_issues_clip_4min.mp4` and `nh352_rohtak_dashcam_2026-03-11.gpx`, type
the name "NH-352 issues demo", leave field of view at 90, press the button. Record the progress list, then **speed it up about 40× in
the editor** with a small "sped up" label.

*On screen: the upload form, then the lines ticking — cutting frames · finding the road in OpenStreetMap · placing frames on the road ·
blurring people and vehicles · finding damage · finding signs and barriers · analysis.*

> "This is the entire input: a dashcam video and its GPS track. No survey vehicle. No calibration visit. Raasta cuts a frame every few
> metres, works out which road you drove from the GPS and OpenStreetMap, places every frame on it by chainage, and blurs every face,
> number plate and vehicle *before* anything is stored. Then the detectors run. This is four minutes of driving, sped up."

---

## 4 · THE CONDITION MAP (1:15 – 1:45) · methodology
**GO TO: Start → "Previous results" → "NH-352 Rohtak dashcam drive, 11 Mar 2026".** You land on the **Corridor** tab. Let the map draw,
then pan slowly along the coloured line.

*On screen: 30.2 km coloured by IRC:82 band, with the strip along the bottom.*

> "Here is the finished run of that same road: thirty kilometres, fifteen hundred frames. Every hundred metres gets a condition rating
> under IRC:82, the Indian code, from the crack and pothole area the detectors actually measured. Two hundred and ninety-eight
> stretches rate Good, five rate Fair. This road is in decent shape, and the system says so. It does not invent problems to look useful."

---

## 5 · WHAT IT FOUND (1:45 – 2:05) · methodology, the detectors
**GO TO: sidebar → "Register: distress & assets".** Scroll the table a little, then open one row's photo.

*On screen: the register — 1,207 rows with chainage, size, confidence and a photograph.*

> "Everything it saw is here, placed on the road: twelve hundred items. Three hundred and seventy-two signs, three hundred and eighteen
> longitudinal cracks, two hundred and fifty-five crash barriers, two hundred and twenty areas of alligator cracking. The crack and
> pothole model learned from about twenty-four thousand road images across six countries plus Beijing street view; signs from
> twenty-nine thousand sign boxes; barriers from Mapillary's own labels of Indian highways."

---

## 6 · FINDINGS, AND THE MISSING SIGN (2:05 – 2:35) · unique value
**GO TO: sidebar → "Review findings" → filter "Critical".** Click the curve warning sign at km 10.29 and let the photos load.

*On screen: the finding, its evidence photos, the IRC clause, the chainage.*

> "Detection is the easy half. An authority has to answer a different question: what *should* be here, and isn't? IRC:67 and IRC:119
> say what every curve, junction, school and bridge requires. Raasta checks that against what the camera saw. Six critical findings on
> this road, every one the same thing: a sharp curve with no warning sign. And notice — the engineer isn't asked to trust a score from
> a model. They're shown the clause that requires the sign, the photograph of the place it is not, and the chainage to drive to."

---

## 7 · THE REFUSAL (2:35 – 2:50) · Responsible AI — **do not cut this**
**GO TO: still in "Review findings"** — clear the filter and scroll to any finding marked "not assessable".

*On screen: a "not assessable" finding.*

> "Now watch what it does when it cannot see. It doesn't guess, and it never says 'fine'. It says **not assessable**, and it puts that
> stretch on the re-survey list. A system that only ever shows you what worked is not a system you can hand a budget to."

---

## 8 · WHAT FAILS NEXT (2:50 – 3:05) · unique value
**GO TO: Corridor tab → click the stretch at km 8.7** (or any stretch the panel flags as at risk). The forecast chart opens in the side
panel.

*On screen: the rating now, and the 3, 6 and 12-month fan with its range.*

> "And for every stretch it looks forward. This one rates one point eight today; in twelve months the model puts it at one point three
> — below the point where resurfacing stops being optional. That forecast uses published HDM-4 relationships, given as a range, not a
> black box. This is the blind spot in current practice: the kilometre that looks acceptable today and won't be by March."

---

## 9 · WHERE TO GO FIRST (3:05 – 3:20) · the PoC
**GO TO: sidebar → "Km sections: where to go first".** Point at the first row.

*On screen: five-kilometre blocks ranked worst first.*

> "Which answers the question a project director actually asks: where do I send a team on Monday? Kilometre ten to fifteen — three
> critical missing assets, four major surface findings, sixty-six lakh of candidate works. With Rodic's package list, each block
> becomes a contractor scorecard."

---

## 10 · THE BUDGET DECISION (3:20 – 3:50) · the PoC, the outcome
**GO TO: sidebar → "Plan works".** Set the budget to **25 lakh** and let it solve. Scroll down to "If the rest waits".

*On screen: the works chosen, the benefit range, the deferred list.*

> "Then the decision. Enter what you actually have — twenty-five lakh — and an exact optimiser picks the works with the most safety and
> preservation benefit for that money. A hundred and seventeen works, forty-two assets fixed, seven kilometres treated. Expected
> benefit around one point eight crore, shown as a range, because an honest estimate has one. Two hundred and eight items are deferred,
> and it tells you what waiting costs for each. There's a pre-monsoon plan too, which reprioritises drainage."

---

## 11 · SIGN-OFF AND AUDIT TRAIL (3:50 – 4:10) · Responsible AI
**GO TO: "Review findings"** — Accept one finding, Correct another with a short note. **Then sidebar → "Reports & sign-off" → "Sign off
this plan".** Show the audit log panel.

*On screen: the two decisions, then the signed report with its fingerprint, then the hash-chained log.*

> "Nothing here is decided by a model. The engineer accepts, corrects or rejects every finding, each saved with their name and the
> time. A plan can only be signed once every critical finding has a decision — and every step is written into a tamper-evident hash
> chain, the same standard Rodic's own risk and compliance agent works to. All of it exports as CSV and an API."

---

## 12 · HOW WELL IT WORKS, HONESTLY (4:10 – 4:30) · outcome, Responsible AI
**GO TO: sidebar → "About & method"**, scroll to "Detector precision on our corridors, checked by a person".

*On screen: the human audit tables, then the limitations list below them.*

> "We checked ourselves by eye, and we published it. On this road: crash barriers sixteen out of sixteen. Alligator cracking sixteen
> out of sixteen. Potholes eight out of eight. Signs and faded markings — about half, and that's our weakest class. Of forty
> missing-asset findings, twenty-three were right, which is exactly why they stay proposals for an engineer and not instructions. This
> page also lists what we can't do yet. A tool engineers are meant to trust has to say where it's weak."

---

## 13 · THE CLOSE (4:30 – 4:50) · impact, path to MVP, team
**GO TO: Start screen.** Caption the live URL on screen and hold it. Team names at the end.

*On screen: the Start screen, the URL caption, then the team card.*

> "All of this, from **one drive**. And every accept, correct and reject an engineer makes is a labelled example — using Raasta is how
> Raasta gets better. Run it on the patrol vehicles that already cover the network daily and it becomes continuous condition data at
> almost no marginal survey cost, feeding exactly the visual monitoring and defect management work Rodic already does. Don't take our
> word for any of it: that link is live right now, there's no login, and you can upload a clip of your own road and watch it come back
> rated and costed. Raasta — by [names and roles], Vorpix Technologies. Thank you."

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
