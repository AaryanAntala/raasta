# Demo video script (under 5 minutes, form item 11)

**The brief** (YouTube or Vimeo, view permission, under 5 minutes) asks for: the business problem, potential impact, a brief overview of
the methodology, the PoC developed, the outcome, and other relevant points. Each section below is tagged with the item it answers.
**Hook:** the system shows what is *absent* from a road and what will fail next, from an ordinary dashcam drive, and turns it into a
signed, costed decision. Target 4 min 40 s, about 640 spoken words. Voice-over on a screen capture; keep the cursor slow and zoom the
browser to 125%.

**Criteria this serves** (PoC): Technical Solutioning 40, Unique Value 15, Responsible AI 15, Team 15, Execution and Presentation 15.

---

## SIGNATURE MOMENTS: the four things that make this stand out

Judges watch many competent demos. They remember *moments*. Build the video around these four; everything else is connective tissue.

**1. The refusal (strongest single moment, and it is unusual).**
*Where:* 1:50 section, on a stretch marked "not assessable".
*Line:* "Now watch what it does when it cannot see. It does not guess. It says not assessable, and it puts the stretch on the re-survey
list. A system that only ever shows you what worked is a system you cannot hand a budget to."
*Why it lands:* Responsible AI is 15% of the score, and almost nobody demonstrates their system declining to answer. It converts a
limitation into evidence of engineering judgement.

**2. The invitation (the thing they will talk about afterwards).**
*Where:* 4:10 close, with the URL on screen.
*Line:* "Do not take our word for any of this. The link is on your screen and it is live right now. Take a dashcam clip of any road you
like, upload it, and Raasta will find the road, blur the faces, rate it and cost the repairs. No login. Nothing to install."
*Why it lands:* it is a confidence signal no slide can fake, and it is true, uploads are switched on. Judges who try it remember you.

**3. The clause, not the confidence score.**
*Where:* 1:50 section, on the missing curve sign.
*Line:* "Every finding cites the clause it comes from. The engineer is not asked to trust a number from a model; they are shown the code
that requires the sign, the photo of the place it is not, and the chainage to drive to."
*Why it lands:* it is the difference between a detection demo and something an authority can act on in a contract.

**4. The flywheel (answers "so what happens after the PoC?").**
*Where:* 4:10 section.
*Line:* "And every accept, correct or reject an engineer makes is a labelled example. The system is designed so that using it is how it
improves. Today signs are our weakest class; a few hundred decisions from Rodic's own surveys is what fixes that."
*Why it lands:* it turns the weakest part of the demo into the strongest part of the roadmap.

**The refrain.** Say "one drive" three times, deliberately: at the hook, after the findings, and at the close. "All of this, from one
drive." Repetition is what people quote back.

---

## SPEAKING TO RODIC, IN RODIC'S OWN WORDS

Their Digital Construction Workforce deck describes five agents. Use their vocabulary, once, in the 4:10 section; it shows you did
the reading and positions Raasta as a component rather than a competitor:

"Rodic's platform already has a Visual Monitoring agent for drone, CCTV and NSV streams, and a Defect Management agent with an NCR
register and a contractor scorecard. Raasta is the road-network feed for exactly those two: it takes the drives you already make, and
returns a defect register with chainage, evidence and the codal clause, on a tamper-evident hash chain, which is the standard your Risk
and Compliance agent already works to. The pre-monsoon plan does for drainage what AICIP does for climate risk."

*Optional sharper framing, pick one:*
- "Most computer vision for roads answers: what is in this image? An authority has to answer a different question: what should be here,
  and what will it cost me if it is not? That is the question we built for."
- "We did not build another pothole detector. We built the decision that comes after the pothole detector."
- "Quarterly inspection tells you the road was fine in July. This tells you which kilometre fails by March, and what it costs to stop it."

---

## DELIVERY NOTES (how it sounds, not what it says)

- **Pause after the hook.** Two full seconds of the map on screen before the problem section. Confidence reads as pace.
- **Numbers slowly, adjectives never.** "Twenty-three of forty" lands; "incredibly accurate" invites doubt. Let the tables be impressive.
- **Never apologise on camera.** For weak numbers use "this is where we are weakest, and here is the fix", not "unfortunately".
- **Say "we" for the team and "the engineer" for the user.** Never "the user".
- **End on the URL, not on thanks.** Last frame: the live address, held for three seconds in silence.
- **Keep every claim checkable.** Judges can open the app and the testing report during scoring; one inflated number costs more than
  every strong line here gains. The lines above are written to be both bold and true.

## COLD OPEN, first 12 to 15 seconds · HOOK (before the problem section)
*Screen: fast montage, about 1 second each: a dashcam frame, boxes appearing on it, the map turning red and green, the budget slider moving, the Raasta name. Music up, then under the voice.*

"Somewhere on a highway right now, a curve has no warning sign. A crack is becoming a pothole. And nobody knows until it's too late.
We built Raasta to see it first. One dashcam video in. What's wrong, what's missing, what fails next, and exactly what to fix with
the money you have, out. Raasta: see what's missing. Fix what's next."

*Shorter alternative (8 s):* "Other tools tell you what's on the road. Raasta tells you what isn't, what's about to fail, and what to fix first. From one dashcam video. Let's show you."

Every line is backed by the app: the missing curve signs it flagged on NH-352, the 3, 6 and 12-month forecast, the budget optimiser and
the video upload. Keep it that way: no "detects everything" or accuracy claims, because the judges open the testing report.
*Timing:* the cold open takes 12 to 15 seconds, so cut the problem section below by about 10 seconds (drop its third sentence) to stay under 5:00.

---

## 0:00 to 0:30 · BUSINESS PROBLEM
*Screen: a clean title card "Raasta" over the NH-352 map, then the start screen. Optional on-screen figures: 1,77,175 deaths (2024); 36.6% on National Highways; about 2% of the network.*

"India recorded 1,77,175 road deaths in 2024. More than a third happened on National Highways, which are about two percent of the
network, and post-crash audits keep finding the same thing: not a pothole, but what was *missing*. A curve sign, a marking, a barrier.
Meanwhile condition is checked by periodic surveys and survey vehicles that cost crores, so roads are repaired after they fail,
at several times the cost of fixing them in time. Raasta turns an ordinary dashcam drive into the decision."

## 0:30 to 1:10 · PoC, STEP 1: INGESTION (shown sped up)
*Screen: "Add a video". Pick the NH-352 clip and its GPX, name it, press Start. Then the progress list running, sped up about 40 times (it takes about 20 minutes on our small server). Show these lines ticking: cutting frames, finding the road in OpenStreetMap, placing frames on the road, blurring people and vehicles, detecting, signs, analysis. A small "sped up 40x" label.*

"This is the whole input: a video and its GPS track. Raasta cuts a frame every few metres, finds the road in OpenStreetMap from the GPS
alone, places every frame on it, blurs faces, number plates and vehicles before anything is stored for viewing, and runs the detectors.
No survey vehicle, no calibration visit. Here is a three-kilometre clip, speeded up."

## 1:10 to 1:50 · METHODOLOGY: DETECT AND RATE
*Screen: open the finished NH-352 result: map coloured by IRC:82 band; open Review, filter Major; open a pothole or cracking finding with its photos and the band shown.*

"The detectors are YOLO networks. The crack and pothole model learned from about twenty-four thousand road images from six countries
plus Beijing street view; the sign model from twenty-nine thousand sign boxes; barriers from Mapillary's own labels of Indian
highways. Each detection is placed on the road by chainage and rolled up into an IRC:82 rating for every hundred metres. On this
thirty-kilometre corridor most of the road rates Good, five stretches Fair, and we say so. Cracks and potholes also become findings,
each with its photos and the code band that made it major."

## 1:50 to 2:30 · METHODOLOGY: WHAT IS ABSENT, AND WHAT WILL FAIL NEXT (Unique value)
*Screen: Review, filter Critical, open the km 10.29 curve warning sign; then a segment with the forecast fan.*

"Inventory tools list what is present. The safety-critical question is what is absent. IRC:67 and IRC:119 say what each curve,
junction, school and bridge needs; Raasta compares that with what it saw and reports a missing curve sign, with the clause and the
photos. Where it cannot see, it says not assessable, never fine. And for each stretch it forecasts three, six and twelve months ahead
with HDM-4 relationships, as a range, so a road that looks acceptable today but will not be in a year shows up before it fails."

## 2:30 to 3:15 · PoC: FROM FINDINGS TO A FUNDED DECISION
*Screen: Km sections (worst block first), then Plan works: move the budget slider, show works chosen, saving range, cost of waiting, then pre-monsoon.*

"The Km sections page ranks five-kilometre blocks, worst first, so a team knows where to go; with Rodic's package list, a block
becomes a contractor scorecard. Then the budget: type what is available and an exact optimiser selects the works with the most safety
and preservation benefit, shows the range of that benefit, and what waiting costs for whatever stays unfunded. Switch to the
pre-monsoon plan and it changes. This is where analysis becomes a decision."

## 3:15 to 3:40 · RESPONSIBLE AI: HUMAN DECISION AND AUDIT TRAIL
*Screen: Accept one finding, Correct one with a note; Sign off; Reports; the audit log.*

"The system proposes; an engineer decides. Accept, correct or reject, each saved with a name and time. A plan can be signed only after
every critical finding has a decision, and every step goes into a tamper-evident hash-chained log. It is all exportable as CSV and an
API."

## 3:40 to 4:10 · OUTCOME: HOW WELL IT WORKS, HONESTLY
*Screen: About, the human-audit tables.*

"We checked ourselves, by eye. On NH-352 barriers were right sixteen of sixteen, alligator cracks sixteen of sixteen, potholes eight of
eight. Signs and faded markings are our weak spots, about half right, and of forty missing-asset findings twenty-three were right, so
they stay proposals. We publish that, and what we cannot do yet, because a tool engineers trust has to say where it is weak."

## 4:10 to 4:50 · POTENTIAL IMPACT, PATH TO MVP AND CLOSE
*Screen: Review queue with decisions; then the live URL and team names.*

"The outcome on this one drive: a register of over twelve hundred items, sixty-five road-surface findings, six critical missing curve
signs and a costed plan for any budget, from a video. The next step is already built in: every engineer decision is a labelled
example, so a few hundred of Rodic's own survey frames would lift signs and markings, and any better detector drops into the registry
without touching the rating, rules, optimiser or audit trail. Run on the vehicles that already patrol the network, it becomes continuous
condition data at near-zero marginal cost, ready to sit behind Rodic's Visual Monitoring and Defect Management agents. Raasta, by
[names and roles], is live at the address on screen. Thank you."

---

## Brief checklist (tick while editing)
- Business problem: 0:00 (statistics come from our application form's sources).
- Potential impact: 0:00 and 4:10 (deaths concentrated on NHs, reactive repair cost, near-zero marginal survey cost).
- Methodology overview: 1:10 to 2:30.
- PoC / MVP developed: 0:30 and 2:30 (ingestion, findings, plan, sign-off) and the live URL.
- Outcome: 3:40 and 4:10.
- Other relevant points: privacy blur, audit trail, honest audit, platform fit.

## Recording the ingestion shot
1. Use `demo_inputs/nh352_rohtak_demo_clip_3min.mp4` with `demo_inputs/nh352_rohtak_dashcam_2026-03-11.gpx` (hfov 90).
2. Open the hosted app in a private window, "Add a video", fill the name, press Start, and screen-record the progress list for the
   whole run (about 20 minutes). Speed it to about 30 seconds in the editor and add a "sped up" label.
3. A finished NH-352 demo clip result is already listed under Previous results if you prefer not to record it live.
4. Do all the other screens on the full NH-352 result, not the 3-minute clip.

## Before recording
- Hard refresh; start from the blank start screen; open Review, Plan and Km sections once so nothing loads slowly on camera.
- Never show `.env`, tokens, or the Kaggle and AWS consoles.
- Upload to YouTube as **Unlisted** or Public, title "Raasta: from a dashcam drive to a signed road-works plan (Rodic InfraAI Challenge
  2026)"; check in a private window that it plays without signing in and shows under 5:00.
- If the final cut is over 5:00, drop the 0:30 detail on the first sentence of 4:10 and shorten the closing line.
