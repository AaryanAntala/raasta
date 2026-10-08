# Raasta: the voice-over script (form item 11)

**How to read this.** It is written as one continuous speech. Each paragraph begins with **▶ GO TO**, the exact place on screen to be
at *while you say that paragraph*. Paragraphs hand over to each other ("So how does it see?", "Now the part that matters most"), so
keep the thread and do not stop between them. *Italics* are stage directions, not spoken.

**Length.** This full version is **846 spoken words, about 6:03** at a calm 140 words a minute, so it runs over the limit on purpose: record it all first. The submission needs **under 5:00**, and the title card and pauses add about 15 seconds, so use the **cut list at the end** (10 cuts, about 180 words, 1:17): applying all of them brings the speech to **about 4:45**, or about 5:00 finished. Apply them in order and stop as soon as the edited video is under 4:55.

**The brief it answers:** business problem · potential impact · methodology · the PoC · the outcome · other relevant points.
**The numbers are live on the NH-352 result;** if one on your screen differs, say what you see.

---

## ACT 1 · WHY THIS EXISTS

**▶ GO TO: nothing yet.** A fast montage, a second each: a dashcam frame; boxes snapping onto it; the corridor map in red and green;
the budget slider moving; then the word **Raasta**. Music up, then under the voice.

> Somewhere on a highway right now, a curve has no warning sign. A crack is quietly becoming a pothole. And nobody knows until someone
> is hurt. We built Raasta to find it first. One drive goes in. Out comes what is wrong, what is missing, what fails next, and what
> to fix with the money you have.

*Two seconds of silence on the title card.*

**▶ GO TO: the Start screen** (blank, with "Analyse a new road" and "Previous results"). Do not open anything yet.

> So why does this matter? India recorded one lakh seventy-seven thousand road deaths in 2024; over a third on National Highways,
> two percent of the network. Crash audits keep finding the same cause: something missing. A sign. A marking. A barrier. Yet surveys
> cost crores, so roads are repaired after they fail.

> Existing tools list what is on the road. The safety-critical question is what is not. That is what we built.

---

## ACT 2 · FROM A VIDEO TO A ROAD

**▶ GO TO: sidebar → "Analyse a new road".** Choose `nh352_rohtak_issues_clip_4min.mp4` and `nh352_rohtak_dashcam_2026-03-11.gpx`, type
"NH-352 issues demo", leave the field of view at 90, press Start. Record the progress list and **speed it up about 40x**, with a small
"sped up" label.

> It starts simply. The entire input is a dashcam video and its GPS track. No survey vehicle. Raasta cuts a frame every few metres,
> matches the GPS to OpenStreetMap to find the road, and places every frame on it by chainage. Before anything is stored, every face,
> number plate and vehicle is blurred. Four minutes of driving, sped up.

*Let the progress list finish. Cut to the finished result.*

**▶ GO TO: Start screen → "Previous results" → "NH-352 Rohtak dashcam drive, 11 Mar 2026".** You land on the **Corridor** tab. Let the map
draw, then pan slowly along the line.

> That was a small clip. Here is a full drive: thirty kilometres, fifteen hundred frames. Each hundred metres gets an IRC:82
> condition rating, the Indian code, from the crack and pothole area actually measured. Two hundred and ninety-eight stretches rate
> Good, five Fair. The road is in decent shape, and the system says so.

---

## ACT 3 · HOW IT SEES

**▶ GO TO: sidebar → "Register: distress & assets".** Scroll the table slowly, then open one row's photo so the detection box shows.
*If you have spare seconds, cut to "About & method" → "Detector evaluation (public datasets)" and show the table.*

> So how does it see? Each of these twelve hundred rows is a detection, with its photograph. Underneath are YOLO detectors, started
> from a general COCO model and trained on open data: twenty-four thousand road images from six countries for cracks and potholes;
> twenty-nine thousand boxes for signs, plus a classifier naming sixteen Indian sign types; and Mapillary's labels of Indian highways
> for barriers. Each box is projected onto the road, merged with other views of the same object, and placed by chainage.

---

## ACT 4 · WHAT IS WRONG, AND WHAT IS MISSING

**▶ GO TO: sidebar → "Review findings" → filter "Major".** Open a cracking or pothole finding and let the photos and the band load.

> A register is a list; engineers need findings. So cracks and potholes become findings, with photographs and the IRC band that set
> their severity.

**▶ GO TO: still in "Review findings" → filter "Critical".** Click the curve warning sign at km 10.29 and let the photos load.

> Now the part that matters most. Detection tells you what is there; an authority needs what should be there and is not. IRC:67
> and 119 say what every curve, junction and bridge requires, and Raasta checks that against the camera. Six critical findings here:
> a sharp curve with no warning sign.

> And the engineer is not shown a model's score. They see the clause, the photograph of the place it is missing, and the chainage to
> drive to.

**▶ GO TO: still in "Review findings" → clear the filter, scroll to any finding marked "not assessable".**

> Equally important is what it does when it cannot tell. It does not guess. It says not assessable, and puts that stretch on the
> re-survey list. A system that only shows you what worked is not one you can hand a budget to.

---

## ACT 5 · WHAT FAILS NEXT, AND WHERE TO GO

**▶ GO TO: Corridor tab → click the stretch at km 8.7.** The forecast fan opens in the side panel.

> And what about next March? For every stretch, Raasta forecasts three, six and twelve months ahead. This one rates one point eight
> now and one point three in a year, past the point where resurfacing stops being optional. HDM-4 relationships, as a range.

**▶ GO TO: sidebar → "Km sections: where to go first".** Point at the first row.

> That becomes one practical question: where do I send a team on Monday? Kilometre ten to fifteen has three critical missing assets
> and sixty-six lakh of candidate works. Block by block, it is a contractor scorecard.

---

## ACT 6 · FROM FINDINGS TO A FUNDED DECISION

**▶ GO TO: sidebar → "Plan works".** Set the budget to **25 lakh** and let it solve. Scroll down to "If the rest waits".

> Then the decision. Enter what you have, twenty-five lakh, and an exact optimiser picks the works with the most benefit: a hundred
> and seventeen works, forty-two assets fixed, seven kilometres treated, benefit about one point eight crore, shown as a range because
> an honest estimate has one.

> Two hundred and eight items are deferred, each with its cost of waiting. A pre-monsoon plan reprioritises drainage.

**▶ GO TO: "Review findings" → Accept one finding, Correct another with a short note.** Then sidebar → "Reports & sign-off" → "Sign
off this plan". Show the audit log.

> Nothing here is decided by a model. The engineer accepts, corrects or rejects every finding, saved with their name and the time. A
> plan can be signed only when every critical finding has a decision, and every step enters a tamper-evident hash chain.

---

## ACT 7 · CAN YOU TRUST IT, AND WHERE DOES IT GO

**▶ GO TO: sidebar → "About & method"**, scroll to "Detector precision on our corridors, checked by a person".

> So how good is it? We checked ourselves, by eye, and published it. Barriers, sixteen of sixteen. Alligator cracking, sixteen of
> sixteen. Potholes, eight of eight. Signs and faded markings, about half, our weakest class. Of forty missing-asset findings,
> twenty-three were right, so they stay proposals. On public test images the model scores about point four eight mean average
> precision. The field audit is the number we trust.

> We show this because an engineer's tool has to say where it is weak, and because that is where the opportunity is.

**▶ GO TO: Start screen.** Caption the live URL on screen and hold it. As you say the names, show a team card: **Aaryan Antalam · Unnath · Ramya · Krishna, Vorpix Technologies**.

> Every engineer decision is a labelled example, so using Raasta is how Raasta improves. A few hundred of Rodic's own frames would lift
> signs and markings, and a better detector drops in without touching the rest. On patrol vehicles already covering the network, this
> is continuous condition data at almost no marginal cost.

> All of this, from one drive. And do not take our word for it: the link is live, no login. Upload a clip of your own road and watch it
> come back rated and costed. This is Raasta, by Aaryan Antalam, Unnath, Ramya and Krishna, of Vorpix Technologies. Thank you.

*Last frame: the live URL alone, held three seconds, in silence.*

---

# CUT LIST: to get under 5:00

Drop these in order until the edited video is under 5:00. Each is a whole sentence or paragraph, so the flow survives.

1. **Act 7:** the paragraph "We show this because...".
2. **Act 6:** the sentence "Two hundred and eight items are deferred..." paragraph.
3. **Act 1:** the paragraph "Existing tools list what is on the road...".
4. **Act 4:** the "Major" paragraph ("A register is a list...") and its GO TO; go straight to Critical.
5. **Act 7:** the second sentence of the closing paragraph ("A few hundred of Rodic's own frames...").
6. **Act 5:** "Block by block, it is a contractor scorecard."
7. **Act 3:** the sentence "Each box is projected onto the road, merged with other views...".
8. **Act 7:** the sentence "On public test images the model scores about point four eight mean average precision."
9. **Act 5:** the whole Km sections paragraph and its GO TO (it is a feature to name, not essential).
10. **Act 2:** "That was a small clip." (start at "Here is a full drive").

**Never cut:** the "not assessable" paragraph (your Responsible AI moment), the ingestion paragraph, the curve-sign finding, the audit
numbers, and the closing invitation to upload a road.

# DELIVERY
- Say it as a story, not a list. The linking sentences ("So how does it see?", "Now the part that matters most") carry the viewer;
  do not swallow them.
- Numbers slowly; adjectives never. "Twenty-three of forty" lands. "Incredibly accurate" invites doubt.
- Never apologise on camera. Weak numbers get "this is where we are weakest, and here is the fix".
- Say "we" for the team and "the engineer" for the user, never "the user".
- Keep every claim checkable; judges can open the app and the testing report while scoring.

# PREPARATION
1. Hosted app in a **private window**, zoom 125%, hard refresh. Visit Corridor, Review, Km sections, Plan and About once so nothing
   loads slowly on camera.
2. Record the ingestion run first (about 25 minutes for the 4-minute clip), then everything else on the **full NH-352 result**.
3. Never show `.env`, tokens, or the Kaggle and AWS consoles. Capture at 1080p, move the cursor slowly, record audio separately if you can.
4. Upload to YouTube **Unlisted or Public**, title "Raasta: from a dashcam drive to a signed road-works plan (Rodic InfraAI Challenge
   2026)". Check in a private window that it plays without signing in and shows under 5:00.
