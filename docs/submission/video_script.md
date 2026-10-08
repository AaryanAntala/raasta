# Demo video script (under 5 minutes, form item 11)

**Story:** one dashcam drive becomes a ranked, costed, evidence-backed and signed-off works list. Raasta is the road-network module
for Rodic's Visual Monitoring and Defect Management agents: it takes a drive (the kind a network survey vehicle records) and
returns the defect register, the safety-asset gaps, the budget decision and the tamper-evident trail.

Aim for 4 min 40 s. Screen capture of the live application, voice-over, cursor slow. Use the **NH-352 Rohtak** result (30.2 km, 1,548
frames, 303 rated stretches): it is the corridor where the detectors did best in our own human audit. Every number below was read
from that result on 8 October; re-check them on screen before recording.

**0:00 to 0:25, why.** "Rodic keeps thousands of kilometres of road in contract. Inspections are by visit and by quarter, so a missing
curve sign or a failing stretch is found late, and the money follows the loudest complaint. Raasta turns an ordinary dashcam drive into a
decision: where to go first, what to fix, what it costs, and who signed it off."

**0:25 to 1:00, input.** Start screen (nothing open). Click "Add a video"; show the form (video and GPX), say what happens: frames every few
metres, road found in OpenStreetMap from the GPS alone, faces and plates blurred, same pipeline as any corridor. Do not wait for it:
"A 30 km drive takes minutes per km on a laptop CPU; here is the finished one." Go back, open NH-352 from "Previous results".

**1:00 to 1:50, what is wrong with the road.** Corridor map coloured by IRC:82 band; "298 of 303 stretches rate Good, 5 Fair: the road is
in decent shape, and Raasta says so." Open "Review findings", filter Major: pothole and Fair-band cracking findings, each with the photos,
the plain-language account and the IRC:82 Table 5.1 band. Open one: "9 stretches of cracking in the Fair band, 6 potholes; below the Fair
band the cracking is still listed as advisory so that nothing the photos show is hidden."

**1:50 to 2:30, what is missing.** Review, filter Critical: "curve warning sign not found" at km 9.2, 10.3, 10.5, 11.4, 23.0, 23.7. Open km 10.29:
photos, the IRC:67 clause, confidence. Accept one, Correct one with a note. Say: "The system proposes, the engineer decides; every decision is
saved with a name and time." Show a stretch the system could not see: "not assessable, never guessed."

**2:30 to 3:05, where to go first.** Open "Km sections": the road in 5 km blocks, worst first: km 10 to 15 has 3 critical missing assets,
4 major surface findings and about 66 lakh of candidate works. "This is the page a project director sends a team with, and with Rodic's
package list a block becomes a contractor scorecard." Click Download CSV.

**3:05 to 3:50, the budget decision.** "Plan works": move the budget slider; the optimiser picks the works with the largest benefit, shows
the saving range, and the cost of waiting for what it does not fund; switch to the pre-monsoon scenario. Click "Sign off this plan",
then Reports: the signed report with the plan fingerprint.

**3:50 to 4:10, audit trail and platform fit.** Show the audit log (hash-chained entries). "Exports are CSV and an API: findings,
register, segments, work orders, sections. It slots behind the NCR register and contractor scorecard Rodic already runs."

**4:10 to 4:50, why you can trust it.** Open About: "Our own human audit, misses included. On NH-352 barriers 16 of 16, alligator
cracks 16 of 16, potholes 8 of 8, signs 8 of 15, faded markings 9 of 16. Of 40 'missing asset' findings, 23 were right; about six in ten, so
they stay proposals for an engineer. We use what works, fix what does not, and say what we cannot do." Close: "Complementary to Rodic's
own detection work: it adds the what-is-absent check, the forecast, the budget decision and the audit trail." Give the URL.

## Before recording
- Hard refresh the app; start from the blank start screen; use a private window so earlier reviews are not in the session.
- Open Review, Plan, Km sections once beforehand so nothing loads slowly on camera.
- Do not show the upload running to the end; show the form and a finished result.
- Never show the `.env` file, tokens, or the Kaggle and AWS consoles.
