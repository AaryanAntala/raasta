# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users
Primary: a highway or PMC engineer at Rodic Consultants (or a client road authority) working at a desk on a laptop or large monitor. They review one corridor at a time, check what the AI found against the photo evidence, accept or reject each finding, choose works for a budget and sign off. They know IRC codes, chainage and strip charts; they do not know machine learning. When needs conflict, this user wins.
Secondary: the Rodic InfraAI Innovation Challenge 2026 jury, who see the same tool in a demo of under five minutes, and Rodic programme managers who read conclusions and budgets.

## Product Purpose
Raasta turns street-level imagery of a highway into: damage and roadside assets placed by chainage, an IRC:82-2015 condition rating per 100 m, an HDM-4 deterioration forecast with uncertainty, checks of what IRC:67 and IRC:119 require (signs at curves, junctions, schools, bridges) against what the photos show, costed works, and the best programme of works for a budget. Success: an engineer can go from a corridor survey to a signed, evidence-backed works list without a site walk for every item.

## Positioning
Most road-AI tools report what a camera saw. Raasta also reports what is absent that the codes require, places everything on chainage, forecasts deterioration with stated uncertainty, and optimises the budget, with every number traceable to a photo and an IRC clause. It is positioned as complementary to Rodic's existing programmes (OPRMC Bihar, BHAVYA, MSIDC, NMDC, NHAI work).

## Operating Context
Desk review of one corridor (proof of concept: NH-48 southbound, Gurugram to Manesar, 24.9 km, Mapillary imagery of 8 Aug 2025). Engineers think in chainage (km), 100 m segments, left/right side, and the strip chart. Outputs feed tender files and the engineer's sign-off; decisions are logged in a tamper-evident review log.

## Capabilities and Constraints
- Detected now: cracks, potholes, traffic signs and sign type, faded markings. Not yet detected and must show as "not assessable": ravelling, patching, edge break, crash barriers, delineators. Out of scope entirely: roughness (IRI), structural strength (FWD).
- Stretches without enough usable photos are "not rated", never shown as good.
- The AI never approves or rejects on its own; every output is a proposal until an engineer accepts it.
- Internal tags (`status`, `rule_status`, `licence_tier`, `source`) and words like provisional/verified/indicative never appear in the UI.
- Faces and number plates are blurred; only blurred images are served. Attribution required: Mapillary (CC BY-SA 4.0), OpenStreetMap (ODbL).
- Stack: React 19, Vite, TypeScript, MapLibre, FastAPI backend (existing `web/` and `src/raasta/api`).

## Brand Commitments
Name: Raasta (Hindi/Urdu for "road"). Built by Vorpix Technologies. No logo, colours or typeface exist yet; the design defines the identity. Indian English (lakh/crore, "prioritise").
Visual direction (chosen 2026-10-04 after three re-rolls): the category standard at full craft, a premium map-first SaaS look. The products it should sit alongside: Felt / Mapbox (map-first, clean floating panels), Palantir Foundry (dense, serious operational analysis) and Stripe Dashboard (clear numbers, polished). The user asked for real screen mockups over abstract direction cards.

## Evidence on Hand
Real NH-48 run: 2,514 usable photos (of 3,347 found), 249 segments (137 Good, 10 Fair, 102 not rated), 45 missing-sign findings (4 critical, 2 major, 39 advisory), budget frontier and works list. Model accuracy on public test sets only (Model A AP50 0.42, Model B signs 0.62, Classifier C accuracy 0.967); accuracy on NH-48 is not yet measured and must not be claimed. No customers, testimonials or field results exist.

## Product Principles
1. Evidence before conclusion: every number links to the photos and the clause behind it.
2. Say "can't tell" instead of guessing; absence of data is shown, never hidden.
3. The engineer decides; the tool proposes and records.
4. Speak the engineer's language: chainage, IRC clauses, strip chart, lakh and crore.
5. Uncertainty is shown as a range, not hidden behind a single number.

## Accessibility & Inclusion
Desktop first (1440 px and larger monitors), usable on a phone. WCAG AA contrast; condition colours must differ in lightness, not hue alone; full keyboard operation for the review queue.
