# Raasta: Video Script

## 1. Introduction

Somewhere on a highway right now, a curve has no warning sign, and a crack is quietly becoming a pothole. India recorded one lakh seventy-seven thousand road deaths in 2024, over a third on National Highways, and crash audits keep finding the same cause: something missing. A sign, a marking, a barrier. This is Raasta. From one dashcam drive, it tells you what is wrong, what is missing, what will fail next, and what to fix with your budget.

## 2. Ingestion

Here is what happens when a video goes in. The input is just a dashcam video and its GPS track. Raasta cuts a frame every few metres, matches the GPS to OpenStreetMap to find the road, and blurs every face, number plate and vehicle before anything is stored. YOLO detectors, started from a COCO model and trained on open data, then look for cracks, potholes, signs and barriers: twenty-four thousand road images from six countries, twenty-nine thousand sign boxes with a second model naming sixteen Indian sign types, and Mapillary's labels of Indian highways. Each detection is projected onto the road by chainage, and then the engineering begins.

## 3. The NH-352 corridor

This is a real drive on NH-352 near Rohtak: thirty kilometres, fifteen hundred frames. Every hundred metres is rated under IRC:82, the Indian code, from the crack and pothole area measured. Two hundred and ninety-eight stretches rate Good, five Fair. The road is in decent shape, and the system says so. Beside it is what needs attention: six critical missing curve signs and sixty-five road-surface findings. Click any stretch for its rating as a range, its photographs, and a three, six and twelve-month forecast from published HDM-4 relationships, so you see what looks fine today but will not be by next March.

## 4. Register: distress and assets

The register is everything Raasta saw, placed on the road: twelve hundred items, each with its position, size, confidence and photograph. But detection is half the job. Raasta also checks what should be here under IRC:67 and 119, and is not. That is how it found six curves with no warning sign, each with the clause, the photograph and the chainage. When it cannot see, it says not assessable, never fine. We checked ourselves by eye: barriers sixteen of sixteen, alligator cracking sixteen of sixteen, potholes eight of eight. Signs and faded markings are about half, our weakest class, so findings stay proposals for an engineer.

## 5. Reports and sign-off

Nothing here is decided by a model. The engineer accepts, corrects or rejects each finding, saved with name and time. A plan can be signed only once every critical finding has a decision, and every step goes into a tamper-evident hash chain. It all exports as CSV and an API.

## 6. Changes between surveys

Changes between surveys compares two drives of the same road. A stretch counts as changed only when the ratings' ranges do not overlap, and it warns when a different camera could explain the difference. Over time, it shows whether the money is working.

## 7. Plan works

Finally, Plan works turns all of it into a decision. Enter your budget, say twenty-five lakh, and an exact optimiser picks the works with the most benefit: a hundred and seventeen works, forty-two assets fixed, seven kilometres treated, a benefit of about one point eight crore, as a range. It shows what is deferred and what waiting costs.

## 8. Conclusion

All of this, from one drive. Every engineer decision is a labelled example, so using Raasta is how Raasta improves. On patrol vehicles already covering the network, this becomes continuous condition data at almost no marginal cost, ready for Rodic's monitoring and defect management work. Do not take our word for it: the link is live, with no login, so upload your own road. This is Raasta, by Aaryan Antalam, Unnath, Ramya and Krishna, of Vorpix Technologies. Thank you.
