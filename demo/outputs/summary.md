# Demo results

Run 2026-10-22 23:49. Explained in `demo/README.md`.

## 1. Works verification

Simulated works on the real NH-48 survey (right answer known):

| draw | claims | judged | right | wrong | not assessable |
|---|---|---|---|---|---|
| seed 7 | 40 | 40 | 40 | 0 | 0 |
| seed 11 | 40 | 40 | 40 | 0 | 0 |
| seed 23 | 40 | 40 | 40 | 0 | 0 |

Survey compared with itself (nothing done): {'done': 0, 'partly_done': 0, 'not_done': 65, 'already_present': 0, 'not_assessable': 87}

Real pair August 2025 to March 2026: {'done': 1, 'partly_done': 0, 'not_done': 0, 'already_present': 0, 'not_assessable': 151}

- warning: 121 works lie off the road the later survey followed.
- warning: Different cameras (GoPro HERO13 Black, 1920x1080; video, 1920x994): 15 works on cracks, potholes or markings were not judged.
- done: BARRIER_INSTALL: 25-25 m of crash barrier seen of 25 m claimed. The earlier survey saw none here: check its photos first, because something it missed looks the same as new work.

## 2. Bridge monitoring

Vänersborg: 28 healthy openings tested, 0 false alarms (5 single openings flagged, none twice in a row). Crack detected: True, 17.9 h after it formed, at SG10, SG9.

Alarm: SG10 carries less load at 50-75° of opening, -21 µm/m (-6.6% lower, -5.0% raise); SG9 carries more load at 50-75° of opening, +23 µm/m (+5.0% lower, +3.6% raise)

Sensor faults: ['SG12']; set aside as erratic: ['SG11', 'SG13']

Route 345: healthy tests flagged 0 of 6; damage cases alarmed 5 of 6.

- damage_1: Damage 1 - Upward displacement of eastmost rocker bearing by approximately 3 mm | flagged 3 of 3 | alarm True
- damage_2: Damage 2 - Upward displacement of eastmost rocker bearing by approximately 5 mm | flagged 3 of 3 | alarm True
- damage_3: Damage 3 - Removal of 4 of 6 bolts from intermediate diaphragm between stringers 4 and 5 at stringer 4 | flagged 1 of 3 | alarm False
- damage_4: Damage 4 - Removal of all 6 bolts from intermediate diaphragm between stringers 4 and 5 at stringer 4 | flagged 2 of 3 | alarm True
- damage_5: Damage 5 - Removal of all 6 bolts from intermediate diaphragm between stringers 2 and 3 at stringer 3 | flagged 3 of 3 | alarm True
- damage_6: Damage 6 - Removal of all 6 bolts from end diaphragm between stringers 2 and 3 at stringer 3 | flagged 4 of 4 | alarm True

## 3. Tunnel lighting

Lamps found on 69 hand-checked photos (355 lit lamps, 12 tunnels):

| method | found | false alarms | recall | precision | F1 |
|---|---|---|---|---|---|
| Trained detector + lit-lamp checks | 281/355 | 89 | 0.792 | 0.759 | 0.775 |
| Mapillary's own street-light boxes | 225/355 | 48 | 0.634 | 0.824 | 0.717 |
| Trained detector alone (score >= 0.2) | 280/355 | 274 | 0.789 | 0.505 | 0.616 |
| Bright spots (score >= 0.99) | 232/355 | 1417 | 0.654 | 0.141 | 0.232 |

Lamps out, single photos: 35 of 68 photos usable, 5 missing lamps reported, 0 of them on a lamp that is lit.

Eidet drive: 225 photos (207 usable), lamp spacing 6.21 m, 132 lit lamps over 806 m, 0 lamps reported out, 2 single-photo calls set aside.

Lamps switched off along the drive: found 14 of 15; other lamps wrongly reported out: 0.
