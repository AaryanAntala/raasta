# Bridge structural health monitoring (sensor data)

`src/raasta/shm/` reads a bridge's monitoring sensors (strain gauges, accelerometers, an inclinometer,
temperature). It learns how the bridge behaves while it is healthy, and raises an alarm when the bridge starts
carrying load differently. Each alarm names the sensors involved, and dead or erratic sensors are reported
separately. It is a separate module: it changes nothing in the road pipeline.

It answers the "structural health monitoring for bridges and viaducts" item of the problem statement for a bridge
that has sensors installed. The road survey's bridge screening (deck, approaches, barriers) and close-up defect
detection on inspection photos are separate layers, not built yet.

## Test data (both CC BY 4.0, usable commercially with attribution)

| Dataset | What it holds | Get it |
|---|---|---|
| **Vänersborg Bridge**, Sweden (railway bascule bridge) | 64 records around openings, 20 Feb to 11 Mar 2023, 200 Hz: 16 strain gauges, 5 accelerometers, inclinometer, air temperature. A crack formed in a counterweight truss member during the opening of 9 Mar 2023 23:45 UTC and was confirmed by inspection. | [Zenodo 8300495](https://zenodo.org/records/8300495) (`DiB.zip`, 552 MB) · paper: Leander et al., *Data in Brief* 51:109729 (2023) |
| **Route 345 Bridge** over Big Sucker Brook, NY, USA (steel stringer road bridge) | 30 accelerometers at 128 Hz during vehicle passes. Two healthy states and six imposed damages (bearing lifted 3 and 5 mm, diaphragm bolts removed in steps), 3 to 4 tests each, one day in June 2008. | [Zenodo 13737790](https://zenodo.org/records/13737790) (`Rt345Bridge.h5`, 907 MB); Whelan, Gangone, Janoyan |

Put them in `data/raw/shm/vanersborg/csv/` (unzipped) and `data/raw/shm/route345/`. Reading Route 345 needs h5py:
`uv run --with h5py ...`.

**Rejected:** the KW51 railway bridge set (Belgium, the best-known benchmark) is CC BY-NC-SA, non-commercial.

**Required attribution:** credit both datasets as above (CC BY 4.0) wherever their results are shown. Add them to
`docs/licences.md` when the module is wired into the application.

**Data problem found in Route 345:** its strain group is byte-for-byte the same in all 8 states (checked by
hashing), so it carries no information about damage. Only the acceleration is read.

## How it works
1. **Events.** For a movable bridge, each opening is one event. The inclinometer does not rest at 0°
   (Vänersborg's reads about -1.05°), so angles are measured from each record's own resting reading. For a road
   bridge, each test or vehicle pass is one event.
2. **Load-sharing signature.** For each gauge, the change in strain from the closed position at each 5° angle
   band, while raising and while lowering. The temperature trap: the gauges' resting levels drift with the
   weather (SG9 rests anywhere between 662 and 717 µm/m), while the change on opening stays within a few µm/m.
   Measuring from the closed position just before each opening cancels the drift.
3. **Load factor.** For each gauge and direction, one number: how this opening's signature compares with the
   healthy one (1.05 = carries 5 % more).
4. **Vibration** (road bridges), vertical and sideways:
   - the main resonance frequency;
   - the shape of that vibration across the accelerometers;
   - **neighbour ratios**: how strongly a sensor vibrates relative to the one on the neighbouring girder at the
     same section, in three frequency bands (5-15, 15-30, 30-50 Hz). The cross-beams that tie girders together
     set this ratio, and dividing one sensor by the other cancels the size of the passing vehicle.
5. **Known causes removed (covariates).** A number such as air temperature is removed with a robust straight line
   learnt on healthy events. A category such as vehicle class, lane or test-truck position is compared within its
   own category, like with like. A category the healthy period never saw is not judged.
6. **Bridge-wide patterns removed.** On healthy openings, SG9, SG10 and their neighbours sometimes all carry a
   few per cent more together (wind, counterweight balance, friction). A crack instead moves load *from* one
   member *to* another. The main patterns of the healthy period (principal components, learnt with extreme
   values capped) are projected out, and only what they cannot explain is judged.
7. **Score and threshold.** The residual is measured in units of its spread on healthy events, each left out in
   turn. A gauge must have changed both while raising and while lowering; a neighbour ratio may change in any one
   frequency band. The threshold is 1.5 × the 90th percentile of healthy scores (never below 6), set from the
   healthy period alone.
8. **Alarm** when the same sensor is unusual in 2 events in a row.
9. **Naming.** The alarm names the members that explain the change, by reconstruction (Alcala and Qin, 2009):
   for each sensor, how much of the anomaly disappears if only that sensor may take any value. Sensors explaining
   at least a quarter of what the top one does are named. The simpler "largest leftover per sensor" named the
   wrong member: removing the healthy patterns moves part of a one-member change onto correlated members.
10. **Sensor checks.**
    - A flat or mostly missing channel is a *sensor fault*, reported apart from structural alarms. A dead sensor
      otherwise looks like "this part stopped moving".
    - A gauge that jumps about within the healthy period is *set aside* as erratic.
11. **What the monitor can see.** Every report states:
    - how many healthy events and sessions it learnt from, over how many hours, and over what temperature range;
    - the smallest change each sensor could flag;
    - warnings when the healthy period is too narrow: fewer than 5 sessions; healthy sessions differing by more
      than the alarm threshold; events outside the healthy temperature range.

## Results (21 Oct 2026)

**Vänersborg** (healthy period: the 29 openings before 1 March; tested on everything after):

| | Result |
|---|---|
| Healthy openings after the training period | 28: **no alarm**, but 5 single openings were flagged, scoring 6 to 11. The cracked openings score about 10.5, so **score alone does not separate them; repetition does**: the crack's change appears in every opening after it, while no healthy oddity came twice in a row. 4 of the 5 happened between 06:25 and 08:35 UTC. Correcting for air temperature changed nothing, so sun on the truss (not measured) is the likelier cause. The report itself warns that healthy sessions differ by more than the threshold at SG10, SG9, SG8 and SG5. |
| Fracture | **alarm at 10 Mar 17:37, 18 h after the crack formed** (third opening counted from the fracture). The opening after the fracture is already flagged; the fracture opening itself is not, since the crack formed partway through it. |
| Alarm text | "SG10 carries less load at 50-75° of opening, -21 µm/m (-6.6 % lowering, -5.0 % raising); SG9 carries more load at 50-75° of opening, +23 µm/m (+5.0 %, +3.6 %). Inspect the members at SG10, SG9 (counterweight truss)." SG9 and SG10 are the gauges by the cracked member. |
| What it could see | smallest flaggable change: SG9 2.6 %, SG10 4.0 % of the load each carries. The crack moved 5 to 6.6 %. |
| Sensors | SG11 and SG13 set aside as erratic; SG12 reported as a fault (no output in 41 of 64 openings) |
| Robustness | over 54 combinations of three settings and three healthy-period lengths: detected in 54, a false alarm in 0 |

**Route 345** (healthy: the 6 baseline tests; one event per 90 s test):

| Damage (cumulative: bolts removed earlier stay out) | Alarm | Where it points |
|---|---|---|
| none (6 healthy tests) | **0 of 6 flagged** | – |
| 1: bearing of girder 5 lifted 3 mm (at 0 m) | yes | girders 4-5 at 3.9 m: the right girder, one sensor section (1.96 m apart) from the bearing |
| 2: the same bearing lifted 5 mm | yes | girders 2-4 at 9.8 m: **wrong place** |
| 3: 4 of 6 bolts out, cross-beam of girders 4-5 at 6.86 m | **no** (1 of 3 tests flagged) | – |
| 4: all 6 bolts out there | yes | girders 4-5 at 5.9-7.8 m: **right place** |
| 5: all bolts out, cross-beam of girders 2-3 at 6.86 m | yes | girders 2-3 at 7.8 m: **right place** |
| 6: all bolts out, end cross-beam of girders 2-3 | yes | girders 2-3 at 5.9-7.8 m (still damage 5's place): **wrong place** |

**Route 345, in numbers:**
- healthy tests flagged: 0 of 6;
- damaged tests flagged: 16 of 19 (84 %, 95 % range 62-94 %);
- damage cases alarmed: 5 of 6;
- alarms at the right place: 2 of 5, or 3 of 5 counting one sensor section away.

Its report warns: "The healthy period has only 2 session(s) over 0.9 h: how much a healthy bridge varies from one
day or one load to the next is barely known."

**How Route 345 went from 0 to 5 of 6, and what did not work:**

| Step | Why | Result |
|---|---|---|
| First version: main resonance and its shape, vertical only | – | 0 of 6 damage cases alarmed |
| Neighbour ratios and the sideways direction, chosen from how the bridge is built, run once | cross-beams set how girders share vibration | 1 of 6, at the wrong place |
| Diagnosis | a classifier told the answer separates damage 2-6 at 100 %, so the information is in the data | – |
| **Logic error fixed**: the rule "changed both while raising and while lowering" had also been applied across the three frequency bands of a neighbour ratio, so a pair counted only if all three bands changed | damage can show in one band | **5 of 6 alarmed**, healthy still 0 of 6 |
| Free vibration after each vehicle leaves, so the vehicle's weight and lane drop out; run once | physically right | **worse** (0 of 6): windows of about 2.4 s are too short for stable features. Kept as an option (`free=True`), off |
| Naming by reconstruction | the plain leftover named the wrong member in a test with known damage | localisation as in the table above |

## What the results do and do not show
- **Small data.**
  - Vänersborg has one real fracture. Route 345 has 6 healthy tests from 2 sessions on one day, and its damage
    cases build on each other, so a later alarm can partly reflect an earlier damage.
  - The method was shaped while looking at these datasets. Each change was justified from physics or found as
    a logic error, and evaluated once, but the numbers are still optimistic.
  - Proving the method needs a monitored bridge with weeks of healthy data and a known event.
- **Repetition carries the decision on Vänersborg.** Single healthy openings can score as high as cracked ones,
  so two odd openings in a row would raise a false alarm.
- **Placement is weaker than detection.** On Route 345, 5 of 6 damage cases raised an alarm but only 2 to 3 of 5
  pointed at the right place.
- **Trade-off of removing healthy patterns.** A change that looks exactly like a pattern seen while healthy (for
  example a weather effect) is absorbed. A temperature effect seen while healthy is handled whether or not
  temperature is given as a covariate; damage on top of it is still found (tested).
- **What this means for an Indian bridge:** strain gauges on the critical members found and placed the real
  crack; vibration found most imposed damages but placed them less well. Use both, with strain where it matters.

## What to collect on an Indian bridge
- **Strain gauges** on the members whose failure matters (load path, fracture-critical members, bearings), plus
  accelerometers on neighbouring girders at a few sections.
- **A healthy period of weeks across seasons**, at least 5 sessions and ideally a monsoon and a summer. The
  monitor warns when the healthy period is narrower than that.
- **The load:**
  - for a road bridge, the vehicle class and lane (weigh-in-motion or a camera), or a known test truck;
  - for a movable bridge, the opening angle.
  The monitor then compares like with like (covariates).
- **Air temperature and, if possible, steel temperature or sun.** Vänersborg's morning flags were not explained
  by air temperature.
- **A log of events:** maintenance, repairs, sensor changes, inspections. A repair looks exactly like damage to
  the monitor.
- **Sensor positions and directions** in the bridge's own axes, so neighbours are paired and alarms are placed.

## Running it
```bash
uv run python -m raasta.shm vanersborg --folder data/raw/shm/vanersborg/csv --healthy-until 2023-03-01
uv run --with h5py python -m raasta.shm route345 --file data/raw/shm/route345/Rt345Bridge.h5
```
Output:
- `data/shm/<dataset>/<dataset>_events.csv`: every event, with its score, flag, alarm, sensors and explanation;
- `<dataset>.json`: alarms, sensor faults, sensors set aside, *what the monitor can see*, covariates, threshold
  and metrics.

The command also prints the alarms, sensor faults and limits.

Tests: `tests/shm/`:
- a simulated bascule bridge: temperature drift, bridge-wide variation, a crack moving load between two gauges,
  a change in one direction only, an erratic gauge, a dead gauge, a weather effect with damage on top, lanes
  as a category;
- a simulated deck for vibration;
- neighbour pairing and a change in one frequency band;
- the detectability report;
- the dataset readers;
- the two real datasets, marked slow and skipped when the data is not downloaded.

## In the app: any bridge's sensor table

The "Bridge monitoring (sensors)" page (`#/monitor`, `POST /monitor/analyse`) takes a CSV with one row per event
(`raasta.shm.upload`).
- **Columns:**
  - `time` (optional);
  - `healthy` (optional: 1 for events from the healthy bridge; otherwise the first rows are used);
  - `temperature` (optional, a covariate);
  - one column per sensor reading, with any names.
- **Plain readings** are taken as shares of the event's load, so the load cancels. The healthy-pattern removal is
  then switched off: shares already remove the common load. On simulated tables a gauge losing 15 % of its share
  was found and named in 10 of 10 tables, 0 of 10 false alarms; a 7 % change was not found.
- **Columns already in the monitor's feature names** (`strain|SG1|raise|60`, `shape|A05y`, ...) keep the full
  method. Uploading the Vänersborg feature table gives the same alarm as the full run (10 March 17:37, SG10 and SG9).
- **Healthy period:** the table's `healthy` column, else the first third; or, on the page, the first N rows, a date
  range (`healthy_from`, `healthy_to`), or a stretch dragged across the chart (`healthy_rows`, first:last counted
  from 0 in time order).
- **What the page shows:** the score of each event over time (click an event, or an alarm's "show this event"),
  the sensors that moved at that event as a bar chart, a heat map of every sensor at every event (the 24 that moved
  most; click a cell to open that event), and CSV downloads of the event scores and the per-sensor scores.
- **Samples** to try are in `web/public/features/samples/`; nothing runs until "Analyse" is pressed.

## Wiring it in later
- **Input:** any logger's export becomes `Record`s (channels with kind, unit, location, position and axis). Each
  new bridge needs one reader and one channel list.
- **In Raasta:** OpenStreetMap already gives every bridge a chainage range (stage S11). A monitored bridge would
  get a sensor configuration linked to that bridge. Its alarms, sensor faults and limits would show on the
  bridge's card and the strip chart.
- **Next layer:** close-up defect detection on inspection or drone photos, training on SDNET2018 (CC BY 4.0).
