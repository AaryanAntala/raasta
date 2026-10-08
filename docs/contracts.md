# Artefact contracts

Generated from `src/raasta/core/contracts.py` by `make docs-contracts`. Do not edit by hand.
Column meaning follows PLAN.md §6; additions are recorded in `docs/decisions.md` (ADR-002).

Conventions: geometry in EPSG:4326 (column `geometry`, GeoParquet); chainage in metres from the
corridor start along the centreline; timestamps are timezone-aware UTC; JSON columns are strings.

## `images` (stage S01, `images.parquet`)

S01 `images`: candidate street-level images.

Key: `image_id`.

| Column | Type | Nullable |
|---|---|---|
| `image_id` | string | no |
| `source` | string | no |
| `sequence_id` | string | no |
| `captured_at` | timestamp[us, tz=UTC] | no |
| `lon` | double | no |
| `lat` | double | no |
| `heading_deg` | double | yes |
| `position_is_computed` | bool | no |
| `camera_type` | string | no |
| `fx` | double | yes |
| `fy` | double | yes |
| `cx` | double | yes |
| `cy` | double | yes |
| `k1` | double | yes |
| `k2` | double | yes |
| `width` | int64 | no |
| `height` | int64 | no |
| `make` | string | yes |
| `model` | string | yes |
| `quality_score` | double | yes |
| `local_path` | string | no |
| `sha256` | string | no |

## `images_qc` (stage S01, `images_qc.parquet`)

S01 `images_qc`: quality control and distance-bin selection.

Key: `image_id`.

| Column | Type | Nullable |
|---|---|---|
| `image_id` | string | no |
| `keep` | bool | no |
| `reason` | string | yes |
| `blur_var` | double | yes |
| `chainage_m` | double | yes |
| `offset_m` | double | yes |
| `heading_delta_deg` | double | yes |
| `bin_id` | int64 | yes |
| `is_night` | bool | no |

## `blur_log` (stage S02, `blur_log.parquet`)

S02 `blur_log`: privacy blurring log.

Key: `image_id`.

| Column | Type | Nullable |
|---|---|---|
| `image_id` | string | no |
| `n_faces` | int64 | no |
| `n_plates` | int64 | no |
| `blurred_path` | string | no |
| `model_version` | string | no |

## `detections` (stage S03, `detections.parquet`)

S03 `detections`: detector output in pixel coordinates.

Key: `det_id`.

| Column | Type | Nullable |
|---|---|---|
| `det_id` | string | no |
| `image_id` | string | no |
| `model` | string: A \| B | no |
| `class_id` | int64 | no |
| `class_name` | string | no |
| `score` | double | no |
| `x1` | double | no |
| `y1` | double | no |
| `x2` | double | no |
| `y2` | double | no |
| `model_version` | string | no |

## `crop_labels` (stage S03, `crop_labels.parquet`)

S03 `crop_labels`: crop classifier output (sign type/condition, drainage).

Key: none.

| Column | Type | Nullable |
|---|---|---|
| `det_id` | string | yes |
| `image_id` | string | no |
| `side` | string: L \| R | yes |
| `classifier` | string: C \| D \| E | no |
| `label` | string | no |
| `score` | double | no |

## `centreline` (stage S06, `centreline.geoparquet`)

S06 `centreline` (LineString): the corridor road centreline.

Key: `corridor_id`.
Geometry: LineString.

| Column | Type | Nullable |
|---|---|---|
| `corridor_id` | string | no |
| `length_m` | double | no |
| `osm_way_ids` | list<item: int64> | no |
| `carriageway_width_m` | double | no |
| `lanes` | int64 | yes |
| `maxspeed_kmh` | double | yes |
| `highway_class` | string | no |
| `width_profile` | string (JSON) | yes |
| `geometry` | WKB | no |

## `projections` (stage S04, `projections.parquet`)

S04 `projections`: ground projection of each detection.

Key: `det_id`.

| Column | Type | Nullable |
|---|---|---|
| `det_id` | string | no |
| `ground_x_m` | double | yes |
| `ground_z_m` | double | yes |
| `lon` | double | yes |
| `lat` | double | yes |
| `chainage_m` | double | yes |
| `offset_m` | double | yes |
| `side` | string: L \| R \| C | yes |
| `extent_m2` | double | yes |
| `extent_lo_m2` | double | yes |
| `extent_hi_m2` | double | yes |
| `along_m` | double | yes |
| `across_m` | double | yes |
| `range_m` | double | yes |
| `valid` | bool | no |
| `reason` | string | yes |
| `truncated` | bool | no |
| `calibration_ratio` | double | yes |

## `observations` (stage S05, `observations.geoparquet`)

S05 `observations` (Point): de-duplicated physical objects.

Key: `obs_id`.
Geometry: Point.

| Column | Type | Nullable |
|---|---|---|
| `obs_id` | string | no |
| `kind` | string: distress \| asset | no |
| `class_name` | string | no |
| `chainage_m` | double | no |
| `offset_m` | double | no |
| `side` | string: L \| R \| C | no |
| `extent_m2` | double | yes |
| `extent_lo_m2` | double | yes |
| `extent_hi_m2` | double | yes |
| `along_m` | double | yes |
| `across_m` | double | yes |
| `n_views` | int64 | no |
| `best_det_id` | string | no |
| `best_image_id` | string | no |
| `mean_score` | double | no |
| `sign_type` | string | yes |
| `condition` | string | yes |
| `condition_score` | double | yes |
| `geometry` | WKB | no |

## `segments` (stage S07, `segments.geoparquet`)

S07 `segments` (LineString slice of the centreline): 100 m segments.

Key: `segment_id`.
Geometry: LineString.

| Column | Type | Nullable |
|---|---|---|
| `segment_id` | string | no |
| `ch_start_m` | double | no |
| `ch_end_m` | double | no |
| `area_m2` | double | no |
| `imaged_area_m2` | double | no |
| `coverage_frac` | double | no |
| `assessable` | bool | no |
| `geometry` | WKB | no |

## `segment_distress` (stage S08, `segment_distress.parquet`)

S08 `segment_distress`: IRC:82 quantities and rating per segment.

Key: `segment_id`.

| Column | Type | Nullable |
|---|---|---|
| `segment_id` | string | no |
| `cracking_pct` | double | yes |
| `cracking_lo` | double | yes |
| `cracking_hi` | double | yes |
| `ravelling_pct` | double | yes |
| `ravelling_lo` | double | yes |
| `ravelling_hi` | double | yes |
| `potholes_pct` | double | yes |
| `potholes_lo` | double | yes |
| `potholes_hi` | double | yes |
| `patching_pct` | double | yes |
| `patching_lo` | double | yes |
| `patching_hi` | double | yes |
| `edge_break_m` | double | yes |
| `rating_params` | string (JSON) | no |
| `rating_irc_norm` | double | yes |
| `rating_irc_published` | double | yes |
| `rating_lo` | double | yes |
| `rating_hi` | double | yes |
| `band` | string: Poor \| Fair \| Good | yes |
| `n_params_assessed` | int64 | no |

## `segment_drainage` (stage S09, `segment_drainage.parquet`)

S09 `segment_drainage`: drainage state per segment and side.

Key: `segment_id`, `side`.

| Column | Type | Nullable |
|---|---|---|
| `segment_id` | string | no |
| `side` | string: L \| R | no |
| `state` | string: drain_clear \| drain_blocked \| no_drain_visible \| not_visible | no |
| `confidence` | double | no |
| `n_images` | int64 | no |
| `df_hdm4` | double | no |

## `forecast` (stage S10, `forecast.parquet`)

S10 `forecast`: rating forecast per segment and horizon (months).

Key: `segment_id`, `horizon_label`.

| Column | Type | Nullable |
|---|---|---|
| `segment_id` | string | no |
| `horizon_m` | int64 | no |
| `horizon_label` | string: 0 \| 3 \| 6 \| 12 \| monsoon_onset \| monsoon_end | no |
| `rating_p10` | double | no |
| `rating_p50` | double | no |
| `rating_p90` | double | no |
| `cracking_p50` | double | no |
| `ravelling_p50` | double | yes |
| `potholes_p50` | double | no |
| `p_below_2` | double | no |
| `p_below_1_1` | double | no |
| `t_eff_years` | double | no |

## `geometry_features` (stage S11, `geometry_features.geoparquet`)

S11 `geometry_features` (any geometry): curves, junctions, schools, bridges, ...

Key: `feature_id`.
Geometry: Point, LineString, Polygon, MultiPoint, MultiLineString, MultiPolygon.

| Column | Type | Nullable |
|---|---|---|
| `feature_id` | string | no |
| `type` | string: curve \| reverse_bend \| junction \| school \| bridge \| water \| level_crossing \| embankment | no |
| `ch_start_m` | double | no |
| `ch_end_m` | double | no |
| `side` | string: L \| R \| C | yes |
| `attrs` | string (JSON) | no |
| `geometry` | WKB | no |

## `requirements` (stage S12, `requirements.parquet`)

S12 `requirements`: what should exist, derived from rules and geometry.

Key: `req_id`.

| Column | Type | Nullable |
|---|---|---|
| `req_id` | string | no |
| `rule_id` | string | no |
| `feature_id` | string | no |
| `asset_type` | string: traffic_sign \| crash_barrier \| delineator \| marking \| pavement | no |
| `sign_type` | string | yes |
| `side` | string | no |
| `window_start_m` | double | no |
| `window_end_m` | double | no |
| `direction` | string | yes |
| `spacing_m` | double | yes |
| `expected_count` | int64 | yes |
| `criticality` | string: critical \| major \| advisory | no |
| `citation` | string | no |
| `rule_status` | string: verified \| provisional | no |

## `findings` (stage S13, `findings.parquet`)

S13 `findings`: typed compliance and condition findings with evidence.

Key: `finding_id`.

| Column | Type | Nullable |
|---|---|---|
| `finding_id` | string | no |
| `req_id` | string | yes |
| `obs_id` | string | yes |
| `rule_id` | string | yes |
| `asset_type` | string: traffic_sign \| crash_barrier \| delineator \| marking \| pavement | yes |
| `finding_type` | string: missing \| damaged \| faded \| obscured \| present_ok \| not_assessable \| distress | no |
| `criticality` | string: critical \| major \| advisory | yes |
| `chainage_m` | double | no |
| `evidence_image_ids` | list<item: string> | no |
| `matched_obs_id` | string | yes |
| `confidence` | double | yes |
| `citation` | string | yes |
| `rule_status` | string: verified \| provisional | yes |
| `detail` | string | yes |

## `interventions` (stage S14, `interventions.parquet`)

S14 `interventions`: candidate works with cost, benefit and cost of waiting.

Key: `iv_id`.

| Column | Type | Nullable |
|---|---|---|
| `iv_id` | string | no |
| `group_id` | string | yes |
| `target_type` | string: segment \| finding | no |
| `target_id` | string | no |
| `treatment_code` | string | no |
| `qty` | double | no |
| `unit` | string | no |
| `cost_inr` | double | no |
| `benefit_pav_inr` | double | no |
| `benefit_pav_lo` | double | no |
| `benefit_pav_hi` | double | no |
| `benefit_safety_inr` | double | no |
| `benefit_safety_lo` | double | no |
| `benefit_safety_hi` | double | no |
| `delay_cost_3m` | double | no |
| `delay_cost_3m_lo` | double | no |
| `delay_cost_3m_hi` | double | no |
| `delay_cost_6m` | double | no |
| `delay_cost_6m_lo` | double | no |
| `delay_cost_6m_hi` | double | no |
| `delay_cost_12m` | double | no |
| `delay_cost_12m_lo` | double | no |
| `delay_cost_12m_hi` | double | no |
| `trigger_month` | int64 | yes |
| `must_do` | bool | no |
| `rating_now` | double | yes |
| `conflicts_with` | list<item: string> | no |
| `rationale` | string | no |
| `citations` | list<item: string> | no |

## `interventions_monsoon` (stage S14, `interventions_monsoon.parquet`)

S14 `interventions`: candidate works with cost, benefit and cost of waiting.

Key: `iv_id`.

| Column | Type | Nullable |
|---|---|---|
| `iv_id` | string | no |
| `group_id` | string | yes |
| `target_type` | string: segment \| finding | no |
| `target_id` | string | no |
| `treatment_code` | string | no |
| `qty` | double | no |
| `unit` | string | no |
| `cost_inr` | double | no |
| `benefit_pav_inr` | double | no |
| `benefit_pav_lo` | double | no |
| `benefit_pav_hi` | double | no |
| `benefit_safety_inr` | double | no |
| `benefit_safety_lo` | double | no |
| `benefit_safety_hi` | double | no |
| `delay_cost_3m` | double | no |
| `delay_cost_3m_lo` | double | no |
| `delay_cost_3m_hi` | double | no |
| `delay_cost_6m` | double | no |
| `delay_cost_6m_lo` | double | no |
| `delay_cost_6m_hi` | double | no |
| `delay_cost_12m` | double | no |
| `delay_cost_12m_lo` | double | no |
| `delay_cost_12m_hi` | double | no |
| `trigger_month` | int64 | yes |
| `must_do` | bool | no |
| `rating_now` | double | yes |
| `conflicts_with` | list<item: string> | no |
| `rationale` | string | no |
| `citations` | list<item: string> | no |

## `monsoon_readiness` (stage S10, `monsoon_readiness.parquet`)

F15 `monsoon_readiness`: per-segment monsoon readiness and hotspots.

Key: `segment_id`.

| Column | Type | Nullable |
|---|---|---|
| `segment_id` | string | no |
| `p_below_2_monsoon_end` | double | yes |
| `drain_state_left` | string: drain_clear \| drain_blocked \| no_drain_visible \| not_visible | no |
| `drain_state_right` | string: drain_clear \| drain_blocked \| no_drain_visible \| not_visible | no |
| `hotspot` | bool | no |

## `resurvey` (stage S18, `resurvey.parquet`)

F16 `resurvey` (S18): stretches where the system is blind.

Key: `stretch_id`.

| Column | Type | Nullable |
|---|---|---|
| `stretch_id` | string | no |
| `ch_start_m` | double | no |
| `ch_end_m` | double | no |
| `length_m` | double | no |
| `reasons` | list<item: string> | no |
| `coverage_frac` | double | no |
| `n_critical_requirements_blocked` | int64 | no |
| `last_capture_date` | timestamp[us, tz=UTC] | yes |
| `recommended_action` | string | no |

## `plans` (stage S15, `plans.parquet`)

S15 `plans`: stored optimiser results.

Key: `plan_id`.

| Column | Type | Nullable |
|---|---|---|
| `plan_id` | string | no |
| `budget_inr` | double | no |
| `scenario` | string: standard \| pre_monsoon | no |
| `params` | string (JSON) | no |
| `selected_iv_ids` | list<item: string> | no |
| `totals` | string (JSON) | no |
| `deferred` | string (JSON) | no |
| `deferred_cost_of_waiting` | string (JSON) | no |
| `created_at` | timestamp[us, tz=UTC] | no |

## `frontier` (stage S15, `frontier.parquet`)

S15 `frontier`: benefit versus budget curve.

Key: `scenario`, `budget_inr`.

| Column | Type | Nullable |
|---|---|---|
| `scenario` | string: standard \| pre_monsoon | no |
| `budget_inr` | double | no |
| `cost_inr` | double | no |
| `benefit_p50` | double | no |
| `benefit_lo` | double | no |
| `benefit_hi` | double | no |
| `n_selected` | int64 | no |

## `sensitivity` (stage S15, `sensitivity.parquet`)

S15 `sensitivity`: plan robustness under alternate assumptions.

Key: `scenario`, `assumption`.

| Column | Type | Nullable |
|---|---|---|
| `scenario` | string: standard \| pre_monsoon | no |
| `assumption` | string | no |
| `jaccard` | double | no |
| `kendall_tau` | double | yes |
| `n_selected` | int64 | no |

