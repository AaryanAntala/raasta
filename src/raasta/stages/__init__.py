"""Pipeline stages. Each stage module defines a ``Stage`` subclass; register it in ``all_stages``."""

from __future__ import annotations

from raasta.core.run import StageRegistry
from raasta.core.stage import Stage
from raasta.stages.s01_ingest import Ingest
from raasta.stages.s02_blur import Blur
from raasta.stages.s03_detect import Detect
from raasta.stages.s04_projection import Projection
from raasta.stages.s05_observations import Observations
from raasta.stages.s06_centreline import Centreline
from raasta.stages.s07_segments import Segments
from raasta.stages.s08_health import Health
from raasta.stages.s09_drainage import Drainage
from raasta.stages.s10_forecast import Forecast
from raasta.stages.s11_geometry import GeometryFeatures
from raasta.stages.s12_requirements import Requirements
from raasta.stages.s13_findings import Findings
from raasta.stages.s14_interventions import Interventions
from raasta.stages.s15_plans import Plans
from raasta.stages.s18_resurvey import Resurvey


def all_stages() -> list[Stage]:
    """Every real stage, in no particular order (the registry sorts them into a DAG)."""
    return [
        Ingest(),
        Blur(),
        Detect(),
        Projection(),
        Observations(),
        Centreline(),
        Segments(),
        Health(),
        Drainage(),
        Forecast(),
        GeometryFeatures(),
        Requirements(),
        Findings(),
        Interventions(),
        Plans(),
        Resurvey(),
    ]


def build_registry() -> StageRegistry:
    return StageRegistry(all_stages())
