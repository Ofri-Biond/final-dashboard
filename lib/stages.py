"""Development-stage buckets ("Early stage" / "Late stage") built on top of the
canonical phases in lib.models.PHASE_ORDER. The grouping lives in
config/settings.yaml (`stage_groups`) so Biond can move a phase between buckets
without a code change. Pure -- no `streamlit` import -- so the chart builders, the
report and the tests share one definition.

Config problems never break the dashboard: anything unusable is logged and the
confirmed defaults (Early = Discovery..Phase 1/2, Late = Phase 2 onward) apply.
"""

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

from lib.models import PHASE_ORDER

logger = logging.getLogger(__name__)

UNSPECIFIED_STAGE = "Unspecified"
_UNSPECIFIED_PHASE = "Unspecified"
_SETTINGS_PATH = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"
_CONFIG_KEY = "stage_groups"


@dataclass(frozen=True)
class StageGroups:
    """Ordered (stage label, phases) pairs. Any phase not listed -- including
    "Unspecified" and a missing phase -- belongs to UNSPECIFIED_STAGE."""

    groups: tuple[tuple[str, tuple[str, ...]], ...]

    def stage_of(self, phase: object) -> str:
        for label, phases in self.groups:
            if phase in phases:
                return label
        return UNSPECIFIED_STAGE

    @property
    def labels(self) -> list[str]:
        """Stage labels in display order, "Unspecified" always last."""
        return [label for label, _ in self.groups] + [UNSPECIFIED_STAGE]

    def phases_in(self, stage: str) -> tuple[str, ...]:
        return next((phases for label, phases in self.groups if label == stage), ())

    def describe(self, stage: str) -> str:
        """Phase range for captions, e.g. "Discovery–Phase 1/2" (in PHASE_ORDER)."""
        phases = sorted(self.phases_in(stage), key=PHASE_ORDER.index)
        if not phases:
            return ""
        return phases[0] if len(phases) == 1 else f"{phases[0]}–{phases[-1]}"


DEFAULT_STAGE_GROUPS = StageGroups(
    groups=(
        ("Early stage", ("Discovery", "Preclinical", "IND", "Phase 1", "Phase 1/2")),
        (
            "Late stage",
            ("Phase 2", "Phase 2/3", "Phase 3", "Submitted", "Approved", "Marketed"),
        ),
    )
)


def parse_stage_groups(raw: object) -> StageGroups:
    """Validate the `stage_groups` config value. Never raises: an unusable value
    falls back to DEFAULT_STAGE_GROUPS with a logged warning; an unknown phase name
    is dropped (warned) rather than rejecting the whole config."""
    if raw is None:
        return DEFAULT_STAGE_GROUPS
    if not isinstance(raw, dict) or not raw:
        logger.warning("stage_groups must be a non-empty mapping; using defaults")
        return DEFAULT_STAGE_GROUPS

    groups: list[tuple[str, tuple[str, ...]]] = []
    seen: set[str] = set()
    for label, phases in raw.items():
        if not isinstance(label, str) or not label.strip() or not isinstance(phases, list):
            logger.warning("stage_groups entry %r is malformed; using defaults", label)
            return DEFAULT_STAGE_GROUPS
        label = label.strip()
        if label == UNSPECIFIED_STAGE:
            logger.warning("stage_groups can't redefine %r; ignoring it", UNSPECIFIED_STAGE)
            continue
        kept: list[str] = []
        for phase in phases:
            if phase == _UNSPECIFIED_PHASE:
                continue  # always its own bucket
            if phase not in PHASE_ORDER:
                logger.warning("stage_groups: unknown phase %r under %r; ignoring it", phase, label)
                continue
            if phase in seen:
                logger.warning("stage_groups: phase %r is in two groups; using defaults", phase)
                return DEFAULT_STAGE_GROUPS
            seen.add(phase)
            kept.append(phase)
        if kept:
            groups.append((label, tuple(kept)))

    if not groups:
        logger.warning("stage_groups has no usable groups; using defaults")
        return DEFAULT_STAGE_GROUPS
    return StageGroups(groups=tuple(groups))


@lru_cache(maxsize=1)
def load_stage_groups() -> StageGroups:
    """Stage groups from config/settings.yaml (read once per process)."""
    try:
        with open(_SETTINGS_PATH) as f:
            config = yaml.safe_load(f) or {}
    except Exception:
        logger.exception("Couldn't read stage_groups from %s; using defaults", _SETTINGS_PATH)
        return DEFAULT_STAGE_GROUPS
    if not isinstance(config, dict):
        logger.warning("settings.yaml is not a mapping; using default stage groups")
        return DEFAULT_STAGE_GROUPS
    return parse_stage_groups(config.get(_CONFIG_KEY))


def add_stage_column(df: pd.DataFrame, stages: StageGroups, col: str = "stage") -> pd.DataFrame:
    """Copy of `df` with `col` = the stage of each deal's phase (missing -> Unspecified)."""
    out = df.copy()
    out[col] = out["phase"].map(stages.stage_of) if "phase" in out.columns else UNSPECIFIED_STAGE
    return out
