"""Pieces shared by the normal chart panels (lib/report_data.py) and the compare-mode
panels (lib/compare_panels.py): the ChartPanel record, the money aggregate wrapper and
a few ranking helpers. Pure -- no `streamlit` import. Lives apart from report_data so
the two builders can both depend on it without importing each other.
"""

from dataclasses import dataclass, replace

import pandas as pd
import plotly.graph_objects as go

from lib.aggregate import Aggregate, Coverage, aggregate, top_n
from lib.filters import FilterState
from lib.models import PHASE_ORDER
from lib.money import MoneyMetric
from lib.stages import StageGroups

TOP_N = 10
TOP_COMPANIES_IN_GRID = 15
MIN_DISCLOSED_PER_CELL = 3  # a median of 1-2 deals is an anecdote, not a market level
MIN_DEALS_FOR_FINDING = 5  # findings compare years/technologies only when each has this many deals
STAGE_COL = "stage"


@dataclass(frozen=True)
class ChartPanel:
    key: str
    title: str
    finding: str
    figure: go.Figure
    coverage: Coverage | None  # None for count-only charts -- always fully covered
    export_sheets: dict[str, pd.DataFrame]
    export_filename: str
    note: str | None = None  # extra caption under the chart (e.g. what was left out and why)
    # compare mode: one money-coverage line per group, e.g. ("2025", Coverage(...))
    group_coverage: tuple[tuple[str, Coverage], ...] = ()


def money_aggregate(
    df: pd.DataFrame, by: str, metric: MoneyMetric, filters: FilterState,
    year_col: str | None = None,
) -> Aggregate:
    """`metric` grouped by `by` (and `year_col`). Undisclosed (None) values are dropped by
    lib.aggregate -- never imputed as 0 -- and the coverage note is worded for the
    chosen column ("no disclosed upfront", not always "no disclosed value").
    """
    result = aggregate(
        df, by=by, measure=metric.measure, value_col=metric.value_col, year_col=year_col,
        exclude_mega=filters.exclude_mega_deals,
    )
    return Aggregate(frame=result.frame, coverage=replace(result.coverage, subject=metric.subject))


def money_sheet(metric: MoneyMetric) -> str:
    return f"{metric.label} ($M)"


def time_grain(filters: FilterState) -> tuple[str, str]:
    """(column, label) the trend charts bucket by: per chosen quarter when quarters
    are filtered, otherwise per year."""
    return ("period", "Quarter") if filters.periods else ("year", "Year")


def phase_counts(df: pd.DataFrame) -> Aggregate:
    """Deal count per phase; a missing phase counts as "Unspecified" -- never dropped."""
    working = df.assign(phase=df["phase"].fillna("Unspecified")) if "phase" in df else df
    return aggregate(working, by="phase", measure="count")


def stage_ranges(stages: StageGroups) -> dict[str, str]:
    return {label: stages.describe(label) for label, _ in stages.groups}


def phase_table(counts: Aggregate, stages: StageGroups) -> pd.DataFrame:
    """Phase, stage, deal count and % of deals, in PHASE_ORDER (Unspecified last)."""
    frame = counts.frame.rename(columns={"phase": "Phase", "value": "Deal count"}).copy()
    total = frame["Deal count"].sum()
    frame["Stage"] = frame["Phase"].map(stages.stage_of)
    frame["% of deals"] = (frame["Deal count"] / total * 100).round(1) if total else 0.0
    rank = {phase: i for i, phase in enumerate(PHASE_ORDER)}
    frame = frame.sort_values("Phase", key=lambda col: col.map(lambda p: rank.get(p, len(rank))))
    return frame[["Phase", "Stage", "Deal count", "% of deals"]].reset_index(drop=True)


def top_technologies(df: pd.DataFrame) -> list[str]:
    """Top technologies by deal count, largest first -- the same rule as the Technology chart."""
    ranked = top_n(aggregate(df, by="technologies", measure="count"), n=TOP_N)
    return ranked.frame["technologies"].tolist()
