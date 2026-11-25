"""Chart-panel construction shared by the live dashboard (components/sections.py)
and the downloadable report (lib/report.py): the same lib.aggregate/lib.findings/
components.charts calls, computed once so the two renderers can never disagree
about a chart's data. Pure -- no `streamlit` import.
"""

from dataclasses import dataclass, replace

import pandas as pd
import plotly.graph_objects as go

from assets import theme
from components import charts
from lib.aggregate import Aggregate, Coverage, aggregate, share, top_n
from lib.filters import FilterState, apply_filters
from lib.findings import (
    concentration_finding,
    leader_finding,
    mix_finding,
    trend_finding,
)
from lib.money import MoneyMetric, money_metric

_TOP_N = 10
_TOP_COMPANIES_IN_GRID = 15


@dataclass(frozen=True)
class ChartPanel:
    key: str
    title: str
    finding: str
    figure: go.Figure
    coverage: Coverage | None  # None for count-only charts -- always fully covered
    export_sheets: dict[str, pd.DataFrame]
    export_filename: str


def _money_aggregate(
    df: pd.DataFrame, by: str, metric: MoneyMetric, filters: FilterState
) -> Aggregate:
    """`metric` grouped by `by`. Undisclosed (None) values are dropped by
    lib.aggregate -- never imputed as 0 -- and the coverage note is worded for the
    chosen column ("no disclosed upfront", not always "no disclosed value").
    """
    result = aggregate(
        df, by=by, measure=metric.measure, value_col=metric.value_col,
        exclude_mega=filters.exclude_mega_deals,
    )
    return Aggregate(frame=result.frame, coverage=replace(result.coverage, subject=metric.subject))


def _money_sheet(metric: MoneyMetric) -> str:
    return f"{metric.label} ($M)"


def _time_grain(filters: FilterState) -> tuple[str, str]:
    """(column, label) the trend charts bucket by: per chosen quarter when quarters
    are filtered, otherwise per year."""
    return ("period", "Quarter") if filters.periods else ("year", "Year")


def _trend_panel(df: pd.DataFrame, filters: FilterState, money: MoneyMetric) -> ChartPanel:
    column, label = _time_grain(filters)
    counts = aggregate(df, by=column, measure="count")
    values = _money_aggregate(df, column, money, filters)
    return ChartPanel(
        key="trend",
        title=f"Deal volume & {money.label.lower()} by {label.lower()}",
        finding=trend_finding(counts, "Deal count"),
        figure=charts.trend_bars_and_value(counts, values, "Deals", money.label),
        coverage=values.coverage,
        export_sheets={"Deal count": counts.frame, _money_sheet(money): values.frame},
        export_filename="deal_trend",
    )


def _mix_panel(df: pd.DataFrame, filters: FilterState) -> ChartPanel:
    column, label = _time_grain(filters)
    by_type = aggregate(df, by="deal_type_groups", measure="count", year_col=column)
    mix = share(by_type, within=column)
    return ChartPanel(
        key="mix",
        title=f"Deal-type mix by {label.lower()}",
        finding=mix_finding(mix, within=column),
        figure=charts.stacked_share(mix, x=column, color="deal_type_groups", x_title=label),
        coverage=None,
        export_sheets={"Deal type mix": mix.frame},
        export_filename="deal_type_mix",
    )


def _tech_panel(df: pd.DataFrame, filters: FilterState, money: MoneyMetric) -> ChartPanel:
    tech_counts = top_n(aggregate(df, by="technologies", measure="count"), n=_TOP_N)
    tech_values = _money_aggregate(df, "technologies", money, filters)
    return ChartPanel(
        key="tech",
        title=f"Technology: deals vs {money.label.lower()}",
        finding=leader_finding(tech_counts, "deals"),
        figure=charts.paired_ranked_bars(tech_counts, tech_values, value_title=money.label),
        coverage=tech_values.coverage,
        export_sheets={"Deal count": tech_counts.frame, _money_sheet(money): tech_values.frame},
        export_filename="technology_deals",
    )


def _geo_panel(df: pd.DataFrame) -> ChartPanel:
    geography = aggregate(df, by="based_at", measure="count")
    return ChartPanel(
        key="geo",
        title="Deals by geography",
        finding=concentration_finding(geography, "regions"),
        figure=charts.donut(geography),
        coverage=None,
        export_sheets={"Deals by geography": geography.frame},
        export_filename="deals_by_geography",
    )


def _players_top_panel(df: pd.DataFrame, label: str, key_prefix: str, title: str) -> ChartPanel:
    totals = aggregate(df, by="collaborators", measure="count")
    players = top_n(totals, n=_TOP_N)
    return ChartPanel(
        key=f"{key_prefix}_players",
        title=title,
        finding=leader_finding(players, "deals"),
        figure=charts.ranked_bars(players, "Deals"),
        coverage=None,
        export_sheets={f"Top {label}": players.frame},
        export_filename=f"top_{key_prefix}",
    )


def _players_grid_panel(df: pd.DataFrame, label: str, key_prefix: str, title: str) -> ChartPanel:
    totals = aggregate(df, by="collaborators", measure="count")
    by_year = aggregate(df, by="collaborators", measure="count", year_col="year")
    top_companies = set(top_n(totals, n=_TOP_COMPANIES_IN_GRID).frame["collaborators"])
    grid = Aggregate(
        frame=by_year.frame[by_year.frame["collaborators"].isin(top_companies)],
        coverage=by_year.coverage,
    )
    return ChartPanel(
        key=f"{key_prefix}_grid",
        title=title,
        finding=concentration_finding(totals, "players"),
        figure=charts.activity_grid(
            grid, index="collaborators", columns="year", accent=theme.primary_color(),
        ),
        coverage=None,
        export_sheets={f"{label} activity by year": grid.frame},
        export_filename=f"{key_prefix}_activity",
    )


def build_trending_panels(
    df: pd.DataFrame, filters: FilterState, money: MoneyMetric | None = None
) -> tuple[ChartPanel, ChartPanel]:
    return _trend_panel(df, filters, money or money_metric(None)), _mix_panel(df, filters)


def build_landscape_panels(
    df: pd.DataFrame, filters: FilterState, money: MoneyMetric | None = None
) -> tuple[ChartPanel, ChartPanel]:
    return _tech_panel(df, filters, money or money_metric(None)), _geo_panel(df)


def build_players_panels(df: pd.DataFrame, label: str, key_prefix: str) -> tuple[ChartPanel, ChartPanel]:
    top_title = f"Top {label}"
    grid_title = f"{label.capitalize()} activity by year"
    return (
        _players_top_panel(df, label, key_prefix, top_title),
        _players_grid_panel(df, label, key_prefix, grid_title),
    )


def build_chart_panels(
    df: pd.DataFrame, filters: FilterState, money: MoneyMetric | None = None
) -> list[ChartPanel]:
    """Every chart panel shown on the dashboard, in display order -- the report's
    single source for "each current chart". `money` is the metric the money
    charts show (default: total disclosed value).
    """
    panels = list(build_trending_panels(df, filters, money))
    panels += build_landscape_panels(df, filters, money)

    investors = apply_filters(df, FilterState(deal_types=("Investment",)))
    panels += build_players_panels(investors, "investors", "invest")

    dealmakers = apply_filters(df, FilterState(deal_types=("M&A", "License")))
    panels += build_players_panels(dealmakers, "dealmakers", "deal")

    return panels


def build_aggregate_tables(
    df: pd.DataFrame, filters: FilterState, money: MoneyMetric | None = None
) -> dict[str, pd.DataFrame]:
    """"By year" and "By technology" tables behind the trend/technology charts,
    each carrying its money aggregate's overall Coverage as three extra columns
    (used/total/missing) -- Coverage describes the whole aggregate, not a single
    row, so the same three numbers repeat down the column (matching the one
    coverage caption the UI shows per chart, not a per-row figure).
    """
    money = money or money_metric(None)

    def _table(by: str, group_label: str) -> pd.DataFrame:
        counts = aggregate(df, by=by, measure="count")
        values = _money_aggregate(df, by, money, filters)
        merged = pd.merge(
            counts.frame.rename(columns={"value": "Deal count"}),
            values.frame.rename(columns={"value": _money_sheet(money)}),
            on=by, how="outer",
        )
        merged["Deal count"] = merged["Deal count"].fillna(0).astype(int)
        merged = merged.rename(columns={by: group_label})
        merged["Value coverage used"] = values.coverage.used
        merged["Value coverage total"] = values.coverage.total
        merged["Value coverage missing"] = values.coverage.missing
        return merged.sort_values(group_label).reset_index(drop=True)

    by_year = _table("year", "Year")
    by_year["Year"] = by_year["Year"].apply(lambda v: int(v) if pd.notna(v) else v)
    by_technology = _table("technologies", "Technology").sort_values(
        "Deal count", ascending=False
    ).reset_index(drop=True)

    return {"By year": by_year, "By technology": by_technology}
