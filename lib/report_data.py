"""Chart-panel construction shared by the live dashboard (components/sections.py)
and the downloadable report (lib/report.py): the same lib.aggregate/lib.findings/
components.charts calls, computed once so the two renderers can never disagree
about a chart's data. Pure -- no `streamlit` import.
"""

from dataclasses import replace

import pandas as pd

from assets import theme
from components import charts
from lib import compare_panels
from lib.aggregate import (
    Aggregate,
    aggregate,
    disclosed_counts,
    explode,
    share,
    top_n,
)
from lib.compare import (
    GROUP_COLUMN,
    CompareSpec,
    assign_compare_group,
    group_table,
)
from lib.filters import FilterState, apply_filters
from lib.findings import (
    concentration_finding,
    extremes_finding,
    leader_finding,
    mix_finding,
    peak_cell_finding,
    share_shift_finding,
    stage_split_finding,
    trend_finding,
)
from lib.models import PHASE_ORDER
from lib.money import MoneyMetric, money_metric
from lib.panel_common import (
    MIN_DEALS_FOR_FINDING,
    MIN_DISCLOSED_PER_CELL,
    STAGE_COL,
    TOP_COMPANIES_IN_GRID,
    TOP_N,
    ChartPanel,
    money_aggregate,
    money_sheet,
    phase_counts,
    phase_table,
    stage_ranges,
    time_grain,
    top_technologies,
)
from lib.stages import (
    UNSPECIFIED_STAGE,
    StageGroups,
    add_stage_column,
    load_stage_groups,
)


def _trend_panel(
    df: pd.DataFrame, filters: FilterState, money: MoneyMetric,
    grain: tuple[str, str] | None = None,
) -> ChartPanel:
    """`grain` = (column, label) to bucket by; default per year (or per chosen quarter).
    Compare mode passes the compare-group column, so the bars are the compared groups."""
    column, label = grain or time_grain(filters)
    counts = aggregate(df, by=column, measure="count")
    values = money_aggregate(df, column, money, filters)
    return ChartPanel(
        key="trend",
        title=f"Deal volume & {money.label.lower()} by {label.lower()}",
        finding=trend_finding(counts, "Deal count"),
        figure=charts.trend_bars_and_value(counts, values, "Deals", money.label),
        coverage=values.coverage,
        export_sheets={"Deal count": counts.frame, money_sheet(money): values.frame},
        export_filename="deal_trend",
    )


def _mix_panel(
    df: pd.DataFrame, filters: FilterState, grain: tuple[str, str] | None = None
) -> ChartPanel:
    column, label = grain or time_grain(filters)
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
    tech_counts = top_n(aggregate(df, by="technologies", measure="count"), n=TOP_N)
    tech_values = money_aggregate(df, "technologies", money, filters)
    return ChartPanel(
        key="tech",
        title=f"Technology: deals vs {money.label.lower()}",
        finding=leader_finding(tech_counts, "deals"),
        figure=charts.paired_ranked_bars(tech_counts, tech_values, value_title=money.label),
        coverage=tech_values.coverage,
        export_sheets={"Deal count": tech_counts.frame, money_sheet(money): tech_values.frame},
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
    players = top_n(totals, n=TOP_N)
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
    top_companies = set(top_n(totals, n=TOP_COMPANIES_IN_GRID).frame["collaborators"])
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


# ---------------------------------------------------------------------------
# Development phase (D) and cross views (E)
# ---------------------------------------------------------------------------


def _phase_panel(df: pd.DataFrame, stages: StageGroups) -> ChartPanel:
    counts = phase_counts(df)
    by_stage = aggregate(add_stage_column(df, stages, STAGE_COL), by=STAGE_COL, measure="count")
    palette = theme.stage_colors(stages.labels, UNSPECIFIED_STAGE)
    return ChartPanel(
        key="phase",
        title="Deals by development phase",
        finding=stage_split_finding(by_stage, stage_ranges(stages), UNSPECIFIED_STAGE),
        figure=charts.phase_bars(
            counts, order=PHASE_ORDER,
            stage_by_phase={p: stages.stage_of(p) for p in PHASE_ORDER},
            stage_order=stages.labels, stage_palette=palette,
        ),
        coverage=None,
        export_sheets={"Deals by phase": phase_table(counts, stages)},
        export_filename="deals_by_phase",
    )


def _stage_panel(df: pd.DataFrame, filters: FilterState, stages: StageGroups) -> ChartPanel:
    column, label = time_grain(filters)
    staged = add_stage_column(df, stages, STAGE_COL)
    counts = aggregate(staged, by=STAGE_COL, measure="count", year_col=column)
    mix = share(counts, within=column)
    early = stages.labels[0]
    undated = int(df[column].isna().sum()) if column in df.columns else 0
    note = (
        f"{undated:,} deal{'s' if undated != 1 else ''} with no date "
        f"{'are' if undated != 1 else 'is'} left out of this per-{label.lower()} view."
        if undated else None
    )
    ranges = "; ".join(f"{s}: {r}" for s, r in stage_ranges(stages).items() if r)
    note = f"{note} {ranges}." if note else f"{ranges}."
    return ChartPanel(
        key="phase_stage",
        title=f"Early vs late stage by {label.lower()}",
        finding=share_shift_finding(
            mix, within=column, category=early, counts=counts, min_deals=MIN_DEALS_FOR_FINDING
        ),
        figure=charts.stacked_share(
            mix, x=column, color=STAGE_COL, x_title=label,
            order=stages.labels, colors=theme.stage_colors(stages.labels, UNSPECIFIED_STAGE),
        ),
        coverage=None,
        export_sheets={
            "Stage share (%)": mix.frame.rename(columns={STAGE_COL: "Stage", "value": "% of deals"}),
            "Stage deal count": counts.frame.rename(columns={STAGE_COL: "Stage", "value": "Deals"}),
        },
        export_filename="early_vs_late_stage",
        note=note,
    )


def _tech_phase_panel(df: pd.DataFrame, stages: StageGroups) -> ChartPanel:
    techs = top_technologies(df)
    working = df.assign(phase=df["phase"].fillna("Unspecified"))
    crossed = aggregate(working, by="technologies", measure="count", year_col="phase")
    crossed = Aggregate(
        frame=crossed.frame[crossed.frame["technologies"].isin(techs)].reset_index(drop=True),
        coverage=crossed.coverage,
    )
    mix = share(crossed, within="technologies")

    early_phases = set(stages.phases_in(stages.labels[0]))
    deals_per_tech = crossed.frame.groupby("technologies")["value"].sum()
    # compare only technologies with enough deals -- "100% early-stage" of 1 deal says nothing
    comparable = [t for t in techs if deals_per_tech.get(t, 0) >= MIN_DEALS_FOR_FINDING]
    early_share = (
        mix.frame[mix.frame["phase"].isin(early_phases)]
        .groupby("technologies")["value"].sum()
        .reindex(comparable, fill_value=0.0)
        .reset_index(name="value")
    ) if comparable else pd.DataFrame(columns=["technologies", "value"])
    stage_palette = theme.stage_colors(stages.labels, UNSPECIFIED_STAGE)

    export = mix.frame.merge(
        crossed.frame.rename(columns={"value": "Deals"}), on=["technologies", "phase"]
    ).rename(columns={"technologies": "Technology", "phase": "Phase", "value": "% of technology"})
    return ChartPanel(
        key="cross_tech_phase",
        title="Technology × development phase",
        finding=extremes_finding(
            Aggregate(frame=early_share, coverage=crossed.coverage),
            stages.labels[0].lower().replace(" stage", "-stage"),
        ),
        figure=charts.share_bars(
            mix, crossed, category="technologies", segment="phase",
            category_order=techs, segment_order=PHASE_ORDER,
            colors=theme.phase_colors(list(stages.groups), stage_palette, UNSPECIFIED_STAGE),
        ),
        coverage=None,
        export_sheets={"Technology x phase": export},
        export_filename="technology_by_phase",
        note=f"Top {TOP_N} technologies by deal count. Light-to-dark shades follow the phases "
        "within each stage; gray = no phase recorded.",
    )


def _tech_upfront_panel(df: pd.DataFrame, filters: FilterState) -> ChartPanel:
    column, label = time_grain(filters)
    techs = top_technologies(df)
    # one row per (deal, technology), kept only for the technologies shown -- so the
    # coverage caption describes exactly the cells in the grid
    exploded = explode(df, "technologies")
    scoped = exploded[exploded["technologies"].isin(techs)]
    medians = aggregate(
        scoped, by="technologies", measure="median", value_col="upfront_musd",
        year_col=column, exclude_mega=filters.exclude_mega_deals,
    )
    medians = Aggregate(
        frame=medians.frame[medians.frame["technologies"].isin(techs)].reset_index(drop=True),
        coverage=replace(medians.coverage, subject="upfront"),
    )
    counts = disclosed_counts(
        scoped, by="technologies", value_col="upfront_musd", year_col=column,
        exclude_mega=filters.exclude_mega_deals,
    )
    export = medians.frame.merge(
        counts.frame.rename(columns={"value": "Disclosed deals"}), on=["technologies", column]
    ).rename(columns={"technologies": "Technology", column: label, "value": "Median upfront ($M)"})
    return ChartPanel(
        key="cross_tech_upfront",
        title=f"Median upfront by technology & {label.lower()}",
        finding=peak_cell_finding(medians, counts, "median upfront", MIN_DISCLOSED_PER_CELL),
        figure=charts.money_heatmap(
            medians, counts, row="technologies", col=column, row_order=techs,
            value_label="median upfront", min_n=MIN_DISCLOSED_PER_CELL,
            accent=theme.primary_color(),
        ),
        coverage=medians.coverage,
        export_sheets={"Median upfront": export},
        export_filename="technology_upfront_by_period",
        note=f"Blank cells: fewer than {MIN_DISCLOSED_PER_CELL} deals with a disclosed upfront. "
        f"Top {TOP_N} technologies by deal count.",
    )


def _comparing(compare: CompareSpec | None) -> bool:
    return compare is not None and compare.active


def build_phase_panels(
    df: pd.DataFrame,
    filters: FilterState,
    stages: StageGroups | None = None,
    compare: CompareSpec | None = None,
) -> tuple[ChartPanel, ChartPanel]:
    """(deals by phase, early-vs-late share over time). `stages` defaults to config.
    With an active `compare`, the same two panels drawn per year/period."""
    stages = stages or load_stage_groups()
    if _comparing(compare):
        grouped = assign_compare_group(df, compare)
        return (
            compare_panels.phase_panel(grouped, compare, stages),
            compare_panels.stage_panel(grouped, compare, stages),
        )
    return _phase_panel(df, stages), _stage_panel(df, filters, stages)


def build_cross_panels(
    df: pd.DataFrame,
    filters: FilterState,
    stages: StageGroups | None = None,
    compare: CompareSpec | None = None,
) -> tuple[ChartPanel, ChartPanel]:
    """(technology x phase, technology x median upfront over time)."""
    stages = stages or load_stage_groups()
    if _comparing(compare):
        grouped = assign_compare_group(df, compare)
        return (
            compare_panels.tech_phase_panel(grouped, compare, stages),
            compare_panels.tech_upfront_panel(grouped, compare, filters),
        )
    return _tech_phase_panel(df, stages), _tech_upfront_panel(df, filters)


def build_trending_panels(
    df: pd.DataFrame,
    filters: FilterState,
    money: MoneyMetric | None = None,
    compare: CompareSpec | None = None,
) -> tuple[ChartPanel, ChartPanel]:
    """(deal volume & money over time, deal-type mix over time). With an active
    `compare`, "time" is the compared groups: only the chosen years, or one bar per
    custom period -- deals outside them are left out, as in every compared chart."""
    money = money or money_metric(None)
    if _comparing(compare):
        grouped = assign_compare_group(df, compare)
        if len(grouped.groups) == 1 and compare.unit == "year":
            grain = ("period", "Quarter")  # a single year: show its quarters, not one bar
        else:
            grain = (GROUP_COLUMN, compare.unit.title())
        return (
            _trend_panel(grouped.frame, filters, money, grain),
            _mix_panel(grouped.frame, filters, grain),
        )
    return _trend_panel(df, filters, money), _mix_panel(df, filters)


def build_landscape_panels(
    df: pd.DataFrame,
    filters: FilterState,
    money: MoneyMetric | None = None,
    compare: CompareSpec | None = None,
) -> tuple[ChartPanel, ChartPanel]:
    money = money or money_metric(None)
    if _comparing(compare):
        grouped = assign_compare_group(df, compare)
        return compare_panels.tech_panel(grouped, compare), compare_panels.geo_panel(grouped, compare)
    return _tech_panel(df, filters, money), _geo_panel(df)


def build_tech_money_panel(
    df: pd.DataFrame, filters: FilterState, money: MoneyMetric | None, compare: CompareSpec
) -> ChartPanel:
    """Compare mode only: the money half of the technology chart as its own panel, so
    the section lays out as an even 2 x 2 grid (deals | money / phase | geography)."""
    return compare_panels.tech_money_panel(
        assign_compare_group(df, compare), compare, filters, money or money_metric(None)
    )


def build_players_panels(
    df: pd.DataFrame, label: str, key_prefix: str, compare: CompareSpec | None = None
) -> tuple[ChartPanel, ChartPanel]:
    top_title = f"Top {label}"
    grid_title = f"{label.capitalize()} activity by year"
    if _comparing(compare):
        grouped = assign_compare_group(df, compare)
        return (
            compare_panels.players_top_panel(grouped, compare, label, key_prefix, top_title),
            compare_panels.players_grid_panel(
                grouped, compare, label, key_prefix, f"{label.capitalize()} activity"
            ),
        )
    return (
        _players_top_panel(df, label, key_prefix, top_title),
        _players_grid_panel(df, label, key_prefix, grid_title),
    )


def build_chart_panels(
    df: pd.DataFrame,
    filters: FilterState,
    money: MoneyMetric | None = None,
    stages: StageGroups | None = None,
    compare: CompareSpec | None = None,
) -> list[ChartPanel]:
    """Every chart panel shown on the dashboard, in display order -- the report's
    single source for "each current chart". `money` is the metric the money
    charts show (default: total disclosed value). Both phase views are included
    (the dashboard shows one at a time behind a toggle). With an active `compare`
    every panel is drawn per year/period, exactly as on screen.
    """
    stages = stages or load_stage_groups()
    tech_panel, geo_panel = build_landscape_panels(df, filters, money, compare)
    panels = list(build_trending_panels(df, filters, money, compare))
    panels.append(tech_panel)
    if _comparing(compare):
        panels.append(build_tech_money_panel(df, filters, money, compare))
    panels += [*build_phase_panels(df, filters, stages, compare), geo_panel]
    panels += build_cross_panels(df, filters, stages, compare)

    investors = apply_filters(df, FilterState(deal_types=("Investment",)))
    panels += build_players_panels(investors, "investors", "invest", compare)

    dealmakers = apply_filters(df, FilterState(deal_types=("M&A", "License")))
    panels += build_players_panels(dealmakers, "dealmakers", "deal", compare)

    return panels


def build_aggregate_tables(
    df: pd.DataFrame,
    filters: FilterState,
    money: MoneyMetric | None = None,
    stages: StageGroups | None = None,
    compare: CompareSpec | None = None,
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
        values = money_aggregate(df, by, money, filters)
        merged = pd.merge(
            counts.frame.rename(columns={"value": "Deal count"}),
            values.frame.rename(columns={"value": money_sheet(money)}),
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

    by_phase = phase_table(phase_counts(df), stages or load_stage_groups())

    tables = {"By year": by_year, "By technology": by_technology, "By phase": by_phase}
    if _comparing(compare):
        tables["Compare groups"] = group_table(compare, assign_compare_group(df, compare))
    return tables
