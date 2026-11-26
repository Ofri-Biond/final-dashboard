"""Compare-mode chart panels: the same panels as lib/report_data.py (same keys, so the
page layout, tabs and report order don't change), drawn once per compare group --
grouped bars, a bar cluster per category with one bar per year/period.

Every builder takes a `GroupedDeals` (deals already placed in groups by
lib.compare.assign_compare_group) and the `CompareSpec`. Money is never imputed: a
group with no disclosed value is a gap. Pure -- no `streamlit` import.
"""

from dataclasses import replace

import pandas as pd

from assets import theme
from components import charts
from lib.aggregate import Aggregate, aggregate, disclosed_counts, explode, share
from lib.compare import GROUP_COLUMN, CompareSpec, GroupedDeals
from lib.filters import FilterState
from lib.findings import (
    concentration_finding,
    extremes_finding,
    group_change_finding,
    peak_cell_finding,
    share_shift_finding,
)
from lib.models import PHASE_ORDER
from lib.money import MoneyMetric
from lib.panel_common import (
    MIN_DEALS_FOR_FINDING,
    MIN_DISCLOSED_PER_CELL,
    STAGE_COL,
    TOP_COMPANIES_IN_GRID,
    TOP_N,
    ChartPanel,
    money_aggregate,
    money_sheet,
    stage_ranges,
    top_technologies,
)
from lib.stages import UNSPECIFIED_STAGE, StageGroups, add_stage_column

_GEO_SLICES = 5  # top regions shown per group; the rest collapse into "Other"
_OTHER = "Other"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _title(base: str, spec: CompareSpec) -> str:
    return f"{base} · by {spec.unit}"


def _empty_panel(key: str, title: str, filename: str, spec: CompareSpec) -> ChartPanel:
    """The panel when no deal falls in any compared group: it says so, on screen and in
    its (still downloadable) export, instead of drawing bare axes."""
    message = f"No deals fall in the compared {spec.unit}s with the current filters"
    return ChartPanel(
        key=key, title=_title(title, spec), finding=f"{message}.",
        figure=charts.empty_figure(message), coverage=None,
        # a fixed, Excel-safe sheet name: chart titles contain ":" and "×"
        export_sheets={"No data": pd.DataFrame({"Note": [f"{message}."]})},
        export_filename=filename,
    )


def _counts(frame: pd.DataFrame, by: str) -> Aggregate:
    return aggregate(frame, by=by, measure="count", year_col=GROUP_COLUMN)


def _top(counts: Aggregate, by: str, n: int) -> list[str]:
    """The `n` categories with the most deals across all groups, largest first."""
    totals = counts.frame.groupby(by)["value"].sum().sort_values(ascending=False)
    return list(totals.head(n).index)


def _cut(agg: Aggregate, by: str, keep: list[str]) -> Aggregate:
    frame = agg.frame[agg.frame[by].isin(keep)].reset_index(drop=True)
    return Aggregate(frame=frame, coverage=agg.coverage)


def _shown(counts: Aggregate, spec: CompareSpec) -> tuple[Aggregate, str]:
    """What the count charts plot: deals, or each group's % when the user chose
    "% of group" (periods differ in length, so raw counts favour the longer one)."""
    if spec.as_share:
        return share(counts, within=GROUP_COLUMN), "share"
    return counts, "count"


def _named(frame: pd.DataFrame, spec: CompareSpec, **renames: str) -> pd.DataFrame:
    """Export copy with the compare group column given a human name."""
    return frame.rename(columns={GROUP_COLUMN: spec.unit.title(), **renames})


def _change_finding(
    shown: Aggregate, counts: Aggregate, by: str, spec: CompareSpec, groups: list[str]
) -> str:
    """Which category rose / fell most between the first and last group -- over
    categories with enough deals only (the same guard the single-view findings use)."""
    totals = counts.frame.groupby(by)["value"].sum()
    eligible = [c for c in totals.index if totals[c] >= MIN_DEALS_FOR_FINDING]
    if not eligible:
        return "Too few deals per category to compare the groups."
    return group_change_finding(
        _cut(shown, by, eligible), GROUP_COLUMN, groups, "deals", as_percent=spec.as_share,
    )


def _share_note(spec: CompareSpec, what: str = "deals") -> str | None:
    return f"Bars show each {spec.unit}'s own % of {what}." if spec.as_share else None


def _join_notes(*notes: str | None) -> str | None:
    text = " ".join(n for n in notes if n)
    return text or None


# ---------------------------------------------------------------------------
# panels
# ---------------------------------------------------------------------------


def tech_panel(grouped: GroupedDeals, spec: CompareSpec) -> ChartPanel:
    """Deal count (or % of group) per technology and group."""
    if grouped.frame.empty:
        return _empty_panel("tech", "Technology: deals", "technology_deals", spec)
    groups = list(grouped.groups)
    counts = _counts(grouped.frame, "technologies")
    top = _top(counts, "technologies", TOP_N)
    shown, kind = _shown(counts, spec)
    return ChartPanel(
        key="tech",
        title=_title("Technology: deals", spec),
        finding=_change_finding(shown, counts, "technologies", spec, groups),
        figure=charts.grouped_bars(
            _cut(shown, "technologies", top), category="technologies", group=GROUP_COLUMN,
            category_order=top, group_order=groups, colors=theme.group_colors(groups),
            value_kind=kind, counts=_cut(counts, "technologies", top),
            x_title="% of group's deals" if spec.as_share else "Deals",
        ),
        coverage=None,
        export_sheets={
            "Deal count": _named(counts.frame, spec, technologies="Technology", value="Deals"),
        },
        export_filename="technology_deals_compared",
        note=_join_notes(
            f"Top {TOP_N} technologies by deal count across the groups.",
            "Bars show each group's % of its technology mentions (a deal can have several)."
            if spec.as_share else None,
        ),
    )


def tech_money_panel(
    grouped: GroupedDeals, spec: CompareSpec, filters: FilterState, money: MoneyMetric
) -> ChartPanel:
    """The chosen money metric per technology and group -- the same technologies, in
    the same order, as `tech_panel`, so the two charts read side by side."""
    title = f"Technology: {money.label.lower()}"
    if grouped.frame.empty:
        return _empty_panel("tech_money", title, "technology_money", spec)
    frame, groups = grouped.frame, list(grouped.groups)
    top = _top(_counts(frame, "technologies"), "technologies", TOP_N)
    values = money_aggregate(frame, "technologies", money, filters, year_col=GROUP_COLUMN)
    shown = _cut(values, "technologies", top)
    group_coverage = tuple(
        (g, money_aggregate(frame[frame[GROUP_COLUMN] == g], "technologies", money, filters).coverage)
        for g in groups
    )
    figure = (
        charts.grouped_bars(
            shown, category="technologies", group=GROUP_COLUMN, category_order=top,
            group_order=groups, colors=theme.group_colors(groups), value_kind="money",
            x_title=money.label,
        )
        if not shown.frame.empty
        else charts.empty_figure(f"No disclosed {money.subject} in the compared groups")
    )
    return ChartPanel(
        key="tech_money",
        title=_title(title, spec),
        finding=_money_finding(shown, money),
        figure=figure,
        coverage=None,
        group_coverage=group_coverage,
        export_sheets={money_sheet(money): _named(values.frame, spec, technologies="Technology")},
        export_filename="technology_money_compared",
        note=f"Top {TOP_N} technologies by deal count across the groups. A missing bar "
        f"means no disclosed {money.subject}.",
    )


def _money_finding(shown: Aggregate, money: MoneyMetric) -> str:
    """The biggest money cell: which technology, in which group."""
    if shown.frame.empty:
        return f"No disclosed {money.subject} in the compared groups."
    top = shown.frame.loc[shown.frame["value"].idxmax()]
    return (
        f"Highest {money.label.lower()}: {top['technologies']} in {top[GROUP_COLUMN]} "
        f"(${top['value']:,.0f}M)."
    )


def _phase_order(present: list[str]) -> list[str]:
    return [p for p in PHASE_ORDER if p in present] + sorted(p for p in present if p not in PHASE_ORDER)


def phase_panel(grouped: GroupedDeals, spec: CompareSpec, stages: StageGroups) -> ChartPanel:
    if grouped.frame.empty:
        return _empty_panel("phase", "Deals by development phase", "deals_by_phase", spec)
    frame, groups = grouped.frame, list(grouped.groups)
    working = frame.assign(phase=frame["phase"].fillna("Unspecified"))
    counts = _counts(working, "phase")
    shown, kind = _shown(counts, spec)
    order = _phase_order(list(counts.frame["phase"].unique()))
    table = _named(counts.frame, spec, phase="Phase", value="Deals")
    table.insert(1, "Stage", table["Phase"].map(stages.stage_of))
    return ChartPanel(
        key="phase",
        title=_title("Deals by development phase", spec),
        finding=_change_finding(shown, counts, "phase", spec, groups),
        figure=charts.grouped_bars(
            shown, category="phase", group=GROUP_COLUMN, category_order=order, group_order=groups,
            colors=theme.group_colors(groups), value_kind=kind, counts=counts,
            x_title="% of group's deals" if spec.as_share else "Deals",
        ),
        coverage=None,
        export_sheets={"Deals by phase": table},
        export_filename="deals_by_phase_compared",
        note=_share_note(spec),
    )


def stage_panel(grouped: GroupedDeals, spec: CompareSpec, stages: StageGroups) -> ChartPanel:
    if grouped.frame.empty:
        return _empty_panel("phase_stage", "Early vs late stage", "early_vs_late_stage", spec)
    groups = list(grouped.groups)
    staged = add_stage_column(grouped.frame, stages, STAGE_COL)
    counts = _counts(staged, STAGE_COL)
    mix = share(counts, within=GROUP_COLUMN)
    ranges = "; ".join(f"{s}: {r}" for s, r in stage_ranges(stages).items() if r)
    return ChartPanel(
        key="phase_stage",
        title=_title("Early vs late stage", spec),
        finding=share_shift_finding(
            mix, within=GROUP_COLUMN, category=stages.labels[0], counts=counts,
            min_deals=MIN_DEALS_FOR_FINDING, order=groups,
        ),
        figure=charts.stacked_share(
            mix, x=GROUP_COLUMN, color=STAGE_COL, x_title=spec.unit.title(),
            order=stages.labels, colors=theme.stage_colors(stages.labels, UNSPECIFIED_STAGE),
            x_order=groups,
        ),
        coverage=None,
        export_sheets={
            "Stage share (%)": _named(mix.frame, spec, stage="Stage", value="% of deals"),
            "Stage deal count": _named(counts.frame, spec, stage="Stage", value="Deals"),
        },
        export_filename="early_vs_late_stage_compared",
        note=f"{ranges}." if ranges else None,
    )


def geo_panel(grouped: GroupedDeals, spec: CompareSpec) -> ChartPanel:
    """Grouped horizontal bars: a donut can't compare groups."""
    if grouped.frame.empty:
        return _empty_panel("geo", "Deals by geography", "deals_by_geography", spec)
    groups = list(grouped.groups)
    counts = _counts(grouped.frame, "based_at")
    top = _top(counts, "based_at", _GEO_SLICES)
    shown, kind = _shown(counts, spec)

    # collapse the tail into "Other" per group (counts and shares both add up)
    collapsed = shown.frame.assign(
        based_at=shown.frame["based_at"].where(shown.frame["based_at"].isin(top), _OTHER)
    ).groupby(["based_at", GROUP_COLUMN], as_index=False)["value"].sum()
    collapsed_counts = counts.frame.assign(
        based_at=counts.frame["based_at"].where(counts.frame["based_at"].isin(top), _OTHER)
    ).groupby(["based_at", GROUP_COLUMN], as_index=False)["value"].sum()
    order = top + ([_OTHER] if _OTHER in set(collapsed["based_at"]) else [])
    cov = shown.coverage
    return ChartPanel(
        key="geo",
        title=_title("Deals by geography", spec),
        finding=_change_finding(
            Aggregate(collapsed, cov), Aggregate(collapsed_counts, cov), "based_at", spec, groups
        ),
        figure=charts.grouped_bars(
            Aggregate(collapsed, cov), category="based_at", group=GROUP_COLUMN,
            category_order=order, group_order=groups, colors=theme.group_colors(groups),
            value_kind=kind, counts=Aggregate(collapsed_counts, cov),
            x_title="% of group's deals" if spec.as_share else "Deals",
        ),
        coverage=None,
        export_sheets={"Deals by geography": _named(counts.frame, spec, based_at="Region", value="Deals")},
        export_filename="deals_by_geography_compared",
        note=_join_notes(f"Top {_GEO_SLICES} regions; the rest are grouped as “{_OTHER}”.", _share_note(spec)),
    )


def tech_phase_panel(grouped: GroupedDeals, spec: CompareSpec, stages: StageGroups) -> ChartPanel:
    """One 100%-stacked technology x phase chart per group, side by side."""
    if grouped.frame.empty:
        return _empty_panel("cross_tech_phase", "Technology × development phase",
                            "technology_by_phase", spec)
    frame, groups = grouped.frame, list(grouped.groups)
    techs = top_technologies(frame)

    crossed_parts, mix_parts = [], []
    for group in groups:
        part = frame[frame[GROUP_COLUMN] == group]
        working = part.assign(phase=part["phase"].fillna("Unspecified"))
        crossed = aggregate(working, by="technologies", measure="count", year_col="phase")
        cut = crossed.frame[crossed.frame["technologies"].isin(techs)].assign(**{GROUP_COLUMN: group})
        crossed_parts.append(cut)
        mix_parts.append(share(Aggregate(cut, crossed.coverage), within="technologies").frame)
    cov = aggregate(frame, by="technologies", measure="count").coverage
    crossed_all = Aggregate(pd.concat(crossed_parts, ignore_index=True), cov)
    mix_all = Aggregate(pd.concat(mix_parts, ignore_index=True), cov)

    stage_palette = theme.stage_colors(stages.labels, UNSPECIFIED_STAGE)
    export = mix_all.frame.merge(
        crossed_all.frame.rename(columns={"value": "Deals"}),
        on=["technologies", "phase", GROUP_COLUMN],
    )
    export = _named(export, spec, technologies="Technology", phase="Phase", value="% of technology")
    return ChartPanel(
        key="cross_tech_phase",
        title=_title("Technology × development phase", spec),
        finding=_early_share_finding(crossed_all, groups, techs, stages),
        figure=charts.faceted_share_bars(
            mix_all, crossed_all, category="technologies", segment="phase", facet=GROUP_COLUMN,
            category_order=techs, segment_order=PHASE_ORDER, facet_order=groups,
            colors=theme.phase_colors(list(stages.groups), stage_palette, UNSPECIFIED_STAGE),
        ),
        coverage=None,
        export_sheets={"Technology x phase": export},
        export_filename="technology_by_phase_compared",
        note=f"Top {TOP_N} technologies by deal count across the groups. Light-to-dark shades "
        "follow the phases within each stage; gray = no phase recorded.",
    )


def _early_share_finding(
    crossed: Aggregate, groups: list[str], techs: list[str], stages: StageGroups
) -> str:
    """How each technology's early-stage share moved from the first to the last group,
    over technologies with enough deals in both (a share of 1-2 deals says nothing)."""
    early = set(stages.phases_in(stages.labels[0]))
    frame = crossed.frame
    deals = frame.groupby(["technologies", GROUP_COLUMN])["value"].sum()
    early_deals = (
        frame[frame["phase"].isin(early)].groupby(["technologies", GROUP_COLUMN])["value"].sum()
    )
    rows = []
    for tech in techs:
        for group in groups:
            n = float(deals.get((tech, group), 0))
            rows.append({
                "technologies": tech, GROUP_COLUMN: group, "n": n,
                "value": float(early_deals.get((tech, group), 0)) / n * 100 if n else 0.0,
            })
    table = pd.DataFrame(rows)
    label = stages.labels[0].lower()
    if len(groups) < 2:
        only = table[table["n"] >= MIN_DEALS_FOR_FINDING][["technologies", "value"]]
        return extremes_finding(Aggregate(only, crossed.coverage), label.replace(" stage", "-stage"))

    first, last = groups[0], groups[-1]
    enough = table[table[GROUP_COLUMN].isin([first, last])].pivot_table(
        index="technologies", columns=GROUP_COLUMN, values="n"
    )
    keep = [t for t in enough.index if (enough.loc[t] >= MIN_DEALS_FOR_FINDING).all()]
    if not keep:
        return f"Too few deals per technology to compare {first} with {last}."
    sentence = group_change_finding(
        _cut(Aggregate(table[["technologies", GROUP_COLUMN, "value"]], crossed.coverage),
             "technologies", keep),
        GROUP_COLUMN, groups, "deals", as_percent=True,
    )
    return f"{label.capitalize()} share of each technology's deals. {sentence}"


def tech_upfront_panel(grouped: GroupedDeals, spec: CompareSpec, filters: FilterState) -> ChartPanel:
    if grouped.frame.empty:
        return _empty_panel("cross_tech_upfront", "Median upfront by technology",
                            "technology_upfront_by_period", spec)
    frame, groups = grouped.frame, list(grouped.groups)
    techs = top_technologies(frame)
    scoped = explode(frame, "technologies")
    scoped = scoped[scoped["technologies"].isin(techs)]
    medians = aggregate(
        scoped, by="technologies", measure="median", value_col="upfront_musd",
        year_col=GROUP_COLUMN, exclude_mega=filters.exclude_mega_deals,
    )
    medians = Aggregate(medians.frame, replace(medians.coverage, subject="upfront"))
    counts = disclosed_counts(
        scoped, by="technologies", value_col="upfront_musd", year_col=GROUP_COLUMN,
        exclude_mega=filters.exclude_mega_deals,
    )
    export = medians.frame.merge(
        counts.frame.rename(columns={"value": "Disclosed deals"}), on=["technologies", GROUP_COLUMN]
    )
    export = _named(export, spec, technologies="Technology", value="Median upfront ($M)")
    return ChartPanel(
        key="cross_tech_upfront",
        title=_title("Median upfront by technology", spec),
        finding=peak_cell_finding(medians, counts, "median upfront", MIN_DISCLOSED_PER_CELL),
        figure=charts.money_heatmap(
            medians, counts, row="technologies", col=GROUP_COLUMN, row_order=techs,
            value_label="median upfront", min_n=MIN_DISCLOSED_PER_CELL,
            accent=theme.primary_color(), col_order=groups,
        ),
        coverage=medians.coverage,
        export_sheets={"Median upfront": export},
        export_filename="technology_upfront_by_period_compared",
        note=f"Blank cells: fewer than {MIN_DISCLOSED_PER_CELL} deals with a disclosed upfront. "
        f"Top {TOP_N} technologies by deal count across the groups.",
    )


def players_top_panel(
    grouped: GroupedDeals, spec: CompareSpec, label: str, key_prefix: str, title: str
) -> ChartPanel:
    if grouped.frame.empty:
        return _empty_panel(f"{key_prefix}_players", title, f"top_{key_prefix}", spec)
    groups = list(grouped.groups)
    counts = _counts(grouped.frame, "collaborators")
    top = _top(counts, "collaborators", TOP_N)
    shown, kind = _shown(counts, spec)
    return ChartPanel(
        key=f"{key_prefix}_players",
        title=_title(title, spec),
        finding=_change_finding(shown, counts, "collaborators", spec, groups),
        figure=charts.grouped_bars(
            _cut(shown, "collaborators", top), category="collaborators", group=GROUP_COLUMN,
            category_order=top, group_order=groups, colors=theme.group_colors(groups),
            value_kind=kind, counts=_cut(counts, "collaborators", top),
            x_title="% of group's deals" if spec.as_share else "Deals",
        ),
        coverage=None,
        export_sheets={f"Top {label}": _named(counts.frame, spec, collaborators="Collaborator", value="Deals")},
        export_filename=f"top_{key_prefix}_compared",
        note=_share_note(spec),
    )


def players_grid_panel(
    grouped: GroupedDeals, spec: CompareSpec, label: str, key_prefix: str, title: str
) -> ChartPanel:
    if grouped.frame.empty:
        return _empty_panel(f"{key_prefix}_grid", title, f"{key_prefix}_activity", spec)
    groups = list(grouped.groups)
    counts = _counts(grouped.frame, "collaborators")
    top = _top(counts, "collaborators", TOP_COMPANIES_IN_GRID)
    grid = _cut(counts, "collaborators", top)
    totals = aggregate(grouped.frame, by="collaborators", measure="count")
    return ChartPanel(
        key=f"{key_prefix}_grid",
        title=_title(title, spec),
        finding=concentration_finding(totals, "players"),
        figure=charts.activity_grid(
            grid, index="collaborators", columns=GROUP_COLUMN, accent=theme.primary_color(),
            x_title=spec.unit.title(), col_order=groups,
        ),
        coverage=None,
        export_sheets={
            f"{label} activity by {spec.unit}": _named(grid.frame, spec, collaborators="Collaborator")
        },
        export_filename=f"{key_prefix}_activity_compared",
    )
