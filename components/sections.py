"""The three chart sections and the raw-data expander. Each chart is the same
unit: a finding sentence (with an Excel export alongside it), the figure, and
(money charts only) a coverage caption. Chart/finding/coverage construction
lives in lib.report_data, shared with the downloadable report (lib/report.py)
so the two can never disagree about a chart's data.
"""

from dataclasses import replace

import pandas as pd
import streamlit as st

from components import states
from components.money_selector import render_money_selector
from components.phase_view import BY_PHASE, render_phase_view_toggle
from lib.filters import FilterState, apply_filters
from lib.money import MoneyMetric
from lib.report_data import (
    ChartPanel,
    build_cross_panels,
    build_landscape_panels,
    build_phase_panels,
    build_players_panels,
    build_trending_panels,
)


def _render_panel(panel: ChartPanel) -> None:
    text_col, export_col = st.columns([0.85, 0.15])
    with text_col:
        states.finding(panel.finding)
    with export_col:
        states.download_button(panel.export_sheets, panel.export_filename, panel.key)
    states.plot(panel.figure, key=panel.key)
    if panel.coverage is not None:
        states.coverage_caption(panel.coverage)
    if panel.note:
        st.caption(panel.note)


def _render_trending_section(df: pd.DataFrame, filters: FilterState, money: MoneyMetric) -> None:
    st.subheader(":material/trending_up: How is the market trending?")
    st.caption("Deal volume and deal money by year, and how the deal-type mix has shifted.")
    left, right = st.columns([3, 2])

    trend_panel, mix_panel = build_trending_panels(df, filters, money)
    with left:
        _render_panel(trend_panel)
    with right:
        _render_panel(mix_panel)


def _render_landscape_section(df: pd.DataFrame, filters: FilterState, money: MoneyMetric) -> None:
    st.subheader(":material/explore: Where & what?")
    st.caption("Technologies, development phases, and where deals are happening.")
    tech_col, phase_col, geo_col = st.columns(3)

    tech_panel, geo_panel = build_landscape_panels(df, filters, money)
    by_phase_panel, early_late_panel = build_phase_panels(df, filters)
    with tech_col:
        _render_panel(tech_panel)
    with phase_col:
        view = render_phase_view_toggle()
        _render_panel(by_phase_panel if view == BY_PHASE else early_late_panel)
    with geo_col:
        _render_panel(geo_panel)


def _render_cross_section(df: pd.DataFrame, filters: FilterState) -> None:
    st.subheader(":material/grid_view: Cross views")
    st.caption(
        "Two dimensions at once: what each technology's deals look like by phase, and how "
        "upfronts have moved over time. The sidebar filters narrow both."
    )
    tech_phase_panel, tech_upfront_panel = build_cross_panels(df, filters)
    phase_tab, upfront_tab = st.tabs(["Technology × phase", "Upfront by technology & year"])
    with phase_tab:
        _render_panel(tech_phase_panel)
    with upfront_tab:
        _render_panel(tech_upfront_panel)


def _render_players_subsection(df: pd.DataFrame, label: str, key_prefix: str) -> None:
    left, right = st.columns([2, 3])
    top_panel, grid_panel = build_players_panels(df, label, key_prefix)

    with left:
        _render_panel(top_panel)
    with right:
        _render_panel(grid_panel)
        st.caption(
            "Color shows each cell's deal count as a share of the busiest cell shown here "
            "(count ÷ peak count); hover a cell for the exact number of deals."
        )


def _render_players_section(df: pd.DataFrame) -> None:
    st.subheader(":material/groups: Who is active?")
    st.caption("Most active collaborators, and who has shown up or gone quiet year to year.")
    st.caption("IPO and Other deal types aren't shown in either tab below.")

    investing, dealmaking = st.tabs(["Investments", "M&A / Licensing"])
    with investing:
        investors = apply_filters(df, FilterState(deal_types=("Investment",)))
        _render_players_subsection(investors, "investors", "invest")
    with dealmaking:
        dealmakers = apply_filters(df, FilterState(deal_types=("M&A", "License")))
        _render_players_subsection(dealmakers, "dealmakers", "deal")


def _chart_scope(df: pd.DataFrame, filters: FilterState) -> tuple[pd.DataFrame, FilterState] | None:
    """A chart-only narrowing of the sidebar's time selection: lists the chosen
    quarters (or years), all pre-selected; removing some narrows only the charts
    below it, never the sidebar/KPIs/brief. Hidden without a sidebar time filter.
    None when everything is deselected.
    """
    field = "periods" if filters.periods else "years" if filters.years else None
    if field is None:
        return df, filters

    options = sorted(getattr(filters, field), reverse=True)
    chosen = st.multiselect(
        "Include in the charts below", options=options, default=options,
        key=f"chart_scope_{field}_{'_'.join(map(str, options))}",  # sidebar change -> fresh "all selected"
        help="Narrows only the charts below; the sidebar filters stay as they are.",
    )
    if not chosen:
        return None
    scoped = replace(filters, **{field: tuple(chosen)})
    return apply_filters(df, scoped), scoped


def render_sections(df: pd.DataFrame, filters: FilterState) -> None:
    money = render_money_selector()
    states.safe_render("Trends", _render_trending_section, df, filters, money)

    scope = _chart_scope(df, filters)
    if scope is None:
        st.info("Pick at least one period above to see these charts.")
        return
    scoped_df, scoped_filters = scope
    states.safe_render(
        "Market landscape", _render_landscape_section, scoped_df, scoped_filters, money
    )
    states.safe_render("Cross views", _render_cross_section, scoped_df, scoped_filters)
    states.safe_render("Active players", _render_players_section, scoped_df)


def render_raw_data(df: pd.DataFrame) -> None:
    with st.expander("Raw data preview", icon=":material/table_view:"):
        st.dataframe(states.display_frame(df), width="stretch")
