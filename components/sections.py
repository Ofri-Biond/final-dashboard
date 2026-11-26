"""The three chart sections and the raw-data expander. Each chart is the same
unit: a finding sentence (with an Excel export alongside it), the figure, and
(money charts only) a coverage caption. Chart/finding/coverage construction
lives in lib.report_data, shared with the downloadable report (lib/report.py)
so the two can never disagree about a chart's data.
"""

import pandas as pd
import streamlit as st

from components import states
from components.money_selector import render_money_selector
from components.phase_view import BY_PHASE, render_phase_view_toggle
from lib.compare import GROUP_COLUMN, OFF_SPEC, CompareSpec
from lib.filters import FilterState, apply_filters
from lib.money import MoneyMetric
from lib.report_data import (
    ChartPanel,
    build_cross_panels,
    build_landscape_panels,
    build_phase_panels,
    build_players_panels,
    build_tech_money_panel,
    build_trending_panels,
)

_GROUP_HEADER = "Compare group"  # not "year"/"period": the deals table already has those


def _render_panel(panel: ChartPanel) -> None:
    text_col, export_col = st.columns([0.86, 0.14], vertical_alignment="top")
    with text_col:
        states.finding(panel.finding)
    with export_col:
        states.download_button(panel.export_sheets, panel.export_filename, panel.key)
    states.plot(panel.figure, key=panel.key)
    if panel.coverage is not None:
        states.coverage_caption(panel.coverage)
    for group, coverage in panel.group_coverage:
        st.caption(f"{group}: {coverage.note()}")
    if panel.note:
        st.caption(panel.note)


def _render_trending_section(
    df: pd.DataFrame, filters: FilterState, money: MoneyMetric, compare: CompareSpec
) -> None:
    st.subheader(":material/trending_up: How is the market trending?")
    st.caption("Deal volume and deal money over time, and how the deal-type mix has shifted.")
    left, right = st.columns([3, 2])

    trend_panel, mix_panel = build_trending_panels(df, filters, money, compare)
    with left:
        _render_panel(trend_panel)
    with right:
        _render_panel(mix_panel)


def _render_landscape_section(
    df: pd.DataFrame, filters: FilterState, money: MoneyMetric, compare: CompareSpec
) -> None:
    st.subheader(":material/explore: Where & what?")
    st.caption(
        "Technologies, development phases, and where deals are happening"
        + (f", side by side for each {compare.unit}." if len(compare.groups) > 1 else ".")
    )
    tech_panel, geo_panel = build_landscape_panels(df, filters, money, compare)
    by_phase_panel, early_late_panel = build_phase_panels(df, filters, compare=compare)

    # The phase view switch gets its own row above the chart it controls, so every
    # chart in a row starts at the same height.
    if compare.active:
        # an even 2 x 2 grid: grouped bars need the width, and no chart is left on its own
        money_panel = build_tech_money_panel(df, filters, money, compare)
        tech_col, money_col = st.columns(2)
        with tech_col:
            _render_panel(tech_panel)
        with money_col:
            _render_panel(money_panel)
        toggle_col, _ = st.columns(2)
        phase_col, geo_col = st.columns(2)
    else:
        _, toggle_col, _ = st.columns(3)
        tech_col, phase_col, geo_col = st.columns(3)
        with tech_col:
            _render_panel(tech_panel)
    with toggle_col:
        view = render_phase_view_toggle()
    with phase_col:
        _render_panel(by_phase_panel if view == BY_PHASE else early_late_panel)
    with geo_col:
        _render_panel(geo_panel)


def _render_cross_section(df: pd.DataFrame, filters: FilterState, compare: CompareSpec) -> None:
    st.subheader(":material/grid_view: Cross views")
    st.caption(
        "Two dimensions at once: what each technology's deals look like by phase, and how "
        "upfronts have moved over time. The sidebar filters narrow both."
    )
    tech_phase_panel, tech_upfront_panel = build_cross_panels(df, filters, compare=compare)
    grain = compare.unit if compare.active else "year"
    phase_tab, upfront_tab = st.tabs(["Technology × phase", f"Upfront by technology & {grain}"])
    with phase_tab:
        _render_panel(tech_phase_panel)
    with upfront_tab:
        _render_panel(tech_upfront_panel)


def _render_players_subsection(
    df: pd.DataFrame, label: str, key_prefix: str, compare: CompareSpec
) -> None:
    left, right = st.columns([2, 3])
    top_panel, grid_panel = build_players_panels(df, label, key_prefix, compare)

    with left:
        _render_panel(top_panel)
    with right:
        _render_panel(grid_panel)
        st.caption(
            "Color shows each cell's deal count as a share of the busiest cell shown here "
            "(count ÷ peak count); hover a cell for the exact number of deals."
        )


def _render_players_section(df: pd.DataFrame, compare: CompareSpec) -> None:
    st.subheader(":material/groups: Who is active?")
    grain = compare.unit if compare.active else "year"
    st.caption(f"Most active collaborators, and who has shown up or gone quiet {grain} to {grain}.")
    st.caption("IPO and Other deal types aren't shown in either tab below.")

    investing, dealmaking = st.tabs(["Investments", "M&A / Licensing"])
    with investing:
        investors = apply_filters(df, FilterState(deal_types=("Investment",)))
        _render_players_subsection(investors, "investors", "invest", compare)
    with dealmaking:
        dealmakers = apply_filters(df, FilterState(deal_types=("M&A", "License")))
        _render_players_subsection(dealmakers, "dealmakers", "deal", compare)


def render_sections(df: pd.DataFrame, filters: FilterState, compare: CompareSpec = OFF_SPEC) -> None:
    """The chart sections. `compare` (from the toolbar at the top of the page) redraws
    every section per year/period."""
    money = render_money_selector()
    states.safe_render("Trends", _render_trending_section, df, filters, money, compare)
    states.safe_render("Market landscape", _render_landscape_section, df, filters, money, compare)
    states.safe_render("Cross views", _render_cross_section, df, filters, compare)
    states.safe_render("Active players", _render_players_section, df, compare)


def render_raw_data(df: pd.DataFrame, compare: CompareSpec = OFF_SPEC) -> None:
    """The deals behind the page. With a comparison on, `df` is the compared deals
    (lib.compare.assign_compare_group) and their group is shown as the first column."""
    comparing = compare.active and GROUP_COLUMN in df.columns
    label = "Raw data preview" + (f" · {len(df):,} compared deals" if comparing else "")
    with st.expander(label, icon=":material/table_view:"):
        frame = states.display_frame(df)
        if comparing:
            ordered = [GROUP_COLUMN, *[c for c in frame.columns if c != GROUP_COLUMN]]
            frame = frame[ordered].rename(columns={GROUP_COLUMN: _GROUP_HEADER})
        st.dataframe(frame, width="stretch")
