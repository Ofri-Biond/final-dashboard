"""Row 1: the four headline KPI cards with prior-period deltas and monthly
sparklines. All numbers come from lib.aggregate.summarize/monthly -- this module
only formats and lays out.
"""

import pandas as pd
import streamlit as st

from lib.aggregate import monthly, summarize
from lib.compare import GROUP_COLUMN, CompareSpec, GroupedDeals
from lib.filters import FilterState

# (label, measure, value_col, sparkline chart_type)
_CARDS = [
    ("Deals", "count", None, "bar"),
    ("Total disclosed value", "sum", "total_musd", "area"),
    ("Median deal size", "median", "total_musd", "line"),
    ("Median upfront", "median", "upfront_musd", "line"),
]


def _format(value: float | None, value_col: str | None) -> str:
    if value is None:
        return "not disclosed"
    return f"{value:,.0f}" if value_col is None else f"${value:,.0f}M"


def _delta(current: float | None, previous: float | None) -> str | None:
    if current is None or previous is None or previous == 0:
        return None
    return f"{(current - previous) / previous * 100:+.1f}%"


def render_kpis(
    df: pd.DataFrame, prev_df: pd.DataFrame | None, filters: FilterState, compared_to: str | None
) -> None:
    """`compared_to` names the earlier period the % deltas are measured against
    (None when there is no earlier period), explained under the Deals card."""
    for column, (label, measure, value_col, chart_type) in zip(st.columns(4), _CARDS, strict=True):
        with column:
            current = summarize(df, measure, value_col, exclude_mega=filters.exclude_mega_deals)
            previous = (
                summarize(prev_df, measure, value_col, exclude_mega=filters.exclude_mega_deals)
                if prev_df is not None
                else None
            )
            spark = monthly(df, measure, value_col, exclude_mega=filters.exclude_mega_deals)

            st.metric(
                label,
                _format(current.value, value_col),
                delta=_delta(current.value, previous.value if previous else None),
                border=True,
                chart_data=spark.frame["value"].tolist(),
                chart_type=chart_type,
            )
            if value_col is not None:
                st.caption(current.coverage.note())
            elif compared_to is not None:
                st.caption(f"% = change vs. {compared_to}, with the same filters.")
            else:
                st.caption("Use Compare above to see years or periods side by side.")


def render_compare_kpis(grouped: GroupedDeals, filters: FilterState, compare: CompareSpec) -> None:
    """Compare mode: the same four KPIs as one compact row per compared year/period,
    each measured against the group before it. No sparklines (the trend chart below
    shows the shape) and the coverage note moves into each card's help tooltip, so
    five years still fit on one screen."""
    if not grouped.groups:
        st.info(f"No deals fall in the compared {compare.unit}s with the current filters.")
        return

    mega = filters.exclude_mega_deals
    previous_frame = None
    for group in grouped.groups:
        frame = grouped.frame[grouped.frame[GROUP_COLUMN] == group]
        label_col, *card_cols = st.columns([0.9, 2, 2, 2, 2], vertical_alignment="center")
        label_col.markdown(f"**{group}**")
        for column, (label, measure, value_col, _chart) in zip(card_cols, _CARDS, strict=True):
            current = summarize(frame, measure, value_col, exclude_mega=mega)
            previous = (
                summarize(previous_frame, measure, value_col, exclude_mega=mega)
                if previous_frame is not None else None
            )
            column.metric(
                label,
                _format(current.value, value_col),
                delta=_delta(current.value, previous.value if previous else None),
                border=True,
                help=current.coverage.note() if value_col is not None else None,
            )
        previous_frame = frame

    notes = []
    if len(grouped.groups) > 1:
        notes.append(f"% = change vs. the {compare.unit} before it, with the same filters.")
    spans = compare.spans
    if len({spans[g][1] - spans[g][0] for g in grouped.groups if g in spans}) > 1:
        notes.append("The periods differ in length -- compare medians rather than counts and totals.")
    notes.append("Hover a money card's (?) for how many deals disclosed a value.")
    st.caption(" ".join(notes))
