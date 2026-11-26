"""Shared rendering primitives: plotting, empty state, coverage/finding captions,
and the raw-data preview frame. Kept tiny and generic so sections.py composes
them rather than repeating st.plotly_chart/st.caption boilerplate at each call site.
"""

import logging
from collections.abc import Callable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from assets.theme import PLOTLY_CONFIG
from lib.aggregate import Coverage
from lib.export import to_excel_bytes
from lib.filters import FilterState

logger = logging.getLogger(__name__)


def safe_render(label: str, render_fn: Callable[..., None], *args) -> None:
    """Run one page section so its failure can't take the rest of the page down:
    log the traceback and show a warning in its place. Streamlit's stop/rerun
    signals are BaseExceptions, so they pass through untouched.
    """
    try:
        render_fn(*args)
    except Exception:
        logger.exception("%s failed to render", label)
        st.warning(f"{label} is temporarily unavailable.")


def plot(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key=key)


def finding(sentence: str) -> None:
    st.markdown(f"**{sentence}**")


def download_button(sheets: dict[str, pd.DataFrame], filename: str, key: str) -> None:
    """A small Excel-export affordance for a chart's underlying data, one sheet
    per frame in `sheets` (e.g. {"Deal count": ..., "Disclosed value": ...}).
    """
    st.download_button(
        "",
        data=to_excel_bytes(sheets),
        file_name=f"{filename}.xlsx",
        icon=":material/download:",
        help="Download this chart's data (Excel)",
        key=f"{key}_xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


def coverage_caption(coverage: Coverage) -> None:
    st.caption(coverage.note())


def clear_filters(include_quarters: bool = True) -> None:
    """Reset the filter widgets to FilterState()'s defaults. Use as a button callback
    (`on_click=clear_filters`): a callback runs before the widgets are drawn again, which
    is the only point where their values may be set -- and setting the value is how a
    widget bound to the URL (bind="query-params") is cleared; Streamlit refuses to have
    a bound URL param deleted directly. `include_quarters=False` leaves the Quarters
    choice in the period card alone (the sidebar's button clears the sidebar only).
    """
    defaults = FilterState()
    for name in FilterState.__dataclass_fields__:
        if name == "years" or (name == "periods" and not include_quarters):
            continue  # "years" has no widget any more; quarters belong to the period card
        value = getattr(defaults, name)
        st.session_state[name] = list(value) if isinstance(value, tuple) else value


def empty_state(culprits: list[str]) -> None:
    culprit_text = " and ".join(culprits) if culprits else "the current filters"
    st.info(f"No deals match {culprit_text}. Try clearing a filter.")
    st.button("Clear filters", key="empty_state_clear", on_click=clear_filters)


def display_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Display copy where undisclosed money is a "not disclosed" chip, never 0/blank."""
    display = df.copy()
    for col in ("upfront_musd", "total_musd"):
        if col in display.columns:
            display[col] = display[col].apply(
                lambda v: "not disclosed" if pd.isna(v) else f"${v:,.0f}M"
            )
    return display
