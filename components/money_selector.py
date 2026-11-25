"""The "Money shown as" control: one choice that drives every money chart and the
downloadable report. Kept out of FilterState on purpose -- it changes what a chart
measures, not which deals are in view -- and bound to the URL so a shared link
reproduces it. Metric definitions live in lib.money; this module is only the widget.
"""

import logging

import streamlit as st

from lib.money import DEFAULT_MONEY_METRIC_KEY, MONEY_METRICS, MoneyMetric, money_metric

logger = logging.getLogger(__name__)

_KEY = "money_metric"


def render_money_selector() -> MoneyMetric:
    """Draw the selector and return the chosen metric. If the widget fails, the
    charts still render with the default metric rather than disappearing."""
    try:
        choice = st.segmented_control(
            "Money shown as",
            options=[metric.label for metric in MONEY_METRICS.values()],
            default=MONEY_METRICS[DEFAULT_MONEY_METRIC_KEY].label,
            required=True,
            key=_KEY,
            bind="query-params",
            help="Applies to the money charts below and to the downloadable report.",
        )
    except Exception:
        logger.exception("Could not render the money metric selector; using the default")
        choice = None
    return money_metric(choice)


def current_money_metric() -> MoneyMetric:
    """The metric currently chosen, readable before the selector has rendered in this
    run (the sidebar's report popover is built ahead of the charts). Prefers the live
    widget value, then the URL, then the default; anything unusable falls back to it.
    """
    try:
        choice = st.session_state.get(_KEY)
        if choice is None:
            choice = st.query_params.get(_KEY)
    except Exception:
        logger.exception("Could not read the money metric; using the default")
        choice = None
    return money_metric(choice)
