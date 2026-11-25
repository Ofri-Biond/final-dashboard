"""The phase panel's view switch: "By phase" (deal count per phase) or "Early vs
late" (stage share over time). Kept out of FilterState on purpose -- it changes how
phase is drawn, not which deals are in view -- and bound to the URL so a shared link
reproduces it. Mirrors components.money_selector.
"""

import logging

import streamlit as st

logger = logging.getLogger(__name__)

_KEY = "phase_view"
BY_PHASE = "By phase"
EARLY_VS_LATE = "Early vs late"
PHASE_VIEWS = (BY_PHASE, EARLY_VS_LATE)


def phase_view(token: object) -> str:
    """`token` if it names a view, else the default. Never raises (old or tampered URLs)."""
    return token if isinstance(token, str) and token in PHASE_VIEWS else BY_PHASE


def render_phase_view_toggle() -> str:
    """Draw the switch and return the chosen view. If the widget fails, the default
    view still renders rather than the panel disappearing."""
    try:
        choice = st.segmented_control(
            "Phase view",
            options=list(PHASE_VIEWS),
            default=BY_PHASE,
            required=True,
            key=_KEY,
            bind="query-params",
            label_visibility="collapsed",
            help="By phase: deals in each development phase. Early vs late: how the "
            "share of early- and late-stage deals changed over time.",
        )
    except Exception:
        logger.exception("Could not render the phase view toggle; using the default")
        choice = None
    return phase_view(choice)
