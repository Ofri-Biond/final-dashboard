"""The AI Market Brief card: a cached brief renders instantly (zero API calls);
otherwise a button lets the user spend one call on the current view. Every
number shown comes from lib.facts; the LLM (lib.brief) only turns those numbers
into prose, validated against the pack before it renders. On any failure --
missing API key, a bad response, a timeout -- the card falls back to the
Python-formatted fact-pack snapshot. Never an error.
"""

import logging
from dataclasses import replace

import pandas as pd
import streamlit as st

from lib.brief import (
    Brief,
    BriefUnavailable,
    cached_brief_for,
    generate_brief,
    is_configured,
)
from lib.compare import OFF_SPEC, CompareSpec, assign_compare_group
from lib.extras import get_extras_context
from lib.facts import build_fact_pack, snapshot_lines
from lib.filters import FilterState, describe

logger = logging.getLogger(__name__)


def _render_related_news(extras: list[dict]) -> None:
    if not extras:
        return
    with st.expander(f"Related news ({len(extras)})", icon=":material/newspaper:"):
        for row in extras:
            date_text = row["date"].isoformat() if row["date"] else "undated"
            title = row["title"] or row["url"] or "untitled"
            link = f"[{title}]({row['url']})" if row["url"] else title
            st.markdown(
                f"{date_text} — {link} &nbsp;:gray-badge[{row['category']}] "
                f"&nbsp;score {row['score']:.2f}"
            )


def _md(text: str) -> str:
    """Brief text made safe for st.markdown: a line with two "$" amounts ("from $319M to
    $466M") would otherwise render the text between them as LaTeX math."""
    return text.replace("$", "\\$")


def _compared_groups(fact_pack: dict) -> list[str]:
    return list(fact_pack.get("view", {}).get("comparing", []))


def _view_text(groups: list[str]) -> str:
    """ "comparing 2022–2024 vs 2025–2026", "2025 only", or "" without a comparison."""
    if len(groups) >= 2:
        return f"comparing {' vs '.join(groups)}"
    return f"{groups[0]} only" if groups else ""


def _render_footer(filters: FilterState, generated_at, view_text: str) -> None:
    compared = f", {view_text}" if view_text else ""
    st.caption(
        f"AI-generated from the numbers above. Generated {generated_at:%H:%M}, "
        f"filters: {describe(filters)}{compared}"
    )


def _render_brief(brief: Brief, extras: list[dict], filters: FilterState, view_text: str) -> None:
    for bullet in brief.bullets:
        st.markdown(f"- {_md(bullet)}")

    if brief.insights:
        st.markdown("**What you might have missed**")
        for insight in brief.insights:
            text = _md(insight.text)
            if insight.news_url:
                text = f"{text} ([{insight.news_title}]({insight.news_url}))"
            st.markdown(f":orange-badge[Missed] {text}")

    _render_related_news(extras)
    _render_footer(filters, brief.generated_at, view_text)


def _render_unavailable(fact_pack: dict, extras: list[dict]) -> None:
    for line in snapshot_lines(fact_pack):
        st.markdown(f"- {_md(line)}")
    _render_related_news(extras)
    st.caption("AI unavailable, showing computed summary")


def brief_inputs(
    df_filtered: pd.DataFrame, df_all: pd.DataFrame, filters: FilterState, compare: CompareSpec
) -> tuple[dict, list[dict]]:
    """(fact pack, related news) for the current view -- the one place that decides
    what the brief is about, shared with the report (components/report_ui.py) so both
    look up the same cached brief. With a comparison on, the pack compares the groups
    and the news is limited to the compared years."""
    if compare.active:
        news_scope = assign_compare_group(df_filtered, compare).frame
        news_filters = replace(filters, years=compare.covered_years)
    else:
        news_scope, news_filters = df_filtered, filters
    extras = get_extras_context(news_scope, news_filters)
    return build_fact_pack(df_filtered, df_all, filters, compare), extras


def render_brief(
    df_filtered: pd.DataFrame,
    df_all: pd.DataFrame,
    filters: FilterState,
    compare: CompareSpec = OFF_SPEC,
) -> None:
    with st.container(border=True):
        st.subheader(":material/auto_awesome: AI Market Brief")

        fact_pack, extras = brief_inputs(df_filtered, df_all, filters, compare)
        groups = _compared_groups(fact_pack)
        view_text = _view_text(groups)
        if view_text:
            st.caption(f":material/compare_arrows: {view_text[0].upper()}{view_text[1:]}")
        cached = cached_brief_for(fact_pack, extras)

        if cached is not None:
            _render_brief(cached, extras, filters, view_text)
            return

        if not is_configured():
            _render_unavailable(fact_pack, extras)
            return

        if len(groups) >= 2:
            waiting, label = "No brief generated yet for this comparison.", "Generate comparison brief"
        else:
            waiting, label = "No brief generated yet for this view.", "Generate brief for current view"
        st.caption(waiting)
        if st.button(label, key="brief_generate"):
            with st.spinner("Reading the data..."):
                try:
                    generate_brief(fact_pack, extras)
                except BriefUnavailable as exc:
                    # generate_brief caches nothing on failure, so the fallback
                    # renders in place here rather than rerunning into the same
                    # "no brief yet" state with no explanation of what happened.
                    logger.warning("Brief generation failed: %s", exc)
                    _render_unavailable(fact_pack, extras)
                    return
            st.rerun()  # re-enter this function so the now-cached brief renders
