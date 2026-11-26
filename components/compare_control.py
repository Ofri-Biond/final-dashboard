"""The period card at the top of the page: every time choice in one place.

- Quarters narrows the whole page to specific quarters (it is FilterState.periods).
- Compare picks how the page is split: Off, By year (one year to focus on it, several
  to see them side by side) or Custom periods (e.g. 2022–2024 vs 2025–2026).

The sidebar keeps the non-time filters. All rules (validation, grouping, URL format)
live in lib.compare; this module is only the widgets.

URL state: quarters, mode, years and the "Deal counts as" switch are bound widgets
(bind="query-params"). The custom periods are a list, so they are written to one
`compare_periods` param after each run and read back once on the first run. A shared
link therefore reproduces the view; a link without these params means "all years, no
comparison". An old link with the retired sidebar `years=` filter opens as By year.

Each part of the card fails on its own: a broken widget logs, falls back to "no
choice" and leaves the rest of the card -- and the page -- working.
"""

import logging
from dataclasses import replace

import pandas as pd
import streamlit as st

from lib.compare import (
    BY_YEAR,
    MAX_PERIODS,
    MAX_YEARS,
    MODES,
    OFF,
    OFF_SPEC,
    PERIODS,
    CompareSpec,
    Period,
    assign_compare_group,
    compare_mode,
    default_period_name,
    describe,
    parse_periods,
    parse_years,
    serialize_periods,
    validate,
)
from lib.filters import FilterState, apply_filters

logger = logging.getLogger(__name__)

_QUARTERS_KEY = "periods"  # FilterState.periods; same key and URL param as before
_MODE_KEY = "compare"
_SHOW_KEY = "compare_show"
_YEARS_KEY = "compare_years"
_URL_PERIODS = "compare_periods"
_LEGACY_YEARS = "years"  # the retired sidebar Year filter's URL param
_ROWS = "cmp_rows"  # how many period rows are on screen
_SEEDED = "cmp_seeded"
_SHOW_OPTIONS = ("Number of deals", "% of group")
_DEFAULT_YEARS = 3


def _key(field: str, index: int) -> str:
    return f"cmp_{field}_{index}"


def _data_years(deals: pd.DataFrame) -> list[int]:
    if "year" not in deals.columns:
        return []
    return sorted(int(y) for y in deals["year"].dropna().unique())


# ---------------------------------------------------------------------------
# state: reset, old links, custom-period rows
# ---------------------------------------------------------------------------


def _reset() -> None:
    """Back to "all quarters, no comparison". Runs as a button callback, where bound
    widgets are reset by setting their value (Streamlit then updates the URL itself --
    a bound URL param can't be deleted directly); the period rows and their
    `compare_periods` param are not bound, so those are simply dropped."""
    st.session_state[_QUARTERS_KEY] = []
    st.session_state[_MODE_KEY] = OFF
    st.session_state[_SHOW_KEY] = _SHOW_OPTIONS[0]
    for key in [k for k in st.session_state if isinstance(k, str) and k.startswith("cmp_")]:
        st.session_state.pop(key, None)
    st.query_params.pop(_URL_PERIODS, None)


def _adopt_legacy_years(years: list[int]) -> None:
    """A link shared before the sidebar Year filter was retired (`?years=2024&years=2025`)
    opens as "By year" with those years -- the closest view to what its sender saw."""
    if _LEGACY_YEARS not in st.query_params:
        return
    wanted = parse_years(st.query_params.get_all(_LEGACY_YEARS), years)
    st.query_params.pop(_LEGACY_YEARS, None)
    if wanted and _MODE_KEY not in st.session_state and _MODE_KEY not in st.query_params:
        st.session_state[_MODE_KEY] = BY_YEAR
        st.session_state[_YEARS_KEY] = list(wanted)
        st.query_params[_MODE_KEY] = BY_YEAR
        st.query_params[_YEARS_KEY] = [str(year) for year in wanted]


def _default_periods(years: list[int]) -> list[Period]:
    """An earlier 3-year window vs the latest 2 years, e.g. 2022–2024 vs 2025–2026."""
    first, last = years[0], years[-1]
    recent_start = max(last - 1, first)
    earlier_end = max(recent_start - 1, first)
    earlier_start = max(earlier_end - 2, first)
    return [
        Period(default_period_name(earlier_start, earlier_end), earlier_start, earlier_end),
        Period(default_period_name(recent_start, last), recent_start, last),
    ]


def _set_row(index: int, start: int, end: int) -> None:
    st.session_state[_key("from", index)] = start
    st.session_state[_key("to", index)] = end


def _prepare_period_rows(years: list[int]) -> None:
    """Fill the rows once per session -- from the shared link if it carries periods,
    else the defaults -- and afterwards only repair a stored year the data no longer
    has (after a refresh), which would otherwise crash its selectbox."""
    if not st.session_state.get(_SEEDED):
        periods = list(parse_periods(st.query_params.get(_URL_PERIODS), years)) or _default_periods(years)
        for index, period in enumerate(periods):
            _set_row(index, period.start, period.end)
        st.session_state[_ROWS] = len(periods)
        st.session_state[_SEEDED] = True
    for index in range(st.session_state.get(_ROWS, 0)):
        for field, fallback in (("from", years[0]), ("to", years[-1])):
            if st.session_state.get(_key(field, index)) not in years:
                st.session_state[_key(field, index)] = fallback


def _add_period(years: list[int]) -> None:
    count = st.session_state.get(_ROWS, 0)
    if count >= MAX_PERIODS:
        return
    covered = {
        y for i in range(count)
        for y in range(st.session_state[_key("from", i)], st.session_state[_key("to", i)] + 1)
    }
    free = next((y for y in reversed(years) if y not in covered), years[-1])
    _set_row(count, free, free)
    st.session_state[_ROWS] = count + 1


def _remove_period(index: int) -> None:
    count = st.session_state.get(_ROWS, 0)
    for row in range(index, count - 1):
        _set_row(row, st.session_state[_key("from", row + 1)], st.session_state[_key("to", row + 1)])
    for field in ("from", "to"):
        st.session_state.pop(_key(field, count - 1), None)
    st.session_state[_ROWS] = count - 1


def _sync_url(periods: tuple[Period, ...] | None) -> None:
    """Mirror the custom periods on screen into the URL (the one thing a bound widget
    can't hold); None removes them. Invalid periods are kept too, so reloading the page
    doesn't lose what the user was choosing. Writes only when the value changed."""
    try:
        wanted = serialize_periods(periods) if periods else None
        if st.query_params.get(_URL_PERIODS) == wanted:
            return
        if wanted:
            st.query_params[_URL_PERIODS] = wanted
        else:
            st.query_params.pop(_URL_PERIODS, None)
    except Exception:
        logger.exception("Could not write the compare periods to the URL")


# ---------------------------------------------------------------------------
# widgets
# ---------------------------------------------------------------------------


def _quarter_options(deals: pd.DataFrame, spec: CompareSpec) -> list[str]:
    """Quarters ("2026-Q1") to offer, newest first: every quarter in the data, or --
    with a comparison on -- only the quarters of the compared years."""
    options = set(deals["period"].dropna().unique()) if "period" in deals.columns else set()
    if spec.active:
        years = set(spec.covered_years)
        options = {quarter for quarter in options if int(quarter[:4]) in years}
    return sorted(options, reverse=True)


def _render_quarters(deals: pd.DataFrame, spec: CompareSpec) -> tuple[str, ...]:
    """The Quarters filter. Its options follow the comparison: with years or periods
    chosen, only their quarters are offered, and a quarter picked earlier that now
    falls outside them is dropped (it could only ever match deals the comparison leaves
    out). Without a comparison, quarters already selected stay offered so a data
    refresh never invalidates a live selection."""
    options = _quarter_options(deals, spec)
    selected = list(st.session_state.get(_QUARTERS_KEY, []))
    if spec.active:
        kept = [quarter for quarter in selected if quarter in options]
        if kept != selected:
            st.session_state[_QUARTERS_KEY] = kept  # before the widget is drawn: allowed
    else:
        options = sorted(set(options) | set(selected), reverse=True)

    scope = f" Only quarters of the compared {spec.unit}s are offered." if spec.active else ""
    chosen = st.multiselect(
        "Quarters", options=options, key=_QUARTERS_KEY, bind="query-params",
        placeholder="All quarters",
        help="Limits the whole page to specific quarters -- e.g. 2026-Q1 and 2025-Q3. "
        f"Deals with no date are left out while a quarter is selected.{scope}",
    )
    return tuple(chosen)


def _render_mode() -> str:
    return compare_mode(st.segmented_control(
        "Compare", options=list(MODES), default=OFF, required=True,
        key=_MODE_KEY, bind="query-params",
        help="By year: focus on one year, or see up to five side by side. Custom periods: "
        "e.g. 2022–2024 vs 2025–2026. Everything below follows: KPIs, AI brief, charts, "
        "the data table and the downloadable report.",
    ))


def _render_show() -> bool:
    shown = st.segmented_control(
        "Deal counts as", options=list(_SHOW_OPTIONS), default=_SHOW_OPTIONS[0],
        required=True, key=_SHOW_KEY, bind="query-params",
        help="% of group: each bar is that group's share of its own deals, so a 3-year "
        "period and a 2-year period compare fairly. Applies to the deal-count charts "
        "(technology, phase, geography, players); money charts are unchanged.",
    )
    return shown == _SHOW_OPTIONS[1]


def _render_years(years: list[int]) -> tuple[int, ...]:
    chosen = st.multiselect(
        "Years", options=years, default=years[-_DEFAULT_YEARS:],
        max_selections=MAX_YEARS, key=_YEARS_KEY, bind="query-params",
        placeholder="Pick a year",
        help="One year focuses the page on it. Two to five are shown side by side.",
    )
    return parse_years(chosen, years)


def _render_period_rows(years: list[int]) -> tuple[Period, ...]:
    """One row per period: from, to, remove. A period is named by its range
    ("2022–2024") -- there is nothing to type. Returns what is on screen."""
    count = st.session_state[_ROWS]
    widths = [1, 1.5, 0.3, 1.5, 0.5, 5.2]  # last column is breathing room: pickers stay compact
    periods = []
    for index in range(count):
        label_col, from_col, to_word, to_col, remove_col, _ = st.columns(
            widths, vertical_alignment="center"
        )
        label_col.markdown(f"**Period {index + 1}**")
        start = from_col.selectbox(
            f"Period {index + 1} from", years, key=_key("from", index), label_visibility="collapsed",
        )
        to_word.markdown("to")
        end = to_col.selectbox(
            f"Period {index + 1} to", years, key=_key("to", index), label_visibility="collapsed",
        )
        remove_col.button(
            "", key=f"cmp_remove_{index}", icon=":material/close:", type="tertiary",
            help="Remove this period", disabled=count <= 2,
            on_click=_remove_period, args=(index,),
        )
        periods.append(Period(default_period_name(start, end), start, end))

    st.button(
        "Add period", key="cmp_add", icon=":material/add:", type="tertiary",
        disabled=count >= MAX_PERIODS, on_click=_add_period, args=(years,),
        help=f"Compare up to {MAX_PERIODS} periods.",
    )
    return tuple(periods)


def _render_summary(deals: pd.DataFrame, filters: FilterState, spec: CompareSpec) -> None:
    """What is being compared, how many deals are left out and why. Informational only:
    a failure here must not take the comparison down with it."""
    try:
        grouped = assign_compare_group(apply_filters(deals, filters), spec)
        st.caption(f":material/compare_arrows: {describe(spec, grouped)}")
        if grouped.empty_groups:
            hint = " The Quarters selection limits what can be compared." if filters.periods else ""
            st.caption(
                ":material/info: No deals with the current filters in: "
                f"{', '.join(grouped.empty_groups)}.{hint}"
            )
    except Exception:
        logger.exception("Could not describe the comparison")


def _render_compare(
    deals: pd.DataFrame, mode_col, show_col
) -> tuple[CompareSpec, tuple[Period, ...] | None]:
    """(spec to chart, custom periods to mirror into the URL or None)."""
    years = _data_years(deals)
    if len(years) < 2:
        mode_col.caption("Comparing needs deals from at least two different years.")
        return OFF_SPEC, None

    _adopt_legacy_years(years)
    with mode_col:
        mode = _render_mode()
    if mode == OFF:
        return OFF_SPEC, None

    with show_col:
        as_share = _render_show()
    if mode == BY_YEAR:
        spec = CompareSpec(BY_YEAR, years=_render_years(years), as_share=as_share)
    else:
        _prepare_period_rows(years)
        spec = CompareSpec(PERIODS, periods=_render_period_rows(years), as_share=as_share)
    url_periods = spec.periods if mode == PERIODS else None

    problems = validate(spec)
    if problems:
        for problem in problems:
            st.error(problem, icon=":material/error:")
        st.caption("Fix the above to compare. Until then the page shows all deals in view.")
        return OFF_SPEC, url_periods
    return spec, url_periods


def render_time_controls(
    deals: pd.DataFrame, filters: FilterState
) -> tuple[FilterState, CompareSpec]:
    """Draw the period card and return (`filters` with the chosen quarters added,
    CompareSpec). The spec is Off when there is nothing valid to compare."""
    spec, url_periods = OFF_SPEC, None
    with st.container(border=True):
        quarter_col, mode_col, show_col, reset_col = st.columns(
            [3, 3, 2.2, 0.9], vertical_alignment="bottom"
        )
        # Compare is read first -- the Quarters options depend on it -- but Quarters is
        # still drawn in the first column: a column can be filled in any order.
        try:
            spec, url_periods = _render_compare(deals, mode_col, show_col)
        except Exception:
            logger.exception("Could not render the compare controls; comparing is off")
            st.caption(":material/warning: Compare is temporarily unavailable.")
            spec, url_periods = OFF_SPEC, None

        try:
            with quarter_col:
                filters = replace(filters, periods=_render_quarters(deals, spec))
        except Exception:
            logger.exception("Could not render the Quarters filter; showing all quarters")
            quarter_col.caption(":material/warning: Quarters are temporarily unavailable.")

        if spec.active:
            _render_summary(deals, filters, spec)

        engaged = compare_mode(st.session_state.get(_MODE_KEY)) != OFF
        if filters.periods or engaged:
            reset_col.button(
                "Reset", key="period_reset", icon=":material/restart_alt:", type="tertiary",
                help="Back to all quarters and no comparison.", on_click=_reset,
            )
        else:
            st.caption(
                "Narrow the page to specific quarters, or compare years / custom periods "
                "side by side -- the KPIs, AI brief, charts and report all follow."
            )
    _sync_url(url_periods)
    return filters, spec
