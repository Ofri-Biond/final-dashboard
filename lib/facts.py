"""The fact pack: every number the AI Market Brief is allowed to talk about,
precomputed in pure Python. No Streamlit, no `anthropic` import here -- this
module only produces a JSON-serializable dict (build_fact_pack) and its plain-
English fallback rendering (snapshot_lines).

With a comparison active (lib.compare: years or custom periods side by side) the
pack describes the compared deals only and adds a `comparison` section with the same
numbers per group, so the brief talks about the same view as the KPI rows and charts.
"current"/"prior" then mean the latest and the earliest compared group instead of two
trailing-12-month windows. Without a comparison the pack is exactly what it always was
(same keys, same cache key).

Two different "prior period" concepts are used, and both are labelled in the
pack so they can't be confused:

- `kpis` mirrors components/kpis.py exactly (same summarize() calls, same
  previous_period() window) so the brief's headline numbers can never disagree
  with the KPI cards rendered above it.
- `periods`/`candidate_misses` compare two trailing-12-month windows anchored
  on the latest deal_date in the whole dataset, not on the year filter. This is
  deliberate: previous_period() returns None on the unfiltered view (the data
  spans 2010-2026, so there's no year before 2010 to compare against).
  Trailing-date windows exist on every view and never include undated rows.
"""

from dataclasses import replace
from datetime import timedelta

import pandas as pd

from lib.aggregate import aggregate, explode, share, summarize, top_n
from lib.compare import GROUP_COLUMN, CompareSpec, GroupedDeals, assign_compare_group
from lib.filters import (
    FilterState,
    apply_filters,
    data_year_range,
    describe,
    previous_period,
    selected_years,
)
from lib.models import PHASE_ORDER
from lib.stages import UNSPECIFIED_STAGE, add_stage_column, load_stage_groups

FACT_PACK_VERSION = 1

_TOP_N = 5
_MIN_SHARE_SHIFT_DEALS = 5
_MIN_LICENSE_DEALS_PER_YEAR = 15
_MIN_NEW_ENTRANT_DEALS = 2
_MIN_QUIET_EXIT_DEALS = 3
_MIN_GEOGRAPHY_DEALS = 5
_GEOGRAPHY_SHIFT_PP = 5.0
_DISCLOSURE_SHIFT_PP = 10.0
_ZERO_UPFRONT_SHARE_TRIGGER = 0.05

# PHASE_ORDER is a closed enum ending in "Unspecified" (lib/models.py), which
# isn't a point on the development-stage axis -- exclude it from the ordinal.
_PHASE_ORDINALS = {p: i for i, p in enumerate(PHASE_ORDER) if p != "Unspecified"}
_ORDINAL_TO_PHASE = {i: p for p, i in _PHASE_ORDINALS.items()}
_PHASE_1_ORDINAL = _PHASE_ORDINALS["Phase 1"]


def _jsonify(value):
    """Recursively coerce a value into something json.dumps can serialize
    losslessly and deterministically: numpy/pandas scalars -> Python scalars,
    NaN/NaT -> None, date/Timestamp -> ISO string, floats rounded to 1dp so the
    same underlying number always renders (and hashes) the same way. Does NOT
    reorder lists -- callers that build a list from a set (new entrants, quiet
    exits, ...) are responsible for sorting it themselves with an explicit key,
    since some lists (top-5 rankings, per-year trends) have meaningful order
    that a generic re-sort would destroy.
    """
    if isinstance(value, dict):
        return {str(k): _jsonify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonify(v) for v in value]
    if value is None:
        return None
    if hasattr(value, "item"):  # numpy scalar (int64, float64, bool_, ...) -> python scalar
        return _jsonify(value.item())
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return None if pd.isna(value) else round(value, 1)
    if isinstance(value, int):
        return value
    if hasattr(value, "isoformat"):  # date, datetime, Timestamp, NaT
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
        return value.isoformat()
    return value


def _ranked(counts: pd.Series, min_count: int, top: int) -> list[tuple[str, int]]:
    """(name, count) pairs with count >= min_count, sorted count desc then name
    asc -- deterministic regardless of the set/groupby iteration order that
    produced `counts` (which, under hash randomization, can vary run to run).
    """
    items = [(str(name), int(count)) for name, count in counts.items() if count >= min_count]
    items.sort(key=lambda pair: (-pair[1], pair[0]))
    return items[:top]


def _rate(numerator: int, denominator: int) -> float | None:
    return (numerator / denominator) if denominator else None


# ---------------------------------------------------------------------------
# KPIs -- mirrors components/kpis.py exactly.
# ---------------------------------------------------------------------------

_KPI_FIELDS = [
    ("deal_count", "count", None),
    ("disclosed_total_value_musd", "sum", "total_musd"),
    ("median_total_musd", "median", "total_musd"),
    ("median_upfront_musd", "median", "upfront_musd"),
]


def _kpi_values(df: pd.DataFrame, filters: FilterState) -> dict:
    return {
        key: summarize(df, measure, value_col, exclude_mega=filters.exclude_mega_deals).value
        for key, measure, value_col in _KPI_FIELDS
    }


def _kpis(
    df: pd.DataFrame, df_all: pd.DataFrame, filters: FilterState, data_year_range: tuple[int, int]
) -> dict:
    current = _kpi_values(df, filters)
    prev_filters = previous_period(filters, data_year_range)

    if prev_filters is None:
        return {
            "current": current,
            "prior": None,
            "prior_period_years": None,
            "prior_period_absent_reason": (
                "no prior period available before the earliest year in the data "
                f"({data_year_range[0]})"
            ),
        }

    prev_selected = selected_years(prev_filters)
    prev_years = [prev_selected[0], prev_selected[-1]] if prev_selected else list(data_year_range)
    prev_df = apply_filters(df_all, prev_filters)
    return {
        "current": current,
        "prior": _kpi_values(prev_df, filters),
        "prior_period_years": prev_years,
        "prior_period_absent_reason": None,
    }


# ---------------------------------------------------------------------------
# Trailing-12-month windows for the detectors and the trend/YoY sections.
# ---------------------------------------------------------------------------


def _date_windows(df_all: pd.DataFrame, filters: FilterState):
    """Two trailing-12-month windows (current, prior) anchored on the latest
    deal_date across the WHOLE dataset (not the filtered view, so the anchor
    doesn't move when a year filter narrows the view), each further scoped by
    every active filter except years/periods. Also returns `historical` --
    everything dated before the current window, under the same non-year scope
    -- which quiet-exit detection needs (a wider "has this ever happened"
    baseline, not just the one prior 12-month window).
    """
    non_year = replace(filters, years=(), periods=())
    scoped = apply_filters(df_all, non_year)
    dated = scoped.dropna(subset=["deal_date"]).copy()
    dated["deal_date"] = pd.to_datetime(dated["deal_date"])

    all_dated = df_all.dropna(subset=["deal_date"])
    if all_dated.empty:
        return None

    anchor = pd.to_datetime(all_dated["deal_date"]).max()
    current_start = anchor - timedelta(days=365)
    prior_end = current_start - timedelta(days=1)
    prior_start = prior_end - timedelta(days=365)

    current_df = dated[(dated["deal_date"] > current_start) & (dated["deal_date"] <= anchor)]
    prior_df = dated[(dated["deal_date"] > prior_start) & (dated["deal_date"] <= prior_end)]
    historical_df = dated[dated["deal_date"] <= current_start]

    windows = {
        "current": {
            "start": (current_start + timedelta(days=1)).date().isoformat(),
            "end": anchor.date().isoformat(),
            "deal_count": len(current_df),
        },
        "prior": {
            "start": (prior_start + timedelta(days=1)).date().isoformat(),
            "end": prior_end.date().isoformat(),
            "deal_count": len(prior_df),
        },
    }
    return windows, current_df, prior_df, historical_df


# ---------------------------------------------------------------------------
# Trends
# ---------------------------------------------------------------------------


def _by_year(df: pd.DataFrame, filters: FilterState) -> list[dict]:
    counts = aggregate(df, by="year", measure="count")
    values = aggregate(
        df, by="year", measure="sum", value_col="total_musd",
        exclude_mega=filters.exclude_mega_deals,
    )
    counts_map = {row["year"]: row["value"] for _, row in counts.frame.iterrows()}
    values_map = {row["year"]: row["value"] for _, row in values.frame.iterrows()}
    return [
        {
            "year": int(year),
            "deal_count": int(counts_map[year]),
            "disclosed_value_musd": values_map.get(year),
        }
        for year in sorted(counts_map)
    ]


def _top_technologies_by_count(current_df: pd.DataFrame, prior_df: pd.DataFrame) -> dict:
    cur = top_n(aggregate(current_df, by="technologies", measure="count"), _TOP_N)
    pri = aggregate(prior_df, by="technologies", measure="count")
    pri_map = {row["technologies"]: row["value"] for _, row in pri.frame.iterrows()}
    rows = []
    for _, row in cur.frame.iterrows():
        name, cur_n = row["technologies"], int(row["value"])
        pri_n = pri_map.get(name)
        change_pct = round((cur_n - pri_n) / pri_n * 100, 1) if pri_n else None
        rows.append({
            "name": name, "deal_count": cur_n,
            "prior_period_deal_count": int(pri_n) if pri_n is not None else 0,
            "change_pct": change_pct,
        })
    return {
        "unit": "deal-technology pairs",
        "note": "each deal is credited to every technology it lists; these do not sum to the view total",
        "rows": rows,
    }


def _top_technologies_by_value(
    current_df: pd.DataFrame, prior_df: pd.DataFrame, filters: FilterState
) -> dict:
    cur = top_n(
        aggregate(
            current_df, by="technologies", measure="sum", value_col="total_musd",
            exclude_mega=filters.exclude_mega_deals,
        ),
        _TOP_N,
    )
    pri = aggregate(
        prior_df, by="technologies", measure="sum", value_col="total_musd",
        exclude_mega=filters.exclude_mega_deals,
    )
    pri_map = {row["technologies"]: row["value"] for _, row in pri.frame.iterrows()}
    rows = []
    for _, row in cur.frame.iterrows():
        name, cur_v = row["technologies"], float(row["value"])
        pri_v = pri_map.get(name)
        change_pct = round((cur_v - pri_v) / pri_v * 100, 1) if pri_v else None
        rows.append({
            "name": name, "disclosed_value_musd": cur_v,
            "prior_period_value_musd": float(pri_v) if pri_v is not None else 0.0,
            "change_pct": change_pct,
        })
    return {
        "unit": "deal-technology pairs",
        "note": "each deal is credited to every technology it lists; these do not sum to the view total",
        "rows": rows,
    }


def _top_collaborators(current_df: pd.DataFrame, prior_df: pd.DataFrame) -> dict:
    cur = top_n(aggregate(current_df, by="collaborators", measure="count"), _TOP_N)
    pri = aggregate(prior_df, by="collaborators", measure="count")
    pri_map = {row["collaborators"]: row["value"] for _, row in pri.frame.iterrows()}
    rows = []
    for _, row in cur.frame.iterrows():
        name, cur_n = row["collaborators"], int(row["value"])
        pri_n = pri_map.get(name)
        change_pct = round((cur_n - pri_n) / pri_n * 100, 1) if pri_n else None
        rows.append({
            "name": name, "deal_count": cur_n,
            "prior_period_deal_count": int(pri_n) if pri_n is not None else 0,
            "change_pct": change_pct,
        })
    return {
        "unit": "deal-company pairs",
        "note": "a syndicate deal credits every collaborator listed; these do not sum to the view total",
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Analyst-miss detectors
# ---------------------------------------------------------------------------


def _share_shift(current_df: pd.DataFrame, prior_df: pd.DataFrame, column: str, label: str) -> list[dict]:
    cur_exploded = explode(current_df, column)
    pri_exploded = explode(prior_df, column)
    cur_total, pri_total = len(cur_exploded), len(pri_exploded)
    if cur_total == 0 or pri_total == 0:
        return []

    cur_counts = cur_exploded[column].value_counts()
    pri_counts = pri_exploded[column].value_counts()

    misses = []
    for value, cur_n in cur_counts.items():
        cur_n = int(cur_n)
        if cur_n < _MIN_SHARE_SHIFT_DEALS:
            continue
        pri_n = int(pri_counts.get(value, 0))
        pri_share = pri_n / pri_total
        if pri_share <= 0:
            continue
        cur_share = cur_n / cur_total
        ratio = cur_share / pri_share
        if ratio >= 2.0 or ratio <= 0.5:
            misses.append({
                "kind": "share_shift",
                "dimension": label,
                "subject": str(value),
                "numbers": {
                    "current_deal_count": cur_n,
                    "current_share_pct": round(cur_share * 100, 1),
                    "prior_share_pct": round(pri_share * 100, 1),
                    "ratio": round(ratio, 2),
                },
            })

    misses.sort(key=lambda m: (-max(m["numbers"]["ratio"], 1 / m["numbers"]["ratio"]), m["subject"]))
    return misses


def _phase_shift(df_filtered: pd.DataFrame) -> dict | None:
    if df_filtered.empty:
        # An empty boolean mask built from .apply() on a 0-row Series comes back
        # object-dtype, not bool -- df_filtered[mask] then reads as "select these
        # (zero) column labels" rather than "keep these (zero) rows", collapsing
        # license_deals to zero columns and breaking the "phase" lookup below.
        return None
    license_deals = df_filtered[
        df_filtered["deal_type_groups"].apply(lambda groups: "License" in groups)
    ]
    valid = license_deals[license_deals["phase"].isin(_PHASE_ORDINALS)].dropna(subset=["year"])
    if valid.empty:
        return None

    counts_by_year = valid.groupby("year").size()
    eligible_years = sorted(
        year for year, n in counts_by_year.items() if n >= _MIN_LICENSE_DEALS_PER_YEAR
    )
    if len(eligible_years) < 2:
        return None

    first_year, last_year = eligible_years[0], eligible_years[-1]

    def stats(year: float) -> dict:
        sub = valid[valid["year"] == year]
        ordinals = sub["phase"].map(_PHASE_ORDINALS)
        median_ordinal = float(ordinals.median())
        nearest_label = _ORDINAL_TO_PHASE[round(median_ordinal)]
        share_early = float((ordinals <= _PHASE_1_ORDINAL).mean())
        return {
            "year": int(year),
            "deal_count": len(sub),
            "median_phase": nearest_label,
            "share_at_or_before_phase1_pct": round(share_early * 100, 1),
        }

    first, last = stats(first_year), stats(last_year)
    first_ordinal = _PHASE_ORDINALS[first["median_phase"]]
    last_ordinal = _PHASE_ORDINALS[last["median_phase"]]
    if abs(last_ordinal - first_ordinal) < 1:
        return None

    return {
        "kind": "phase_shift",
        "dimension": "phase",
        "subject": "License deals",
        "numbers": {"first_period": first, "last_period": last},
    }


def _new_entrants(current_df: pd.DataFrame, prior_df: pd.DataFrame) -> dict | None:
    current_counts = explode(current_df, "collaborators")["collaborators"].value_counts()
    prior_names = set(explode(prior_df, "collaborators")["collaborators"])
    candidates = current_counts[~current_counts.index.isin(prior_names)]
    ranked = _ranked(candidates, _MIN_NEW_ENTRANT_DEALS, _TOP_N)
    if not ranked:
        return None
    return {
        "kind": "new_entrant",
        "dimension": "collaborators",
        "subject": None,
        "numbers": {"entrants": [{"name": n, "deal_count": c} for n, c in ranked]},
    }


def _quiet_exits(current_df: pd.DataFrame, historical_df: pd.DataFrame) -> dict | None:
    historical_counts = explode(historical_df, "collaborators")["collaborators"].value_counts()
    current_names = set(explode(current_df, "collaborators")["collaborators"])
    candidates = historical_counts[~historical_counts.index.isin(current_names)]
    ranked = _ranked(candidates, _MIN_QUIET_EXIT_DEALS, _TOP_N)
    if not ranked:
        return None
    return {
        "kind": "quiet_exit",
        "dimension": "collaborators",
        "subject": None,
        "numbers": {"exits": [{"name": n, "historical_deal_count": c} for n, c in ranked]},
    }


def _geography_shift(current_df: pd.DataFrame, prior_df: pd.DataFrame) -> dict | None:
    cur_total, pri_total = len(current_df), len(prior_df)
    if cur_total == 0 or pri_total == 0:
        return None

    cur_counts = current_df["based_at"].value_counts()
    pri_counts = prior_df["based_at"].value_counts()

    movers = []
    for geo in set(cur_counts.index) | set(pri_counts.index):
        if geo == "Unknown":  # normalize.py buckets missing geography here -- not a real shift
            continue
        cur_n = int(cur_counts.get(geo, 0))
        if cur_n < _MIN_GEOGRAPHY_DEALS:
            continue
        cur_share = cur_n / cur_total
        pri_share = int(pri_counts.get(geo, 0)) / pri_total
        delta_pp = (cur_share - pri_share) * 100
        if abs(delta_pp) >= _GEOGRAPHY_SHIFT_PP:
            movers.append({
                "geography": str(geo),
                "current_deal_count": cur_n,
                "current_share_pct": round(cur_share * 100, 1),
                "prior_share_pct": round(pri_share * 100, 1),
                "change_pp": round(delta_pp, 1),
            })

    if not movers:
        return None
    movers.sort(key=lambda m: (-abs(m["change_pp"]), m["geography"]))
    return {
        "kind": "geography_shift", "dimension": "based_at", "subject": None,
        "numbers": {"movers": movers[:_TOP_N]},
    }


def _disclosure_shift(current_df: pd.DataFrame, prior_df: pd.DataFrame) -> dict | None:
    def rates(df: pd.DataFrame) -> dict | None:
        n = len(df)
        if n == 0:
            return None
        disclosed_upfront_n = int(df["has_disclosed_upfront"].sum())
        zero_upfront_n = int((df["upfront_musd"] == 0).sum())
        return {
            "deal_count": n,
            "total_disclosed_rate_pct": round(float(df["has_disclosed_total"].mean()) * 100, 1),
            "upfront_disclosed_rate_pct": round(float(df["has_disclosed_upfront"].mean()) * 100, 1),
            "zero_upfront_count": zero_upfront_n,
            "zero_upfront_share_of_disclosed_upfront_pct": round(
                _rate(zero_upfront_n, disclosed_upfront_n) * 100, 1
            ) if disclosed_upfront_n else 0.0,
        }

    current, prior = rates(current_df), rates(prior_df)
    if current is None or prior is None:
        return None

    total_delta = current["total_disclosed_rate_pct"] - prior["total_disclosed_rate_pct"]
    upfront_delta = current["upfront_disclosed_rate_pct"] - prior["upfront_disclosed_rate_pct"]
    zero_share_high = current["zero_upfront_share_of_disclosed_upfront_pct"] >= (
        _ZERO_UPFRONT_SHARE_TRIGGER * 100
    )
    if abs(total_delta) < _DISCLOSURE_SHIFT_PP and abs(upfront_delta) < _DISCLOSURE_SHIFT_PP and not zero_share_high:
        return None

    return {
        "kind": "disclosure_shift", "dimension": "disclosure", "subject": None,
        "numbers": {
            "current": current, "prior": prior,
            "total_disclosed_rate_change_pp": round(total_delta, 1),
            "upfront_disclosed_rate_change_pp": round(upfront_delta, 1),
        },
    }


def _candidate_misses(
    df_filtered: pd.DataFrame,
    current_df: pd.DataFrame,
    prior_df: pd.DataFrame,
    historical_df: pd.DataFrame,
) -> list[dict]:
    misses: list[dict] = []
    misses += _share_shift(current_df, prior_df, "technologies", "technology")
    misses += _share_shift(current_df, prior_df, "deal_type_groups", "deal_type")

    for detector in (
        lambda: _phase_shift(df_filtered),
        lambda: _new_entrants(current_df, prior_df),
        lambda: _quiet_exits(current_df, historical_df),
        lambda: _geography_shift(current_df, prior_df),
        lambda: _disclosure_shift(current_df, prior_df),
    ):
        result = detector()
        if result is not None:
            misses.append(result)

    return misses


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------


def _snapshot(df: pd.DataFrame, filters: FilterState) -> dict:
    total = len(df)
    dated = int(df["year"].notna().sum())
    return {
        "deal_count": total,
        "dated_deal_count": dated,
        "disclosed_total_value_musd": summarize(
            df, "sum", "total_musd", exclude_mega=filters.exclude_mega_deals
        ).value,
        "median_total_musd": summarize(
            df, "median", "total_musd", exclude_mega=filters.exclude_mega_deals
        ).value,
        "median_upfront_musd": summarize(
            df, "median", "upfront_musd", exclude_mega=filters.exclude_mega_deals
        ).value,
        "deals_with_disclosed_total": int(df["has_disclosed_total"].sum()),
        "deals_missing_total": int((~df["has_disclosed_total"]).sum()),
        "deals_with_disclosed_upfront": int(df["has_disclosed_upfront"].sum()),
        "deals_missing_upfront": int((~df["has_disclosed_upfront"]).sum()),
        "deals_with_zero_upfront": int((df["upfront_musd"] == 0).sum()),
        "deals_missing_date": int(total - dated),
    }


def _caveats(pack_snapshot: dict, filters: FilterState, windows_available: bool) -> list[str]:
    caveats = []
    if pack_snapshot["deals_missing_date"]:
        caveats.append(
            f"{pack_snapshot['deals_missing_date']} of {pack_snapshot['deal_count']} deals in "
            "this view have no date and are excluded from year trends and all period comparisons."
        )
    if pack_snapshot["deals_missing_total"]:
        caveats.append(
            f"{pack_snapshot['deals_missing_total']} deals have no disclosed total value; "
            "money figures are based only on the deals that disclosed one, never treated as zero."
        )
    if filters.exclude_mega_deals:
        caveats.append("Mega-deals (≥ $10,000M total) are excluded from money figures by the active filter.")
    if not windows_available:
        caveats.append("No dated deals are available to compute period-over-period comparisons.")
    return caveats


# ---------------------------------------------------------------------------
# Comparison (lib.compare): the same numbers per compared year / period
# ---------------------------------------------------------------------------

_STAGE_COL = "stage"


def _change_pct(first: float | None, last: float | None) -> float | None:
    if first is None or last is None or not first:
        return None
    return round((last - first) / first * 100, 1)


def _share_table(frame: pd.DataFrame, column: str, groups: list[str]) -> dict[str, dict]:
    """{category: {group: (deal count, % of that group)}} for one dimension. The %
    is of the group's own rows (post-explode for list columns), as in the charts."""
    counts = aggregate(frame, by=column, measure="count", year_col=GROUP_COLUMN)
    pct = share(counts, within=GROUP_COLUMN)
    merged = counts.frame.merge(pct.frame, on=[column, GROUP_COLUMN], suffixes=("_n", "_pct"))
    table: dict[str, dict] = {}
    for _, row in merged.iterrows():
        table.setdefault(str(row[column]), {})[row[GROUP_COLUMN]] = (
            int(row["value_n"]), float(row["value_pct"]),
        )
    for cells in table.values():
        for group in groups:
            cells.setdefault(group, (0, 0.0))
    return table


def _top_categories(table: dict[str, dict], exclude: tuple[str, ...] = ()) -> list[str]:
    totals = [(-sum(n for n, _ in cells.values()), name) for name, cells in table.items()]
    return [name for _, name in sorted(totals) if name not in exclude][:_TOP_N]


def _group_rows(table: dict[str, dict], names: list[str], group: str) -> list[dict]:
    return [
        {"name": name, "deal_count": table[name][group][0], "share_pct": table[name][group][1]}
        for name in names
    ]


def _share_changes(table: dict[str, dict], first: str, last: str) -> list[dict]:
    """Biggest share moves between the first and the last group, in percentage
    points, over categories with enough deals to mean something."""
    moves = []
    for name, cells in table.items():
        (first_n, first_pct), (last_n, last_pct) = cells[first], cells[last]
        if first_n + last_n < _MIN_SHARE_SHIFT_DEALS:
            continue
        moves.append({
            "name": name, "from_share_pct": first_pct, "to_share_pct": last_pct,
            "change_pp": round(last_pct - first_pct, 1),
        })
    moves.sort(key=lambda m: (-abs(m["change_pp"]), m["name"]))
    return moves[:_TOP_N]


def _comparison(grouped: GroupedDeals, compare: CompareSpec, filters: FilterState) -> dict:
    frame, groups = grouped.frame, list(grouped.groups)
    spans = compare.spans
    stages = load_stage_groups()
    staged = add_stage_column(frame, stages, _STAGE_COL)

    tech = _share_table(frame, "technologies", groups)
    geo = _share_table(frame, "based_at", groups)
    stage = _share_table(staged, _STAGE_COL, groups)
    top_tech = _top_categories(tech)
    top_geo = _top_categories(geo, exclude=("Unknown",))

    rows = []
    for group in groups:
        part = frame[frame[GROUP_COLUMN] == group]
        collaborators = explode(part, "collaborators")["collaborators"].value_counts()
        first_year, last_year = spans[group]
        rows.append({
            "name": group,
            "from_year": first_year,
            "to_year": last_year,
            "years_covered": last_year - first_year + 1,
            **_kpi_values(part, filters),
            "deals_with_disclosed_total": int(part["has_disclosed_total"].sum()),
            "deals_with_disclosed_upfront": int(part["has_disclosed_upfront"].sum()),
            "stage_share_pct": {
                label: stage.get(label, {}).get(group, (0, 0.0))[1]
                for label in stages.labels
                if label != UNSPECIFIED_STAGE or stage.get(label, {}).get(group, (0, 0.0))[0]
            },
            "top_technologies": _group_rows(tech, top_tech, group),
            "top_geographies": _group_rows(geo, top_geo, group),
            "top_collaborators": [
                {"name": name, "deal_count": count} for name, count in _ranked(collaborators, 1, _TOP_N)
            ],
        })

    result: dict = {
        "unit": compare.unit,
        "note": (
            "share_pct is each group's own share (technology shares count a deal once per "
            "technology it lists). Groups are listed earliest first."
        ),
        "groups": rows,
        "deals_left_out": {"undated": grouped.undated, "outside_the_groups": grouped.outside},
        "groups_without_deals": list(grouped.empty_groups),
    }
    if len(rows) >= 2:
        first, last = rows[0], rows[-1]
        early = stages.labels[0]
        result["first_vs_last"] = {
            "from": first["name"],
            "to": last["name"],
            "kpi_change_pct": {
                key: _change_pct(first[key], last[key]) for key, _, _ in _KPI_FIELDS
            },
            "early_stage_share_change_pp": round(
                last["stage_share_pct"].get(early, 0.0) - first["stage_share_pct"].get(early, 0.0), 1
            ),
            "technology_share_changes": _share_changes(tech, first["name"], last["name"]),
            "geography_share_changes": _share_changes(
                {k: v for k, v in geo.items() if k != "Unknown"}, first["name"], last["name"]
            ),
        }
    return result


def _compare_windows(grouped: GroupedDeals, compare: CompareSpec):
    """The detectors' (windows, current, prior, historical) with the compared groups
    in place of trailing-12-month windows: current = the latest group, prior = the
    earliest, historical = every group before the latest. None with under 2 groups."""
    groups = list(grouped.groups)
    if len(groups) < 2:
        return None
    frame = grouped.frame
    first, last = groups[0], groups[-1]
    current_df = frame[frame[GROUP_COLUMN] == last]
    prior_df = frame[frame[GROUP_COLUMN] == first]
    historical_df = frame[frame[GROUP_COLUMN] != last]

    def window(name: str, part: pd.DataFrame) -> dict:
        first_year, last_year = compare.spans[name]
        return {"group": name, "from_year": first_year, "to_year": last_year, "deal_count": len(part)}

    windows = {
        "basis": "compared groups: current = the latest group, prior = the earliest",
        "current": window(last, current_df),
        "prior": window(first, prior_df),
    }
    return windows, current_df, prior_df, historical_df


def _compare_caveats(grouped: GroupedDeals, compare: CompareSpec) -> list[str]:
    caveats = []
    left_out = grouped.undated + grouped.outside
    if left_out:
        caveats.append(
            f"{left_out} deals matching the filters are not in any compared {compare.unit} "
            f"({grouped.undated} have no date) and are left out of every figure here."
        )
    lengths = {end - start + 1 for name, (start, end) in compare.spans.items() if name in grouped.groups}
    if len(lengths) > 1:
        caveats.append(
            "The compared periods cover different numbers of years, so compare shares and "
            "medians between them rather than raw deal counts or total values."
        )
    if grouped.empty_groups:
        caveats.append(f"No deals with the current filters in: {', '.join(grouped.empty_groups)}.")
    return caveats


def build_fact_pack(
    df_filtered: pd.DataFrame,
    df_all: pd.DataFrame,
    filters: FilterState,
    compare: CompareSpec | None = None,
) -> dict:
    """The complete, JSON-serializable fact pack for the current filtered view.
    Every number the AI Market Brief may cite lives here -- lib.brief validates
    every figure in the model's output against exactly this structure.

    With an active `compare` the pack covers the compared deals and gains `comparison`
    (see the module docstring); otherwise it is unchanged, key for key.
    """
    comparing = compare is not None and compare.active
    grouped = assign_compare_group(df_filtered, compare) if comparing else None
    view_df = grouped.frame if comparing else df_filtered
    year_range = data_year_range(df_all)

    windows_result = _compare_windows(grouped, compare) if comparing else _date_windows(df_all, filters)
    if windows_result is None:
        periods = None
        candidate_misses: list[dict] = []
    else:
        windows, current_df, prior_df, historical_df = windows_result
        periods = windows
        candidate_misses = _candidate_misses(view_df, current_df, prior_df, historical_df)

    snapshot = _snapshot(view_df, filters)

    trends = {"by_year": _by_year(view_df, filters)}
    if windows_result is not None:
        trends["top_technologies_by_count"] = _top_technologies_by_count(current_df, prior_df)
        trends["top_technologies_by_value"] = _top_technologies_by_value(current_df, prior_df, filters)
        trends["top_collaborators"] = _top_collaborators(current_df, prior_df)

    view = {
        "filters": describe(filters),
        "exclude_mega_deals": filters.exclude_mega_deals,
        "mega_deal_threshold_musd": 10_000,
        "data_year_range": list(year_range),
    }
    caveats = _caveats(snapshot, filters, windows_result is not None or comparing)
    if comparing:
        view["comparing"] = list(grouped.groups)
        kpis = {
            "current": _kpi_values(view_df, filters),
            "prior": None,
            "prior_period_years": None,
            "prior_period_absent_reason": (
                "a comparison is active: 'current' covers all compared deals together; "
                "the per-group figures are in comparison.groups"
            ),
        }
        caveats += _compare_caveats(grouped, compare)
    else:
        kpis = _kpis(df_filtered, df_all, filters, year_range)

    pack = {
        "version": FACT_PACK_VERSION,
        "view": view,
        "kpis": kpis,
        "periods": periods,
        "snapshot": snapshot,
        "trends": trends,
        "candidate_misses": candidate_misses,
        "caveats": caveats,
    }
    if comparing:
        pack["comparison"] = _comparison(grouped, compare, filters)
    return _jsonify(pack)


def _money_text(value) -> str:
    return "not disclosed" if value is None else f"${value:,.0f}M"


def comparison_lines(fact_pack: dict) -> list[str]:
    """One plain-English line per compared group (empty without a comparison) -- for
    the AI-unavailable fallback and the report's KPI block."""
    comparison = fact_pack.get("comparison")
    if not comparison:
        return []
    return [
        (
            f"{group['name']}: {group['deal_count']:,.0f} deals · total disclosed value "
            f"{_money_text(group['disclosed_total_value_musd'])} · median deal size "
            f"{_money_text(group['median_total_musd'])} · median upfront "
            f"{_money_text(group['median_upfront_musd'])}."
        )
        for group in comparison["groups"]
    ]


def snapshot_lines(fact_pack: dict) -> list[str]:
    """Plain-English rendering of the snapshot, for the AI-unavailable fallback
    -- matches the formatting components/kpis.py and components/states.py
    already use ("$1,234M" / "not disclosed").
    """
    snapshot = fact_pack["snapshot"]
    money = _money_text

    lines = [
        (
            f"{snapshot['deal_count']:,} deals in view "
            f"({snapshot['dated_deal_count']:,} dated, {snapshot['deals_missing_date']:,} without a date)."
        ),
        f"Disclosed total value: {money(snapshot['disclosed_total_value_musd'])}.",
        f"Median deal size: {money(snapshot['median_total_musd'])}.",
        f"Median upfront: {money(snapshot['median_upfront_musd'])}.",
        (
            f"{snapshot['deals_with_disclosed_total']:,} of {snapshot['deal_count']:,} deals disclosed "
            f"a total value; {snapshot['deals_with_disclosed_upfront']:,} disclosed an upfront "
            f"({snapshot['deals_with_zero_upfront']:,} of those disclosed as $0M)."
        ),
    ]
    lines.extend(comparison_lines(fact_pack))
    lines.extend(fact_pack["caveats"])
    return lines
