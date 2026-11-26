"""Plain-English finding sentences from an already-computed Aggregate. Pure
functions, no Streamlit, no re-aggregation -- callers pass the same Aggregate
they hand to a chart factory in components/charts.py.
"""

from lib.aggregate import Aggregate, group_column


def _fmt(value: float) -> str:
    return f"{value:,.0f}"


def _label(value: object) -> str:
    """Render a group key as text. A "year" group column is float64 in the real
    data (pandas upcasts int+None to float for the undated rows) -- print whole
    numbers as "2024", never "2024.0".
    """
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def trend_finding(agg: Aggregate, noun: str) -> str:
    """`agg` grouped by a single, sortable period column (e.g. year). `noun` is the
    sentence subject, e.g. "Deal count".
    """
    frame = agg.frame
    if frame.empty:
        return f"Not enough data to describe the {noun.lower()} trend."

    group_col = group_column(agg)
    frame = frame.sort_values(group_col)
    peak = frame.loc[frame["value"].idxmax()]
    latest = frame.iloc[-1]

    if len(frame) < 2:
        return f"{noun} totals {_fmt(latest['value'])} in {_label(latest[group_col])}."

    prev = frame.iloc[-2]
    if latest["value"] > prev["value"]:
        trend = "climbing"
    elif latest["value"] < prev["value"]:
        trend = "cooling"
    else:
        trend = "flat"

    if peak[group_col] == latest[group_col]:
        return (
            f"{noun} peaked in {_label(latest[group_col])} at {_fmt(latest['value'])} "
            f"and is still {trend}."
        )
    return (
        f"{noun} peaked in {_label(peak[group_col])} ({_fmt(peak['value'])}) and is {trend} — "
        f"{_fmt(latest['value'])} in {_label(latest[group_col])}."
    )


def leader_finding(agg: Aggregate, noun: str) -> str:
    """`agg` grouped by one category (e.g. technology), unranked. `noun` is the unit
    being counted, e.g. "deals".
    """
    frame = agg.frame
    if frame.empty:
        return f"No {noun} in this selection."

    group_col = group_column(agg)
    ranked = frame.sort_values("value", ascending=False)
    top = ranked.iloc[0]

    if len(ranked) == 1:
        return f"{_label(top[group_col])} is the only entry, with {_fmt(top['value'])} {noun}."

    second = ranked.iloc[1]
    return (
        f"{_label(top[group_col])} leads with {_fmt(top['value'])} {noun}, ahead of "
        f"{_label(second[group_col])} ({_fmt(second['value'])})."
    )


def mix_finding(agg: Aggregate, within: str) -> str:
    """`agg` is a `share()` result (values are percentages) grouped by category and
    `within` (e.g. year). Describes how the largest current category has moved.
    """
    frame = agg.frame
    if frame.empty:
        return "Not enough data to describe the mix."

    group_col = group_column(agg, within)
    periods = sorted(frame[within].unique())
    last_period = periods[-1]
    last_frame = frame[frame[within] == last_period].sort_values("value", ascending=False)
    if last_frame.empty:
        return "Not enough data to describe the mix."
    leader = last_frame.iloc[0]

    if len(periods) < 2:
        return f"{_label(leader[group_col])} leads the mix at {leader['value']:.0f}%."

    first_period = periods[0]
    first_frame = frame[frame[within] == first_period]
    matching = first_frame[first_frame[group_col] == leader[group_col]]
    first_share = float(matching["value"].iloc[0]) if not matching.empty else 0.0

    if leader["value"] > first_share:
        direction = "grew"
    elif leader["value"] < first_share:
        direction = "shrank"
    else:
        direction = "held steady"

    return (
        f"{_label(leader[group_col])} {direction} from {first_share:.0f}% to "
        f"{leader['value']:.0f}% of the mix between {_label(first_period)} and "
        f"{_label(last_period)}."
    )


def concentration_finding(agg: Aggregate, noun: str, top: int = 3) -> str:
    """`agg` grouped by one category, unranked. `noun` names the group, e.g.
    "regions". Reports what share of the total the top `top` groups hold.
    """
    frame = agg.frame
    total = frame["value"].sum() if not frame.empty else 0
    if not total:
        return f"No {noun} data in this selection."

    ranked = frame.sort_values("value", ascending=False).head(top)
    share = ranked["value"].sum() / total * 100
    return f"The top {len(ranked)} {noun} account for {share:.0f}% of the total."


def stage_split_finding(agg: Aggregate, stage_ranges: dict[str, str], unspecified: str) -> str:
    """`agg` = deal count per stage (e.g. "Early stage"/"Late stage"/"Unspecified").
    `stage_ranges` maps a stage to its phase range for the sentence ("Discovery–Phase 1/2").
    Names the split, not the biggest single phase -- "Preclinical leads" would be the
    same always-true headline the client asked to remove from Where & What.
    """
    frame = agg.frame
    total = frame["value"].sum() if not frame.empty else 0
    if not total:
        return "No deals with a phase in this selection."

    group_col = group_column(agg)
    shares = frame.groupby(group_col)["value"].sum() / total * 100
    parts = []
    for stage, phase_range in stage_ranges.items():
        share = float(shares.get(stage, 0.0))
        label = f"{stage.lower()} ({phase_range})" if phase_range and not parts else stage.lower()
        parts.append(f"{share:.0f}% {label}")
    if not parts:
        return "No stage groups are configured."
    sentence = f"{parts[0]}" + (f", {', '.join(parts[1:])}" if len(parts) > 1 else "")
    unspecified_share = float(shares.get(unspecified, 0.0))
    if unspecified_share >= 0.5:
        sentence += f"; {unspecified_share:.0f}% have no phase recorded"
    return sentence[0].upper() + sentence[1:] + "."


def share_shift_finding(
    agg: Aggregate,
    within: str,
    category: str,
    counts: Aggregate | None = None,
    min_deals: int = 1,
    order: list | None = None,
) -> str:
    """`agg` is a `share()` result grouped by category and `within` (e.g. year).
    Tracks one named `category` (e.g. "Early stage") from the first to the last period
    (`order` = the periods in the order they should be read, for named compare periods).
    With `counts` (the deal counts behind `agg`), periods with fewer than `min_deals`
    deals are skipped -- "100% in 2010" off a single deal is not a trend.
    """
    frame = agg.frame
    if frame.empty:
        return "Not enough dated deals to show a trend."

    group_col = group_column(agg, within)
    present = set(frame[within].unique())
    periods = [p for p in order if p in present] if order else sorted(present)
    if counts is not None and min_deals > 1:
        per_period = counts.frame.groupby(within)["value"].sum()
        periods = [p for p in periods if per_period.get(p, 0) >= min_deals]
        if not periods:
            return f"Too few dated deals per period to show a {category.lower()} trend."
    tracked = frame[frame[group_col] == category].set_index(within)["value"]

    def share_in(period) -> float:
        return float(tracked.get(period, 0.0))

    last = periods[-1]
    if len(periods) < 2:
        return f"{category} is {share_in(last):.0f}% of deals in {_label(last)}."

    first = periods[0]
    start, end = share_in(first), share_in(last)
    if round(end) > round(start):
        direction = "rose"
    elif round(end) < round(start):
        direction = "fell"
    else:
        return f"{category} held at {end:.0f}% of deals between {_label(first)} and {_label(last)}."
    return (
        f"{category} {direction} from {start:.0f}% of deals in {_label(first)} "
        f"to {end:.0f}% in {_label(last)}."
    )


def extremes_finding(agg: Aggregate, measure: str) -> str:
    """`agg` = one percentage per category (e.g. early-stage share per technology).
    `measure` names it in the sentence, e.g. "early-stage". Highest and lowest."""
    frame = agg.frame
    if frame.empty:
        return "Not enough deals to compare in this selection."

    group_col = group_column(agg)
    ranked = frame.sort_values("value", ascending=False)
    top = ranked.iloc[0]
    if len(ranked) == 1:
        return f"{_label(top[group_col])}: {top['value']:.0f}% of its deals are {measure}."
    bottom = ranked.iloc[-1]
    return (
        f"Highest {measure} share: {_label(top[group_col])} ({top['value']:.0f}% of its deals); "
        f"lowest: {_label(bottom[group_col])} ({bottom['value']:.0f}%)."
    )


def peak_cell_finding(values: Aggregate, counts: Aggregate, label: str, min_n: int) -> str:
    """Highest money cell in a category x period grid, counting only cells with at
    least `min_n` disclosed deals (the same rule the heatmap uses to blank cells).
    `label` names the measure, e.g. "median upfront".
    """
    if values.frame.empty:
        return f"No disclosed {label} in this selection."

    keys = [c for c in values.frame.columns if c != "value"]
    merged = values.frame.merge(
        counts.frame.rename(columns={"value": "n"}), on=keys, how="left"
    )
    reliable = merged[merged["n"].fillna(0) >= min_n]
    if reliable.empty:
        return f"Too few disclosed deals to compare {label} in this selection."

    top = reliable.loc[reliable["value"].idxmax()]
    category, period = top[keys[0]], top[keys[1]] if len(keys) > 1 else None
    where = f" in {_label(period)}" if period is not None else ""
    return (
        f"Highest {label}: {_label(category)}{where} "
        f"(${top['value']:,.0f}M, n={int(top['n'])})."
    )


def group_change_finding(
    agg: Aggregate,
    group: str,
    group_order: list[str],
    noun: str,
    min_total: int = 1,
    as_percent: bool = False,
) -> str:
    """`agg` = one value per (category, compare `group`). Says which category rose and
    which fell the most between the first and the last group in `group_order`.
    `noun` is the unit ("deals"); `as_percent` formats values as "% of the group".
    Categories with fewer than `min_total` across the groups are skipped -- a swing
    from 1 to 3 deals isn't a trend. One group only: falls back to the leader sentence.
    """
    frame = agg.frame
    if frame.empty:
        return f"No {noun} in this selection."

    category = group_column(agg, group)
    present = set(frame[group].unique())
    groups = [g for g in group_order if g in present]
    if len(groups) < 2:
        totals = frame.groupby(category)["value"].sum().reset_index()
        return leader_finding(Aggregate(frame=totals, coverage=agg.coverage), noun)

    first, last = groups[0], groups[-1]
    table = frame.pivot_table(index=category, columns=group, values="value", aggfunc="sum")
    table = table.reindex(columns=[first, last]).fillna(0.0)
    table = table[table.sum(axis=1) >= min_total]
    if table.empty:
        return f"Too few {noun} per category to compare {first} with {last}."

    def show(value: float) -> str:
        return f"{value:.0f}%" if as_percent else _fmt(value)

    def span(name: object) -> str:
        arrow = f"{show(table.at[name, first])} → {show(table.at[name, last])}"
        return f"({arrow})" if as_percent else f"({arrow} {noun})"

    delta = table[last] - table[first]
    parts = []
    if delta.max() > 0:
        top = delta.idxmax()
        parts.append(f"{_label(top)} rose the most {span(top)}")
    if delta.min() < 0:
        bottom = delta.idxmin()
        parts.append(f"{_label(bottom)} fell the most {span(bottom)}")
    if not parts:
        return f"No category changed between {first} and {last}."
    return f"From {first} to {last}, {'; '.join(parts)}."
