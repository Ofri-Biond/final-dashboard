"""Compare mode: which deals fall in which comparison group ("2025", or a named
period like "2022–2024"), and the validation and URL round-trip around that. Pure --
no `streamlit` import -- so the chart builders, the report and the UI control share
one definition.

A deal belongs to exactly one group (periods may not overlap). Undated deals and
deals outside every group can't be placed, so they are left out of compare views --
and counted, so the caption can say how many.

Nothing here raises on bad input (old or tampered URLs): unusable values are
dropped and the caller ends up with the Off spec.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import pairwise

import pandas as pd

OFF = "Off"
BY_YEAR = "By year"
PERIODS = "Custom periods"
MODES = (OFF, BY_YEAR, PERIODS)

MAX_YEARS = 5
MAX_PERIODS = 3
MAX_NAME_LENGTH = 30
GROUP_COLUMN = "compare_group"

# Period names are user text that ends up in Plotly legends (which render HTML), the
# PDF and the URL: drop markup/delimiter characters instead of trying to escape them.
_UNSAFE_NAME_CHARS = re.compile(r"[;:<>&\"'\x00-\x1f\x7f]")
_RANGE = re.compile(r"^(\d{4})-(\d{4})$")


@dataclass(frozen=True)
class Period:
    name: str
    start: int
    end: int

    @property
    def years(self) -> range:
        return range(self.start, self.end + 1)


@dataclass(frozen=True)
class CompareSpec:
    mode: str = OFF
    years: tuple[int, ...] = field(default_factory=tuple)  # BY_YEAR
    periods: tuple[Period, ...] = field(default_factory=tuple)  # PERIODS
    as_share: bool = False  # count charts as "% of group" instead of deal counts

    @property
    def active(self) -> bool:
        return self.mode in (BY_YEAR, PERIODS)

    @property
    def unit(self) -> str:
        """What one group is called in titles and captions: "year" or "period"."""
        return "year" if self.mode == BY_YEAR else "period"

    @property
    def spans(self) -> dict[str, tuple[int, int]]:
        """Group label -> (first year, last year) it covers."""
        if self.mode == BY_YEAR:
            return {str(y): (y, y) for y in self.years}
        if self.mode == PERIODS:
            return {p.name: (p.start, p.end) for p in self.periods}
        return {}

    @property
    def covered_years(self) -> tuple[int, ...]:
        """Every year that belongs to some group, ascending."""
        years = {y for start, end in self.spans.values() for y in range(start, end + 1)}
        return tuple(sorted(years))

    @property
    def groups(self) -> tuple[str, ...]:
        """Group labels in display order: years ascending, periods by start year."""
        if self.mode == BY_YEAR:
            return tuple(str(y) for y in sorted(set(self.years)))
        if self.mode == PERIODS:
            return tuple(p.name for p in sorted(self.periods, key=lambda p: (p.start, p.end)))
        return ()


OFF_SPEC = CompareSpec()


@dataclass(frozen=True)
class GroupedDeals:
    frame: pd.DataFrame  # deals that landed in a group, plus a GROUP_COLUMN column
    groups: tuple[str, ...]  # groups that have at least one deal, in display order
    undated: int  # deals with no year (can't be placed)
    outside: int  # dated deals in no group
    empty_groups: tuple[str, ...]  # chosen groups with no deals in this view


def default_period_name(start: int, end: int) -> str:
    return str(start) if start == end else f"{start}–{end}"


def sanitize_name(raw: object, fallback: str = "") -> str:
    """Safe, short display name: markup/delimiters stripped, whitespace collapsed,
    capped at MAX_NAME_LENGTH. `fallback` when nothing usable is left."""
    text = _UNSAFE_NAME_CHARS.sub("", raw) if isinstance(raw, str) else ""
    text = " ".join(text.split())[:MAX_NAME_LENGTH].strip()
    return text or fallback


def parse_periods(raw: object, allowed_years: Iterable[int] | None = None) -> tuple[Period, ...]:
    """Periods from the URL form "2022-2024:Early;2025-2026:Recent". Malformed
    entries are dropped; at most MAX_PERIODS are kept. With `allowed_years`, an entry
    whose range lies entirely outside the data is dropped too."""
    if not isinstance(raw, str) or not raw:
        return ()
    allowed = set(allowed_years) if allowed_years is not None else None
    periods: list[Period] = []
    for entry in raw.split(";"):
        span, _, name = entry.partition(":")
        match = _RANGE.match(span.strip())
        if not match:
            continue
        start, end = int(match.group(1)), int(match.group(2))
        if allowed is not None and not allowed.intersection(range(start, end + 1)):
            continue
        periods.append(Period(sanitize_name(name, default_period_name(start, end)), start, end))
        if len(periods) == MAX_PERIODS:
            break
    return tuple(periods)


def serialize_periods(periods: Iterable[Period]) -> str:
    """URL form. A period named by its own range is written as just "2022-2024"."""
    return ";".join(
        f"{p.start}-{p.end}"
        if p.name == default_period_name(p.start, p.end)
        else f"{p.start}-{p.end}:{sanitize_name(p.name)}"
        for p in periods
    )


def parse_years(raw: object, allowed_years: Iterable[int]) -> tuple[int, ...]:
    """Years from a list or "2024,2025" string, keeping only years in the data (at
    most MAX_YEARS, ascending)."""
    allowed = set(allowed_years)
    values = raw.split(",") if isinstance(raw, str) else raw if isinstance(raw, (list, tuple)) else []
    years: set[int] = set()
    for value in values:
        try:
            year = int(value)
        except (TypeError, ValueError):
            continue
        if year in allowed:
            years.add(year)
    return tuple(sorted(years))[:MAX_YEARS]


def compare_mode(token: object) -> str:
    """`token` if it names a mode, else Off. Never raises."""
    return token if isinstance(token, str) and token in MODES else OFF


def validate(spec: CompareSpec) -> list[str]:
    """User-facing problems that stop `spec` from being compared; empty when fine."""
    errors: list[str] = []
    if spec.mode == BY_YEAR:
        if not spec.years:
            errors.append("Pick at least one year to compare.")
    elif spec.mode == PERIODS:
        if len(spec.periods) < 2:
            errors.append("Add at least two periods to compare.")
        for period in spec.periods:
            if period.start > period.end:
                errors.append(f"{period.name}: the start year is after the end year.")
        ordered = sorted((p for p in spec.periods if p.start <= p.end), key=lambda p: p.start)
        overlaps = [
            f"{earlier.name} and {later.name} overlap -- a deal can only be in one period."
            for earlier, later in pairwise(ordered) if later.start <= earlier.end
        ]
        errors += overlaps
        names = [p.name.casefold() for p in spec.periods]
        if not overlaps and len(set(names)) != len(names):
            errors.append("Each period needs its own name.")
    return errors


def _year_to_group(spec: CompareSpec) -> dict[int, str]:
    if spec.mode == BY_YEAR:
        return {y: str(y) for y in spec.years}
    mapping: dict[int, str] = {}
    for period in sorted(spec.periods, key=lambda p: (p.start, p.end)):
        for year in period.years:
            mapping.setdefault(year, period.name)  # first period wins if ranges ever overlap
    return mapping


def assign_compare_group(df: pd.DataFrame, spec: CompareSpec) -> GroupedDeals:
    """`df` restricted to deals that fall in one of `spec`'s groups, with a GROUP_COLUMN
    column. Undated deals and deals outside every group are dropped and counted."""
    if not spec.active:
        return GroupedDeals(df, (), 0, 0, ())
    if "year" not in df.columns:
        empty = df.iloc[0:0].assign(**{GROUP_COLUMN: pd.Series(dtype=object)})
        return GroupedDeals(empty, (), len(df), 0, spec.groups)

    years = df["year"]
    group = years.map(_year_to_group(spec))  # NaN year or unlisted year -> NaN
    placed = group.notna()
    undated = int(years.isna().sum())
    outside = int((~placed & years.notna()).sum())
    frame = df.assign(**{GROUP_COLUMN: group})[placed]

    present = set(frame[GROUP_COLUMN].unique())
    return GroupedDeals(
        frame=frame,
        groups=tuple(g for g in spec.groups if g in present),
        undated=undated,
        outside=outside,
        empty_groups=tuple(g for g in spec.groups if g not in present),
    )


def describe(spec: CompareSpec, grouped: GroupedDeals) -> str:
    """One line for captions and the report cover, e.g.
    "Comparing 2022–2024 vs 2025–2026 · 14 deals left out (9 undated, 5 outside the periods)".
    A single group reads "Showing 2025 only": that is a focus, not a comparison."""
    if not spec.active:
        return ""
    if not grouped.groups:
        text = f"No deals in the chosen {spec.unit}s"
    elif len(grouped.groups) == 1:
        text = f"Showing {grouped.groups[0]} only"
    else:
        text = f"Comparing {' vs '.join(grouped.groups)}"
    left_out = grouped.undated + grouped.outside
    if left_out:
        parts = []
        if grouped.undated:
            parts.append(f"{grouped.undated:,} undated")
        if grouped.outside:
            parts.append(f"{grouped.outside:,} outside the {spec.unit}s")
        text += f" · {left_out:,} deal{'s' if left_out != 1 else ''} left out ({', '.join(parts)})"
    return text


def group_table(spec: CompareSpec, grouped: GroupedDeals) -> pd.DataFrame:
    """Group, from, to, deals -- the "Compare groups" sheet of the Excel report."""
    counts = grouped.frame[GROUP_COLUMN].value_counts() if GROUP_COLUMN in grouped.frame else {}
    spans = spec.spans
    rows = [
        {"Group": g, "From": spans[g][0], "To": spans[g][1], "Deals": int(counts.get(g, 0))}
        for g in spec.groups if g in spans
    ]
    return pd.DataFrame(rows, columns=["Group", "From", "To", "Deals"])
