"""Pure Plotly figure factories: Aggregate -> go.Figure. No `streamlit` import --
keeps these reusable by the future PDF/report renderer and unit-testable without
a Streamlit runtime. Trace styling (bar corner radius, spline lines, donut hole,
colorway) comes from the "biond" template registered in assets/theme.py and
applies automatically to any go.Figure built after assets.theme.register() runs.
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from assets.theme import CARD, SLATE, TEAL, UNSPECIFIED_COLOR, tint
from lib.aggregate import Aggregate, group_column

_OTHER_LABEL = "Other"

# Money values are already in $M. Spell that out on every money axis and hover so
# Plotly never auto-abbreviates ("153.173k" for $153,173M reads as $153 thousand).
_MONEY_TICKS = {"tickprefix": "$", "ticksuffix": "M", "tickformat": ",.0f"}
_NO_VALUES_NOTE = "No disclosed values in this view"


def _label(value: object) -> str:
    """Render an axis category as text. A "year" group column is float64 in the
    real data (pandas upcasts int+None to float for the undated rows) -- print
    whole numbers as "2024", never "2024.0".
    """
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _year_axis(fig: go.Figure) -> None:
    """Years as discrete categories, ascending: only years with data get a slot, so
    a selection like 2010 + 2026 shows two adjacent bars -- not a continuous axis
    with "2,023.5" ticks implying data between them."""
    fig.update_xaxes(type="category", categoryorder="category ascending")


def _no_values_note(fig: go.Figure, axis: int, text: str = _NO_VALUES_NOTE) -> None:
    """Centered note over subplot `axis` (1-based) when it has nothing to draw, so a
    slice with no disclosed money shows why instead of a bare empty axis."""
    fig.add_annotation(
        text=text, xref=f"x{axis} domain", yref=f"y{axis} domain",
        x=0.5, y=0.5, showarrow=False, font={"color": SLATE},
    )


def empty_figure(text: str) -> go.Figure:
    """A figure that only says why there's nothing to draw -- no bare axes. Works the
    same on screen and in the PDF export."""
    fig = go.Figure()
    fig.add_annotation(
        text=text, xref="paper", yref="paper", x=0.5, y=0.5,
        showarrow=False, font={"color": SLATE, "size": 14},
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(showlegend=False)
    return fig


def trend_bars_and_value(
    counts: Aggregate, values: Aggregate, count_label: str, value_label: str
) -> go.Figure:
    """Deal count and disclosed value as bars over the same year axis, stacked in
    two rows rather than sharing one axis (no dual axes). Bars, not a line: the
    selected years needn't be contiguous, so nothing connects one to the next.
    """
    count_col = group_column(counts)
    value_col = group_column(values)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08)
    fig.add_trace(
        go.Bar(
            x=counts.frame[count_col].map(_label), y=counts.frame["value"], name=count_label,
            hovertemplate="%{x}: %{y:,} deals<extra></extra>",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Bar(
            x=values.frame[value_col].map(_label), y=values.frame["value"], name=value_label,
            hovertemplate="%{x}: $%{y:,.0f}M<extra></extra>",
        ),
        row=2, col=1,
    )
    fig.update_yaxes(title_text=count_label, row=1, col=1)
    # automargin: widen the left margin to fit tick labels like "$150,000M" instead of clipping them
    fig.update_yaxes(title_text=value_label, row=2, col=1, automargin=True, **_MONEY_TICKS)
    if values.frame.empty:
        _no_values_note(fig, axis=2)
    _year_axis(fig)
    fig.update_layout(showlegend=False)
    return fig


def _ordered(present: list, order: list | None) -> list:
    """`present` categories in `order` first, then any unlisted ones as they came --
    a category missing from `order` is still drawn, never silently dropped."""
    if not order:
        return present
    listed = [c for c in order if c in present]
    return listed + [c for c in present if c not in listed]


def stacked_share(
    agg: Aggregate,
    x: str,
    color: str,
    x_title: str = "Year",
    order: list[str] | None = None,
    colors: dict[str, str] | None = None,
) -> go.Figure:
    """100%-stacked bars: `agg` is a share() result (values already percentages),
    grouped by `color` within `x`. `order` fixes the stacking/legend order (first =
    bottom) and `colors` pins a color per category; both optional.
    """
    if agg.frame.empty:
        return empty_figure("No dated deals in this view")
    fig = go.Figure()
    for category in _ordered(list(agg.frame[color].unique()), order):
        subset = agg.frame[agg.frame[color] == category].sort_values(x)
        marker = {"color": colors[category]} if colors and category in colors else None
        fig.add_trace(
            go.Bar(
                x=subset[x].map(_label), y=subset["value"], name=str(category), marker=marker,
                hovertemplate=f"%{{x}} · {category}: %{{y:.0f}}%<extra></extra>",
            )
        )
    fig.update_layout(
        barmode="stack", xaxis_title=x_title, yaxis_title="% of deals", legend_traceorder="normal",
    )
    fig.update_yaxes(range=[0, 100], ticksuffix="%")
    _year_axis(fig)
    return fig


def phase_bars(
    agg: Aggregate,
    order: list[str],
    stage_by_phase: dict[str, str],
    stage_order: list[str],
    stage_palette: dict[str, str],
) -> go.Figure:
    """Deal count per phase as horizontal bars, earliest phase on top (in `order`),
    each bar colored by its development stage (one legend entry per stage)."""
    if agg.frame.empty or agg.frame["value"].sum() == 0:
        return empty_figure("No deals with a phase in this view")

    group_col = group_column(agg)
    frame = agg.frame.copy()
    frame[group_col] = frame[group_col].astype(str)
    total = frame["value"].sum()
    frame["share"] = frame["value"] / total * 100
    frame["stage"] = frame[group_col].map(lambda p: stage_by_phase.get(p, stage_order[-1]))
    phases = _ordered(list(frame[group_col]), order)

    fig = go.Figure()
    for stage in _ordered(list(frame["stage"].unique()), stage_order):
        subset = frame[frame["stage"] == stage]
        fig.add_trace(
            go.Bar(
                x=subset["value"], y=subset[group_col], orientation="h", name=stage,
                marker={"color": stage_palette.get(stage, UNSPECIFIED_COLOR)},
                customdata=subset["share"],
                hovertemplate="%{y}: %{x:,} deals (%{customdata:.0f}%)<extra></extra>",
            )
        )
    fig.update_yaxes(
        categoryorder="array", categoryarray=list(reversed(phases)), automargin=True,
    )
    fig.update_layout(
        xaxis_title="Deals", yaxis_title=None, barmode="stack", legend_traceorder="normal"
    )
    return fig


def share_bars(
    share_agg: Aggregate,
    counts_agg: Aggregate,
    category: str,
    segment: str,
    category_order: list[str],
    segment_order: list[str],
    colors: dict[str, str],
) -> go.Figure:
    """Horizontal 100%-stacked bars: one row per `category` (first in
    `category_order` on top, labelled with its deal count), split into `segment`s.
    `share_agg` holds the percentages, `counts_agg` the deal counts behind them."""
    if share_agg.frame.empty:
        return empty_figure("Not enough deals to cross in this view")

    keys = [category, segment]
    frame = share_agg.frame.merge(
        counts_agg.frame.rename(columns={"value": "deals"}), on=keys, how="left"
    )
    frame["deals"] = frame["deals"].fillna(0).astype(int)
    n_by_category = frame.groupby(category)["deals"].sum()
    rows = [c for c in category_order if c in n_by_category.index]
    row_label = {c: f"{c} (n={n_by_category[c]:,})" for c in rows}
    frame = frame[frame[category].isin(rows)]

    fig = go.Figure()
    for seg in _ordered(list(frame[segment].unique()), segment_order):
        subset = frame[frame[segment] == seg]
        fig.add_trace(
            go.Bar(
                x=subset["value"], y=subset[category].map(row_label), orientation="h",
                name=str(seg), marker={"color": colors.get(seg, UNSPECIFIED_COLOR)},
                customdata=subset["deals"],
                hovertemplate=(
                    f"%{{y}} · {seg}: %{{x:.0f}}% (%{{customdata:,}} deals)<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        barmode="stack", xaxis_title="% of the technology's deals", yaxis_title=None,
        legend_traceorder="normal",
    )
    fig.update_xaxes(range=[0, 100], ticksuffix="%")
    fig.update_yaxes(
        categoryorder="array", categoryarray=[row_label[c] for c in reversed(rows)],
        automargin=True,
    )
    return fig


def money_heatmap(
    values: Aggregate,
    counts: Aggregate,
    row: str,
    col: str,
    row_order: list[str],
    value_label: str,
    min_n: int = 3,
    accent: str = TEAL,
) -> go.Figure:
    """Category x period heatmap of a money measure (e.g. median upfront, $M).
    `counts` = disclosed deals per cell (lib.aggregate.disclosed_counts). A cell with
    fewer than `min_n` is left blank -- never 0 -- and its hover says why. Periods
    with no reliable cell at all are dropped so the grid has no empty stripes.
    """
    if values.frame.empty:
        return empty_figure(f"No disclosed {value_label} in this view")

    value_grid = values.frame.pivot(index=row, columns=col, values="value")
    n_grid = counts.frame.pivot(index=row, columns=col, values="value").reindex_like(value_grid)
    n_grid = n_grid.fillna(0)
    reliable = value_grid.where(n_grid >= min_n)
    columns = sorted(c for c in value_grid.columns if reliable[c].notna().any())
    rows = list(row_order)  # a category with nothing disclosed stays as a blank row, not missing
    if not rows or not columns:
        return empty_figure(f"Too few disclosed deals to compare {value_label}")

    reliable = reliable.reindex(index=rows, columns=columns)
    n_grid = n_grid.reindex(index=rows, columns=columns).fillna(0).astype(int)
    col_labels = [_label(c) for c in columns]

    z, cell_text, hover = [], [], []
    for r in rows:
        z_row, text_row, hover_row = [], [], []
        for c, c_label in zip(columns, col_labels, strict=True):
            value, n = reliable.at[r, c], int(n_grid.at[r, c])
            if pd.isna(value):
                z_row.append(None)
                text_row.append("")
                hover_row.append(f"{r} · {c_label}: too few disclosed deals (n={n})")
            else:
                z_row.append(float(value))
                text_row.append(f"${value:,.0f}M")
                hover_row.append(
                    f"{r} · {c_label}: ${value:,.0f}M {value_label}, n={n} disclosed deals"
                )
        z.append(z_row)
        cell_text.append(text_row)
        hover.append(hover_row)

    fig = go.Figure(
        go.Heatmap(
            z=z, x=col_labels, y=rows, text=cell_text, texttemplate="%{text}",
            customdata=hover, hovertemplate="%{customdata}<extra></extra>",
            # palest step is a visible tint so the lowest value never looks like a blank cell
            colorscale=[[0, tint(accent, 0.8)], [1, accent]],
            colorbar={"title": value_label.capitalize(), **_MONEY_TICKS},
            xgap=2, ygap=2, hoverongaps=True,
        )
    )
    fig.update_xaxes(type="category", title_text=None)
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig.update_layout(plot_bgcolor=CARD, font={"color": SLATE})
    return fig


def ranked_bars(agg: Aggregate, label: str) -> go.Figure:
    """Horizontal top-N bar chart. Assumes `agg` is already narrowed (e.g. via
    lib.aggregate.top_n) -- this factory only orders and draws.
    """
    group_col = group_column(agg)
    frame = agg.frame.sort_values("value", ascending=True)  # ascending: largest ends up on top
    fig = go.Figure(go.Bar(x=frame["value"], y=frame[group_col], orientation="h"))
    fig.update_layout(xaxis_title=label, yaxis_title=None)
    return fig


def paired_ranked_bars(
    count_agg: Aggregate, value_agg: Aggregate, value_title: str = "Disclosed value"
) -> go.Figure:
    """Count and value side by side, sharing one category order taken from
    `count_agg`. A category with no disclosed value is left as a gap, never 0.
    `value_title` names the money panel; the ticks already carry the "$...M" unit,
    so the short subplot titles replace per-axis titles (which clipped at 3-column width).
    """
    count_col = group_column(count_agg)
    value_col = group_column(value_agg)

    ordered = count_agg.frame.sort_values("value", ascending=True)
    categories = ordered[count_col].tolist()
    value_by_category = value_agg.frame.set_index(value_col)["value"]
    aligned_values = [value_by_category.get(c) for c in categories]

    fig = make_subplots(
        rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.08,
        subplot_titles=("Deals", value_title),
    )
    fig.add_trace(
        go.Bar(
            x=ordered["value"], y=categories, orientation="h", name="Count",
            hovertemplate="%{y}: %{x:,} deals<extra></extra>",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Bar(
            x=aligned_values, y=categories, orientation="h", name="Value",
            hovertemplate="%{y}: $%{x:,.0f}M<extra></extra>",
        ),
        row=1, col=2,
    )
    fig.update_xaxes(row=1, col=2, **_MONEY_TICKS)
    fig.update_yaxes(automargin=True)  # long category names ("Multi-specific engager") must not clip
    if all(pd.isna(v) for v in aligned_values):
        _no_values_note(fig, axis=2)
    fig.update_layout(showlegend=False)
    return fig


def donut(agg: Aggregate, max_slices: int = 5) -> go.Figure:
    """Pie with a hole, tail collapsed into "Other" so it never exceeds
    `max_slices` slices regardless of how many categories the data has.
    """
    group_col = group_column(agg)
    ranked = agg.frame.sort_values("value", ascending=False)

    if len(ranked) > max_slices:
        head = ranked.iloc[: max_slices - 1]
        other_total = ranked.iloc[max_slices - 1 :]["value"].sum()
        other_row = pd.DataFrame({group_col: [_OTHER_LABEL], "value": [other_total]})
        ranked = pd.concat([head, other_row], ignore_index=True)

    return go.Figure(
        go.Pie(
            labels=ranked[group_col],
            values=ranked["value"],
            hovertemplate="%{label}: %{value} (%{percent})<extra></extra>",
        )
    )


def activity_grid(agg: Aggregate, index: str, columns: str, accent: str = TEAL) -> go.Figure:
    """Company x year (or similar) heatmap. `agg` is a count aggregate -- 0 is a
    legitimate value here (no deals that period), unlike money aggregates.

    Color encodes each cell's count as a share of the grid's busiest cell (so the
    scale stays meaningful regardless of how active the top company is), while
    `customdata`+`hovertemplate` keep the real count discoverable on hover.
    """
    pivot = agg.frame.pivot(index=index, columns=columns, values="value").fillna(0)
    peak = pivot.values.max() if pivot.values.size else 0
    peak = peak or 1
    fig = go.Figure(
        go.Heatmap(
            z=pivot.values / peak,
            x=[_label(c) for c in pivot.columns],
            y=pivot.index,
            customdata=pivot.values,
            hovertemplate="%{y} — %{x}: %{customdata:.0f} deals<extra></extra>",
            colorscale=[[0, "#FFFFFF"], [1, accent]],
            colorbar=dict(title="Share of peak", tickformat=".0%"),
            xgap=2,
            ygap=2,
        )
    )
    fig.update_xaxes(title_text="Year")
    fig.update_yaxes(title_text="Collaborator", autorange="reversed")
    fig.update_layout(font=dict(color=SLATE))
    return fig
