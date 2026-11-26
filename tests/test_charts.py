import pandas as pd

from components import charts
from lib.aggregate import Aggregate, Coverage


def _agg(frame: pd.DataFrame) -> Aggregate:
    return Aggregate(frame=frame, coverage=Coverage(used=len(frame), total=len(frame)))


def test_donut_collapses_tail_into_other_beyond_max_slices():
    frame = pd.DataFrame(
        {
            "based_at": ["USA", "Europe", "China", "Asia", "Canada", "Israel"],
            "value": [10, 8, 6, 4, 2, 1],
        }
    )
    fig = charts.donut(_agg(frame), max_slices=5)
    labels = list(fig.data[0].labels)
    assert len(labels) == 5
    assert "Other" in labels


def test_donut_keeps_all_slices_when_within_max():
    frame = pd.DataFrame({"based_at": ["USA", "Europe"], "value": [10, 8]})
    fig = charts.donut(_agg(frame), max_slices=5)
    assert len(fig.data[0].labels) == 2


def test_trend_bars_and_value_uses_two_stacked_axes_not_a_dual_axis():
    counts = _agg(pd.DataFrame({"year": [2023, 2024], "value": [10, 20]}))
    values = _agg(pd.DataFrame({"year": [2023, 2024], "value": [100.0, 200.0]}))
    fig = charts.trend_bars_and_value(counts, values, "Deals", "Value ($M)")

    yaxis_keys = [k for k in fig.layout if k.startswith("yaxis")]
    assert len(yaxis_keys) == 2
    # a dual axis sets `overlaying` to plot a second axis over the first; two
    # stacked subplots instead never do
    for key in yaxis_keys:
        assert getattr(fig.layout[key], "overlaying", None) is None


def test_trend_bars_and_value_draws_both_rows_as_bars():
    counts = _agg(pd.DataFrame({"year": [2023], "value": [10]}))
    values = _agg(pd.DataFrame({"year": [2023], "value": [100.0]}))
    fig = charts.trend_bars_and_value(counts, values, "Deals", "Value ($M)")
    assert [trace.type for trace in fig.data] == ["bar", "bar"]


def test_trend_year_axis_is_categorical_so_gaps_between_years_collapse():
    counts = _agg(pd.DataFrame({"year": [2010.0, 2026.0], "value": [3, 5]}))
    values = _agg(pd.DataFrame({"year": [2026.0], "value": [100.0]}))
    fig = charts.trend_bars_and_value(counts, values, "Deals", "Value ($M)")
    assert fig.layout.xaxis.type == "category"
    assert fig.layout.xaxis2.type == "category"
    assert list(fig.data[0].x) == ["2010", "2026"]


def test_ranked_bars_orders_largest_value_on_top():
    frame = pd.DataFrame({"technologies": ["Small molecule", "ADC"], "value": [10, 20]})
    fig = charts.ranked_bars(_agg(frame), "Deals")
    assert fig.data[0].y[-1] == "ADC"  # last in a horizontal bar's y-list renders at the top


def test_paired_ranked_bars_leaves_a_gap_not_zero_for_missing_value():
    counts = _agg(pd.DataFrame({"technologies": ["ADC", "CAR"], "value": [10, 5]}))
    values = _agg(pd.DataFrame({"technologies": ["ADC"], "value": [100.0]}))  # CAR undisclosed
    fig = charts.paired_ranked_bars(counts, values)
    value_trace = fig.data[1]
    car_index = list(value_trace.y).index("CAR")
    assert value_trace.x[car_index] is None


def test_activity_grid_pivots_to_a_company_by_year_matrix():
    frame = pd.DataFrame(
        {
            "collaborators": ["Pfizer", "Pfizer", "Roche"],
            "year": [2023, 2024, 2023],
            "value": [2, 1, 3],
        }
    )
    fig = charts.activity_grid(_agg(frame), index="collaborators", columns="year")
    heatmap = fig.data[0]
    assert set(heatmap.x) == {"2023", "2024"}
    assert set(heatmap.y) == {"Pfizer", "Roche"}


def test_activity_grid_normalizes_color_but_keeps_raw_counts_for_hover():
    frame = pd.DataFrame(
        {
            "collaborators": ["Pfizer", "Pfizer", "Roche"],
            "year": [2023, 2024, 2023],
            "value": [2, 1, 3],
        }
    )
    fig = charts.activity_grid(_agg(frame), index="collaborators", columns="year")
    heatmap = fig.data[0]
    assert heatmap.z.max() == 1.0  # normalized to the busiest cell (Roche/2023's 3 deals)
    assert heatmap.z.min() >= 0.0
    assert set(heatmap.customdata.flatten()) == {0.0, 1.0, 2.0, 3.0}


def test_activity_grid_handles_an_empty_segment_without_raising():
    frame = pd.DataFrame({"collaborators": [], "year": [], "value": []})
    fig = charts.activity_grid(_agg(frame), index="collaborators", columns="year")
    assert list(fig.data[0].x) == []


def test_trend_panels_bucket_by_quarter_when_quarters_are_filtered():
    from lib.filters import FilterState
    from lib.report_data import build_trending_panels

    df = pd.DataFrame({
        "year": [2025, 2026], "period": ["2025-Q3", "2026-Q1"], "total_musd": [10.0, 20.0],
        "is_mega_deal": [False, False], "deal_type_groups": [["License"], ["M&A"]],
    })
    trend, mix = build_trending_panels(df, FilterState(periods=("2025-Q3", "2026-Q1")))
    assert list(trend.figure.data[0].x) == ["2025-Q3", "2026-Q1"]
    assert trend.title.endswith("by quarter") and mix.title.endswith("by quarter")

    trend, _ = build_trending_panels(df, FilterState(years=(2025, 2026)))
    assert list(trend.figure.data[0].x) == ["2025", "2026"]


def _money_ticks(axis) -> tuple:
    return axis.tickprefix, axis.ticksuffix, axis.tickformat


def test_trend_money_axis_spells_out_millions_with_no_si_suffix():
    counts = _agg(pd.DataFrame({"year": [2023, 2024], "value": [10, 20]}))
    values = _agg(pd.DataFrame({"year": [2023, 2024], "value": [50000.0, 153173.0]}))
    fig = charts.trend_bars_and_value(counts, values, "Deals", "Total value")
    assert _money_ticks(fig.layout.yaxis2) == ("$", "M", ",.0f")
    assert fig.layout.yaxis.tickformat is None  # the count axis is untouched
    assert fig.data[1].hovertemplate == "%{x}: $%{y:,.0f}M<extra></extra>"


def test_paired_money_axis_and_hover_spell_out_millions():
    counts = _agg(pd.DataFrame({"technologies": ["ADC", "CAR"], "value": [10, 5]}))
    values = _agg(pd.DataFrame({"technologies": ["ADC", "CAR"], "value": [153173.0, 50.0]}))
    fig = charts.paired_ranked_bars(counts, values, value_title="Median upfront")
    assert _money_ticks(fig.layout.xaxis2) == ("$", "M", ",.0f")
    assert fig.data[1].hovertemplate == "%{y}: $%{x:,.0f}M<extra></extra>"
    assert fig.data[0].hovertemplate == "%{y}: %{x:,} deals<extra></extra>"


def test_paired_uses_short_subplot_titles_and_no_duplicate_axis_titles():
    counts = _agg(pd.DataFrame({"technologies": ["ADC"], "value": [10]}))
    values = _agg(pd.DataFrame({"technologies": ["ADC"], "value": [100.0]}))
    fig = charts.paired_ranked_bars(counts, values)
    assert [a.text for a in fig.layout.annotations] == ["Deals", "Disclosed value"]
    assert not fig.layout.xaxis.title.text and not fig.layout.xaxis2.title.text


def test_money_panels_say_so_when_nothing_is_disclosed():
    counts = _agg(pd.DataFrame({"technologies": ["ADC"], "value": [10]}))
    no_values = _agg(pd.DataFrame({"technologies": [], "value": []}))
    paired = charts.paired_ranked_bars(counts, no_values)
    assert "No disclosed values in this view" in [a.text for a in paired.layout.annotations]

    year_counts = _agg(pd.DataFrame({"year": [2023], "value": [10]}))
    year_values = _agg(pd.DataFrame({"year": [], "value": []}))
    trend = charts.trend_bars_and_value(year_counts, year_values, "Deals", "Total value")
    assert "No disclosed values in this view" in [a.text for a in trend.layout.annotations]


def test_money_panels_have_no_note_when_values_exist():
    counts = _agg(pd.DataFrame({"technologies": ["ADC"], "value": [10]}))
    values = _agg(pd.DataFrame({"technologies": ["ADC"], "value": [100.0]}))
    fig = charts.paired_ranked_bars(counts, values)
    assert "No disclosed values in this view" not in [a.text for a in fig.layout.annotations]


# ---------------------------------------------------------------------------
# Phase view and cross views
# ---------------------------------------------------------------------------

_STAGE_OF = {"Preclinical": "Early stage", "Phase 1": "Early stage", "Phase 3": "Late stage"}
_STAGE_PALETTE = {"Early stage": "#2E86A0", "Late stage": "#B5CC18", "Unspecified": "#C9D3D8"}
_STAGE_ORDER = ["Early stage", "Late stage", "Unspecified"]


def test_phase_bars_follow_pipeline_order_and_color_by_stage():
    frame = pd.DataFrame({"phase": ["Phase 3", "Preclinical", "Phase 1"], "value": [5, 20, 10]})
    fig = charts.phase_bars(
        _agg(frame), ["Preclinical", "Phase 1", "Phase 3"], _STAGE_OF, _STAGE_ORDER, _STAGE_PALETTE
    )
    assert list(fig.layout.yaxis.categoryarray)[::-1] == ["Preclinical", "Phase 1", "Phase 3"]
    by_stage = {t.name: t.marker.color for t in fig.data}
    assert by_stage == {"Early stage": "#2E86A0", "Late stage": "#B5CC18"}
    assert [t.name for t in fig.data] == ["Early stage", "Late stage"]  # legend order = stage order


def test_phase_bars_say_so_when_there_is_nothing_to_draw():
    fig = charts.phase_bars(
        _agg(pd.DataFrame({"phase": [], "value": []})), ["Phase 1"], {}, _STAGE_ORDER, _STAGE_PALETTE
    )
    assert fig.layout.annotations[0].text and not fig.data


def test_stacked_share_honours_order_and_colors_but_defaults_are_unchanged():
    frame = pd.DataFrame({"stage": ["Late", "Early"], "year": [2024, 2024], "value": [40.0, 60.0]})
    plain = charts.stacked_share(_agg(frame), x="year", color="stage")
    assert [t.name for t in plain.data] == ["Late", "Early"]
    styled = charts.stacked_share(
        _agg(frame), x="year", color="stage", order=["Early", "Late"], colors={"Early": "#111111"}
    )
    assert [t.name for t in styled.data] == ["Early", "Late"]
    assert styled.data[0].marker.color == "#111111"
    assert tuple(styled.layout.yaxis.range) == (0, 100)


def test_stacked_share_empty_input_draws_a_note():
    fig = charts.stacked_share(_agg(pd.DataFrame({"stage": [], "year": [], "value": []})), "year", "stage")
    assert fig.layout.annotations and not fig.data


def test_share_bars_label_rows_with_deal_counts_and_keep_unlisted_segments():
    shares = _agg(pd.DataFrame({
        "technologies": ["ADC", "ADC", "Peptide"], "phase": ["Phase 1", "Phase 2", "Phase 1"],
        "value": [75.0, 25.0, 100.0],
    }))
    counts = _agg(pd.DataFrame({
        "technologies": ["ADC", "ADC", "Peptide"], "phase": ["Phase 1", "Phase 2", "Phase 1"],
        "value": [30, 10, 5],
    }))
    fig = charts.share_bars(shares, counts, "technologies", "phase", ["ADC", "Peptide"], ["Phase 1"], {})
    assert list(fig.layout.yaxis.categoryarray)[::-1] == ["ADC (n=40)", "Peptide (n=5)"]
    assert [t.name for t in fig.data] == ["Phase 1", "Phase 2"]  # unlisted Phase 2 still drawn


def _heat_inputs(n_values: int = 3):
    values = _agg(pd.DataFrame({"tech": ["ADC", "ADC", "Peptide"], "year": [2023, 2024, 2024],
                                "value": [50.0, 80.0, 20.0]}))
    counts = _agg(pd.DataFrame({"tech": ["ADC", "ADC", "Peptide"], "year": [2023, 2024, 2024],
                                "value": [n_values, 7, 2]}))
    return values, counts


def test_money_heatmap_blanks_cells_below_the_minimum_and_never_zero_fills():
    values, counts = _heat_inputs()
    fig = charts.money_heatmap(values, counts, "tech", "year", ["ADC", "Peptide"], "median upfront")
    trace = fig.data[0]
    assert list(trace.y) == ["ADC", "Peptide"] and list(trace.x) == ["2023", "2024"]
    assert list(trace.z[0]) == [50.0, 80.0]
    assert list(trace.z[1]) == [None, None]  # Peptide 2024 has n=2; 2023 has no data at all
    assert "too few disclosed deals (n=2)" in trace.customdata[1][1]
    assert "$80M median upfront, n=7 disclosed deals" in trace.customdata[0][1]


def test_money_heatmap_colorbar_spells_out_millions_and_drops_unreliable_periods():
    values, counts = _heat_inputs()
    counts.frame.loc[0, "value"] = 1  # 2023 is now thin for every technology
    fig = charts.money_heatmap(values, counts, "tech", "year", ["ADC", "Peptide"], "median upfront")
    assert list(fig.data[0].x) == ["2024"]
    bar = fig.data[0].colorbar
    assert (bar.tickprefix, bar.ticksuffix, bar.tickformat) == ("$", "M", ",.0f")


def test_money_heatmap_empty_states_explain_themselves():
    empty = _agg(pd.DataFrame({"tech": [], "year": [], "value": []}))
    fig = charts.money_heatmap(empty, empty, "tech", "year", [], "median upfront")
    assert "No disclosed median upfront" in fig.layout.annotations[0].text
    values, counts = _heat_inputs()
    counts.frame["value"] = 1
    thin = charts.money_heatmap(values, counts, "tech", "year", ["ADC"], "median upfront")
    assert "Too few" in thin.layout.annotations[0].text


# --- compare mode ------------------------------------------------------------


def _grouped_agg() -> Aggregate:
    frame = pd.DataFrame({
        "tech": ["ADC", "ADC", "CAR", "CAR"],
        "grp": ["2025", "2026", "2025", "2026"],
        "value": [3, 5, 2, 0],
    })
    return _agg(frame)


_COLORS = {"2025": "#AAAAAA", "2026": "#111111"}


def test_grouped_bars_draw_one_bar_per_group_oldest_group_on_top_and_first_in_the_legend():
    fig = charts.grouped_bars(
        _grouped_agg(), "tech", "grp", ["ADC", "CAR"], ["2025", "2026"], _COLORS,
    )
    assert [t.name for t in fig.data] == ["2026", "2025"]  # newest added first -> oldest on top
    assert fig.layout.legend.traceorder == "reversed"  # ... and the legend still reads oldest first
    assert fig.layout.barmode == "group"
    assert list(fig.layout.yaxis.categoryarray) == ["CAR", "ADC"]  # first category ends on top
    assert fig.data[1].marker.color == "#AAAAAA"


def test_grouped_bars_count_cells_without_deals_are_zero_but_money_cells_are_gaps():
    counts = charts.grouped_bars(_grouped_agg(), "tech", "grp", ["ADC", "CAR"], ["2025", "2026"], _COLORS)
    assert list(counts.data[0].x) == [5, 0]
    money_frame = _grouped_agg().frame.iloc[:3]  # CAR has no 2026 value
    money = charts.grouped_bars(
        _agg(money_frame), "tech", "grp", ["ADC", "CAR"], ["2025", "2026"], _COLORS, value_kind="money",
    )
    assert list(money.data[0].x) == [5, None]
    assert money.layout.xaxis.tickprefix == "$" and money.layout.xaxis.ticksuffix == "M"


def test_grouped_bars_share_hover_carries_the_deal_count():
    fig = charts.grouped_bars(
        _grouped_agg(), "tech", "grp", ["ADC", "CAR"], ["2025", "2026"], _COLORS,
        value_kind="share", counts=_grouped_agg(),
    )
    assert list(fig.data[0].customdata) == [5, 0]
    assert fig.layout.xaxis.ticksuffix == "%"


def test_grouped_bars_empty_input_says_why():
    empty = _agg(pd.DataFrame(columns=["tech", "grp", "value"]))
    fig = charts.grouped_bars(empty, "tech", "grp", [], [], {})
    assert fig.layout.annotations[0].text and len(fig.data) == 0


def test_faceted_share_bars_has_one_subplot_per_facet_and_one_legend_entry_per_segment():
    frame = pd.DataFrame({
        "tech": ["ADC"] * 4, "phase": ["P1", "P2", "P1", "P2"],
        "grp": ["2025", "2025", "2026", "2026"], "value": [60.0, 40.0, 30.0, 70.0],
    })
    counts = _agg(frame.assign(value=[6, 4, 3, 7]))
    fig = charts.faceted_share_bars(
        _agg(frame), counts, "tech", "phase", "grp", ["ADC"], ["P1", "P2"], ["2025", "2026"],
        {"P1": "#111111", "P2": "#999999"},
    )
    assert [a.text for a in fig.layout.annotations] == ["2025", "2026"]
    assert sorted(t.name for t in fig.data if t.showlegend) == ["P1", "P2"]
    assert len(fig.data) == 4


def test_stacked_share_x_order_keeps_named_periods_in_chronological_order():
    frame = pd.DataFrame({"grp": ["Zeta", "Alpha"], "kind": ["a", "a"], "value": [100.0, 100.0]})
    fig = charts.stacked_share(_agg(frame), x="grp", color="kind", x_order=["Zeta", "Alpha"])
    assert list(fig.layout.xaxis.categoryarray) == ["Zeta", "Alpha"]


def test_group_colors_ramp_one_hue_from_light_to_full():
    from assets import theme

    colors = theme.group_colors(["2024", "2025", "2026"])
    assert colors["2026"] == theme.primary_color() and colors["2024"] != colors["2026"]
    assert list(colors) == ["2024", "2025", "2026"]
    assert theme.group_colors(["only"]) == {"only": theme.primary_color()}
