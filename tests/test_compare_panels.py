"""Compare-mode panels: counts match the single-year views, shares add up, order
follows the spec, undisclosed money stays a gap, and reports build."""

import io

import openpyxl
import pandas as pd
import pytest

from lib.compare import BY_YEAR, OFF_SPEC, PERIODS, CompareSpec, Period
from lib.filters import FilterState, apply_filters
from lib.money import money_metric
from lib.report import build_excel_report, build_pdf_report
from lib.report_data import (
    build_aggregate_tables,
    build_chart_panels,
    build_cross_panels,
    build_landscape_panels,
    build_phase_panels,
    build_players_panels,
    build_tech_money_panel,
    build_trending_panels,
)
from tests.test_report import _build_context, _deal_row, _phased_frame

_YEARS = CompareSpec(BY_YEAR, years=(2021, 2022, 2023))


def _frame() -> pd.DataFrame:
    return _phased_frame(240)


def _panel(panels, key):
    return next(p for p in panels if p.key == key)


def _bars(fig, count: int) -> dict[str, dict]:
    """{group: {category: value}} for the first `count` bar traces of a grouped figure."""
    return {t.name: dict(zip(t.y, t.x, strict=True)) for t in fig.data[:count]}


def _single_year_counts(df: pd.DataFrame, year: int) -> dict:
    only = FilterState(years=(year,))
    tech, _ = build_landscape_panels(apply_filters(df, only), only)
    trace = tech.figure.data[0]
    return dict(zip(trace.y, trace.x, strict=True))


def test_by_year_technology_counts_equal_filtering_the_sidebar_to_each_year():
    df = _frame()
    tech, _ = build_landscape_panels(df, FilterState(), compare=_YEARS)
    per_group = _bars(tech.figure, 3)
    for year in (2021, 2022, 2023):
        assert per_group[str(year)] == _single_year_counts(df, year)


def test_custom_periods_equal_the_sum_of_their_years():
    df = _frame()
    spec = CompareSpec(PERIODS, periods=(Period("Early", 2020, 2021), Period("Recent", 2022, 2023)))
    tech, _ = build_landscape_panels(df, FilterState(), compare=spec)
    per_group = _bars(tech.figure, 2)
    for name, years in (("Early", (2020, 2021)), ("Recent", (2022, 2023))):
        expected: dict = {}
        for year in years:
            for category, value in _single_year_counts(df, year).items():
                expected[category] = expected.get(category, 0) + value
        assert per_group[name] == expected


def test_percent_of_group_adds_up_to_100_per_group():
    spec = CompareSpec(BY_YEAR, years=(2021, 2022, 2023), as_share=True)
    phase, _ = build_phase_panels(_frame(), FilterState(), compare=spec)
    for group, values in _bars(phase.figure, 3).items():
        assert sum(values.values()) == pytest.approx(100.0), group
    assert phase.figure.layout.xaxis.ticksuffix == "%"


def test_off_and_none_give_identical_figures_to_today():
    df = _frame()
    plain = build_chart_panels(df, FilterState())
    explicit = build_chart_panels(df, FilterState(), compare=OFF_SPEC)
    assert [p.key for p in plain] == [p.key for p in explicit]
    for a, b in zip(plain, explicit, strict=True):
        assert a.figure.to_json() == b.figure.to_json(), a.key
        assert a.group_coverage == () and b.finding == a.finding


def test_compare_adds_only_the_technology_money_panel_right_after_technology():
    df = _frame()
    plain = [p.key for p in build_chart_panels(df, FilterState())]
    compared = [p.key for p in build_chart_panels(df, FilterState(), compare=_YEARS)]
    assert compared[compared.index("tech") + 1] == "tech_money"
    assert [k for k in compared if k != "tech_money"] == plain


def test_named_periods_keep_the_order_the_user_set_not_alphabetical():
    spec = CompareSpec(PERIODS, periods=(Period("Zeta", 2020, 2021), Period("Alpha", 2022, 2023)))
    df = _frame()
    _, stage = build_phase_panels(df, FilterState(), compare=spec)
    assert list(stage.figure.layout.xaxis.categoryarray) == ["Zeta", "Alpha"]
    assert "Zeta" in stage.finding and stage.finding.index("Zeta") < stage.finding.index("Alpha")
    _, upfront = build_cross_panels(df, FilterState(), compare=spec)
    assert list(upfront.figure.data[0].x) == ["Zeta", "Alpha"]


def test_the_oldest_group_is_drawn_first_in_the_legend_and_lightest():
    tech, _ = build_landscape_panels(_frame(), FilterState(), compare=_YEARS)
    legend_order = [t.name for t in reversed(tech.figure.data[:3])]
    assert legend_order == ["2021", "2022", "2023"]
    assert tech.figure.layout.legend.traceorder == "reversed"


def test_undisclosed_money_in_a_group_is_a_gap_never_zero():
    rows = [
        _deal_row(i, year=2021 + i % 2, upfront_musd=None if i % 2 == 0 else 50.0)
        for i in range(40)
    ]
    df = pd.DataFrame(rows)  # every 2021 deal has an undisclosed upfront
    spec = CompareSpec(BY_YEAR, years=(2021, 2022))
    tech = build_tech_money_panel(df, FilterState(), money_metric("median_upfront"), spec)
    by_group = {t.name: list(t.x) for t in tech.figure.data}
    assert all(v is None for v in by_group["2021"])
    assert all(v == 50.0 for v in by_group["2022"] if v is not None)
    lines = {g: c.note() for g, c in tech.group_coverage}
    assert "no disclosed upfront" in lines["2021"]


def test_tech_money_panel_reports_money_coverage_per_group():
    tech = build_tech_money_panel(_frame(), FilterState(), None, _YEARS)
    assert [g for g, _ in tech.group_coverage] == ["2021", "2022", "2023"]
    assert tech.coverage is None


def test_technology_by_phase_draws_one_panel_per_group():
    tech_phase, _ = build_cross_panels(_frame(), FilterState(), compare=_YEARS)
    titles = [a.text for a in tech_phase.figure.layout.annotations]
    assert titles == ["2021", "2022", "2023"]
    legend = [t.name for t in tech_phase.figure.data if t.showlegend]
    assert len(legend) == len(set(legend))  # each phase listed once


def test_technology_by_phase_shares_add_up_per_technology_in_each_group():
    tech_phase, _ = build_cross_panels(_frame(), FilterState(), compare=_YEARS)
    totals: dict = {}
    for trace in tech_phase.figure.data:
        for tech, value in zip(trace.y, trace.x, strict=True):
            key = (trace.xaxis, tech)
            totals[key] = totals.get(key, 0) + value
    assert totals and all(v == pytest.approx(100.0) for v in totals.values())


def test_a_single_group_still_builds_every_panel_with_a_sentence():
    spec = CompareSpec(BY_YEAR, years=(2022,))
    for panel in build_chart_panels(_frame(), FilterState(), compare=spec):
        assert panel.finding and panel.figure is not None


def test_groups_with_no_deals_give_an_explained_empty_panel_not_an_error():
    spec = CompareSpec(BY_YEAR, years=(1990, 1991))
    panels = build_chart_panels(_frame(), FilterState(), compare=spec)
    compared = [p for p in panels if p.key not in ("trend", "mix")]
    assert compared and all("No deals fall in the compared years" in p.finding for p in compared)
    assert all(p.figure.layout.annotations for p in compared)
    assert all(p.finding for p in panels)  # the trend panels cope with an empty comparison too


def test_players_panels_compare_the_collaborators_per_group():
    top, grid = build_players_panels(_frame(), "dealmakers", "deal", compare=_YEARS)
    assert (top.key, grid.key) == ("deal_players", "deal_grid")
    assert [t.name for t in reversed(top.figure.data)] == ["2021", "2022", "2023"]
    assert list(grid.figure.data[0].x) == ["2021", "2022", "2023"]


def test_exports_carry_the_group_column():
    tech, _ = build_landscape_panels(_frame(), FilterState(), compare=_YEARS)
    assert "Year" in tech.export_sheets["Deal count"].columns
    spec = CompareSpec(PERIODS, periods=(Period("A", 2020, 2021), Period("B", 2022, 2023)))
    phase, _ = build_phase_panels(_frame(), FilterState(), compare=spec)
    assert {"Period", "Phase", "Stage", "Deals"} <= set(phase.export_sheets["Deals by phase"].columns)


def test_money_metric_still_drives_the_compared_money_chart():
    df = _frame()
    total = build_tech_money_panel(df, FilterState(), money_metric("total"), _YEARS)
    upfront = build_tech_money_panel(df, FilterState(), money_metric("median_upfront"), _YEARS)
    assert "total value" in total.title.lower() and "median upfront" in upfront.title.lower()
    assert total.figure.to_json() != upfront.figure.to_json()


# --- reports ----------------------------------------------------------------


def test_aggregate_tables_gain_a_compare_groups_sheet_only_when_comparing():
    df = _frame()
    assert "Compare groups" not in build_aggregate_tables(df, FilterState())
    tables = build_aggregate_tables(df, FilterState(), compare=_YEARS)
    assert list(tables["Compare groups"]["Group"]) == ["2021", "2022", "2023"]


def test_excel_and_pdf_reports_build_and_name_the_compare_groups():
    from datetime import UTC, datetime

    df = _frame()
    fact_pack, _, _ = _build_context(df)
    line = "Comparing 2021 vs 2022 vs 2023"
    tables = build_aggregate_tables(df, FilterState(), compare=_YEARS)
    panels = build_chart_panels(df, FilterState(), compare=_YEARS)

    xlsx = build_excel_report(df, fact_pack, None, tables, [], FilterState(), None, datetime(2026, 1, 1, tzinfo=UTC), line)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx))
    summary = [row[0].value for row in wb["Summary"].iter_rows()]
    assert f"Compare: {line}" in summary and "Compare groups" in wb.sheetnames

    pdf = build_pdf_report(df, fact_pack, None, panels, [], FilterState(), None, datetime(2026, 1, 1, tzinfo=UTC), line)
    assert pdf.startswith(b"%PDF")


# --- the trend section follows the comparison too ---------------------------------


def test_trend_charts_show_only_the_compared_years():
    trend, mix = build_trending_panels(_frame(), FilterState(), compare=_YEARS)
    assert list(trend.figure.data[0].x) == ["2021", "2022", "2023"]
    assert sorted(set(mix.figure.data[0].x)) == ["2021", "2022", "2023"]
    plain, _ = build_trending_panels(_frame(), FilterState())
    assert "2020" in list(plain.figure.data[0].x)  # without a comparison every year is there


def test_trend_charts_use_one_bar_per_custom_period_with_the_summed_deals():
    df = _frame()
    spec = CompareSpec(PERIODS, periods=(Period("2020–2021", 2020, 2021), Period("2022–2023", 2022, 2023)))
    trend, _ = build_trending_panels(df, FilterState(), compare=spec)
    counts = dict(zip(trend.figure.data[0].x, trend.figure.data[0].y, strict=True))
    assert counts == {
        "2020–2021": int(df["year"].isin([2020, 2021]).sum()),
        "2022–2023": int(df["year"].isin([2022, 2023]).sum()),
    }
    assert "period" in trend.title.lower()


def test_grouped_bars_carry_a_value_label_that_switches_with_percent_of_group():
    deals, _ = build_landscape_panels(_frame(), FilterState(), compare=_YEARS)
    share_spec = CompareSpec(BY_YEAR, years=(2021, 2022, 2023), as_share=True)
    share, _ = build_landscape_panels(_frame(), FilterState(), compare=share_spec)
    assert deals.figure.data[0].texttemplate == "%{x:,}"
    assert share.figure.data[0].texttemplate == "%{x:.0f}%"
    assert list(deals.figure.data[0].x) != list(share.figure.data[0].x)


# --- every panel's Excel export builds, in every state ----------------------------


@pytest.mark.parametrize("spec", [
    _YEARS,
    CompareSpec(BY_YEAR, years=(2022,)),
    CompareSpec(BY_YEAR, years=(1990, 1991)),  # no deals at all in the groups
    CompareSpec(PERIODS, periods=(Period("2020–2021", 2020, 2021), Period("2022–2023", 2022, 2023)), as_share=True),
])
def test_every_compared_panel_exports_to_excel(spec):
    from lib.export import to_excel_bytes

    for panel in build_chart_panels(_frame(), FilterState(), compare=spec):
        workbook = openpyxl.load_workbook(io.BytesIO(to_excel_bytes(panel.export_sheets)))
        assert workbook.sheetnames, panel.key


def test_one_selected_year_shows_its_quarters_in_the_trend_charts():
    trend, _ = build_trending_panels(_frame(), FilterState(), compare=CompareSpec(BY_YEAR, years=(2022,)))
    assert all(str(x).startswith("2022-Q") for x in trend.figure.data[0].x)
    assert "quarter" in trend.title.lower()
