import io
import time
from datetime import UTC, date, datetime

import openpyxl
import pandas as pd

from lib.aggregate import summarize
from lib.brief import Brief, Insight
from lib.facts import build_fact_pack
from lib.filters import FilterState
from lib.models import DEAL_COLUMNS
from lib.money import MONEY_METRICS, money_metric
from lib.report import build_excel_report, build_pdf_report
from lib.report_data import (
    build_aggregate_tables,
    build_chart_panels,
    build_cross_panels,
    build_landscape_panels,
    build_phase_panels,
)
from lib.stages import StageGroups


def _deal_row(i: int, **overrides) -> dict:
    row = {
        "record_id": f"r{i}",
        "originator": "Acme Bio",
        "collaborators": ["Pfizer"],
        "drug": "acme-101",
        "indications_raw": ["Oncology"],
        "indications": ["Oncology"],
        "specific_indication": None,
        "target": None,
        "technologies_raw": ["ADC"],
        "technologies": ["ADC"],
        "phase_raw": None,
        "phase": "Phase 1",
        "maturity": None,
        "asset_type": None,
        "deal_types": ["License"],
        "deal_type_groups": ["License"],
        "deal_type_group": "License",
        "investment_stage": None,
        "upfront_musd": None if i % 5 == 0 else float(10 + i),
        "total_musd": None if i % 7 == 0 else float(100 + i),
        "total_detail": None,
        "based_at": "USA" if i % 2 == 0 else "Europe",
        "deal_date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=i),
        "year": 2020 + i % 5,
        "quarter": 1 + i % 4,
        "period": f"{2020 + i % 5}-Q{1 + i % 4}",
        "source_url": None,
        "related_publications": None,
        "comment": None,
        "needs_review": False,
        "review_notes": None,
        "auto_loaded": True,
        "is_mega_deal": False,
        "has_disclosed_upfront": i % 5 != 0,
        "has_disclosed_total": i % 7 != 0,
    }
    row.update(overrides)
    return row


def _deals_frame(n: int) -> pd.DataFrame:
    if n == 0:
        # Sliced from a populated frame, not pd.DataFrame(columns=...): the
        # latter defaults every column to object dtype, unlike a real 0-row
        # apply_filters() result, which preserves each column's original dtype
        # (bool, float64, ...) -- lib.aggregate's mask/dropna logic depends on
        # that (an object-dtype empty mask silently zeroes out columns).
        return _deals_frame(1).iloc[0:0]
    df = pd.DataFrame([_deal_row(i) for i in range(n)])
    assert set(DEAL_COLUMNS) <= set(df.columns)
    return df


def _extras() -> list[dict]:
    return [{
        "record_id": "extra1",
        "title": "Pfizer expands ADC pipeline",
        "url": "https://example.com/news",
        "why_it_matters": "it matters",
        "category": "readout",
        "date": date(2020, 3, 1),
        "score": 0.83,
        "companies": ["pfizer"],
        "technology_groups": ["adc"],
    }]


def _brief() -> Brief:
    return Brief(
        bullets=["12 deals in view.", "Median deal size $150M."],
        insights=[Insight(text="ADC deals concentrated in the US", news_title=None, news_url=None)],
        news_used=[],
        generated_at=datetime(2026, 1, 1, 12, 0),
    )


def _sheet_rows(wb, name: str) -> list[list]:
    ws = wb[name]
    return [[cell.value for cell in row] for row in ws.iter_rows()]


def _build_context(
    df_filtered: pd.DataFrame,
    df_all: pd.DataFrame | None = None,
    filters: FilterState | None = None,
):
    # df_all mirrors real usage: the whole (never-empty) dataset the filters were
    # applied to, distinct from df_filtered which the empty-result tests narrow
    # to zero rows -- build_fact_pack needs a real year range from df_all even
    # when the filtered view itself is empty.
    df_all = df_filtered if df_all is None else df_all
    filters = filters if filters is not None else FilterState()
    fact_pack = build_fact_pack(df_filtered, df_all, filters)
    agg_tables = build_aggregate_tables(df_filtered, filters)
    panels = build_chart_panels(df_filtered, filters)
    return fact_pack, agg_tables, panels


def test_excel_sheets_and_order():
    df = _deals_frame(20)
    fact_pack, agg_tables, _panels = _build_context(df)
    data = build_excel_report(
        df, fact_pack, _brief(), agg_tables, _extras(), FilterState(), None, datetime(2026, 1, 1),
    )
    wb = openpyxl.load_workbook(io.BytesIO(data))
    assert wb.sheetnames == ["Summary", "Deals", "By technology", "By year", "By phase", "Related news"]


def test_excel_no_related_news_sheet_when_no_matches():
    df = _deals_frame(5)
    fact_pack, agg_tables, _panels = _build_context(df)
    data = build_excel_report(
        df, fact_pack, _brief(), agg_tables, [], FilterState(), None, datetime(2026, 1, 1),
    )
    wb = openpyxl.load_workbook(io.BytesIO(data))
    assert "Related news" not in wb.sheetnames


def test_excel_deals_sheet_matches_filtered_rows_with_human_columns():
    df = _deals_frame(3)
    fact_pack, agg_tables, _panels = _build_context(df)
    data = build_excel_report(
        df, fact_pack, None, agg_tables, [], FilterState(), None, datetime(2026, 1, 1),
    )
    wb = openpyxl.load_workbook(io.BytesIO(data))
    rows = _sheet_rows(wb, "Deals")
    header, data_rows = rows[0], rows[1:]
    assert "Record ID" in header
    assert "Total value ($M)" in header
    assert len(data_rows) == len(df)  # exactly the filtered rows, no more/no fewer


def test_excel_none_money_is_not_disclosed_never_zero_or_blank():
    df = _deals_frame(10)  # i % 5 == 0 -> upfront None; i % 7 == 0 -> total None
    fact_pack, agg_tables, _panels = _build_context(df)
    data = build_excel_report(
        df, fact_pack, None, agg_tables, [], FilterState(), None, datetime(2026, 1, 1),
    )
    wb = openpyxl.load_workbook(io.BytesIO(data))
    rows = _sheet_rows(wb, "Deals")
    header = rows[0]
    upfront_col = header.index("Upfront ($M)")
    total_col = header.index("Total value ($M)")
    for i, row in enumerate(rows[1:]):
        if i % 5 == 0:
            assert row[upfront_col] == "Not disclosed"
        else:
            assert row[upfront_col] not in (0, None, "")
        if i % 7 == 0:
            assert row[total_col] == "Not disclosed"
        else:
            assert row[total_col] not in (0, None, "")


def test_excel_summary_notes_missing_brief():
    df = _deals_frame(5)
    fact_pack, agg_tables, _panels = _build_context(df)
    data = build_excel_report(
        df, fact_pack, None, agg_tables, [], FilterState(), None, datetime(2026, 1, 1),
    )
    wb = openpyxl.load_workbook(io.BytesIO(data))
    summary_text = "\n".join(str(v) for v, in _sheet_rows(wb, "Summary") if v is not None)
    assert "AI brief not yet generated" in summary_text


def test_excel_empty_filter_result_is_valid_with_headers_only():
    df = _deals_frame(0)
    fact_pack, agg_tables, _panels = _build_context(df, df_all=_deals_frame(5))
    data = build_excel_report(
        df, fact_pack, None, agg_tables, [], FilterState(), None, datetime(2026, 1, 1),
    )
    wb = openpyxl.load_workbook(io.BytesIO(data))
    rows = _sheet_rows(wb, "Deals")
    assert len(rows) == 1  # header row only
    summary_text = "\n".join(str(v) for v, in _sheet_rows(wb, "Summary") if v is not None)
    assert "No deals match the selected filters." in summary_text


def test_pdf_builds_valid_bytes_for_normal_and_empty_view():
    df = _deals_frame(15)
    fact_pack, _agg_tables, panels = _build_context(df)
    data = build_pdf_report(
        df, fact_pack, _brief(), panels, _extras(), FilterState(), None, datetime(2026, 1, 1),
    )
    assert data.startswith(b"%PDF")
    assert len(data) > 1000

    empty_df = _deals_frame(0)
    empty_fact_pack, _agg, empty_panels = _build_context(empty_df, df_all=_deals_frame(5))
    empty_data = build_pdf_report(
        empty_df, empty_fact_pack, None, empty_panels, [], FilterState(), None, datetime(2026, 1, 1),
    )
    assert empty_data.startswith(b"%PDF")


def test_5000_rows_builds_under_15_seconds():
    df = _deals_frame(5000)
    filters = FilterState()
    fact_pack, agg_tables, panels = _build_context(df, filters=filters)

    start = time.time()
    excel_bytes = build_excel_report(
        df, fact_pack, None, agg_tables, [], filters, None, datetime(2026, 1, 1),
    )
    pdf_bytes = build_pdf_report(
        df, fact_pack, None, panels, [], filters, None, datetime(2026, 1, 1),
    )
    elapsed = time.time() - start

    assert len(excel_bytes) > 0
    assert pdf_bytes.startswith(b"%PDF")
    assert elapsed < 15


def test_pdf_still_builds_when_chart_export_fails(monkeypatch):
    def no_chrome(*args, **kwargs):
        raise RuntimeError("Kaleido requires Chrome")

    monkeypatch.setattr("lib.report.pio.write_images", no_chrome)
    df = _deals_frame(15)
    fact_pack, _agg_tables, panels = _build_context(df)
    data = build_pdf_report(
        df, fact_pack, _brief(), panels, _extras(), FilterState(), None, datetime(2026, 1, 1),
    )
    assert data.startswith(b"%PDF")


# ---------------------------------------------------------------------------
# Top indications removed (A) and the "Money shown as" metric (C)
# ---------------------------------------------------------------------------


def _panel(panels, key: str):
    return next(p for p in panels if p.key == key)


def _value_trace(panel, index: int = 1) -> dict:
    """{category: value} of a money chart's value trace (row 2 of the trend, col 2 of tech)."""
    trace = panel.figure.data[index]
    cats = trace.x if panel.key == "trend" else trace.y
    vals = trace.y if panel.key == "trend" else trace.x
    return dict(zip(cats, vals, strict=True))


def test_top_indications_panel_is_gone_from_dashboard_and_report():
    df = _deals_frame(20)
    panels = build_chart_panels(df, FilterState())
    assert "areas" not in [p.key for p in panels]
    assert [p.key for p in build_landscape_panels(df, FilterState())] == ["tech", "geo"]


def test_default_metric_is_total_value_so_old_callers_are_unchanged():
    df = _deals_frame(20)
    default = build_chart_panels(df, FilterState())
    explicit = build_chart_panels(df, FilterState(), money_metric("total"))
    assert _value_trace(_panel(default, "trend")) == _value_trace(_panel(explicit, "trend"))
    assert "total value" in _panel(default, "trend").title


def test_each_metric_changes_both_money_charts_and_their_wording():
    df = _deals_frame(40)
    seen = set()
    for metric in MONEY_METRICS.values():
        panels = build_chart_panels(df, FilterState(), metric)
        trend, tech = _panel(panels, "trend"), _panel(panels, "tech")
        assert metric.label.lower() in trend.title and metric.label.lower() in tech.title
        assert f"{metric.label} ($M)" in trend.export_sheets
        assert f"{metric.label} ($M)" in tech.export_sheets
        assert (trend.coverage.subject, tech.coverage.subject) == (metric.subject,) * 2
        seen.add(tuple(sorted(_value_trace(trend).items())))
    assert len(seen) == len(MONEY_METRICS)  # four different pictures of the same deals


def test_median_upfront_per_year_matches_summarize_for_the_same_slice():
    df = _deals_frame(60)
    metric = money_metric("median_upfront")
    trend = _panel(build_chart_panels(df, FilterState(), metric), "trend")
    by_year = _value_trace(trend)
    assert by_year  # the sample has disclosed upfronts in every year
    for year, value in by_year.items():
        expected = summarize(
            df[df["year"] == int(year)], "median", "upfront_musd", exclude_mega=False
        ).value
        assert value == expected


def test_undisclosed_upfront_is_dropped_never_counted_as_zero():
    df = _deals_frame(60)
    metric = money_metric("median_upfront")
    trend = _panel(build_chart_panels(df, FilterState(), metric), "trend")
    disclosed = int(df["upfront_musd"].notna().sum())
    assert trend.coverage.used == disclosed < trend.coverage.total
    assert f"{trend.coverage.missing} had no disclosed upfront" in trend.coverage.note()
    assert min(_value_trace(trend).values()) > 0  # a 0 would mean None was imputed


def test_mega_deal_toggle_applies_to_the_chosen_metric_but_not_to_counts():
    df = _deals_frame(20)
    df.loc[0, ["is_mega_deal", "upfront_musd", "year"]] = [True, 9000.0, 2020]
    metric = money_metric("upfront")

    def totals(exclude: bool):
        panels = build_chart_panels(df, FilterState(exclude_mega_deals=exclude), metric)
        trend = _panel(panels, "trend")
        return sum(_value_trace(trend).values()), sum(trend.figure.data[0].y)

    (with_mega, count_with), (without_mega, count_without) = totals(False), totals(True)
    assert with_mega - without_mega == 9000.0
    assert count_with == count_without


def test_aggregate_tables_follow_the_chosen_metric():
    df = _deals_frame(40)
    metric = money_metric("median_upfront")
    tables = build_aggregate_tables(df, FilterState(), metric)
    assert "Median upfront ($M)" in tables["By year"].columns
    assert "Median upfront ($M)" in tables["By technology"].columns
    assert "Disclosed value ($M)" not in tables["By year"].columns


def test_money_charts_cope_with_a_slice_that_has_no_disclosed_upfront():
    df = _deals_frame(10)
    df["upfront_musd"] = None
    panels = build_chart_panels(df, FilterState(), money_metric("median_upfront"))
    trend, tech = _panel(panels, "trend"), _panel(panels, "tech")
    assert trend.coverage.used == 0
    note = "No disclosed values in this view"
    assert note in [a.text for a in trend.figure.layout.annotations]
    assert note in [a.text for a in tech.figure.layout.annotations]


def test_reports_build_with_a_non_default_metric():
    df = _deals_frame(25)
    filters, metric = FilterState(), money_metric("median_upfront")
    fact_pack = build_fact_pack(df, df, filters)
    excel = build_excel_report(
        df, fact_pack, None, build_aggregate_tables(df, filters, metric), [],
        filters, None, datetime(2026, 1, 1, tzinfo=UTC),
    )
    wb = openpyxl.load_workbook(io.BytesIO(excel))
    assert "Median upfront ($M)" in [c.value for c in wb["By year"][1]]

    pdf = build_pdf_report(
        df, fact_pack, None, build_chart_panels(df, filters, metric), [],
        filters, None, datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert pdf.startswith(b"%PDF") and len(pdf) > 1000


# ---------------------------------------------------------------------------
# Phase view (D) and cross views (E)
# ---------------------------------------------------------------------------

_PHASES = ["Preclinical", "Phase 1", "Phase 1/2", "Phase 2", "Phase 3", None, "Unspecified"]
_TECHS = [["ADC"], ["Small molecule"], ["ADC", "Peptide"]]


def _phased_frame(n: int = 60) -> pd.DataFrame:
    """Deals spread over phases, technologies, years, with a few undated rows."""
    rows = [
        _deal_row(
            i, phase=_PHASES[i % len(_PHASES)], technologies=_TECHS[i % len(_TECHS)],
            year=None if i % 11 == 0 else 2020 + i % 4,
            period=None if i % 11 == 0 else f"{2020 + i % 4}-Q1",
        )
        for i in range(n)
    ]
    return pd.DataFrame(rows)


def test_chart_panels_include_the_four_new_views_in_dashboard_order():
    keys = [p.key for p in build_chart_panels(_phased_frame(), FilterState())]
    assert keys[:9] == [
        "trend", "mix", "tech", "phase", "phase_stage", "geo", "cross_tech_phase",
        "cross_tech_upfront", "invest_players",
    ]


def test_phase_panel_counts_match_value_counts_for_the_same_filters():
    df = _phased_frame()
    for filters in (FilterState(), FilterState(technologies=("ADC",))):
        from lib.filters import apply_filters

        sliced = apply_filters(df, filters)
        phase_panel, _ = build_phase_panels(sliced, filters)
        shown = {}
        for trace in phase_panel.figure.data:
            shown.update(dict(zip(trace.y, trace.x, strict=True)))
        expected = sliced["phase"].fillna("Unspecified").value_counts().to_dict()
        assert shown == expected  # every phase present appears, none invented


def test_phase_panel_orders_phases_by_pipeline_and_puts_unspecified_last():
    phase_panel, _ = build_phase_panels(_phased_frame(), FilterState())
    order = list(phase_panel.figure.layout.yaxis.categoryarray)[::-1]  # top -> bottom
    assert order == ["Preclinical", "Phase 1", "Phase 1/2", "Phase 2", "Phase 3", "Unspecified"]
    table = phase_panel.export_sheets["Deals by phase"]
    assert table["Phase"].tolist() == order
    assert table["Deal count"].sum() == 60 and round(table["% of deals"].sum()) == 100


def test_early_vs_late_shares_sum_to_100_per_year_and_undated_are_noted():
    df = _phased_frame()
    _, stage_panel = build_phase_panels(df, FilterState())
    shares = stage_panel.export_sheets["Stage share (%)"]
    assert shares.groupby("year")["value" if "value" in shares else "% of deals"].sum().round(6).eq(100).all()
    undated = int(df["year"].isna().sum())
    assert undated > 0 and f"{undated} deals with no date" in stage_panel.note
    counts = stage_panel.export_sheets["Stage deal count"]
    assert counts["Deals"].sum() == len(df) - undated


def test_stage_groups_come_from_config_so_changing_them_changes_the_chart_without_code():
    df = _phased_frame()
    default = build_phase_panels(df, FilterState())[1]
    moved = StageGroups(groups=(("Early stage", ("Preclinical",)), ("Late stage", ("Phase 1", "Phase 1/2", "Phase 2", "Phase 3"))))
    custom = build_phase_panels(df, FilterState(), stages=moved)[1]
    assert default.export_sheets["Stage share (%)"].to_dict() != custom.export_sheets["Stage share (%)"].to_dict()
    early_default = default.figure.data[0].y
    early_custom = custom.figure.data[0].y
    assert tuple(early_default) != tuple(early_custom)


def test_stage_panel_buckets_by_quarter_when_quarters_are_filtered():
    df = _phased_frame()
    _, stage_panel = build_phase_panels(df, FilterState(periods=("2020-Q1",)))
    assert stage_panel.title.endswith("by quarter")


def test_tech_x_phase_shares_sum_to_100_per_technology_and_cover_the_top_10_only():
    df = _phased_frame()
    panel, _ = build_cross_panels(df, FilterState())
    sheet = panel.export_sheets["Technology x phase"]
    assert sheet.groupby("Technology")["% of technology"].sum().round(6).eq(100).all()
    assert set(sheet["Technology"]) == {"ADC", "Small molecule", "Peptide"}

    many = df.copy()
    many["technologies"] = [[f"T{i % 14}"] for i in range(len(many))]
    wide, _ = build_cross_panels(many, FilterState())
    assert wide.export_sheets["Technology x phase"]["Technology"].nunique() == 10


def test_tech_x_phase_rows_carry_their_deal_count_and_segments_follow_pipeline_order():
    panel, _ = build_cross_panels(_phased_frame(), FilterState())
    labels = list(panel.figure.layout.yaxis.categoryarray)
    assert all("(n=" in label for label in labels)
    segment_order = [t.name for t in panel.figure.data]
    assert segment_order == [p for p in ["Preclinical", "Phase 1", "Phase 1/2", "Phase 2", "Phase 3", "Unspecified"] if p in segment_order]


def _heatmap_cells(panel) -> dict:
    trace = panel.figure.data[0]
    return {
        (row, col): value
        for row, values in zip(trace.y, trace.z, strict=True)
        for col, value in zip(trace.x, values, strict=True)
    }


def test_upfront_heatmap_median_matches_a_manual_pandas_median():
    df = _phased_frame(120)
    _, panel = build_cross_panels(df, FilterState())
    cells = _heatmap_cells(panel)
    checked = 0
    for (tech, year), value in cells.items():
        if value is None:
            continue
        mask = df["technologies"].map(lambda ts, tech=tech: tech in ts) & (df["year"] == int(year))
        assert value == df.loc[mask, "upfront_musd"].dropna().median()
        checked += 1
    assert checked > 0


def test_upfront_heatmap_blanks_thin_cells_instead_of_showing_zero():
    df = _phased_frame(120)
    only_small = df["technologies"].map(lambda ts: ts == ["Small molecule"])
    # leave Small molecule with a single disclosed upfront per year: below the 3-deal minimum
    first_per_year = ~df[only_small].duplicated(subset=["year"])
    df.loc[only_small & ~df.index.isin(df[only_small][first_per_year].index), "upfront_musd"] = None
    df.loc[df[only_small].index, "upfront_musd"] = df.loc[df[only_small].index, "upfront_musd"].where(first_per_year)
    _, panel = build_cross_panels(df, FilterState())
    cells = _heatmap_cells(panel)
    small = {k: v for k, v in cells.items() if k[0] == "Small molecule"}
    assert small and all(v is None for v in small.values())
    assert 0 not in cells.values()  # a 0 would mean None was imputed
    hovers = [h for row in panel.figure.data[0].customdata for h in row]
    assert any("Small molecule" in h and "too few disclosed deals" in h for h in hovers)


def test_technology_with_no_disclosed_upfront_stays_as_a_blank_row():
    df = _phased_frame(120)
    df.loc[df["technologies"].map(lambda ts: "Peptide" in ts), "upfront_musd"] = None
    _, panel = build_cross_panels(df, FilterState())
    assert "Peptide" in list(panel.figure.data[0].y)
    assert all(v is None for (tech, _), v in _heatmap_cells(panel).items() if tech == "Peptide")


def test_upfront_heatmap_applies_the_mega_toggle_and_reports_upfront_coverage():
    df = _phased_frame(120)
    df.loc[0, ["is_mega_deal", "upfront_musd", "year"]] = [True, 90000.0, 2020]
    df.at[0, "technologies"] = ["ADC"]
    # FilterState excludes mega-deals by default, so state both cases explicitly
    with_mega = build_cross_panels(df, FilterState(exclude_mega_deals=False))[1]
    without = build_cross_panels(df, FilterState(exclude_mega_deals=True))[1]
    assert with_mega.coverage.subject == "upfront"
    assert with_mega.coverage.used == without.coverage.used + 1
    assert _heatmap_cells(with_mega) != _heatmap_cells(without)


def test_empty_and_degenerate_slices_render_a_note_not_a_bare_axis():
    df = _phased_frame(30)
    df["upfront_musd"] = None
    for panel in build_cross_panels(df, FilterState()):
        assert panel.figure is not None
    heat = build_cross_panels(df, FilterState())[1]
    assert any("disclosed" in a.text for a in heat.figure.layout.annotations)

    empty = _deals_frame(0)
    for panel in (*build_phase_panels(empty, FilterState()), *build_cross_panels(empty, FilterState())):
        assert panel.finding
        assert panel.figure.layout.annotations  # says why it is empty


def test_undated_deals_only_still_builds_all_panels():
    df = _phased_frame(20)
    df["year"], df["period"] = None, None
    keys = [p.key for p in build_chart_panels(df, FilterState())]
    assert "phase_stage" in keys and "cross_tech_upfront" in keys


def test_aggregate_tables_include_by_phase():
    tables = build_aggregate_tables(_phased_frame(), FilterState())
    assert list(tables["By phase"].columns) == ["Phase", "Stage", "Deal count", "% of deals"]
    assert tables["By phase"]["Deal count"].sum() == 60


def test_pdf_and_excel_build_with_the_new_panels_and_show_their_notes():
    df = _phased_frame(40)
    filters = FilterState()
    fact_pack = build_fact_pack(df, df, filters)
    panels = build_chart_panels(df, filters)
    pdf = build_pdf_report(df, fact_pack, None, panels, [], filters, None, datetime(2026, 1, 1, tzinfo=UTC))
    assert pdf.startswith(b"%PDF") and len(pdf) > 1000
    excel = build_excel_report(
        df, fact_pack, None, build_aggregate_tables(df, filters), [], filters, None,
        datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert "By phase" in openpyxl.load_workbook(io.BytesIO(excel)).sheetnames
