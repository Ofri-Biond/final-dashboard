"""The Compare toolbar in a real Streamlit run (AppTest): URL round trip, tampered
links, and the inline error for overlapping periods."""

from streamlit.testing.v1 import AppTest


def _app() -> None:
    import pandas as pd
    import streamlit as st

    from components.compare_control import render_time_controls
    from lib.filters import FilterState

    years = [2020 + i % 7 for i in range(70)]
    deals = pd.DataFrame({
        "year": years, "period": [f"{y}-Q{1 + i % 4}" for i, y in enumerate(years)],
        "technologies": [["ADC"]] * len(years),
    })
    filters, spec = render_time_controls(deals, FilterState(technologies=("ADC",)))
    st.write(f"mode={spec.mode} groups={','.join(spec.groups)} share={spec.as_share}")
    st.write(f"quarters={','.join(filters.periods)} tech={','.join(filters.technologies)}")


def _run(**params: str | list[str]) -> AppTest:
    at = AppTest.from_function(_app, default_timeout=30)
    for key, value in params.items():
        at.query_params[key] = value
    return at.run()


def _result(at: AppTest) -> str:
    assert not at.exception
    return next(m.value for m in at.markdown if m.value.startswith("mode="))


def test_no_url_params_means_off_and_a_one_line_hint():
    at = _run()
    assert _result(at) == "mode=Off groups= share=False"
    assert not at.error and [m.label for m in at.multiselect] == ["Quarters"]


def test_by_year_from_the_url_restores_years_and_the_share_switch():
    at = _run(compare="By year", compare_years=["2023", "2024"], compare_show="% of group")
    assert _result(at) == "mode=By year groups=2023,2024 share=True"


def test_by_year_defaults_to_the_three_latest_years():
    assert _result(_run(compare="By year")) == "mode=By year groups=2024,2025,2026 share=False"


def test_custom_periods_from_the_url_are_named_by_their_range_in_chronological_order():
    at = _run(compare="Custom periods", compare_periods="2024-2026:Zeta;2020-2021")
    assert _result(at) == "mode=Custom periods groups=2020–2021,2024–2026 share=False"
    assert not at.text_input  # nothing to type: the range is the name


def test_custom_periods_default_to_three_earlier_years_vs_the_latest_two():
    assert _result(_run(compare="Custom periods")) == "mode=Custom periods groups=2022–2024,2025–2026 share=False"


def test_tampered_url_values_fall_back_without_error():
    assert _result(_run(compare="<script>alert(1)</script>")) == "mode=Off groups= share=False"
    at = _run(compare="Custom periods", compare_periods="nonsense;<b>:</b>")
    assert _result(at).startswith("mode=Custom periods groups=")  # defaults, no crash


def test_overlapping_periods_show_an_inline_error_and_charts_fall_back_to_off():
    at = _run(compare="Custom periods", compare_periods="2020-2023:A;2022-2025:B")
    assert _result(at) == "mode=Off groups= share=False"
    assert any("overlap" in e.value for e in at.error)


def test_picking_a_mode_switches_the_comparison():
    at = _run()
    at.button_group[0].set_value("By year").run()
    assert _result(at).startswith("mode=By year")


def test_the_periods_are_mirrored_into_the_url_for_sharing():
    at = _run(compare="Custom periods", compare_periods="2020-2021;2024-2026")
    assert at.query_params["compare_periods"] == ["2020-2021;2024-2026"]
    at.button_group[0].set_value("Off").run()
    assert "compare_periods" not in at.query_params


def _kpi_app() -> None:
    import pandas as pd

    from components.kpis import render_compare_kpis
    from lib.compare import BY_YEAR, CompareSpec, assign_compare_group
    from lib.filters import FilterState

    deals = pd.DataFrame({
        "year": [2025, 2025, 2026, 2026, 2026],
        "deal_date": pd.to_datetime(["2025-01-05", "2025-06-01", "2026-02-01", "2026-03-01", "2026-04-01"]),
        "total_musd": [100.0, 300.0, 50.0, None, 150.0],
        "upfront_musd": [10.0, 30.0, None, None, 20.0],
        "is_mega_deal": [False] * 5,
    })
    spec = CompareSpec(BY_YEAR, years=(2025, 2026))
    render_compare_kpis(assign_compare_group(deals, spec), FilterState(), spec)


def test_kpi_cards_show_one_row_per_compared_group_with_a_change_vs_the_group_before():
    at = AppTest.from_function(_kpi_app, default_timeout=30).run()
    assert not at.exception
    deals = [m for m in at.metric if m.label == "Deals"]
    assert [m.value for m in deals] == ["2", "3"]
    assert deals[0].delta in (None, "") and deals[1].delta == "+50.0%"
    medians = [m.value for m in at.metric if m.label == "Median deal size"]
    assert medians == ["$200M", "$100M"]  # the undisclosed 2026 deal is skipped, not counted as 0


def _quarters(at: AppTest) -> str:
    return next(m.value for m in at.markdown if m.value.startswith("quarters="))


def test_quarters_are_picked_in_the_card_and_added_to_the_sidebar_filters():
    at = _run()
    assert _quarters(at) == "quarters= tech=ADC"
    at.multiselect[0].set_value(["2026-Q3", "2025-Q2"]).run()
    assert _quarters(at) == "quarters=2026-Q3,2025-Q2 tech=ADC"


def test_quarters_come_back_from_a_shared_link_alongside_a_comparison():
    at = _run(periods=["2026-Q3"], compare="By year", compare_years=["2025", "2026"])
    assert _quarters(at) == "quarters=2026-Q3 tech=ADC"
    assert _result(at) == "mode=By year groups=2025,2026 share=False"


def test_an_old_link_with_the_retired_year_filter_opens_as_by_year():
    at = _run(years=["2024", "2025"])
    assert _result(at) == "mode=By year groups=2024,2025 share=False"
    assert "years" not in at.query_params
    assert at.query_params["compare"] == ["By year"]


def test_reset_clears_quarters_and_the_comparison_together():
    at = _run(periods=["2026-Q3"], compare="By year")
    assert _quarters(at).startswith("quarters=2026-Q3")
    reset = next(b for b in at.button if b.key == "period_reset")
    reset.click().run()
    assert _result(at) == "mode=Off groups= share=False"
    assert _quarters(at) == "quarters= tech=ADC"
    assert not [b for b in at.button if b.key == "period_reset"]  # nothing left to reset


def test_a_broken_quarters_widget_does_not_take_the_comparison_down(monkeypatch):
    import components.compare_control as control

    def _boom(deals, spec):
        raise RuntimeError("quarters widget broke")

    monkeypatch.setattr(control, "_render_quarters", _boom)
    at = _run(compare="By year")
    assert _result(at).startswith("mode=By year")


def _raw_app() -> None:
    import pandas as pd

    from components.sections import render_raw_data
    from lib.compare import BY_YEAR, CompareSpec, assign_compare_group

    deals = pd.DataFrame({
        "year": [2025, 2026, 2024], "period": ["2025-Q1", "2026-Q1", "2024-Q1"],
        "total_musd": [1.0, None, 3.0], "upfront_musd": [None, 2.0, 1.0],
    })
    spec = CompareSpec(BY_YEAR, years=(2025, 2026))
    render_raw_data(assign_compare_group(deals, spec).frame, spec)


def test_raw_data_shows_the_compared_deals_with_their_group_first():
    at = AppTest.from_function(_raw_app, default_timeout=30).run()
    assert not at.exception
    frame = at.dataframe[0].value
    assert next(iter(frame.columns)) == "Compare group" and len(frame) == 2
    assert list(frame.columns).count("year") == 1 and "period" in frame.columns


def _quarter_options(at: AppTest) -> list[str]:
    return list(next(m for m in at.multiselect if m.label == "Quarters").options)


def test_without_a_comparison_every_quarter_in_the_data_is_offered():
    years = {option[:4] for option in _quarter_options(_run())}
    assert years == {str(y) for y in range(2020, 2027)}


def test_quarter_options_are_limited_to_the_compared_years():
    at = _run(compare="By year", compare_years=["2025", "2026"])
    assert {option[:4] for option in _quarter_options(at)} == {"2025", "2026"}
    at = _run(compare="Custom periods", compare_periods="2020-2021;2024-2024")
    assert {option[:4] for option in _quarter_options(at)} == {"2020", "2021", "2024"}


def test_a_quarter_outside_the_newly_compared_years_is_dropped_and_others_kept():
    at = _run()
    quarters = next(m for m in at.multiselect if m.label == "Quarters")
    in_2026 = next(o for o in quarters.options if o.startswith("2026"))
    in_2021 = next(o for o in quarters.options if o.startswith("2021"))
    quarters.set_value([in_2026, in_2021]).run()
    at.button_group[0].set_value("By year").run()  # default: the three latest years
    assert _quarters(at) == f"quarters={in_2026} tech=ADC"
    assert not at.exception


def test_invalid_periods_do_not_narrow_or_drop_the_quarters():
    at = _run(periods=["2021-Q2"], compare="Custom periods", compare_periods="2022-2025;2025-2026")
    assert any("overlap" in e.value for e in at.error)
    assert _quarters(at) == "quarters=2021-Q2 tech=ADC"
