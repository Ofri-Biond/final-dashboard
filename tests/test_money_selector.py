"""The "Money shown as" widget in a real Streamlit run (AppTest). Guards the URL
round trip: Streamlit matches a bound widget's URL value against the option text it
shows, so the widget must hold labels -- a key in the URL is dropped as invalid and
a shared link would silently reset to the default metric."""

from streamlit.testing.v1 import AppTest


def _app() -> None:
    import streamlit as st

    from components.money_selector import current_money_metric, render_money_selector

    chosen = render_money_selector()
    st.write(f"chosen={chosen.key} current={current_money_metric().key}")


def _run(url_value: str | None = None) -> AppTest:
    at = AppTest.from_function(_app, default_timeout=30)
    if url_value is not None:
        at.query_params["money_metric"] = url_value
    return at.run()


def _result(at: AppTest) -> str:
    assert not at.exception
    return next(m.value for m in at.markdown if m.value.startswith("chosen="))


def test_defaults_to_total_value_without_a_url_param():
    assert _result(_run()) == "chosen=total current=total"


def test_url_label_restores_the_metric_for_the_charts_and_the_report():
    assert _result(_run("Median upfront")) == "chosen=median_upfront current=median_upfront"


def test_unknown_url_value_falls_back_to_the_default_without_error():
    assert _result(_run("<script>alert(1)</script>")) == "chosen=total current=total"


def test_picking_an_option_switches_the_metric():
    at = _run()
    at.button_group[0].set_value("Total upfront").run()
    assert _result(at) == "chosen=upfront current=upfront"
