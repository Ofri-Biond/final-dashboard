"""Clearing filters in a real Streamlit run. Regression: widgets bound to the URL can't
have their URL param deleted ("Cannot directly delete query parameter ... bound to a
widget"), so the buttons reset the widget values from an on_click callback instead."""

from streamlit.testing.v1 import AppTest


def _app() -> None:
    import streamlit as st

    from components.states import clear_filters, empty_state

    tech = st.multiselect("Technology", ["ADC", "CAR"], key="technologies", bind="query-params")
    quarters = st.multiselect("Quarters", ["2025-Q1"], key="periods", bind="query-params")
    mega = st.toggle("Exclude mega", value=True, key="exclude_mega_deals", bind="query-params")
    st.button("sidebar clear", key="side", on_click=clear_filters, kwargs={"include_quarters": False})
    empty_state(["Technology"])
    st.write(f"tech={tech} quarters={quarters} mega={mega}")


def _run() -> AppTest:
    at = AppTest.from_function(_app, default_timeout=30)
    at.query_params["technologies"] = ["ADC"]
    at.query_params["periods"] = ["2025-Q1"]
    at.query_params["exclude_mega_deals"] = "false"
    return at.run()


def _state(at: AppTest) -> str:
    assert not at.exception
    return next(m.value for m in at.markdown if m.value.startswith("tech="))


def test_filters_load_from_the_url():
    assert _state(_run()) == "tech=['ADC'] quarters=['2025-Q1'] mega=False"


def test_sidebar_clear_resets_the_filters_and_the_url_but_keeps_the_quarters():
    at = _run()
    next(b for b in at.button if b.key == "side").click().run()
    assert _state(at) == "tech=[] quarters=['2025-Q1'] mega=True"
    assert "technologies" not in at.query_params and at.query_params["periods"] == ["2025-Q1"]


def test_empty_state_clear_resets_everything_including_quarters():
    at = _run()
    next(b for b in at.button if b.key == "empty_state_clear").click().run()
    assert _state(at) == "tech=[] quarters=[] mega=True"
    assert "technologies" not in at.query_params and "periods" not in at.query_params
