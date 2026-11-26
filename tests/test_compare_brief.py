"""The AI brief follows the comparison: the fact pack compares the groups, the model is
told to write a comparison, group names survive number validation, and the news and
the report look at the same view."""

import json

import pandas as pd
import pytest

import lib.brief as brief_module
from components.brief_card import brief_inputs
from lib.aggregate import summarize
from lib.brief import COMPARE_PROMPT, SYSTEM_PROMPT, generate_brief, system_prompt_for
from lib.compare import BY_YEAR, OFF_SPEC, PERIODS, CompareSpec, Period
from lib.facts import build_fact_pack, comparison_lines, snapshot_lines
from lib.filters import FilterState
from tests.test_report import _deal_row

_PERIODS = CompareSpec(PERIODS, periods=(Period("2020–2021", 2020, 2021), Period("2022–2024", 2022, 2024)))


def _deals(n: int = 200) -> pd.DataFrame:
    rows = []
    for i in range(n):
        year = None if i % 13 == 0 else 2020 + i % 5
        rows.append(_deal_row(
            i, year=year, period=None if year is None else f"{year}-Q{1 + i % 4}",
            deal_date=None if year is None else pd.Timestamp(f"{year}-03-01"),
            technologies=[["ADC"], ["Small molecule"], ["ADC", "Peptide"]][i % 3 if year != 2024 else 0],
            based_at="China" if (year or 0) >= 2023 and i % 2 else "USA",
            collaborators=[["Pfizer"], ["Merck"], ["Lilly"]][i % 3],
            originator=f"Bio{i % 7}",
            phase=["Preclinical", "Phase 1", "Phase 2", "Phase 3"][i % 4],
        ))
    return pd.DataFrame(rows)


def _pack(spec=_PERIODS, filters=None) -> dict:
    df = _deals()
    return build_fact_pack(df, df, filters or FilterState(), spec)


# --- the fact pack ---------------------------------------------------------------


def test_without_a_comparison_the_pack_is_unchanged_key_for_key():
    df = _deals()
    plain = build_fact_pack(df, df, FilterState())
    assert plain == build_fact_pack(df, df, FilterState(), OFF_SPEC) == build_fact_pack(df, df, FilterState(), None)
    assert "comparison" not in plain and "comparing" not in plain["view"]


def test_each_group_carries_the_same_kpis_as_its_kpi_row():
    df = _deals()
    pack = _pack()
    groups = {g["name"]: g for g in pack["comparison"]["groups"]}
    assert list(groups) == ["2020–2021", "2022–2024"] == pack["view"]["comparing"]
    for name, years in (("2020–2021", [2020, 2021]), ("2022–2024", [2022, 2023, 2024])):
        part = df[df["year"].isin(years)]
        assert groups[name]["deal_count"] == len(part)
        assert groups[name]["median_upfront_musd"] == round(
            summarize(part, "median", "upfront_musd", exclude_mega=True).value, 1
        )
        assert (groups[name]["from_year"], groups[name]["to_year"]) == (years[0], years[-1])


def test_the_pack_covers_the_compared_deals_only_and_says_what_was_left_out():
    df = _deals()
    pack = _pack(CompareSpec(BY_YEAR, years=(2023, 2024)))
    compared = int(df["year"].isin([2023, 2024]).sum())
    assert pack["snapshot"]["deal_count"] == compared == pack["kpis"]["current"]["deal_count"]
    assert [row["year"] for row in pack["trends"]["by_year"]] == [2023, 2024]
    left = pack["comparison"]["deals_left_out"]
    assert left["undated"] == int(df["year"].isna().sum())
    assert left["undated"] + left["outside_the_groups"] + compared == len(df)
    assert any("left out" in c for c in pack["caveats"])


def test_changes_are_precomputed_so_the_model_never_has_to_subtract():
    pack = _pack()
    change = pack["comparison"]["first_vs_last"]
    first, last = pack["comparison"]["groups"]
    assert (change["from"], change["to"]) == ("2020–2021", "2022–2024")
    expected = round((last["deal_count"] - first["deal_count"]) / first["deal_count"] * 100, 1)
    assert change["kpi_change_pct"]["deal_count"] == expected
    for move in change["technology_share_changes"]:
        assert move["change_pp"] == pytest.approx(move["to_share_pct"] - move["from_share_pct"], abs=0.11)


def test_shares_per_group_add_up_and_current_prior_mean_latest_and_earliest_group():
    pack = _pack()
    for group in pack["comparison"]["groups"]:
        assert sum(group["stage_share_pct"].values()) == pytest.approx(100, abs=0.3)
    assert pack["periods"]["current"]["group"] == "2022–2024"
    assert pack["periods"]["prior"]["group"] == "2020–2021"
    assert pack["periods"]["current"]["deal_count"] == pack["comparison"]["groups"][-1]["deal_count"]


def test_unequal_period_lengths_get_a_caveat_but_equal_years_do_not():
    assert any("different numbers of years" in c for c in _pack()["caveats"])
    by_year = _pack(CompareSpec(BY_YEAR, years=(2022, 2023)))
    assert not any("different numbers of years" in c for c in by_year["caveats"])


def test_a_single_year_and_an_empty_comparison_still_build_a_valid_pack():
    one = _pack(CompareSpec(BY_YEAR, years=(2022,)))
    assert len(one["comparison"]["groups"]) == 1 and "first_vs_last" not in one["comparison"]
    none = _pack(CompareSpec(BY_YEAR, years=(1990, 1991)))
    assert none["comparison"]["groups"] == [] and none["snapshot"]["deal_count"] == 0
    assert none["comparison"]["groups_without_deals"] == ["1990", "1991"]
    json.dumps(one), json.dumps(none)


def test_compare_pack_is_deterministic_and_differs_from_the_plain_pack():
    assert _pack() == _pack()
    df = _deals()
    assert brief_module.brief_key(_pack(), []) != brief_module.brief_key(build_fact_pack(df, df, FilterState()), [])


def test_fallback_lines_list_each_group():
    lines = comparison_lines(_pack())
    assert len(lines) == 2 and lines[0].startswith("2020–2021: ") and "median upfront $" in lines[0]
    assert set(lines) <= set(snapshot_lines(_pack()))
    df = _deals()
    assert comparison_lines(build_fact_pack(df, df, FilterState())) == []


# --- the prompt and the number validator ----------------------------------------------


def test_the_model_is_told_to_compare_only_when_two_or_more_groups_are_compared():
    df = _deals()
    assert system_prompt_for(build_fact_pack(df, df, FilterState())) == SYSTEM_PROMPT
    assert system_prompt_for(_pack()) == SYSTEM_PROMPT + COMPARE_PROMPT
    one = system_prompt_for(_pack(CompareSpec(BY_YEAR, years=(2022,))))
    assert one.startswith(SYSTEM_PROMPT) and COMPARE_PROMPT not in one and "single year or period" in one


@pytest.fixture
def _no_real_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(brief_module, "_cache_path", lambda: tmp_path / "briefs.json")
    monkeypatch.setattr(brief_module, "is_configured", lambda: True)


def test_a_comparison_bullet_naming_the_groups_and_their_figures_passes_validation(
    monkeypatch, _no_real_cache
):
    pack = _pack()
    first, last = pack["comparison"]["groups"]
    change = pack["comparison"]["first_vs_last"]["kpi_change_pct"]["deal_count"]
    good = (
        f"Deal volume went from {first['deal_count']} deals in 2020–2021 to "
        f"{last['deal_count']} in 2022–2024 ({change}%)."
    )
    invented = "2022–2024 had 99999 deals."
    seen = {}

    def _call(fact_pack, rows):
        seen["system"] = system_prompt_for(fact_pack)
        return {"bullets": [good, invented], "insights": []}

    monkeypatch.setattr(brief_module, "_call_model", _call)
    brief = generate_brief(pack, [])
    assert brief.bullets == [good]  # group names ("2020–2021") are not "invented numbers"
    assert COMPARE_PROMPT in seen["system"]


# --- what the brief card and the report look at -----------------------------------------


def _news(year: int, tech: str) -> dict:
    import datetime

    return {
        "record_id": f"n{year}{tech}", "title": f"{tech} news {year}", "url": "https://example.com",
        "why_it_matters": "x", "category": "readout", "date": datetime.date(year, 6, 1),
        "score": 0.9, "companies": [], "technology_groups": [tech],
    }


def test_related_news_is_limited_to_the_compared_years(monkeypatch):
    import components.brief_card as card

    news = pd.DataFrame([_news(2020, "ADC"), _news(2023, "ADC"), _news(2024, "ADC")])
    real = card.get_extras_context
    monkeypatch.setattr(card, "get_extras_context", lambda df, f: real(df, f, extras=news))
    df = _deals()
    _, plain = brief_inputs(df, df, FilterState(), OFF_SPEC)
    _, compared = brief_inputs(df, df, FilterState(), CompareSpec(BY_YEAR, years=(2023, 2024)))
    assert {row["date"].year for row in plain} == {2020, 2023, 2024}
    assert {row["date"].year for row in compared} == {2023, 2024}


def test_card_and_report_share_one_pack_so_they_find_the_same_cached_brief(monkeypatch):
    import components.brief_card as card

    monkeypatch.setattr(card, "get_extras_context", lambda df, f: [])
    df = _deals()
    pack, extras = brief_inputs(df, df, FilterState(), _PERIODS)
    assert pack == build_fact_pack(df, df, FilterState(), _PERIODS) and extras == []


def test_money_in_brief_text_is_escaped_so_two_amounts_never_render_as_math():
    from components.brief_card import _md

    assert _md("from $319M to $466M") == "from \\$319M to \\$466M"
    assert _md("no money here") == "no money here"
