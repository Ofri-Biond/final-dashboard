"""lib.compare: groups, validation, URL round-trip and name sanitising."""

import pandas as pd

from lib.compare import (
    BY_YEAR,
    GROUP_COLUMN,
    OFF,
    OFF_SPEC,
    PERIODS,
    CompareSpec,
    Period,
    assign_compare_group,
    compare_mode,
    describe,
    group_table,
    parse_periods,
    parse_years,
    sanitize_name,
    serialize_periods,
    validate,
)


def _deals() -> pd.DataFrame:
    # float years with NaN, like the real column
    return pd.DataFrame({"record_id": list("abcdefgh"), "year": [2022, 2022, 2023, 2024, 2025, 2026, 1999, None]})


_TWO_PERIODS = (Period("Early", 2022, 2024), Period("Recent", 2025, 2026))


# --- groups ---------------------------------------------------------------


def test_by_year_groups_are_the_chosen_years_ascending_as_text():
    assert CompareSpec(BY_YEAR, years=(2026, 2024, 2025)).groups == ("2024", "2025", "2026")


def test_period_groups_follow_start_year_not_alphabetical_order():
    spec = CompareSpec(PERIODS, periods=(Period("Recent", 2025, 2026), Period("Early", 2022, 2024)))
    assert spec.groups == ("Early", "Recent")


def test_off_is_not_active_and_assigns_nothing():
    grouped = assign_compare_group(_deals(), OFF_SPEC)
    assert not OFF_SPEC.active
    assert len(grouped.frame) == 8 and grouped.groups == ()


def test_by_year_places_each_deal_in_its_own_year_and_counts_what_is_left_out():
    grouped = assign_compare_group(_deals(), CompareSpec(BY_YEAR, years=(2022, 2025)))
    assert grouped.frame[GROUP_COLUMN].value_counts().to_dict() == {"2022": 2, "2025": 1}
    assert grouped.undated == 1
    assert grouped.outside == 4  # 2023, 2024, 2026, 1999
    assert grouped.groups == ("2022", "2025")


def test_custom_periods_hold_the_sum_of_their_years():
    grouped = assign_compare_group(_deals(), CompareSpec(PERIODS, periods=_TWO_PERIODS))
    counts = grouped.frame[GROUP_COLUMN].value_counts().to_dict()
    assert counts == {"Early": 4, "Recent": 2}  # 2022x2+2023+2024 | 2025+2026
    assert (grouped.undated, grouped.outside) == (1, 1)  # NaN year | 1999


def test_a_group_with_no_deals_is_reported_empty_and_dropped_from_groups():
    grouped = assign_compare_group(_deals(), CompareSpec(BY_YEAR, years=(2022, 2010)))
    assert grouped.groups == ("2022",)
    assert grouped.empty_groups == ("2010",)


def test_missing_year_column_gives_an_empty_frame_not_an_error():
    grouped = assign_compare_group(pd.DataFrame({"record_id": ["a"]}), CompareSpec(BY_YEAR, years=(2022,)))
    assert grouped.frame.empty and grouped.undated == 1


def test_original_frame_is_not_modified():
    df = _deals()
    assign_compare_group(df, CompareSpec(BY_YEAR, years=(2022,)))
    assert GROUP_COLUMN not in df.columns


# --- validation -----------------------------------------------------------


def test_valid_periods_pass():
    assert validate(CompareSpec(PERIODS, periods=_TWO_PERIODS)) == []


def test_overlapping_periods_are_rejected():
    spec = CompareSpec(PERIODS, periods=(Period("A", 2022, 2024), Period("B", 2024, 2025)))
    assert any("overlap" in e for e in validate(spec))


def test_periods_touching_without_a_shared_year_are_allowed():
    assert validate(CompareSpec(PERIODS, periods=(Period("A", 2022, 2023), Period("B", 2024, 2025)))) == []


def test_start_after_end_is_rejected():
    spec = CompareSpec(PERIODS, periods=(Period("A", 2025, 2022), Period("B", 2026, 2026)))
    assert any("start year is after" in e for e in validate(spec))


def test_duplicate_names_are_rejected_ignoring_case():
    spec = CompareSpec(PERIODS, periods=(Period("Same", 2020, 2021), Period("same", 2022, 2023)))
    assert any("own name" in e for e in validate(spec))


def test_one_period_or_no_year_is_not_a_comparison():
    assert validate(CompareSpec(PERIODS, periods=(Period("A", 2020, 2021),)))
    assert validate(CompareSpec(BY_YEAR, years=()))


# --- names and URL --------------------------------------------------------


def test_sanitize_strips_markup_and_delimiters_and_caps_length():
    assert sanitize_name("<script>alert(1)</script>") == "scriptalert(1)/script"
    assert sanitize_name('a;b:c"d\'e&f') == "abcdef"
    assert sanitize_name("x" * 80) == "x" * 30
    assert sanitize_name("  a \n  b\t") == "a b"


def test_sanitize_falls_back_when_nothing_is_left_or_not_text():
    assert sanitize_name("<>;:", fallback="2022–2024") == "2022–2024"
    assert sanitize_name(None, fallback="x") == "x"
    assert sanitize_name(42, fallback="x") == "x"


def test_periods_round_trip_through_the_url_format():
    periods = (Period("Early wave", 2022, 2024), Period("Recent", 2025, 2026))
    assert parse_periods(serialize_periods(periods)) == periods


def test_a_period_named_by_its_range_is_written_as_just_the_range():
    periods = (Period("2022–2024", 2022, 2024), Period("2026", 2026, 2026))
    assert serialize_periods(periods) == "2022-2024;2026-2026"
    assert parse_periods("2022-2024;2026-2026") == periods


def test_two_identical_ranges_report_the_overlap_once_not_also_a_name_clash():
    spec = CompareSpec(PERIODS, periods=(Period("2022–2024", 2022, 2024), Period("2022–2024", 2022, 2024)))
    assert len(validate(spec)) == 1 and "overlap" in validate(spec)[0]


def test_malformed_periods_in_the_url_are_dropped_never_raised():
    raw = "garbage;2022-2024:Ok;20-24:short;2025-:x;;2025-2026"
    parsed = parse_periods(raw)
    assert [p.name for p in parsed] == ["Ok", "2025–2026"]
    assert parse_periods(None) == () and parse_periods(7) == () and parse_periods("") == ()


def test_url_periods_are_capped_and_filtered_to_years_in_the_data():
    raw = ";".join(f"{y}-{y}:p{y}" for y in range(2020, 2027))
    assert len(parse_periods(raw)) == 3
    assert parse_periods("1990-1991:old;2022-2023:ok", allowed_years=range(2020, 2027)) == (
        Period("ok", 2022, 2023),
    )


def test_a_hostile_name_in_the_url_comes_out_clean():
    parsed = parse_periods("2022-2023:<img src=x onerror=alert(1)>")
    assert "<" not in parsed[0].name and ">" not in parsed[0].name and len(parsed[0].name) <= 30


def test_years_parse_from_lists_and_text_keeping_only_data_years_up_to_five():
    assert parse_years("2024,junk,2022,1900", [2022, 2023, 2024]) == (2022, 2024)
    assert parse_years([2026, 2025], [2025, 2026]) == (2025, 2026)
    assert len(parse_years(list(range(2020, 2030)), range(2020, 2030))) == 5
    assert parse_years(None, [2022]) == ()


def test_unknown_mode_token_is_off():
    assert compare_mode("By year") == BY_YEAR
    assert compare_mode("<b>x</b>") == OFF and compare_mode(None) == OFF


# --- wording --------------------------------------------------------------


def test_describe_names_the_groups_and_what_was_left_out():
    spec = CompareSpec(PERIODS, periods=_TWO_PERIODS)
    text = describe(spec, assign_compare_group(_deals(), spec))
    assert text == "Comparing Early vs Recent · 2 deals left out (1 undated, 1 outside the periods)"
    assert describe(OFF_SPEC, assign_compare_group(_deals(), OFF_SPEC)) == ""


def test_group_table_lists_span_and_deal_count():
    spec = CompareSpec(PERIODS, periods=_TWO_PERIODS)
    table = group_table(spec, assign_compare_group(_deals(), spec))
    assert table.to_dict("records") == [
        {"Group": "Early", "From": 2022, "To": 2024, "Deals": 4},
        {"Group": "Recent", "From": 2025, "To": 2026, "Deals": 2},
    ]


def test_one_group_reads_as_a_focus_and_none_says_so():
    one = CompareSpec(BY_YEAR, years=(2025,))
    assert describe(one, assign_compare_group(_deals(), one)).startswith("Showing 2025 only · ")
    none = CompareSpec(BY_YEAR, years=(2001,))
    assert describe(none, assign_compare_group(_deals(), none)).startswith("No deals in the chosen years")


def test_spans_unit_and_covered_years():
    spec = CompareSpec(PERIODS, periods=_TWO_PERIODS)
    assert spec.unit == "period" and CompareSpec(BY_YEAR, years=(2025,)).unit == "year"
    assert spec.spans == {"Early": (2022, 2024), "Recent": (2025, 2026)}
    assert spec.covered_years == (2022, 2023, 2024, 2025, 2026)
    assert OFF_SPEC.spans == {} and OFF_SPEC.covered_years == ()
