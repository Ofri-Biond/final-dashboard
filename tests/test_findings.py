import pandas as pd

from lib.aggregate import Aggregate, Coverage
from lib.findings import (
    concentration_finding,
    leader_finding,
    mix_finding,
    trend_finding,
)


def _agg(frame: pd.DataFrame) -> Aggregate:
    return Aggregate(frame=frame, coverage=Coverage(used=len(frame), total=len(frame)))


def test_trend_finding_names_peak_year_and_cooling_direction():
    frame = pd.DataFrame({"year": [2022, 2023, 2024], "value": [50, 155, 90]})
    result = trend_finding(_agg(frame), "Deal count")
    assert "2023" in result
    assert "155" in result
    assert "cooling" in result


def test_trend_finding_still_climbing_when_latest_is_the_peak():
    frame = pd.DataFrame({"year": [2022, 2023, 2024], "value": [50, 90, 155]})
    result = trend_finding(_agg(frame), "Deal count")
    assert "still climbing" in result


def test_trend_finding_neutral_on_empty_frame():
    frame = pd.DataFrame({"year": [], "value": []})
    result = trend_finding(_agg(frame), "Deal count")
    assert "Not enough data" in result


def test_leader_finding_names_top_two():
    frame = pd.DataFrame(
        {"technologies": ["Small molecule", "ADC", "CAR"], "value": [136, 92, 40]}
    )
    result = leader_finding(_agg(frame), "deals")
    assert "Small molecule leads with 136 deals" in result
    assert "ADC" in result


def test_leader_finding_single_entry():
    frame = pd.DataFrame({"technologies": ["ADC"], "value": [92]})
    result = leader_finding(_agg(frame), "deals")
    assert "only entry" in result


def test_leader_finding_neutral_on_empty_frame():
    frame = pd.DataFrame({"technologies": [], "value": []})
    result = leader_finding(_agg(frame), "deals")
    assert "No deals" in result


def test_mix_finding_reports_growth_of_the_current_leader():
    frame = pd.DataFrame(
        {
            "deal_type_groups": ["License", "Investment", "License", "Investment"],
            "year": [2023, 2023, 2024, 2024],
            "value": [60.0, 40.0, 70.0, 30.0],
        }
    )
    result = mix_finding(_agg(frame), within="year")
    assert "License" in result
    assert "grew" in result
    assert "60%" in result
    assert "70%" in result


def test_mix_finding_single_period_reports_current_leader_only():
    frame = pd.DataFrame(
        {"deal_type_groups": ["License", "Investment"], "year": [2024, 2024], "value": [60.0, 40.0]}
    )
    result = mix_finding(_agg(frame), within="year")
    assert "leads the mix" in result


def test_mix_finding_neutral_on_empty_frame():
    frame = pd.DataFrame({"deal_type_groups": [], "year": [], "value": []})
    result = mix_finding(_agg(frame), within="year")
    assert "Not enough data" in result


def test_concentration_finding_computes_share_of_the_true_total():
    frame = pd.DataFrame(
        {"based_at": ["USA", "Europe", "China", "Asia"], "value": [375, 98, 96, 14]}
    )
    result = concentration_finding(_agg(frame), "regions", top=3)
    share = round((375 + 98 + 96) / (375 + 98 + 96 + 14) * 100)
    assert "top 3 regions" in result
    assert f"{share}%" in result


def test_concentration_finding_neutral_when_nothing_to_measure():
    frame = pd.DataFrame({"based_at": [], "value": []})
    result = concentration_finding(_agg(frame), "regions")
    assert "No regions data" in result


def _stage_agg(rows):
    return _agg(pd.DataFrame(rows, columns=["stage", "value"]))


def test_stage_split_finding_names_the_split_and_the_phase_range():
    from lib.findings import stage_split_finding

    agg = _stage_agg([("Early stage", 62), ("Late stage", 30), ("Unspecified", 8)])
    text = stage_split_finding(
        agg, {"Early stage": "Discovery–Phase 1/2", "Late stage": "Phase 2–Marketed"}, "Unspecified"
    )
    assert text == (
        "62% early stage (Discovery–Phase 1/2), 30% late stage; 8% have no phase recorded."
    )


def test_stage_split_finding_neutral_when_nothing_to_split():
    from lib.findings import stage_split_finding

    assert "No deals" in stage_split_finding(_stage_agg([]), {"Early stage": ""}, "Unspecified")


def _share(rows):
    return _agg(pd.DataFrame(rows, columns=["stage", "year", "value"]))


def test_share_shift_finding_reports_rise_fall_and_steady():
    from lib.findings import share_shift_finding

    rising = _share([("Early", 2020, 40.0), ("Late", 2020, 60.0), ("Early", 2024, 70.0), ("Late", 2024, 30.0)])
    assert share_shift_finding(rising, "year", "Early") == "Early rose from 40% of deals in 2020 to 70% in 2024."
    falling = _share([("Early", 2020, 70.0), ("Early", 2024, 40.0)])
    assert "fell from 70%" in share_shift_finding(falling, "year", "Early")
    steady = _share([("Early", 2020, 50.0), ("Early", 2024, 50.0)])
    assert "held at 50%" in share_shift_finding(steady, "year", "Early")


def test_share_shift_finding_skips_periods_with_too_few_deals():
    from lib.findings import share_shift_finding

    shares = _share([("Early", 2010, 100.0), ("Early", 2020, 40.0), ("Early", 2024, 60.0)])
    counts = _share([("Early", 2010, 1), ("Early", 2020, 20), ("Early", 2024, 30)])
    text = share_shift_finding(shares, "year", "Early", counts=counts, min_deals=5)
    assert "2010" not in text and "from 40% of deals in 2020 to 60% in 2024" in text
    tiny = _share([("Early", 2010, 1)])
    assert "Too few" in share_shift_finding(shares, "year", "Early", counts=tiny, min_deals=5)


def test_share_shift_finding_single_period_and_empty():
    from lib.findings import share_shift_finding

    single = _share([("Early", 2024, 55.0)])
    assert share_shift_finding(single, "year", "Early") == "Early is 55% of deals in 2024."
    assert "Not enough" in share_shift_finding(_share([]), "year", "Early")


def test_extremes_finding_names_highest_and_lowest():
    from lib.findings import extremes_finding

    agg = _agg(pd.DataFrame({"technologies": ["ADC", "Platform", "Peptide"], "value": [40.0, 93.0, 61.0]}))
    assert extremes_finding(agg, "early-stage") == (
        "Highest early-stage share: Platform (93% of its deals); lowest: ADC (40%)."
    )
    single = _agg(pd.DataFrame({"technologies": ["ADC"], "value": [40.0]}))
    assert "ADC: 40%" in extremes_finding(single, "early-stage")
    assert "Not enough" in extremes_finding(_agg(pd.DataFrame({"technologies": [], "value": []})), "early-stage")


def test_peak_cell_finding_only_counts_cells_with_enough_disclosed_deals():
    from lib.findings import peak_cell_finding

    values = _agg(pd.DataFrame({"technologies": ["ADC", "ADC", "Peptide"], "year": [2023, 2024, 2024],
                                "value": [900.0, 120.0, 80.0]}))
    counts = _agg(pd.DataFrame({"technologies": ["ADC", "ADC", "Peptide"], "year": [2023, 2024, 2024],
                                "value": [1, 5, 4]}))
    text = peak_cell_finding(values, counts, "median upfront", min_n=3)
    assert text == "Highest median upfront: ADC in 2024 ($120M, n=5)."  # the $900M cell has n=1
    sparse = _agg(counts.frame.assign(value=1))
    assert "Too few" in peak_cell_finding(values, sparse, "median upfront", min_n=3)
    empty = _agg(pd.DataFrame({"technologies": [], "year": [], "value": []}))
    assert "No disclosed" in peak_cell_finding(empty, empty, "median upfront", min_n=3)


# --- compare mode ------------------------------------------------------------


def _by_group(rows: list[tuple[str, str, float]]) -> Aggregate:
    return _agg(pd.DataFrame(rows, columns=["tech", "grp", "value"]))


def test_group_change_finding_names_biggest_riser_and_faller_first_to_last_group():
    from lib.findings import group_change_finding

    agg = _by_group([
        ("ADC", "2025", 12), ("ADC", "2026", 18), ("SM", "2025", 9), ("SM", "2026", 4),
        ("PEP", "2025", 5), ("PEP", "2026", 6),
    ])
    text = group_change_finding(agg, "grp", ["2025", "2026"], "deals")
    assert text == "From 2025 to 2026, ADC rose the most (12 → 18 deals); SM fell the most (9 → 4 deals)."


def test_group_change_finding_uses_group_order_not_alphabetical_and_formats_percent():
    from lib.findings import group_change_finding

    agg = _by_group([("ADC", "Zeta", 20.0), ("ADC", "Alpha", 35.0), ("SM", "Zeta", 80.0), ("SM", "Alpha", 65.0)])
    text = group_change_finding(agg, "grp", ["Zeta", "Alpha"], "deals", as_percent=True)
    assert text.startswith("From Zeta to Alpha,") and "20% → 35%" in text and "80% → 65%" in text


def test_group_change_finding_skips_categories_below_the_minimum():
    from lib.findings import group_change_finding

    agg = _by_group([("ADC", "a", 1), ("ADC", "b", 3), ("SM", "a", 10), ("SM", "b", 11)])
    text = group_change_finding(agg, "grp", ["a", "b"], "deals", min_total=5)
    assert "ADC" not in text and "SM" in text
    only_thin = group_change_finding(_by_group([("ADC", "a", 1), ("ADC", "b", 2)]), "grp", ["a", "b"], "deals", min_total=5)
    assert "Too few" in only_thin


def test_group_change_finding_with_one_group_or_no_change_still_reads_well():
    from lib.findings import group_change_finding

    one = group_change_finding(_by_group([("ADC", "a", 4), ("SM", "a", 2)]), "grp", ["a"], "deals")
    assert one.startswith("ADC leads with 4 deals")
    flat = group_change_finding(_by_group([("ADC", "a", 4), ("ADC", "b", 4)]), "grp", ["a", "b"], "deals")
    assert flat == "No category changed between a and b."
    assert group_change_finding(_by_group([]), "grp", ["a"], "deals") == "No deals in this selection."


def test_share_shift_finding_reads_periods_in_the_given_order():
    from lib.findings import share_shift_finding

    frame = pd.DataFrame({
        "stage": ["Early", "Early"], "grp": ["Zeta", "Alpha"], "value": [30.0, 50.0],
    })
    text = share_shift_finding(_agg(frame), within="grp", category="Early", order=["Zeta", "Alpha"])
    assert text == "Early rose from 30% of deals in Zeta to 50% in Alpha."
