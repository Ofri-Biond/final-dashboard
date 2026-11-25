import logging

import pandas as pd

from lib.models import PHASE_ORDER
from lib.stages import (
    DEFAULT_STAGE_GROUPS,
    UNSPECIFIED_STAGE,
    StageGroups,
    add_stage_column,
    load_stage_groups,
    parse_stage_groups,
)


def test_default_groups_match_the_confirmed_split():
    stages = DEFAULT_STAGE_GROUPS
    for phase in ("Discovery", "Preclinical", "IND", "Phase 1", "Phase 1/2"):
        assert stages.stage_of(phase) == "Early stage"
    for phase in ("Phase 2", "Phase 2/3", "Phase 3", "Submitted", "Approved", "Marketed"):
        assert stages.stage_of(phase) == "Late stage"


def test_unspecified_unknown_and_missing_phases_are_their_own_bucket():
    stages = DEFAULT_STAGE_GROUPS
    assert stages.stage_of("Unspecified") == UNSPECIFIED_STAGE
    assert stages.stage_of("Phase 9") == UNSPECIFIED_STAGE
    assert stages.stage_of(None) == UNSPECIFIED_STAGE
    assert stages.stage_of(float("nan")) == UNSPECIFIED_STAGE
    assert stages.labels == ["Early stage", "Late stage", UNSPECIFIED_STAGE]


def test_every_canonical_phase_lands_in_exactly_one_stage():
    seen = [p for _, phases in DEFAULT_STAGE_GROUPS.groups for p in phases]
    assert len(seen) == len(set(seen))
    assert set(seen) | {"Unspecified"} == set(PHASE_ORDER)


def test_describe_gives_the_phase_range_in_pipeline_order():
    assert DEFAULT_STAGE_GROUPS.describe("Early stage") == "Discovery–Phase 1/2"
    assert DEFAULT_STAGE_GROUPS.describe("Late stage") == "Phase 2–Marketed"
    assert DEFAULT_STAGE_GROUPS.describe("Nope") == ""


def test_a_yaml_override_changes_the_mapping_without_code():
    stages = parse_stage_groups({"Early": ["Discovery", "Preclinical"], "Late": ["Phase 1", "Phase 3"]})
    assert stages.stage_of("Phase 1") == "Late"
    assert stages.stage_of("Phase 2") == UNSPECIFIED_STAGE  # not listed -> never guessed
    assert stages.labels == ["Early", "Late", UNSPECIFIED_STAGE]


def test_malformed_config_falls_back_to_defaults_and_never_raises(caplog):
    bad_values = [5, "x", [], {}, {"Early": "Phase 1"}, {1: ["Phase 1"]}, {"  ": ["Phase 1"]},
                  {"Early": ["Phase 1"], "Late": ["Phase 1"]}]  # same phase in two groups
    with caplog.at_level(logging.WARNING):
        for raw in bad_values:
            assert parse_stage_groups(raw) == DEFAULT_STAGE_GROUPS, raw
    assert parse_stage_groups(None) == DEFAULT_STAGE_GROUPS


def test_unknown_phase_names_are_dropped_but_the_rest_of_the_config_is_kept():
    stages = parse_stage_groups({"Early": ["Preclinical", "Phase 9"], "Late": ["Phase 3"]})
    assert stages.groups == (("Early", ("Preclinical",)), ("Late", ("Phase 3",)))


def test_unspecified_cannot_be_redefined():
    stages = parse_stage_groups({"Early": ["Preclinical", "Unspecified"], UNSPECIFIED_STAGE: ["Phase 3"]})
    assert stages.groups == (("Early", ("Preclinical",)),)
    assert stages.stage_of("Unspecified") == UNSPECIFIED_STAGE


def test_a_group_left_empty_after_validation_is_dropped():
    assert parse_stage_groups({"Ghost": ["Phase 9"]}) == DEFAULT_STAGE_GROUPS


def test_shipped_settings_yaml_matches_the_confirmed_groups():
    load_stage_groups.cache_clear()
    assert load_stage_groups() == DEFAULT_STAGE_GROUPS


def test_unreadable_settings_file_falls_back_to_defaults(monkeypatch, tmp_path):
    monkeypatch.setattr("lib.stages._SETTINGS_PATH", tmp_path / "missing.yaml")
    load_stage_groups.cache_clear()
    try:
        assert load_stage_groups() == DEFAULT_STAGE_GROUPS
    finally:
        load_stage_groups.cache_clear()


def test_add_stage_column_maps_phases_and_leaves_the_input_untouched():
    df = pd.DataFrame({"phase": ["Phase 1", "Phase 3", None, "Unspecified"]})
    staged = add_stage_column(df, DEFAULT_STAGE_GROUPS)
    assert staged["stage"].tolist() == ["Early stage", "Late stage", UNSPECIFIED_STAGE, UNSPECIFIED_STAGE]
    assert "stage" not in df.columns


def test_stage_groups_is_immutable():
    assert isinstance(DEFAULT_STAGE_GROUPS, StageGroups)
    try:
        DEFAULT_STAGE_GROUPS.groups = ()  # type: ignore[misc]
    except AttributeError:
        return
    raise AssertionError("StageGroups should be frozen")
