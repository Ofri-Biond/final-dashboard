import pytest

from lib.money import DEFAULT_MONEY_METRIC_KEY, MONEY_METRICS, money_metric


def test_default_is_total_value_and_listed_first():
    assert DEFAULT_MONEY_METRIC_KEY == "total"
    assert next(iter(MONEY_METRICS)) == DEFAULT_MONEY_METRIC_KEY
    assert list(MONEY_METRICS) == ["total", "median_deal", "upfront", "median_upfront"]


@pytest.mark.parametrize("key", list(MONEY_METRICS))
def test_every_registered_metric_is_resolvable_and_well_formed(key):
    metric = money_metric(key)
    assert metric.key == key
    assert metric.measure in ("sum", "median")
    assert metric.value_col in ("total_musd", "upfront_musd")
    assert metric.label and metric.subject


@pytest.mark.parametrize("bad", [None, "", "nope", "TOTAL", 3, ["total"], {"total": 1}])
def test_unusable_keys_fall_back_to_the_default_never_raise(bad):
    assert money_metric(bad).key == DEFAULT_MONEY_METRIC_KEY


def test_upfront_metrics_use_the_upfront_column_and_wording():
    assert money_metric("upfront").value_col == "upfront_musd"
    assert money_metric("median_upfront").measure == "median"
    assert money_metric("median_upfront").subject == "upfront"


def test_labels_resolve_too_because_the_widget_and_url_hold_labels():
    assert money_metric("Median upfront").key == "median_upfront"
    assert money_metric("Total value").key == "total"
    assert money_metric("median upfront").key == DEFAULT_MONEY_METRIC_KEY  # exact match only
