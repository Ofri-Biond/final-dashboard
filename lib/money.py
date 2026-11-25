"""The money metrics a chart can show: what is measured (sum or median), of which
deal column, and the wording that goes with it. Pure -- no `streamlit` import --
so the chart builders, the report and the UI selector all share one definition.

Adding a metric is one more entry in MONEY_METRICS; nothing else needs to change.
"""

from dataclasses import dataclass

from lib.aggregate import Measure


@dataclass(frozen=True)
class MoneyMetric:
    key: str  # stable internal id (fingerprints, code)
    label: str  # selector option and URL value (?money_metric=Median+upfront), axis/chart titles, sheet names
    measure: Measure  # "sum" | "median"
    value_col: str  # deal column the measure runs over
    subject: str  # coverage wording: "had no disclosed {subject}"


MONEY_METRICS: dict[str, MoneyMetric] = {
    metric.key: metric
    for metric in (
        MoneyMetric("total", "Total value", "sum", "total_musd", "value"),
        MoneyMetric("median_deal", "Median deal size", "median", "total_musd", "value"),
        MoneyMetric("upfront", "Total upfront", "sum", "upfront_musd", "upfront"),
        MoneyMetric("median_upfront", "Median upfront", "median", "upfront_musd", "upfront"),
    )
}

DEFAULT_MONEY_METRIC_KEY = "total"

# Streamlit matches a bound widget's URL value against the option text it shows, so
# the selector's options are the labels and what comes back is a label, not a key.
_BY_TOKEN: dict[str, MoneyMetric] = {
    **{metric.label: metric for metric in MONEY_METRICS.values()},
    **MONEY_METRICS,
}


def money_metric(token: object) -> MoneyMetric:
    """The metric whose key or label is `token`, or the default for anything
    unusable (None, an unknown string from an old or tampered URL, a non-string).
    Never raises.
    """
    if isinstance(token, str):
        found = _BY_TOKEN.get(token)
        if found is not None:
            return found
    return MONEY_METRICS[DEFAULT_MONEY_METRIC_KEY]
