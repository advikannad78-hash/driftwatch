"""Configuration and report dataclasses for driftwatch."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class Severity(StrEnum):
    """Alert severity levels ordered from healthy to severe."""

    OK = "OK"
    WARN = "WARN"
    CRITICAL = "CRITICAL"

    @property
    def rank(self) -> int:
        return _SEVERITY_RANK[self]

    @classmethod
    def max_of(cls, *levels: Severity) -> Severity:
        if not levels:
            return cls.OK
        return max(levels, key=lambda lvl: lvl.rank)


_SEVERITY_RANK: dict[Severity, int] = {
    Severity.OK: 0,
    Severity.WARN: 1,
    Severity.CRITICAL: 2,
}


@dataclass(slots=True)
class ThresholdConfig:
    """Configurable OK / WARN / CRITICAL alerting thresholds."""

    # Numeric drift thresholds
    psi_warn: float = 0.10
    psi_critical: float = 0.25
    ks_warn: float = 0.10
    ks_critical: float = 0.20
    ks_pvalue_warn: float = 0.05
    ks_pvalue_critical: float = 0.01
    js_warn: float = 0.05
    js_critical: float = 0.15

    # Categorical drift thresholds
    tvd_warn: float = 0.10
    tvd_critical: float = 0.25
    chi2_pvalue_warn: float = 0.05
    chi2_pvalue_critical: float = 0.001
    unseen_share_warn: float = 0.01
    unseen_share_critical: float = 0.05

    # Text drift thresholds
    text_cosine_warn: float = 0.10
    text_cosine_critical: float = 0.25
    text_oov_warn: float = 0.10
    text_oov_critical: float = 0.25
    text_length_js_warn: float = 0.08
    text_length_js_critical: float = 0.20

    # Prediction & missing-rate thresholds
    confidence_drop_warn: float = 0.05
    confidence_drop_critical: float = 0.12
    low_confidence_cutoff: float = 0.60
    class_tvd_warn: float = 0.10
    class_tvd_critical: float = 0.25
    missing_delta_warn: float = 0.03
    missing_delta_critical: float = 0.10

    # Histogram binning
    n_bins: int = 10

    # Per-feature overrides: {feature_name: {threshold_key: value}}
    feature_overrides: dict[str, dict[str, float]] = field(default_factory=dict)

    def for_feature(self, feature_name: str) -> ThresholdConfig:
        """Return a ThresholdConfig applying any overrides for a specific feature."""
        overrides = self.feature_overrides.get(feature_name)
        if not overrides:
            return self
        data = asdict(self)
        data.pop("feature_overrides", None)
        for key, value in overrides.items():
            if key in data:
                data[key] = float(value)
        return ThresholdConfig(**data, feature_overrides={})

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ThresholdConfig:
        """Construct ThresholdConfig from a dictionary, ignoring unknown metadata keys."""
        defaults = asdict(cls())
        kwargs: dict[str, Any] = {}
        for key in defaults:
            if key == "feature_overrides":
                if isinstance(raw.get("feature_overrides"), dict):
                    kwargs[key] = {
                        str(k): {str(mk): float(mv) for mk, mv in v.items()}
                        for k, v in raw["feature_overrides"].items()
                        if isinstance(v, dict)
                    }
            elif key in raw and raw[key] is not None:
                kwargs[key] = int(raw[key]) if key == "n_bins" else float(raw[key])
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class DriftConfig:
    """High-level configuration for a driftwatch check run."""

    model_name: str = "default-model"
    snapshot_label: str = ""
    prediction_col: str | None = None
    confidence_col: str | None = None
    text_cols: list[str] = field(default_factory=list)
    ignore_cols: list[str] = field(default_factory=list)
    categorical_max_unique: int = 25
    text_min_avg_len: float = 28.0
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    webhook_url: str | None = None
    webhook_dry_run: bool = False
    webhook_min_severity: Severity = Severity.WARN


def report_to_dict(report: dict[str, Any]) -> dict[str, Any]:
    """Ensure nested Severity enums are normalized to strings."""
    return _normalize_value(report)  # type: ignore[no-any-return]


def _normalize_value(val: Any) -> Any:
    if isinstance(val, Severity):
        return val.value
    if isinstance(val, dict):
        return {k: _normalize_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_normalize_value(item) for item in val]
    return val
