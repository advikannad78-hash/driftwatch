"""driftwatch: Zero-dependency model drift and prediction monitoring."""

from driftwatch.config import DriftConfig, Severity, ThresholdConfig
from driftwatch.engine import run_drift_check
from driftwatch.store import HistoryStore

__version__ = "0.1.0"

__all__ = [
    "DriftConfig",
    "HistoryStore",
    "Severity",
    "ThresholdConfig",
    "__version__",
    "run_drift_check",
]
