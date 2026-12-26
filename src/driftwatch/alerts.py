"""Threshold config loading (JSON & YAML), alerting evaluation, and webhook emission."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from driftwatch.config import DriftConfig, Severity, ThresholdConfig


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if not val or val.lower() in {"null", "~", "none"}:
        return None
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item) for item in inner.split(",")]
    try:
        if "." in val or "e" in val.lower():
            return float(val)
        return int(val)
    except ValueError:
        return val


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double and (
            idx == 0 or line[idx - 1].isspace()
        ):
            return line[:idx].rstrip()
    return line.rstrip()


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Parse a clean subset of YAML (mappings, nested dicts, lists, scalars) without PyYAML."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        cleaned = _strip_yaml_comment(raw_line)
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        stripped = cleaned.strip()

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if stripped.startswith("- "):
            raise ValueError(
                f"Block YAML lists are not supported without PyYAML (line {line_no}); "
                "use inline lists [a, b] or install driftwatch[yaml]."
            )

        if ":" not in stripped:
            raise ValueError(f"Invalid YAML syntax on line {line_no}: {raw_line!r}")

        key, rest = stripped.split(":", 1)
        key = key.strip().strip("\"'")
        rest = rest.strip()

        if not rest:
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(rest)

    return root


def load_config_file(path: str | Path) -> dict[str, Any]:
    """Load configuration dictionary from a JSON or YAML file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    raw_text = cfg_path.read_text(encoding="utf-8-sig")
    suffix = cfg_path.suffix.lower()

    if suffix == ".json":
        data = json.loads(raw_text)
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore[import-untyped]

            data = yaml.safe_load(raw_text) or {}
        except ImportError:
            data = _parse_simple_yaml(raw_text)
    else:
        raise ValueError(
            f"Unsupported config format '{suffix}' for {cfg_path}. Use .json, .yaml, or .yml."
        )

    if not isinstance(data, dict):
        raise ValueError(f"Config file {cfg_path} must contain a top-level mapping/object.")
    return data


def apply_config_file(base: DriftConfig, path: str | Path) -> DriftConfig:
    """Merge settings from a JSON/YAML config file into a DriftConfig."""
    raw = load_config_file(path)
    thr_raw = raw.get("thresholds", raw)
    if isinstance(thr_raw, dict):
        merged_thr = base.thresholds.to_dict()
        for k, v in thr_raw.items():
            if k == "feature_overrides" and isinstance(v, dict):
                merged_thr.setdefault("feature_overrides", {}).update(v)
            elif k in merged_thr:
                merged_thr[k] = v
        # Also pick up feature_overrides placed at top level
        if "feature_overrides" in raw and isinstance(raw["feature_overrides"], dict):
            merged_thr.setdefault("feature_overrides", {}).update(raw["feature_overrides"])
        base.thresholds = ThresholdConfig.from_dict(merged_thr)

    if raw.get("model_name"):
        base.model_name = str(raw["model_name"])
    if raw.get("prediction_col"):
        base.prediction_col = str(raw["prediction_col"])
    if raw.get("confidence_col"):
        base.confidence_col = str(raw["confidence_col"])
    if isinstance(raw.get("text_cols"), list):
        base.text_cols = [str(c) for c in raw["text_cols"]]
    if isinstance(raw.get("ignore_cols"), list):
        base.ignore_cols = [str(c) for c in raw["ignore_cols"]]
    if raw.get("webhook_url"):
        base.webhook_url = str(raw["webhook_url"])
    if isinstance(raw.get("webhook_min_severity"), str):
        base.webhook_min_severity = Severity(raw["webhook_min_severity"].upper())
    return base


def compute_exit_code(severity: str | Severity, *, fail_on: str = "critical") -> int:
    """Compute CI exit code based on overall severity and fail-on policy.

    Exit codes:
      0: healthy / below fail threshold
      1: WARN threshold breached (when fail_on == 'warn')
      2: CRITICAL threshold breached (when fail_on in {'warn', 'critical'})
    """
    sev = severity if isinstance(severity, Severity) else Severity(severity)
    policy = fail_on.lower()
    if policy == "never":
        return 0
    if policy == "warn":
        if sev == Severity.CRITICAL:
            return 2
        if sev == Severity.WARN:
            return 1
        return 0
    # Default: fail only on CRITICAL
    if sev == Severity.CRITICAL:
        return 2
    return 0


def build_webhook_payload(report: dict[str, Any], *, style: str = "generic") -> dict[str, Any]:
    """Build a structured webhook JSON payload from a drift report."""
    summary = report["summary"]
    meta = report["meta"]
    top_alerts = [
        {
            "feature": f["feature"],
            "type": f["type"],
            "severity": f["severity"],
            "metric": f["primary_metric"],
            "score": f["primary_score"],
            "reasons": f["reasons"],
        }
        for f in report.get("features", [])
        if f["severity"] in {Severity.CRITICAL.value, Severity.WARN.value}
    ][:8]

    headline = (
        f"[driftwatch] {summary['overall_severity']} — {meta['model_name']} "
        f"(snapshot={meta['snapshot_label'] or meta['run_id']})"
    )
    body = (
        f"Features: {summary['total_features']} checked | "
        f"{summary['critical_count']} CRITICAL, {summary['warn_count']} WARN, "
        f"{summary['ok_count']} OK | "
        f"Max PSI: {summary['max_psi']:.3f} | "
        f"Schema: {report['schema']['severity']} | "
        f"Prediction: {report['prediction']['severity']}"
    )

    if style == "slack":
        return {
            "text": f"{headline}\n{body}",
            "attachments": [
                {
                    "color": "#ef4444"
                    if summary["overall_severity"] == "CRITICAL"
                    else "#f59e0b"
                    if summary["overall_severity"] == "WARN"
                    else "#10b981",
                    "title": headline,
                    "text": body,
                    "fields": [
                        {
                            "title": f"{a['feature']} ({a['severity']})",
                            "value": f"{a['metric']}={a['score']:.3f} — {'; '.join(a['reasons'])}",
                            "short": True,
                        }
                        for a in top_alerts[:6]
                    ],
                }
            ],
        }

    if style == "discord":
        color = (
            0xEF4444
            if summary["overall_severity"] == "CRITICAL"
            else 0xF59E0B
            if summary["overall_severity"] == "WARN"
            else 0x10B981
        )
        return {
            "content": headline,
            "embeds": [
                {
                    "title": meta["model_name"],
                    "description": body,
                    "color": color,
                    "fields": [
                        {
                            "name": f"{a['feature']} [{a['severity']}]",
                            "value": f"{a['metric']}={a['score']:.3f}",
                            "inline": True,
                        }
                        for a in top_alerts[:6]
                    ],
                }
            ],
        }

    return {
        "source": "driftwatch",
        "event": "drift_alert",
        "severity": summary["overall_severity"],
        "headline": headline,
        "summary_text": body,
        "model_name": meta["model_name"],
        "run_id": meta["run_id"],
        "snapshot_label": meta["snapshot_label"],
        "timestamp": meta["timestamp"],
        "counts": {
            "total_features": summary["total_features"],
            "critical": summary["critical_count"],
            "warn": summary["warn_count"],
            "ok": summary["ok_count"],
        },
        "max_psi": summary["max_psi"],
        "schema_severity": report["schema"]["severity"],
        "prediction_severity": report["prediction"]["severity"],
        "top_alerts": top_alerts,
    }


def emit_webhook_alert(
    report: dict[str, Any],
    webhook_url: str | None,
    *,
    min_severity: Severity = Severity.WARN,
    dry_run: bool = False,
    style: str = "generic",
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Emit a drift alert webhook, respecting dry-run and severity threshold."""
    overall = Severity(report["summary"]["overall_severity"])
    if overall.rank < min_severity.rank:
        return {
            "sent": False,
            "dry_run": dry_run,
            "skipped_reason": (
                f"Severity {overall.value} below webhook threshold {min_severity.value}"
            ),
            "payload": None,
        }

    if not webhook_url and not dry_run:
        return {
            "sent": False,
            "dry_run": False,
            "skipped_reason": "No webhook URL configured",
            "payload": None,
        }

    payload = build_webhook_payload(report, style=style)
    if dry_run:
        return {
            "sent": False,
            "dry_run": True,
            "target_url": webhook_url or "(dry-run-no-url)",
            "payload": payload,
        }

    assert webhook_url is not None
    if not webhook_url.startswith(("https://", "http://")):
        return {
            "sent": False,
            "dry_run": False,
            "error": f"Unsupported webhook URL scheme: {webhook_url}",
            "payload": payload,
        }

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        webhook_url,
        data=data,
        headers={"Content-Type": "application/json", "User-Agent": "driftwatch/0.1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
        return {
            "sent": 200 <= status < 300,
            "dry_run": False,
            "status_code": status,
            "target_url": webhook_url,
            "payload": payload,
        }
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return {
            "sent": False,
            "dry_run": False,
            "error": str(exc),
            "target_url": webhook_url,
            "payload": payload,
        }
