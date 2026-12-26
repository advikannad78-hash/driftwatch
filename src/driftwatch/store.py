"""SQLite history store for rolling drift snapshots and trend sparklines."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    snapshot_label TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    ref_source TEXT NOT NULL,
    cur_source TEXT NOT NULL,
    ref_rows INTEGER NOT NULL,
    cur_rows INTEGER NOT NULL,
    overall_severity TEXT NOT NULL,
    drift_index REAL NOT NULL,
    total_features INTEGER NOT NULL,
    critical_count INTEGER NOT NULL,
    warn_count INTEGER NOT NULL,
    ok_count INTEGER NOT NULL,
    max_psi REAL NOT NULL,
    report_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_model_ts ON runs (model_name, timestamp);

CREATE TABLE IF NOT EXISTS feature_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    feature TEXT NOT NULL,
    feature_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    primary_metric TEXT NOT NULL,
    primary_score REAL NOT NULL,
    js_divergence REAL NOT NULL,
    missing_delta REAL NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs (run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_fm_model_feature_ts
    ON feature_metrics (model_name, feature, timestamp);
"""


class HistoryStore:
    """Persistent zero-dependency SQLite store for drift check snapshots."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> HistoryStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def save_run(self, report: dict[str, Any]) -> str:
        """Persist a drift report and its per-feature metrics."""
        meta = report["meta"]
        summary = report["summary"]
        run_id = str(meta["run_id"])
        model_name = str(meta["model_name"])
        timestamp = str(meta["timestamp"])

        self._conn.execute(
            """
            INSERT OR REPLACE INTO runs (
                run_id, model_name, snapshot_label, timestamp, ref_source, cur_source,
                ref_rows, cur_rows, overall_severity, drift_index, total_features,
                critical_count, warn_count, ok_count, max_psi, report_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                model_name,
                str(meta["snapshot_label"]),
                timestamp,
                str(meta["ref_source"]),
                str(meta["cur_source"]),
                int(meta["ref_rows"]),
                int(meta["cur_rows"]),
                str(summary["overall_severity"]),
                float(summary["drift_index"]),
                int(summary["total_features"]),
                int(summary["critical_count"]),
                int(summary["warn_count"]),
                int(summary["ok_count"]),
                float(summary["max_psi"]),
                json.dumps(report),
            ),
        )

        self._conn.execute("DELETE FROM feature_metrics WHERE run_id = ?", (run_id,))
        rows = [
            (
                run_id,
                model_name,
                timestamp,
                str(f["feature"]),
                str(f["type"]),
                str(f["severity"]),
                str(f["primary_metric"]),
                float(f["primary_score"]),
                float(f.get("js_divergence", 0.0)),
                float(f.get("missing_delta", 0.0)),
            )
            for f in report.get("features", [])
        ]
        if rows:
            self._conn.executemany(
                """
                INSERT INTO feature_metrics (
                    run_id, model_name, timestamp, feature, feature_type, severity,
                    primary_metric, primary_score, js_divergence, missing_delta
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        self._conn.commit()
        return run_id

    def list_runs(
        self, *, model_name: str | None = None, limit: int = 20
    ) -> list[dict[str, Any]]:
        """List recent runs ordered newest-first."""
        if model_name:
            cur = self._conn.execute(
                """
                SELECT run_id, model_name, snapshot_label, timestamp, ref_source, cur_source,
                       ref_rows, cur_rows, overall_severity, drift_index, total_features,
                       critical_count, warn_count, ok_count, max_psi
                FROM runs WHERE model_name = ?
                ORDER BY timestamp DESC, rowid DESC LIMIT ?
                """,
                (model_name, limit),
            )
        else:
            cur = self._conn.execute(
                """
                SELECT run_id, model_name, snapshot_label, timestamp, ref_source, cur_source,
                       ref_rows, cur_rows, overall_severity, drift_index, total_features,
                       critical_count, warn_count, ok_count, max_psi
                FROM runs
                ORDER BY timestamp DESC, rowid DESC LIMIT ?
                """,
                (limit,),
            )
        return [dict(row) for row in cur.fetchall()]

    def get_report(
        self, run_id: str | None = None, *, model_name: str | None = None
    ) -> dict[str, Any]:
        """Load a saved report by run_id, or the most recent run."""
        if run_id:
            cur = self._conn.execute(
                "SELECT report_json FROM runs WHERE run_id = ?", (run_id,)
            )
        elif model_name:
            cur = self._conn.execute(
                "SELECT report_json FROM runs WHERE model_name = ? "
                "ORDER BY timestamp DESC, rowid DESC LIMIT 1",
                (model_name,),
            )
        else:
            cur = self._conn.execute(
                "SELECT report_json FROM runs ORDER BY timestamp DESC, rowid DESC LIMIT 1"
            )
        row = cur.fetchone()
        if not row:
            target = f"run_id={run_id}" if run_id else f"model={model_name or '*'}"
            raise LookupError(f"No drift snapshot found for {target} in {self.db_path}")
        return json.loads(row["report_json"])  # type: ignore[no-any-return]

    def get_trends(
        self, model_name: str, *, limit: int = 20, max_features: int = 6
    ) -> dict[str, Any]:
        """Return chronological trend series for overall drift index and top drifting features."""
        runs_desc = self.list_runs(model_name=model_name, limit=limit)
        runs = list(reversed(runs_desc))
        if not runs:
            return {"model_name": model_name, "snapshots": [], "features": {}}

        run_ids = [r["run_id"] for r in runs]
        label_map = {r["run_id"]: r["snapshot_label"] for r in runs}
        order_map = {rid: idx for idx, rid in enumerate(run_ids)}
        placeholders = ",".join("?" for _ in run_ids)

        cur = self._conn.execute(
            f"""
            SELECT run_id, feature, feature_type, primary_metric, primary_score, severity
            FROM feature_metrics
            WHERE run_id IN ({placeholders})
            """,
            run_ids,
        )
        by_feature: dict[str, list[dict[str, Any]]] = {}
        for row in cur.fetchall():
            feat = str(row["feature"])
            by_feature.setdefault(feat, []).append(
                {
                    "idx": order_map[row["run_id"]],
                    "run_id": row["run_id"],
                    "label": label_map[row["run_id"]],
                    "metric": row["primary_metric"],
                    "score": float(row["primary_score"]),
                    "severity": row["severity"],
                    "type": row["feature_type"],
                }
            )

        # Rank features by peak score across window
        ranked = sorted(
            by_feature.items(),
            key=lambda kv: max(p["score"] for p in kv[1]),
            reverse=True,
        )[:max_features]

        features_trend = {}
        for feat, points in ranked:
            points_sorted = sorted(points, key=lambda p: p["idx"])
            features_trend[feat] = points_sorted

        return {
            "model_name": model_name,
            "snapshots": [
                {
                    "run_id": r["run_id"],
                    "label": r["snapshot_label"],
                    "timestamp": r["timestamp"],
                    "drift_index": r["drift_index"],
                    "max_psi": r["max_psi"],
                    "critical_count": r["critical_count"],
                    "warn_count": r["warn_count"],
                    "severity": r["overall_severity"],
                }
                for r in runs
            ],
            "features": features_trend,
        }
