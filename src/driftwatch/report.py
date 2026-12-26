"""Self-contained interactive HTML dashboard (zero CDN) and Markdown/JSON formatters."""

from __future__ import annotations

import html
import json
from typing import Any


def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safely for embedding inside an inline <script> tag."""
    return json.dumps(obj).replace("</", "<\\/").replace("<!--", "<\\!--")


def render_markdown_summary(report: dict[str, Any]) -> str:
    """Render a concise GitHub-flavored Markdown summary for PRs and CI logs."""
    meta = report["meta"]
    summary = report["summary"]
    schema = report["schema"]
    pred = report["prediction"]

    lines = [
        f"## driftwatch Report — `{meta['model_name']}` ({summary['overall_severity']})",
        "",
        f"- **Snapshot:** `{meta['snapshot_label']}` (`{meta['run_id']}`) at `{meta['timestamp']}`",
        f"- **Rows:** baseline={meta['ref_rows']:,} vs production={meta['cur_rows']:,}",
        f"- **Features:** {summary['total_features']} checked — "
        f"**{summary['critical_count']} CRITICAL**, **{summary['warn_count']} WARN**, "
        f"**{summary['ok_count']} OK**",
        f"- **Max PSI:** `{summary['max_psi']:.3f}` | "
        f"**Max JS:** `{summary['max_js_divergence']:.3f}` "
        f"| **Drift Index:** `{summary['drift_index']:.3f}`",
        f"- **Schema:** `{schema['severity']}` (missing={len(schema['missing_columns'])}, "
        f"unexpected={len(schema['unexpected_columns'])}, "
        f"type_mismatches={len(schema['type_mismatches'])})",
        f"- **Prediction:** `{pred['severity']}`",
        "",
        "| Feature | Type | Severity | Primary Metric | JS Div | Missing Δ | Alerts |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | :--- |",
    ]
    for f in report.get("features", []):
        reasons = "; ".join(f.get("reasons", [])) or "—"
        lines.append(
            f"| `{f['feature']}` | {f['type']} | **{f['severity']}** | "
            f"{f['primary_metric']} `{f['primary_score']:.3f}` | "
            f"`{f.get('js_divergence', 0.0):.3f}` | `{f.get('missing_delta', 0.0):+.1%}` | "
            f"{reasons} |"
        )
    return "\n".join(lines) + "\n"


def _svg_sparkline(
    values: list[float],
    labels: list[str],
    *,
    width: int = 240,
    height: int = 58,
    stroke: str = "var(--accent)",
    fill: str = "var(--accent-soft)",
    warn_line: float | None = None,
    crit_line: float | None = None,
    max_y: float | None = None,
) -> str:
    if not values:
        return '<div class="empty-spark">No history yet</div>'
    pad_x, pad_y = 8, 8
    inner_w = width - 2 * pad_x
    inner_h = height - 2 * pad_y
    top = max_y if max_y is not None else max(max(values), crit_line or 0.0, warn_line or 0.0, 0.1)
    top = top * 1.12 if top > 0 else 1.0

    def px(i: int) -> float:
        if len(values) == 1:
            return pad_x + inner_w / 2.0
        return pad_x + (i / (len(values) - 1)) * inner_w

    def py(v: float) -> float:
        clamped = max(0.0, min(top, v))
        return pad_y + inner_h - (clamped / top) * inner_h

    pts = [(px(i), py(v)) for i, v in enumerate(values)]
    line_d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
    area_d = (
        f"{line_d} L{pts[-1][0]:.1f},{pad_y + inner_h:.1f} "
        f"L{pts[0][0]:.1f},{pad_y + inner_h:.1f} Z"
    )

    guides = []
    if warn_line is not None and warn_line <= top:
        wy = py(warn_line)
        guides.append(
            f'<line x1="{pad_x}" y1="{wy:.1f}" x2="{width - pad_x}" y2="{wy:.1f}" '
            f'stroke="var(--warn)" stroke-dasharray="3,3" stroke-width="1" opacity="0.65" />'
        )
    if crit_line is not None and crit_line <= top:
        cy = py(crit_line)
        guides.append(
            f'<line x1="{pad_x}" y1="{cy:.1f}" x2="{width - pad_x}" y2="{cy:.1f}" '
            f'stroke="var(--crit)" stroke-dasharray="3,3" stroke-width="1" opacity="0.7" />'
        )

    dots = []
    for i, ((x, y), val) in enumerate(zip(pts, values, strict=True)):
        lbl = html.escape(labels[i] if i < len(labels) else f"#{i + 1}")
        dots.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{stroke}" '
            f'stroke="var(--surface)" stroke-width="1.2">'
            f"<title>{lbl}: {val:.3f}</title></circle>"
        )

    return (
        f'<svg class="sparkline" viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        f'role="img" aria-label="Trend sparkline">'
        f"{''.join(guides)}"
        f'<path d="{area_d}" fill="{fill}" />'
        f'<path d="{line_d}" fill="none" stroke="{stroke}" stroke-width="2" '
        f'stroke-linejoin="round" stroke-linecap="round" />'
        f"{''.join(dots)}"
        f"</svg>"
    )


def _svg_overlaid_histogram(
    bins: list[dict[str, Any]],
    *,
    width: int = 440,
    height: int = 165,
    mode: str = "overlay",
) -> str:
    """Render an overlaid (numeric/text) or paired (categorical) baseline vs prod SVG histogram."""
    if not bins:
        return '<div class="empty-chart">No distribution bins available</div>'
    pad_l, pad_r, pad_t, pad_b = 38, 12, 14, 42
    inner_w = width - pad_l - pad_r
    inner_h = height - pad_t - pad_b
    max_pct = max(
        max(float(b.get("ref_pct", 0.0)), float(b.get("cur_pct", 0.0))) for b in bins
    )
    max_pct = max(max_pct * 1.15, 0.05)

    n = len(bins)
    slot_w = inner_w / max(1, n)
    elems: list[str] = []

    # Horizontal gridlines (0%, 50%, 100% of max_pct)
    for frac in (0.0, 0.5, 1.0):
        gy = pad_t + inner_h - frac * inner_h
        tick_pct = max_pct * frac * 100.0
        elems.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{width - pad_r}" y2="{gy:.1f}" '
            f'stroke="var(--border)" stroke-width="1" opacity="0.6" />'
            f'<text x="{pad_l - 6}" y="{gy + 3:.1f}" text-anchor="end" '
            f'font-size="9" fill="var(--muted)">{tick_pct:.0f}%</text>'
        )

    for idx, b in enumerate(bins):
        ref_p = float(b.get("ref_pct", 0.0))
        cur_p = float(b.get("cur_pct", 0.0))
        raw_label = str(b.get("label", ""))
        short_label = raw_label if len(raw_label) <= 10 else raw_label[:9] + "…"
        esc_full = html.escape(raw_label)
        esc_short = html.escape(short_label)

        x0 = pad_l + idx * slot_w
        ref_h = (ref_p / max_pct) * inner_h
        cur_h = (cur_p / max_pct) * inner_h
        ref_y = pad_t + inner_h - ref_h
        cur_y = pad_t + inner_h - cur_h

        if mode == "paired":
            bw = max(3.0, slot_w * 0.36)
            rx = x0 + slot_w * 0.12
            cx = rx + bw + 2.0
            elems.append(
                f'<rect x="{rx:.1f}" y="{ref_y:.1f}" width="{bw:.1f}" height="{ref_h:.1f}" '
                f'rx="2" fill="var(--ref-bar)" opacity="0.88">'
                f"<title>{esc_full} — Baseline: {ref_p:.1%}</title></rect>"
                f'<rect x="{cx:.1f}" y="{cur_y:.1f}" width="{bw:.1f}" height="{cur_h:.1f}" '
                f'rx="2" fill="var(--cur-bar)" opacity="0.88">'
                f"<title>{esc_full} — Production: {cur_p:.1%}</title></rect>"
            )
        else:
            bw = max(4.0, slot_w * 0.78)
            bx = x0 + (slot_w - bw) / 2.0
            # Baseline semi-transparent fill with crisp border, production overlaid slightly inset
            elems.append(
                f'<rect x="{bx:.1f}" y="{ref_y:.1f}" width="{bw:.1f}" height="{ref_h:.1f}" '
                f'rx="2" fill="var(--ref-fill)" stroke="var(--ref-bar)" stroke-width="1.4">'
                f"<title>{esc_full} — Baseline: {ref_p:.1%}</title></rect>"
                f'<rect x="{bx + 1.5:.1f}" y="{cur_y:.1f}" width="{max(2.0, bw - 3.0):.1f}" '
                f'height="{cur_h:.1f}" rx="2" fill="var(--cur-bar)" opacity="0.58">'
                f"<title>{esc_full} — Production: {cur_p:.1%}</title></rect>"
            )

        unseen_mark = " ★" if b.get("unseen") else ""
        if n <= 12 or idx % 2 == 0 or idx == n - 1:
            lx = x0 + slot_w / 2.0
            ly = pad_t + inner_h + 13
            elems.append(
                f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="end" font-size="8.5" '
                f'fill="var(--muted)" transform="rotate(-28 {lx:.1f} {ly:.1f})">'
                f"{esc_short}{unseen_mark}</text>"
            )

    return (
        f'<svg class="hist-svg" viewBox="0 0 {width} {height}" width="100%" '
        f'preserveAspectRatio="xMidYMid meet" role="img" aria-label="Distribution histogram">'
        f"{''.join(elems)}</svg>"
    )


def _render_feature_card(feat: dict[str, Any]) -> str:
    name = html.escape(str(feat["feature"]))
    ftype = str(feat["type"])
    sev = str(feat["severity"])
    sev_cls = sev.lower()
    reasons = feat.get("reasons", [])
    reason_html = (
        f'<div class="reasons">{html.escape(" · ".join(reasons))}</div>'
        if reasons
        else '<div class="reasons ok-text">Within configured thresholds</div>'
    )

    mode = "paired" if ftype == "categorical" else "overlay"
    hist_svg = _svg_overlaid_histogram(feat.get("histogram", []), mode=mode)

    if ftype == "numeric":
        rs = feat["ref_stats"]
        cs = feat["cur_stats"]
        metrics_strip = (
            f'<div class="metric-chips">'
            f'<span><small>PSI</small><b>{feat["psi"]:.3f}</b></span>'
            f'<span><small>KS</small><b>{feat["ks_stat"]:.3f}</b></span>'
            f'<span><small>p-val</small><b>{feat["ks_pvalue"]:.2g}</b></span>'
            f'<span><small>JS</small><b>{feat["js_divergence"]:.3f}</b></span>'
            f'<span><small>Mean Δ</small><b>{feat["mean_shift_pct"]:+.1f}%</b></span>'
            f'<span><small>Miss Δ</small><b>{feat["missing_delta"]:+.1%}</b></span>'
            f"</div>"
        f'<div class="sub-stats">Baseline μ={rs["mean"]:.3g}, σ={rs["std"]:.3g}, '
        f'p50={rs["p50"]:.3g} · Prod μ={cs["mean"]:.3g}, σ={cs["std"]:.3g}, '
        f'p50={cs["p50"]:.3g}</div>'
        )
        extra_html = ""
    elif ftype == "categorical":
        unseen = feat.get("unseen_categories", [])
        unseen_badge = (
            f'<div class="unseen-box">Unseen in prod ({len(unseen)}): '
            f'{html.escape(", ".join(unseen[:8]))}'
            f'{"…" if len(unseen) > 8 else ""}</div>'
            if unseen
            else ""
        )
        metrics_strip = (
            f'<div class="metric-chips">'
            f'<span><small>TVD</small><b>{feat["tvd"]:.3f}</b></span>'
            f'<span><small>Chi²</small><b>{feat["chi2_stat"]:.1f}</b></span>'
            f'<span><small>p-val</small><b>{feat["chi2_pvalue"]:.2g}</b></span>'
            f'<span><small>JS</small><b>{feat["js_divergence"]:.3f}</b></span>'
            f'<span><small>Unseen</small><b>{feat["unseen_share"]:.1%}</b></span>'
            f'<span><small>Miss Δ</small><b>{feat["missing_delta"]:+.1%}</b></span>'
            f"</div>"
            f'<div class="sub-stats">Cardinality: baseline={feat["ref_unique"]} · '
            f'production={feat["cur_unique"]}</div>'
        )
        extra_html = unseen_badge
    else:
        terms = feat.get("top_shifted_terms", [])[:6]
        term_pills = "".join(
            f'<span class="term-pill {"oov" if t.get("is_oov") else ""}">'
            f"{html.escape(str(t['term']))} "
            f"<small>{'NEW' if t.get('is_oov') else format(t['delta'], '+.3f')}</small></span>"
            for t in terms
        )
        extra_html = (
            f'<div class="term-strip">{term_pills}</div>' if term_pills else ""
        )
        metrics_strip = (
            f'<div class="metric-chips">'
            f'<span><small>CosShift</small><b>{feat["cosine_shift"]:.3f}</b></span>'
            f'<span><small>OOV</small><b>{feat["oov_rate"]:.1%}</b></span>'
            f'<span><small>Len JS</small><b>{feat["js_divergence"]:.3f}</b></span>'
            f'<span><small>Len KS</small><b>{feat["length_ks_stat"]:.3f}</b></span>'
            f'<span><small>Len Δ</small><b>{feat["length_mean_shift_pct"]:+.1f}%</b></span>'
            f'<span><small>Miss Δ</small><b>{feat["missing_delta"]:+.1%}</b></span>'
            f"</div>"
            f'<div class="sub-stats">Avg tokens: baseline={feat["ref_token_len"]["mean"]:.1f} · '
            f'prod={feat["cur_token_len"]["mean"]:.1f} · '
            f'vocab={feat["ref_vocab_size"]} ({feat["oov_term_count"]} OOV terms)</div>'
        )

    return (
        f'<article class="feat-card sev-border-{sev_cls}" '
        f'id="feat-{html.escape(str(feat["feature"]))}" '
        f'data-feature="{name.lower()}" data-type="{ftype}" data-severity="{sev}">'
        f'<div class="card-head">'
        f'<div><h3>{name}</h3><span class="type-tag">{ftype}</span></div>'
        f'<span class="badge badge-{sev_cls}">{sev}</span>'
        f"</div>"
        f"{metrics_strip}"
        f'<div class="chart-wrap">{hist_svg}</div>'
        f"{extra_html}"
        f"{reason_html}"
        f"</article>"
    )


def _render_prediction_panel(pred: dict[str, Any]) -> str:
    if not pred.get("enabled"):
        return ""
    parts: list[str] = []
    cb = pred.get("class_balance")
    if cb:
        svg = _svg_overlaid_histogram(cb.get("classes", []), mode="paired", height=145)
        unseen = cb.get("unseen_classes", [])
        unseen_note = (
            f'<div class="unseen-box">Unseen classes: {html.escape(", ".join(unseen))}</div>'
            if unseen
            else ""
        )
        parts.append(
            f'<div class="panel-card">'
            f'<div class="card-head"><div><h3>Class Balance Drift</h3>'
            f'<span class="type-tag">{html.escape(str(pred.get("prediction_col", "")))}</span>'
            f'</div><span class="badge badge-{cb["severity"].lower()}">'
            f'{cb["severity"]}</span></div>'
            f'<div class="metric-chips">'
            f'<span><small>TVD</small><b>{cb["tvd"]:.3f}</b></span>'
            f'<span><small>Chi²</small><b>{cb["chi2_stat"]:.1f}</b></span>'
            f'<span><small>JS</small><b>{cb["js_divergence"]:.3f}</b></span>'
            f"</div>{svg}{unseen_note}</div>"
        )
    cf = pred.get("confidence")
    if cf:
        svg = _svg_overlaid_histogram(cf.get("histogram", []), mode="overlay", height=145)
        parts.append(
            f'<div class="panel-card">'
            f'<div class="card-head"><div><h3>Prediction Confidence Shift</h3>'
            f'<span class="type-tag">{html.escape(str(pred.get("confidence_col", "")))}</span>'
            f'</div><span class="badge badge-{cf["severity"].lower()}">'
            f'{cf["severity"]}</span></div>'
            f'<div class="metric-chips">'
            f'<span><small>Ref μ</small><b>{cf["ref_mean"]:.3f}</b></span>'
            f'<span><small>Prod μ</small><b>{cf["cur_mean"]:.3f}</b></span>'
            f'<span><small>Drop</small><b>{cf["confidence_drop"]:+.3f}</b></span>'
            f'<span><small>PSI</small><b>{cf["psi"]:.3f}</b></span>'
            f'<span><small>&lt;{cf["low_confidence_cutoff"]:.2f}</small>'
            f'<b>{cf["cur_low_rate"]:.1%}</b></span>'
            f"</div>{svg}</div>"
        )
    return (
        '<section class="section">'
        '<div class="section-head"><h2>Prediction &amp; Confidence Drift</h2></div>'
        f'<div class="pred-grid">{"".join(parts)}</div></section>'
    )


def _render_schema_panel(schema: dict[str, Any]) -> str:
    sev = str(schema["severity"])
    missing = schema.get("missing_columns", [])
    unexp = schema.get("unexpected_columns", [])
    mismatches = schema.get("type_mismatches", [])
    null_shifts = schema.get("missing_rate_shifts", [])[:6]

    chips: list[str] = []
    if missing:
        chips.append(
            f'<div class="schema-item crit"><b>Missing columns ({len(missing)}):</b> '
            f'{html.escape(", ".join(missing))}</div>'
        )
    if unexp:
        chips.append(
            f'<div class="schema-item warn"><b>Unexpected columns ({len(unexp)}):</b> '
            f'{html.escape(", ".join(unexp))}</div>'
        )
    if mismatches:
        desc = ", ".join(
            f"{m['column']} ({m['ref_type']}→{m['cur_type']})" for m in mismatches
        )
        chips.append(
            f'<div class="schema-item crit"><b>Type mismatches ({len(mismatches)}):</b> '
            f"{html.escape(desc)}</div>"
        )
    if not chips:
        chips.append(
            '<div class="schema-item ok">'
            "No missing columns, unexpected columns, or type mismatches.</div>"
        )

    null_rows = ""
    if null_shifts:
        items = "".join(
            f'<tr><td><code>{html.escape(str(s["column"]))}</code></td>'
            f'<td>{s["ref_missing_rate"]:.1%}</td>'
            f'<td>{s["cur_missing_rate"]:.1%}</td>'
            f'<td class="mono">{s["delta"]:+.1%}</td>'
            f'<td><span class="badge badge-{s["severity"].lower()}">'
            f'{s["severity"]}</span></td></tr>'
            for s in null_shifts
        )
        null_rows = (
            '<div class="schema-table-wrap"><table class="mini-table">'
            "<thead><tr><th>Column</th><th>Baseline Nulls</th><th>Prod Nulls</th>"
            "<th>Delta</th><th>Status</th></tr></thead>"
            f"<tbody>{items}</tbody></table></div>"
        )

    return (
        '<section class="section">'
        '<div class="section-head"><h2>Schema &amp; Missing-Rate Integrity</h2>'
        f'<span class="badge badge-{sev.lower()}">{sev}</span></div>'
        f'<div class="schema-grid">{"".join(chips)}</div>{null_rows}</section>'
    )


def _render_trends_panel(trends: dict[str, Any] | None, thresholds: dict[str, Any]) -> str:
    if not trends or not trends.get("snapshots"):
        return ""
    snaps = trends["snapshots"]
    labels = [str(s["label"]) for s in snaps]
    drift_vals = [float(s["drift_index"]) for s in snaps]
    max_psi_vals = [float(s["max_psi"]) for s in snaps]
    crit_vals = [float(s["critical_count"]) for s in snaps]

    drift_spark = _svg_sparkline(
        drift_vals, labels, stroke="var(--accent)", fill="var(--accent-soft)", max_y=1.0
    )
    psi_spark = _svg_sparkline(
        max_psi_vals,
        labels,
        stroke="var(--cur-bar)",
        fill="var(--cur-soft)",
        warn_line=float(thresholds.get("psi_warn", 0.10)),
        crit_line=float(thresholds.get("psi_critical", 0.25)),
    )
    crit_spark = _svg_sparkline(
        crit_vals, labels, stroke="var(--crit)", fill="var(--crit-soft)"
    )

    cards = [
        f'<div class="spark-card"><div class="spark-title">'
        f'<span>Composite Drift Index</span><b>{drift_vals[-1]:.3f}</b></div>'
        f"{drift_spark}"
        f'<div class="spark-foot">{len(snaps)} snapshots tracked</div></div>',
        f'<div class="spark-card"><div class="spark-title">'
        f'<span>Max Numeric PSI</span><b>{max_psi_vals[-1]:.3f}</b></div>'
        f"{psi_spark}"
        f'<div class="spark-foot">Dashed: warn/crit PSI thresholds</div></div>',
        f'<div class="spark-card"><div class="spark-title">'
        f'<span>Critical Alerts Count</span><b>{int(crit_vals[-1])}</b></div>'
        f"{crit_spark}"
        f'<div class="spark-foot">Features breaching CRITICAL</div></div>',
    ]

    for feat_name, points in list(trends.get("features", {}).items())[:3]:
        fvals = [float(p["score"]) for p in points]
        flabels = [str(p["label"]) for p in points]
        metric = str(points[-1]["metric"])
        ftype = str(points[-1]["type"])
        warn_l = (
            float(thresholds.get("psi_warn", 0.10))
            if ftype == "numeric"
            else float(thresholds.get("tvd_warn", 0.10))
            if ftype == "categorical"
            else float(thresholds.get("text_cosine_warn", 0.10))
        )
        crit_l = (
            float(thresholds.get("psi_critical", 0.25))
            if ftype == "numeric"
            else float(thresholds.get("tvd_critical", 0.25))
            if ftype == "categorical"
            else float(thresholds.get("text_cosine_critical", 0.25))
        )
        feat_spark = _svg_sparkline(
            fvals,
            flabels,
            stroke="var(--ref-bar)",
            fill="var(--ref-fill)",
            warn_line=warn_l,
            crit_line=crit_l,
        )
        cards.append(
            f'<div class="spark-card"><div class="spark-title">'
            f'<span>{html.escape(feat_name)} <small>({metric})</small></span>'
            f'<b>{fvals[-1]:.3f}</b></div>'
            f"{feat_spark}"
            f'<div class="spark-foot">{ftype} trend ({len(points)} runs)</div></div>'
        )

    return (
        '<section class="section">'
        '<div class="section-head"><h2>SQLite Rolling Trend Monitor</h2>'
        f'<span class="meta-pill">{len(snaps)} snapshot(s)</span></div>'
        f'<div class="spark-grid">{"".join(cards)}</div></section>'
    )


def render_html_dashboard(
    report: dict[str, Any],
    *,
    trends: dict[str, Any] | None = None,
) -> str:
    """Render a fully self-contained interactive HTML drift dashboard (zero CDN)."""
    meta = report["meta"]
    summary = report["summary"]
    overall = str(summary["overall_severity"])
    ov_cls = overall.lower()

    feature_cards_html = "".join(_render_feature_card(f) for f in report.get("features", []))
    schema_html = _render_schema_panel(report["schema"])
    pred_html = _render_prediction_panel(report["prediction"])
    trends_html = _render_trends_panel(trends, report.get("thresholds", {}))

    table_rows_data = [
        {
            "feature": f["feature"],
            "type": f["type"],
            "severity": f["severity"],
            "severity_rank": {"OK": 0, "WARN": 1, "CRITICAL": 2}.get(f["severity"], 0),
            "primary_metric": f["primary_metric"],
            "primary_score": f["primary_score"],
            "psi": f.get("psi"),
            "ks_stat": f.get("ks_stat", f.get("length_ks_stat")),
            "ks_pvalue": f.get("ks_pvalue", f.get("chi2_pvalue")),
            "js_divergence": f.get("js_divergence", 0.0),
            "missing_delta": f.get("missing_delta", 0.0),
            "secondary_note": (
                f'μΔ {f["mean_shift_pct"]:+.1f}%'
                if f["type"] == "numeric"
                else f'Unseen {f["unseen_share"]:.1%}'
                if f["type"] == "categorical"
                else f'OOV {f["oov_rate"]:.1%}'
            ),
            "reasons": "; ".join(f.get("reasons", [])) or "Healthy",
        }
        for f in report.get("features", [])
    ]
    embedded_json = _safe_json_for_script(table_rows_data)
    md_summary_esc = _safe_json_for_script(render_markdown_summary(report))

    banner_subtitle = (
        f"Baseline <code>{html.escape(str(meta['ref_source']))}</code> "
        f"({meta['ref_rows']:,} rows) → Production "
        f"<code>{html.escape(str(meta['cur_source']))}</code> "
        f"({meta['cur_rows']:,} rows)"
    )

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>driftwatch — {html.escape(str(meta['model_name']))} ({overall})</title>
<style>
:root {{
  --bg: #0b0e14;
  --surface: #121722;
  --surface-2: #192030;
  --border: #263147;
  --text: #eef2f8;
  --muted: #8b9bb4;
  --accent: #38bdf8;
  --accent-soft: rgba(56, 189, 248, 0.14);
  --ok: #10b981;
  --ok-soft: rgba(16, 185, 129, 0.16);
  --warn: #f59e0b;
  --warn-soft: rgba(245, 158, 11, 0.16);
  --crit: #ef4444;
  --crit-soft: rgba(239, 68, 68, 0.18);
  --ref-bar: #6366f1;
  --ref-fill: rgba(99, 102, 241, 0.22);
  --cur-bar: #f97316;
  --cur-soft: rgba(249, 115, 22, 0.15);
  --shadow: 0 8px 24px rgba(0, 0, 0, 0.32);
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}}
[data-theme="light"] {{
  --bg: #f4f6fa;
  --surface: #ffffff;
  --surface-2: #eef2f7;
  --border: #d5dde8;
  --text: #0f172a;
  --muted: #526277;
  --accent: #0284c7;
  --accent-soft: rgba(2, 132, 199, 0.12);
  --ok: #059669;
  --ok-soft: rgba(5, 150, 105, 0.12);
  --warn: #d97706;
  --warn-soft: rgba(217, 119, 6, 0.13);
  --crit: #dc2626;
  --crit-soft: rgba(220, 38, 38, 0.12);
  --ref-bar: #4f46e5;
  --ref-fill: rgba(79, 70, 229, 0.16);
  --cur-bar: #ea580c;
  --cur-soft: rgba(234, 88, 12, 0.12);
  --shadow: 0 4px 16px rgba(15, 23, 42, 0.07);
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  font-family: var(--sans);
  background: var(--bg);
  color: var(--text);
  line-height: 1.45;
  transition: background 0.18s ease, color 0.18s ease;
}}
.shell {{
  max-width: 1380px;
  margin: 0 auto;
  padding: 20px 24px 56px;
}}
.topbar {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 18px;
}}
.brand {{
  display: flex;
  align-items: center;
  gap: 10px;
  font-weight: 800;
  letter-spacing: -0.02em;
  font-size: 1.2rem;
}}
.brand-mark {{
  width: 28px;
  height: 28px;
  border-radius: 6px;
  background: linear-gradient(135deg, var(--ref-bar), var(--cur-bar));
  display: inline-grid;
  place-items: center;
  color: #fff;
  font-family: var(--mono);
  font-size: 0.85rem;
}}
.toolbar-btns {{
  display: flex;
  gap: 8px;
  align-items: center;
}}
.btn {{
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  padding: 7px 12px;
  border-radius: 6px;
  font-size: 0.82rem;
  font-weight: 600;
  cursor: pointer;
  transition: border-color 0.15s, background 0.15s;
}}
.btn:hover {{
  border-color: var(--accent);
  background: var(--surface-2);
}}
.health-banner {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-left: 6px solid var(--ok);
  border-radius: 10px;
  padding: 18px 22px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  box-shadow: var(--shadow);
  margin-bottom: 18px;
}}
.health-banner.warn {{ border-left-color: var(--warn); }}
.health-banner.critical {{ border-left-color: var(--crit); }}
.banner-title {{
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}}
.banner-title h1 {{
  margin: 0;
  font-size: 1.45rem;
  letter-spacing: -0.02em;
}}
.banner-sub {{
  color: var(--muted);
  font-size: 0.88rem;
  margin-top: 4px;
}}
.banner-sub code {{
  font-family: var(--mono);
  color: var(--text);
  background: var(--surface-2);
  padding: 1px 5px;
  border-radius: 4px;
  font-size: 0.82rem;
}}
.badge {{
  display: inline-block;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  font-family: var(--mono);
  text-transform: uppercase;
}}
.badge-ok {{ background: var(--ok-soft); color: var(--ok); border: 1px solid var(--ok); }}
.badge-warn {{ background: var(--warn-soft); color: var(--warn); border: 1px solid var(--warn); }}
.badge-critical {{
  background: var(--crit-soft);
  color: var(--crit);
  border: 1px solid var(--crit);
}}
.meta-pill {{
  font-size: 0.78rem;
  color: var(--muted);
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 999px;
  padding: 3px 10px;
  font-family: var(--mono);
}}
.kpi-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 12px;
  margin-bottom: 24px;
}}
.kpi {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 14px 16px;
}}
.kpi .label {{
  font-size: 0.75rem;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
}}
.kpi .val {{
  font-size: 1.55rem;
  font-weight: 800;
  font-family: var(--mono);
  margin-top: 3px;
}}
.kpi.crit .val {{ color: var(--crit); }}
.kpi.warn .val {{ color: var(--warn); }}
.kpi.ok .val {{ color: var(--ok); }}
.section {{
  margin-bottom: 26px;
}}
.section-head {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 12px;
}}
.section-head h2 {{
  margin: 0;
  font-size: 1.05rem;
  letter-spacing: -0.01em;
}}
.legend {{
  display: flex;
  align-items: center;
  gap: 14px;
  font-size: 0.8rem;
  color: var(--muted);
}}
.legend-dot {{
  display: inline-block;
  width: 10px;
  height: 10px;
  border-radius: 2px;
  margin-right: 5px;
  vertical-align: middle;
}}
.spark-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
  gap: 12px;
}}
.spark-card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px 14px;
}}
.spark-title {{
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-size: 0.82rem;
  color: var(--muted);
  margin-bottom: 6px;
}}
.spark-title b {{
  font-family: var(--mono);
  font-size: 0.98rem;
  color: var(--text);
}}
.spark-foot {{ font-size: 0.72rem; color: var(--muted); margin-top: 4px; }}
.empty-spark {{ color: var(--muted); font-size: 0.8rem; padding: 18px 0; text-align: center; }}
.pred-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
  gap: 14px;
}}
.panel-card, .feat-card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 9px;
  padding: 15px 16px;
  box-shadow: var(--shadow);
}}
.sev-border-critical {{ border-top: 3px solid var(--crit); }}
.sev-border-warn {{ border-top: 3px solid var(--warn); }}
.sev-border-ok {{ border-top: 3px solid var(--ok); }}
.card-head {{
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 8px;
  margin-bottom: 10px;
}}
.card-head h3 {{
  margin: 0;
  font-size: 0.98rem;
  font-family: var(--mono);
  word-break: break-word;
}}
.type-tag {{
  display: inline-block;
  margin-top: 2px;
  font-size: 0.7rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
}}
.metric-chips {{
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 8px;
}}
.metric-chips span {{
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 4px 7px;
  display: inline-flex;
  flex-direction: column;
  min-width: 58px;
}}
.metric-chips small {{ font-size: 0.65rem; color: var(--muted); text-transform: uppercase; }}
.metric-chips b {{ font-family: var(--mono); font-size: 0.8rem; }}
.sub-stats {{
  font-size: 0.74rem;
  color: var(--muted);
  margin-bottom: 6px;
  font-family: var(--mono);
}}
.chart-wrap {{ margin-top: 4px; }}
.hist-svg {{ display: block; width: 100%; height: auto; }}
.term-strip {{ display: flex; flex-wrap: wrap; gap: 5px; margin-top: 6px; }}
.term-pill {{
  font-family: var(--mono);
  font-size: 0.72rem;
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 2px 6px;
}}
.term-pill.oov {{ border-color: var(--crit); color: var(--crit); background: var(--crit-soft); }}
.term-pill small {{ opacity: 0.85; }}
.unseen-box {{
  margin-top: 6px;
  padding: 6px 9px;
  border-radius: 6px;
  background: var(--crit-soft);
  border: 1px solid var(--crit);
  color: var(--crit);
  font-size: 0.76rem;
  font-family: var(--mono);
}}
.reasons {{
  margin-top: 8px;
  padding-top: 7px;
  border-top: 1px dashed var(--border);
  font-size: 0.76rem;
  color: var(--warn);
}}
.reasons.ok-text {{ color: var(--ok); }}
.schema-grid {{ display: grid; gap: 8px; margin-bottom: 10px; }}
.schema-item {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 7px;
  padding: 9px 12px;
  font-size: 0.84rem;
}}
.schema-item.ok {{ border-left: 4px solid var(--ok); }}
.schema-item.warn {{ border-left: 4px solid var(--warn); }}
.schema-item.crit {{ border-left: 4px solid var(--crit); }}
.schema-table-wrap, .table-wrap {{
  overflow-x: auto;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 9px;
}}
table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
th, td {{ padding: 9px 12px; border-bottom: 1px solid var(--border); text-align: left; }}
th {{
  background: var(--surface-2);
  font-size: 0.74rem;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted);
  user-select: none;
  white-space: nowrap;
}}
th.sortable {{ cursor: pointer; }}
th.sortable:hover {{ color: var(--text); }}
td.mono {{ font-family: var(--mono); white-space: nowrap; }}
tbody tr:hover {{ background: var(--surface-2); cursor: pointer; }}
.controls {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
  margin-bottom: 12px;
}}
.pill-group {{ display: inline-flex; gap: 4px; }}
.filter-btn {{
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--muted);
  padding: 5px 10px;
  border-radius: 6px;
  font-size: 0.76rem;
  font-weight: 700;
  cursor: pointer;
}}
.filter-btn.active {{
  background: var(--accent-soft);
  color: var(--accent);
  border-color: var(--accent);
}}
.search-input, .select-input {{
  background: var(--surface);
  border: 1px solid var(--border);
  color: var(--text);
  border-radius: 6px;
  padding: 6px 10px;
  font-size: 0.82rem;
}}
.search-input {{ min-width: 210px; }}
.feat-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(380px, 1fr));
  gap: 14px;
}}
.hidden {{ display: none !important; }}
.footer {{
  margin-top: 32px;
  padding-top: 14px;
  border-top: 1px solid var(--border);
  color: var(--muted);
  font-size: 0.78rem;
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
}}
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand">
      <span class="brand-mark">dw</span>
      <span>driftwatch</span>
      <span class="meta-pill">v{html.escape(str(meta.get('driftwatch_version', '0.1.0')))}</span>
    </div>
    <div class="toolbar-btns">
      <button class="btn" id="copy-md-btn" type="button">Copy Markdown</button>
      <button class="btn" id="theme-toggle" type="button">Light Mode</button>
    </div>
  </header>

  <section class="health-banner {ov_cls}">
    <div>
      <div class="banner-title">
        <h1>{html.escape(str(meta['model_name']))}</h1>
      <span class="badge badge-{ov_cls}">{overall}</span>
      <span class="meta-pill">snapshot: {html.escape(str(meta['snapshot_label']))}</span>
      </div>
      <div class="banner-sub">{banner_subtitle}</div>
    </div>
    <div class="meta-pill">
      {html.escape(str(meta['timestamp']))} · run {html.escape(str(meta['run_id']))}
    </div>
  </section>

  <section class="kpi-grid">
    <div class="kpi">
      <div class="label">Features Checked</div>
      <div class="val">{summary['total_features']}</div>
    </div>
    <div class="kpi crit">
      <div class="label">Critical</div>
      <div class="val">{summary['critical_count']}</div>
    </div>
    <div class="kpi warn">
      <div class="label">Warnings</div>
      <div class="val">{summary['warn_count']}</div>
    </div>
    <div class="kpi ok">
      <div class="label">Healthy</div>
      <div class="val">{summary['ok_count']}</div>
    </div>
    <div class="kpi">
      <div class="label">Max PSI</div>
      <div class="val">{summary['max_psi']:.3f}</div>
    </div>
    <div class="kpi">
      <div class="label">Max JS Div</div>
      <div class="val">{summary['max_js_divergence']:.3f}</div>
    </div>
    <div class="kpi">
      <div class="label">Drift Index</div>
      <div class="val">{summary['drift_index']:.3f}</div>
    </div>
    <div class="kpi">
      <div class="label">Schema Issues</div>
      <div class="val">{summary['schema_issues']}</div>
    </div>
  </section>

  {trends_html}
  {pred_html}
  {schema_html}

  <section class="section">
    <div class="section-head">
      <h2>PSI / KS / JS Feature Drift Summary</h2>
      <div class="legend">
        <span><i class="legend-dot" style="background:var(--ref-bar)"></i>Baseline</span>
        <span><i class="legend-dot" style="background:var(--cur-bar)"></i>Production</span>
      </div>
    </div>
    <div class="controls">
      <div class="pill-group" id="sev-filters">
        <button class="filter-btn active" data-sev="ALL" type="button">ALL</button>
        <button class="filter-btn" data-sev="CRITICAL" type="button">CRITICAL</button>
        <button class="filter-btn" data-sev="WARN" type="button">WARN</button>
        <button class="filter-btn" data-sev="OK" type="button">OK</button>
      </div>
      <select class="select-input" id="type-filter" aria-label="Filter by feature type">
        <option value="ALL">All types</option>
        <option value="numeric">numeric</option>
        <option value="categorical">categorical</option>
        <option value="text">text</option>
      </select>
      <input
        class="search-input"
        id="search-input"
        type="search"
        placeholder="Filter features..."
      />
      <span class="meta-pill" id="match-count"></span>
    </div>
    <div class="table-wrap">
      <table id="summary-table">
        <thead>
          <tr>
            <th class="sortable" data-key="feature">Feature</th>
            <th class="sortable" data-key="type">Type</th>
            <th class="sortable" data-key="severity_rank">Severity</th>
            <th class="sortable" data-key="primary_score">Primary Score</th>
            <th class="sortable" data-key="ks_stat">KS</th>
            <th class="sortable" data-key="js_divergence">JS Div</th>
            <th class="sortable" data-key="missing_delta">Missing Δ</th>
            <th>Details</th>
            <th>Alert Triggers</th>
          </tr>
        </thead>
        <tbody id="summary-tbody"></tbody>
      </table>
    </div>
  </section>

  <section class="section">
    <div class="section-head">
      <h2>Per-Feature Distribution Histograms</h2>
      <div class="legend">
        <span><i class="legend-dot" style="background:var(--ref-bar)"></i>Baseline</span>
        <span><i class="legend-dot" style="background:var(--cur-bar)"></i>Production</span>
      </div>
    </div>
    <div class="feat-grid" id="feature-cards">
      {feature_cards_html}
    </div>
  </section>

  <footer class="footer">
    <span>Generated offline by <strong>driftwatch</strong> — zero cloud lock-in, zero CDN.</span>
    <span>Pure-Python engine: PSI · 2-sample KS · JS · Chi² · TVD · TF-IDF Cosine</span>
  </footer>
</div>

<script>
(function() {{
  const ROWS = {embedded_json};
  const MD_SUMMARY = {md_summary_esc};

  let sevFilter = "ALL";
  let typeFilter = "ALL";
  let searchQuery = "";
  let sortKey = "severity_rank";
  let sortDir = -1;

  const tbody = document.getElementById("summary-tbody");
  const matchCount = document.getElementById("match-count");
  const cards = Array.from(document.querySelectorAll(".feat-card"));

  function fmt(val, digits) {{
    if (val === null || val === undefined || Number.isNaN(val)) return "—";
    return Number(val).toFixed(digits);
  }}

  function esc(s) {{
    return String(s).replace(/[&<>"']/g, function(ch) {{
      return ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}})[ch];
    }});
  }}

  function render() {{
    const q = searchQuery.trim().toLowerCase();
    const filtered = ROWS.filter(function(r) {{
      if (sevFilter !== "ALL" && r.severity !== sevFilter) return false;
      if (typeFilter !== "ALL" && r.type !== typeFilter) return false;
      if (q && !r.feature.toLowerCase().includes(q) &&
          !r.reasons.toLowerCase().includes(q)) return false;
      return true;
    }});

    filtered.sort(function(a, b) {{
      let va = a[sortKey];
      let vb = b[sortKey];
      if (va === null || va === undefined) va = -9999;
      if (vb === null || vb === undefined) vb = -9999;
      if (typeof va === "string") return va.localeCompare(vb) * sortDir;
      if (va === vb) return b.primary_score - a.primary_score;
      return (va < vb ? -1 : 1) * sortDir;
    }});

    tbody.innerHTML = filtered.map(function(r) {{
      const cls = r.severity.toLowerCase();
      return '<tr data-target="feat-' + esc(r.feature) + '">' +
        '<td class="mono"><strong>' + esc(r.feature) + '</strong></td>' +
        '<td>' + esc(r.type) + '</td>' +
        '<td><span class="badge badge-' + cls + '">' + esc(r.severity) + '</span></td>' +
        '<td class="mono">' + esc(r.primary_metric) + ' ' + fmt(r.primary_score, 3) + '</td>' +
        '<td class="mono">' + fmt(r.ks_stat, 3) + '</td>' +
        '<td class="mono">' + fmt(r.js_divergence, 3) + '</td>' +
        '<td class="mono">' +
          (r.missing_delta >= 0 ? "+" : "") + (r.missing_delta * 100).toFixed(1) + '%</td>' +
        '<td class="mono">' + esc(r.secondary_note) + '</td>' +
        '<td>' + esc(r.reasons) + '</td>' +
      '</tr>';
    }}).join("");

    Array.from(tbody.querySelectorAll("tr")).forEach(function(tr) {{
      tr.addEventListener("click", function() {{
        const el = document.getElementById(tr.dataset.target);
        if (el) el.scrollIntoView({{ behavior: "smooth", block: "center" }});
      }});
    }});

    const visibleNames = new Set(filtered.map(function(r) {{ return r.feature.toLowerCase(); }}));
    cards.forEach(function(card) {{
      const show = visibleNames.has(card.dataset.feature);
      card.classList.toggle("hidden", !show);
    }});

    matchCount.textContent = filtered.length + " / " + ROWS.length + " features";
  }}

  document.querySelectorAll("#sev-filters .filter-btn").forEach(function(btn) {{
    btn.addEventListener("click", function() {{
      document.querySelectorAll("#sev-filters .filter-btn").forEach(function(b) {{
        b.classList.remove("active");
      }});
      btn.classList.add("active");
      sevFilter = btn.dataset.sev;
      render();
    }});
  }});

  document.getElementById("type-filter").addEventListener("change", function(e) {{
    typeFilter = e.target.value;
    render();
  }});

  document.getElementById("search-input").addEventListener("input", function(e) {{
    searchQuery = e.target.value;
    render();
  }});

  document.querySelectorAll("#summary-table th.sortable").forEach(function(th) {{
    th.addEventListener("click", function() {{
      const key = th.dataset.key;
      if (sortKey === key) {{
        sortDir *= -1;
      }} else {{
        sortKey = key;
        sortDir = (key === "feature" || key === "type") ? 1 : -1;
      }}
      render();
    }});
  }});

  // Theme toggle
  const root = document.documentElement;
  const themeBtn = document.getElementById("theme-toggle");
  function applyTheme(t) {{
    root.setAttribute("data-theme", t);
    themeBtn.textContent = t === "dark" ? "Light Mode" : "Dark Mode";
    try {{ localStorage.setItem("driftwatch_theme", t); }} catch (_) {{}}
  }}
  try {{
    const saved = localStorage.getItem("driftwatch_theme");
    if (saved === "light" || saved === "dark") applyTheme(saved);
  }} catch (_) {{}}
  themeBtn.addEventListener("click", function() {{
    applyTheme(root.getAttribute("data-theme") === "dark" ? "light" : "dark");
  }});

  // Copy markdown summary
  const copyBtn = document.getElementById("copy-md-btn");
  copyBtn.addEventListener("click", function() {{
    if (navigator.clipboard && navigator.clipboard.writeText) {{
      navigator.clipboard.writeText(MD_SUMMARY).then(function() {{
        const orig = copyBtn.textContent;
        copyBtn.textContent = "Copied!";
        setTimeout(function() {{ copyBtn.textContent = orig; }}, 1400);
      }});
    }}
  }});

  render();
}})();
</script>
</body>
</html>
"""
