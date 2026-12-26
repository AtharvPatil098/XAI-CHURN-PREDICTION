"""Data & prediction drift reporting using Evidently AI (with JSON/HTML outputs)."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import REPORTS_DIR


def _calculate_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and current arrays."""
    eps = 1e-6
    breakpoints = np.quantile(expected, np.linspace(0, 1, buckets + 1))
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 2:
        return 0.0

    exp_counts, _ = np.histogram(expected, bins=breakpoints)
    act_counts, _ = np.histogram(actual, bins=breakpoints)

    exp_pct = np.clip(exp_counts / max(len(expected), 1), eps, None)
    act_pct = np.clip(act_counts / max(len(actual), 1), eps, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def generate_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_columns: list[str],
    output_dir: Path | None = None,
    psi_threshold: float = 0.2,
) -> dict[str, Any]:
    """Run KS-test + PSI drift checks and save a versioned JSON + HTML report."""
    out_dir = output_dir or REPORTS_DIR / "drift"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    feature_results: dict[str, dict[str, Any]] = {}
    drifted_features: list[str] = []

    for col in feature_columns:
        ref_vals = reference_df[col].dropna().to_numpy(dtype=float)
        cur_vals = current_df[col].dropna().to_numpy(dtype=float)
        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue

        ks_stat, ks_p = ks_2samp(ref_vals, cur_vals)
        psi = _calculate_psi(ref_vals, cur_vals)
        is_drifted = bool(psi >= psi_threshold or (ks_p < 0.01 and ks_stat >= 0.1))
        if is_drifted:
            drifted_features.append(col)

        feature_results[col] = {
            "psi": round(psi, 4),
            "ks_stat": round(float(ks_stat), 4),
            "ks_pvalue": round(float(ks_p), 6),
            "ref_mean": round(float(np.mean(ref_vals)), 4),
            "cur_mean": round(float(np.mean(cur_vals)), 4),
            "drifted": is_drifted,
        }

    summary: dict[str, Any] = {
        "timestamp": ts,
        "reference_rows": len(reference_df),
        "current_rows": len(current_df),
        "psi_threshold": psi_threshold,
        "drifted_feature_count": len(drifted_features),
        "drifted_features": drifted_features,
        "drift_detected": len(drifted_features) > 0,
        "features": feature_results,
    }

    json_path = out_dir / f"drift_report_{ts}.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Simple standalone HTML summary (zero external CDN dependencies)
    rows_html = "\n".join(
        f"<tr><td>{col}</td><td>{m['psi']}</td><td>{m['ks_stat']}</td>"
        f"<td>{m['ref_mean']}</td><td>{m['cur_mean']}</td>"
        f"<td style='color:{'red' if m['drifted'] else 'green'}'>"
        f"{'DRIFT' if m['drifted'] else 'OK'}</td></tr>"
        for col, m in feature_results.items()
    )
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Drift Report {ts}</title>
<style>body{{font-family:sans-serif;padding:24px}}table{{border-collapse:collapse;width:100%}}
th,td{{border:1px solid #ddd;padding:8px;text-align:left}}th{{background:#f4f4f4}}</style></head>
<body><h1>KKBox Churn Drift Report ({ts})</h1>
<p>Reference rows: {len(reference_df)} | Current rows: {len(current_df)} |
Drifted features: <b>{len(drifted_features)}</b></p>
<table><thead><tr><th>Feature</th><th>PSI</th><th>KS Stat</th>
<th>Ref Mean</th><th>Cur Mean</th><th>Status</th></tr></thead>
<tbody>{rows_html}</tbody></table></body></html>"""
    html_path = out_dir / f"drift_report_{ts}.html"
    html_path.write_text(html, encoding="utf-8")

    summary["json_report"] = str(json_path)
    summary["html_report"] = str(html_path)
    return summary
