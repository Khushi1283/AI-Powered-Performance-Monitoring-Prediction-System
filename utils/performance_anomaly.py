"""
ML-style performance anomaly detection on saved Locust run JSON files.

- Isolation Forest: unsupervised outlier detection in metric space
  (avg / p95 latency, error rate, log-scaled request volume).

- Time-series style check: runs ordered by timestamp; each run is compared
  to a rolling window of previous runs (z-score vs recent baseline) to flag
  sudden degradation spikes.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np

try:
    from sklearn.ensemble import IsolationForest
except ImportError:  # pragma: no cover - optional until deps installed
    IsolationForest = None  # type: ignore


FEATURE_KEYS = (
    "avg_response_time",
    "p95_response_time",
    "error_rate",
    "total_requests",
)


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def parse_run_time(data: dict[str, Any]) -> datetime:
    ts = data.get("timestamp")
    if isinstance(ts, str):
        try:
            return datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except ValueError:
            pass
    rid = str(data.get("run_id", ""))
    try:
        return datetime.strptime(rid, "%Y%m%d-%H%M%S")
    except ValueError:
        return datetime.min


def feature_vector(data: dict[str, Any]) -> np.ndarray:
    avg = _safe_float(data.get("avg_response_time"))
    p95 = _safe_float(data.get("p95_response_time"))
    err = _safe_float(data.get("error_rate"))
    nreq = max(0.0, _safe_float(data.get("total_requests")))
    return np.array(
        [avg, p95, err, math.log1p(nreq)],
        dtype=np.float64,
    )


def rolling_zscore_degradation(
    values: np.ndarray,
    window: int = 8,
    z_threshold: float = 2.0,
) -> list[Optional[tuple[float, float]]]:
    """
    For each index i, compare values[i] to median/std of values[max(0,i-window):i].
    Returns list aligned with values: None for i==0 or undefined std, else (z, baseline).
    Positive z means current is above recent baseline (latency / errors: worse).
    """
    n = len(values)
    out: list[Optional[tuple[float, float]]] = [None] * n
    for i in range(1, n):
        start = max(0, i - window)
        past = values[start:i]
        if past.size == 0:
            continue
        med = float(np.median(past))
        std = float(np.std(past))
        if std < 1e-9:
            continue
        z = (float(values[i]) - med) / std
        out[i] = (z, med)
    return out


@dataclass
class RunAnomalyRow:
    path: str
    label: str
    timestamp_iso: str
    isolation_forest: str  # "normal" | "outlier" | "n/a"
    if_score: Optional[float]
    ts_avg_z: Optional[float]
    ts_p95_z: Optional[float]
    degradation_hint: str


def _label_for_path(path: Path, data: dict[str, Any]) -> str:
    name = (data.get("run_name") or "").strip()
    stem = path.stem
    if name:
        return f"{name} ({stem})"
    return stem


def analyze_runs(
    run_paths: Iterable[Path],
    *,
    load_json: Optional[Callable[[Path], dict[str, Any]]] = None,
    rolling_window: int = 8,
    z_threshold: float = 2.0,
    contamination: float | str = "auto",
) -> tuple[list[RunAnomalyRow], list[str]]:
    """
    Build an anomaly report for each run file.

    Returns (rows, warnings) where warnings are human-readable caveats
    (e.g. too few samples for Isolation Forest).
    """
    warnings: list[str] = []
    paths = list(run_paths)
    if not paths:
        return [], ["No run files to analyze."]

    loader = load_json or (lambda p: json.loads(p.read_text(encoding="utf-8")))

    records: list[tuple[Path, dict[str, Any], datetime]] = []
    for p in paths:
        try:
            data = loader(p)
        except Exception:
            continue
        records.append((p, data, parse_run_time(data)))

    records.sort(key=lambda x: x[2])
    if not records:
        return [], ["No valid run data could be loaded from the selected files."]
    if len(records) < 2:
        return [], ["Need at least 2 runs for meaningful comparison."]

    X = np.stack([feature_vector(d) for _, d, _ in records], axis=0)

    if_scores: list[Optional[float]] = [None] * len(records)
    if_labels: list[str] = ["n/a"] * len(records)

    if IsolationForest is None:
        warnings.append("scikit-learn not installed; Isolation Forest skipped.")
    elif len(records) < 3:
        warnings.append("Isolation Forest needs at least 3 runs; skipped.")
    else:
        clf = IsolationForest(
            random_state=42,
            contamination=contamination,
            n_estimators=min(200, 50 + 10 * len(records)),
        )
        clf.fit(X)
        preds = clf.predict(X)
        scores = clf.decision_function(X)
        for i, (pr, sc) in enumerate(zip(preds, scores)):
            if_scores[i] = float(sc)
            if_labels[i] = "outlier" if pr == -1 else "normal"

    avgs = np.array([_safe_float(d.get("avg_response_time")) for _, d, _ in records])
    p95s = np.array([_safe_float(d.get("p95_response_time")) for _, d, _ in records])
    z_avgs = rolling_zscore_degradation(avgs, window=rolling_window, z_threshold=z_threshold)
    z_p95s = rolling_zscore_degradation(p95s, window=rolling_window, z_threshold=z_threshold)

    rows: list[RunAnomalyRow] = []
    for i, (path, data, t) in enumerate(records):
        ts_iso = t.isoformat() if t != datetime.min else ""
        za = z_avgs[i]
        zp = z_p95s[i]

        ts_parts: list[str] = []
        if za is not None and za[0] >= z_threshold:
            ts_parts.append(f"avg latency z={za[0]:.2f} vs recent baseline")
        if zp is not None and zp[0] >= z_threshold:
            ts_parts.append(f"p95 latency z={zp[0]:.2f} vs recent baseline")

        deg_hint = ""
        if if_labels[i] == "outlier":
            deg_hint = "Isolation Forest: this run sits in an unusual region of metric space vs all saved runs."
        if ts_parts:
            deg_hint = (
                (deg_hint + " " if deg_hint else "")
                + "Time-series style: "
                + "; ".join(ts_parts)
                + " (sudden increase vs prior runs)."
            ).strip()
        if not deg_hint:
            deg_hint = "No strong ML degradation signal."

        rows.append(
            RunAnomalyRow(
                path=str(path),
                label=_label_for_path(path, data),
                timestamp_iso=ts_iso,
                isolation_forest=if_labels[i],
                if_score=if_scores[i],
                ts_avg_z=za[0] if za else None,
                ts_p95_z=zp[0] if zp else None,
                degradation_hint=deg_hint,
            )
        )

    return rows, warnings


def score_single_run_vs_others(
    target: Path,
    other_paths: Iterable[Path],
    *,
    load_json: Optional[Callable[[Path], dict[str, Any]]] = None,
    contamination: float | str = "auto",
) -> tuple[Optional[str], Optional[float], list[str]]:
    """
    Fit Isolation Forest only on *other* runs, then score *target*.
    Useful for: "is this run abnormal compared to my history?"
    """
    warn: list[str] = []
    if IsolationForest is None:
        return None, None, ["scikit-learn not installed."]

    loader = load_json or (lambda p: json.loads(p.read_text(encoding="utf-8")))
    others = [p for p in other_paths if p.resolve() != target.resolve()]
    if len(others) < 2:
        return None, None, ["Need at least 2 other runs to train Isolation Forest."]

    X_train = np.stack([feature_vector(loader(p)) for p in others], axis=0)
    x_t = feature_vector(loader(target)).reshape(1, -1)

    clf = IsolationForest(
        random_state=42,
        contamination=contamination,
        n_estimators=min(200, 50 + 10 * len(others)),
    )
    clf.fit(X_train)
    pred = clf.predict(x_t)[0]
    score = float(clf.decision_function(x_t)[0])
    label = "outlier" if pred == -1 else "normal"
    return label, score, warn
