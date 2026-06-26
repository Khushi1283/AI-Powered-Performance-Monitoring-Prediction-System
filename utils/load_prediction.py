"""
Train simple linear (Ridge) regressors from saved runs: load knobs -> metrics.

Requires each run JSON to include num_users, spawn_rate, duration_seconds
(written by Locust from environment variables set by the dashboard).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np

try:
    from sklearn.linear_model import Ridge
except ImportError:  # pragma: no cover
    Ridge = None  # type: ignore

FEATURE_NAMES = ("num_users", "spawn_rate", "duration_seconds")
MIN_SAMPLES = 3


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def load_json_default(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def row_has_load_fields(d: dict[str, Any]) -> bool:
    return all(
        d.get(k) is not None
        for k in FEATURE_NAMES
    )


def build_dataset(
    run_paths: Iterable[Path],
    *,
    load_json: Optional[Callable[[Path], dict[str, Any]]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """
    Returns X (n, 3), y_avg, y_p95, y_err (each shape (n,)), labels for each row.
    Skips runs missing load fields or metric fields.
    """
    loader = load_json or load_json_default
    X_list: list[list[float]] = []
    ya: list[float] = []
    yp: list[float] = []
    ye: list[float] = []
    labels: list[str] = []

    for p in run_paths:
        try:
            d = loader(p)
        except Exception:
            continue
        if not row_has_load_fields(d):
            continue
        nu = _safe_float(d.get("num_users"))
        sr = _safe_float(d.get("spawn_rate"))
        ds = _safe_float(d.get("duration_seconds"))
        if nu <= 0 or sr <= 0 or ds <= 0:
            continue
        avg = d.get("avg_response_time")
        p95 = d.get("p95_response_time")
        err = d.get("error_rate")
        if avg is None or p95 is None or err is None:
            continue
        X_list.append([nu, sr, ds])
        ya.append(_safe_float(avg))
        yp.append(_safe_float(p95))
        ye.append(_safe_float(err))
        name = (d.get("run_name") or "").strip()
        stem = p.stem
        labels.append(f"{name} ({stem})" if name else stem)

    if not X_list:
        return (
            np.zeros((0, 3)),
            np.array([]),
            np.array([]),
            np.array([]),
            [],
        )
    return (
        np.asarray(X_list, dtype=np.float64),
        np.asarray(ya, dtype=np.float64),
        np.asarray(yp, dtype=np.float64),
        np.asarray(ye, dtype=np.float64),
        labels,
    )


def _extrapolation_warnings(X: np.ndarray, xq: np.ndarray) -> list[str]:
    if X.size == 0:
        return []
    w: list[str] = []
    for j, name in enumerate(FEATURE_NAMES):
        lo = float(X[:, j].min())
        hi = float(X[:, j].max())
        v = float(xq[0, j])
        if v < lo - 1e-9 or v > hi + 1e-9:
            w.append(f"{name}={v:g} is outside training range [{lo:g}, {hi:g}] (extrapolation).")
    return w


def _clip_metrics(avg: float, p95: float, err: float) -> tuple[float, float, float]:
    err = float(np.clip(err, 0.0, 100.0))
    avg = max(0.0, float(avg))
    p95 = max(0.0, float(p95))
    if p95 < avg:
        p95 = avg
    return avg, p95, err


@dataclass
class LoadPredictionResult:
    avg_response_time_ms: float
    p95_response_time_ms: float
    error_rate_pct: float
    training_samples: int
    warnings: list[str]
    training_table: Optional[dict[str, list[Any]]]  # for UI


def predict_from_runs(
    run_paths: Iterable[Path],
    num_users: float,
    spawn_rate: float,
    duration_seconds: float,
    *,
    load_json: Optional[Callable[[Path], dict[str, Any]]] = None,
    ridge_alpha: float = 1.0,
) -> LoadPredictionResult:
    warns: list[str] = []
    if Ridge is None:
        return LoadPredictionResult(
            0.0,
            0.0,
            0.0,
            0,
            ["scikit-learn is not installed; install requirements.txt to enable prediction."],
            None,
        )

    paths = list(run_paths)
    X, y_avg, y_p95, y_err, labels = build_dataset(paths, load_json=load_json)
    n = X.shape[0]

    if n < MIN_SAMPLES:
        warns.append(
            f"Need at least {MIN_SAMPLES} runs that include num_users, spawn_rate, and duration_seconds. "
            f"Found {n}. Run more tests from this dashboard so load metadata is saved."
        )
        return LoadPredictionResult(0.0, 0.0, 0.0, n, warns, None)

    xq = np.array([[num_users, spawn_rate, duration_seconds]], dtype=np.float64)
    warns.extend(_extrapolation_warnings(X, xq))

    if np.linalg.matrix_rank(X) < X.shape[1]:
        warns.append(
            "Load features are nearly collinear or constant across runs; predictions may be unstable."
        )

    ys = [y_avg, y_p95, y_err]
    preds = []
    for y in ys:
        m = Ridge(alpha=ridge_alpha)
        m.fit(X, y)
        preds.append(float(m.predict(xq)[0]))

    avg, p95, err = _clip_metrics(preds[0], preds[1], preds[2])

    table = {
        "run": labels,
        "num_users": X[:, 0].tolist(),
        "spawn_rate": X[:, 1].tolist(),
        "duration_s": X[:, 2].tolist(),
        "avg_ms": y_avg.tolist(),
        "p95_ms": y_p95.tolist(),
        "error_%": y_err.tolist(),
    }

    return LoadPredictionResult(
        avg_response_time_ms=round(avg, 2),
        p95_response_time_ms=round(p95, 2),
        error_rate_pct=round(err, 2),
        training_samples=n,
        warnings=warns,
        training_table=table,
    )
