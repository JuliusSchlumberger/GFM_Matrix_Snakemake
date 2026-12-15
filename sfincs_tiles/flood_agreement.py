"""Flood-extent and depth agreement primitives, poolable across tiles by summing."""

from __future__ import annotations

import numpy as np

WET_THRESHOLD_M = 0.01  # "flooded" for scoring: the DEM's 1 cm resolution and SFINCS's default twet_threshold
DEPTH_ERROR_KEYS = ("weight", "abs_error", "squared_error", "signed_error", "deeper_weight")  # depth_error_sums order
DEPTH_ERROR_METRICS = ("MAE_m", "RMSE_m", "ME_m", "deeper_pct")  # depth_errors


# Twin of src/validation.py's confusion_counts / metrics_from_counts: src/validation imports
# hydromt.exceptions, which hydromt-sfincs-dev's hydromt 1.x lacks, and compute_calibration_result.py
# runs there. Pinned by tests/metric_parity_validation/validate_sfincs_src_parity.py.
def confusion_counts(
    model_wet: np.ndarray, benchmark_wet: np.ndarray, domain_mask: np.ndarray, weight: np.ndarray,
) -> tuple[float, float, float]:
    """Return weighted (matched, model_only, benchmark_only) areas within `domain_mask`."""
    d = domain_mask
    matched = float(weight[d & model_wet & benchmark_wet].sum())
    model_only = float(weight[d & model_wet & ~benchmark_wet].sum())
    benchmark_only = float(weight[d & ~model_wet & benchmark_wet].sum())
    return matched, model_only, benchmark_only


def _safe_div(a: float, b: float) -> float:
    return a / b if b > 0 else float("nan")


def metrics_from_counts(matched: float, model_only: float, benchmark_only: float) -> dict[str, float]:
    """Compute HR (hit rate), FAR, CSI and bias; each NaN if its denominator is zero."""
    tp, fp, fn = matched, model_only, benchmark_only
    return {
        "HR": _safe_div(tp, tp + fn),
        "FAR": _safe_div(fp, tp + fp),
        "CSI": _safe_div(tp, tp + fp + fn),
        "bias": _safe_div(tp + fp, tp + fn),
    }


def depth_error_sums(model: np.ndarray, reference: np.ndarray, cells: np.ndarray,
                     weight: np.ndarray) -> dict[str, float]:
    """Sum `weight`, the weighted absolute, squared and signed errors and the weight where the model is deeper.

    Errors are model - reference depth on `cells`, in m; weights in km2 or people. The sums pool
    across tiles by adding; `depth_errors` turns them into MAE, RMSE, mean error and the share deeper.
    """
    error_m = model[cells].astype(np.float64) - reference[cells].astype(np.float64)
    w = weight[cells].astype(np.float64)
    # Products and sums, not w @ x: numpy's BLAS dot crashes in hydromt-sfincs-dev on Windows.
    return dict(zip(DEPTH_ERROR_KEYS, (float(w.sum()), float((w * np.abs(error_m)).sum()),
                                       float((w * error_m * error_m).sum()), float((w * error_m).sum()),
                                       float(w[error_m > 0].sum()))))


def depth_errors(sums: dict[str, float]) -> dict[str, float]:
    """Return MAE_m, RMSE_m, ME_m and deeper_pct from `depth_error_sums`, summed over tiles.

    ME_m is the mean signed error (positive: the model floods deeper); deeper_pct the share of the
    weight where the model is deeper. All NaN where the weight is 0; ME_m and deeper_pct NaN for sums
    without their keys (scored before they were added).
    """
    weight = sums["weight"]
    if weight <= 0:
        return dict.fromkeys(DEPTH_ERROR_METRICS, float("nan"))
    return {"MAE_m": sums["abs_error"] / weight, "RMSE_m": float(np.sqrt(sums["squared_error"] / weight)),
            "ME_m": sums.get("signed_error", float("nan")) / weight,
            "deeper_pct": 100 * sums.get("deeper_weight", float("nan")) / weight}
