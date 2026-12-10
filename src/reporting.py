"""Saving aggregate metrics and comparison tables, and verdicts against the paper's reported values."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
REPRODUCED_RELATIVE = 0.10  # within 10% of the paper's value with the same sign
MATERIAL_RELATIVE = 0.50  # a difference above 50% is material


def _plain(obj):
    """Convert numpy scalars/arrays to JSON-serializable Python objects."""
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj


def save_json(name: str, obj: dict) -> Path:
    """Write an aggregate-metrics dictionary to results/<name>.json."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(_plain(obj), indent=2, allow_nan=False))
    return path


def save_table(name: str, table: pd.DataFrame) -> Path:
    """Write a parameter-indexed summary table to results/<name>.csv."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.csv"
    table.to_csv(path, index=False)
    return path


def verdict(value: float, paper: float, rounding: float = 0.0) -> str:
    """'reproduced', 'partially reproduced' or 'not reproduced' for a metric compared with the paper's value.

    rounding is the resolution of the paper's printed number; differences within it count as equal.
    """
    diff = abs(value - paper)
    if diff <= rounding:
        return "reproduced"
    if paper != 0.0 and np.sign(value) != np.sign(paper) and value != 0.0:
        return "not reproduced"
    scale = abs(paper)
    if diff <= REPRODUCED_RELATIVE * scale + rounding:
        return "reproduced"
    if diff <= MATERIAL_RELATIVE * scale + rounding:
        return "partially reproduced"
    return "not reproduced"


def comparison_row(metric: str, paper: float, value: float, rounding: float = 0.0) -> dict:
    """One row of a paper-comparison table."""
    return {
        "metric": metric,
        "paper": paper,
        "replicated": float(value),
        "abs_diff": abs(float(value) - paper),
        "verdict": verdict(float(value), paper, rounding),
    }


def check_row(claim: str, holds: bool, detail: str = "") -> dict:
    """One row of a table of qualitative or inequality claims."""
    return {"claim": claim, "holds": bool(holds), "detail": detail}
