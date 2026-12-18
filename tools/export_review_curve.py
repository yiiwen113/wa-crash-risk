"""Export cumulative detection counts without incident IDs or individual scores."""
from pathlib import Path

import pandas as pd


def export_review_curve(folder):
    scores = pd.read_parquet(folder / "severity_backtest_2025.parquet",
                             columns=["ACC_ID", "Y_FH", "SAVED_SCORE", "SELECTED_SCORE"])
    if not scores.ACC_ID.is_unique or len(scores) < 10000:
        raise ValueError("Expected at least 10,000 distinct reports.")
    budgets = sorted(set(range(1, 10001, 20)) |
                     {250, 500, 1000, 1500, 2000, 2736, 3500, 5000, 7500, 10000})
    counts = pd.DataFrame({"Reviewed": budgets})
    for label, col in [("Saved 06", "SAVED_SCORE"), ("Selected", "SELECTED_SCORE")]:
        ordered = scores.sort_values([col, "ACC_ID"], ascending=[False, True])
        hits = ordered.Y_FH.to_numpy().cumsum()
        counts[label] = hits[counts.Reviewed.to_numpy()-1]
    counts.to_csv(folder / "review_curve.csv", index=False)


if __name__ == "__main__":
    export_review_curve(Path(__file__).resolve().parents[1] / "data" / "processed" / "severity_lab")
