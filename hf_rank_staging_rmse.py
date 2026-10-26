import math
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess

DATA_CSV = os.path.join("data", "20260808-lengths.csv")
OUTPUT_PNG = os.path.join("data", "time_from_length_loess.png")

KEY_COLUMNS = ("embryo", "time", "aligned_time")
EXCLUDE_COLUMNS = [
    "l_aNNE",
    "l_streak",
]
LOESS_FRAC = 0.4
SUBPLOT_COLS = 3


def get_data_columns(df: pd.DataFrame) -> list[str]:
    return [
        col
        for col in df.columns
        if col not in KEY_COLUMNS and col not in EXCLUDE_COLUMNS
    ]


def loess_fit_and_rmse(
    x: np.ndarray,
    y: np.ndarray,
    frac: float = LOESS_FRAC,
) -> tuple[np.ndarray | None, np.ndarray | None, float | None]:
    """Fit y on x with LOESS and return the curve plus overall RMSE."""
    mask = np.isfinite(x) & np.isfinite(y)
    x_clean = x[mask]
    y_clean = y[mask]
    if len(x_clean) < 3:
        return None, None, None

    fitted_at_points = lowess(
        y_clean,
        x_clean,
        frac=frac,
        return_sorted=False,
    )
    rmse = float(np.sqrt(np.mean((y_clean - fitted_at_points) ** 2)))

    unique_x, inverse_indices = np.unique(x_clean, return_inverse=True)
    unique_fitted_y = np.bincount(
        inverse_indices, weights=fitted_at_points
    ) / np.bincount(inverse_indices)

    return unique_x, unique_fitted_y, rmse


df = pd.read_csv(DATA_CSV)
data_columns = get_data_columns(df)
aligned_time = df["aligned_time"].to_numpy()

fit_results: dict[str, dict] = {}
for column in data_columns:
    fit_x, fit_y, rmse = loess_fit_and_rmse(
        df[column].to_numpy(),
        aligned_time,
    )
    fit_results[column] = {
        "fit_x": fit_x,
        "fit_y": fit_y,
        "rmse": rmse,
    }

valid_results = [
    (col, result["rmse"])
    for col, result in fit_results.items()
    if result["rmse"] is not None
]
ranked = sorted(valid_results, key=lambda item: item[1])
smallest_column = ranked[0][0] if ranked else None

print("RMSE of aligned_time given length (smallest to largest):")
for rank, (column, rmse) in enumerate(ranked, start=1):
    marker = "  <-- smallest" if column == smallest_column else ""
    print(f"  {rank:2d}. {column}: {rmse:.4f}{marker}")

if smallest_column is not None:
    print(f"\nSmallest RMSE: {smallest_column} ({ranked[0][1]:.4f})")

n_cols = SUBPLOT_COLS
n_rows = math.ceil(len(data_columns) / n_cols)
fig, axes = plt.subplots(
    n_rows, n_cols, figsize=(4.5 * n_cols, 3.5 * n_rows)
)
axes = np.atleast_1d(axes).ravel()

for ax, column in zip(axes, data_columns):
    result = fit_results[column]
    fit_x = result["fit_x"]
    fit_y = result["fit_y"]
    rmse = result["rmse"]

    for embryo in sorted(df["embryo"].unique()):
        sub = df[df["embryo"] == embryo]
        valid = sub[column].notna() & sub["aligned_time"].notna()
        if not valid.any():
            continue
        ax.plot(
            sub.loc[valid, column],
            sub.loc[valid, "aligned_time"],
            marker="o",
            linewidth=0,
            markersize=3,
            alpha=0.45,
            label=f"embryo {embryo}",
        )

    if fit_x is not None:
        ax.plot(fit_x, fit_y, color="black", linewidth=2.5, label="LOESS fit")

    rmse_label = f"{rmse:.2f}" if rmse is not None else "n/a"
    title = f"{column}\n(RMSE = {rmse_label})"
    if column == smallest_column:
        title += " *"
        for spine in ax.spines.values():
            spine.set_edgecolor("green")
            spine.set_linewidth(2.5)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(column)
    ax.set_ylabel("aligned_time")
    ax.grid(True, alpha=0.3)

for ax in axes[len(data_columns) :]:
    ax.set_visible(False)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    title="Embryo",
    bbox_to_anchor=(1.02, 0.5),
    loc="center left",
    fontsize=7,
)
fig.suptitle(
    f"LOESS of aligned_time on length (* = smallest RMSE: {smallest_column})",
    y=1.02,
)
fig.tight_layout()
fig.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight")
plt.show()
