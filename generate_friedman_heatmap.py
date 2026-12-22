from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATION
# ============================================================

INPUT = Path(
    "outputs/statistical_analysis/friedman_nemenyi/"
    "friedman_omnibus_results.csv"
)

OUTPUT = Path(
    "outputs/statistical_analysis/plots/"
    "friedman_omnibus_heatmap.png"
)

DATASET_ORDER = [
    "adult",
    "bank_marketing",
    "breast_cancer",
    "diabetes_readmission",
]

DATASET_LABELS = {
    "adult": "Adult",
    "bank_marketing": "Bank Marketing",
    "breast_cancer": "Breast Cancer",
    "diabetes_readmission": "Diabetes Readmission",
}

METRIC_ORDER = [
    "roc_auc",
    "average_precision",
    "f1",
    "brier_score",
    "log_loss",
]

METRIC_LABELS = {
    "roc_auc": "ROC-AUC",
    "average_precision": "Average Precision",
    "f1": "F1-score",
    "brier_score": "Brier Score",
    "log_loss": "Log Loss",
}

ALPHA = 0.05
DPI = 300

# ============================================================
# LOAD AND VALIDATE
# ============================================================

if not INPUT.exists():
    raise FileNotFoundError(f"Missing input CSV: {INPUT}")

df = pd.read_csv(INPUT)

required_columns = {
    "dataset",
    "metric",
    "n_blocks",
    "n_models",
    "friedman_statistic",
    "p_value",
    "significant",
}

missing = required_columns - set(df.columns)

if missing:
    raise ValueError(f"Missing required columns: {missing}")

df["p_value"] = pd.to_numeric(df["p_value"], errors="raise")

if df["p_value"].isna().any():
    raise ValueError("Missing p-values detected.")

if not df["p_value"].between(0, 1).all():
    raise ValueError("P-values must be between 0 and 1.")

if df.duplicated(["dataset", "metric"]).any():
    raise ValueError("Duplicate dataset-metric combinations detected.")

# Verify significance flags against alpha.
expected_significance = df["p_value"] < ALPHA

if not np.array_equal(
    df["significant"].astype(bool).to_numpy(),
    expected_significance.to_numpy()
):
    raise ValueError(
        "The CSV significance flags do not agree with p < 0.05."
    )

# ============================================================
# BUILD MATRICES
# ============================================================

p_matrix = (
    df.pivot(index="dataset", columns="metric", values="p_value")
    .reindex(index=DATASET_ORDER, columns=METRIC_ORDER)
)

if p_matrix.isna().any().any():
    raise ValueError("Incomplete dataset-metric combinations.")

# Transform p-values for improved visual separation.
# Smaller p-values produce larger -log10(p).
epsilon = np.finfo(float).tiny

heatmap_values = -np.log10(
    np.maximum(p_matrix.to_numpy(dtype=float), epsilon)
)

# ============================================================
# SIGNIFICANCE ANNOTATIONS
# ============================================================

def significance_marker(p):
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return "ns"


# ============================================================
# PLOT
# ============================================================

fig, ax = plt.subplots(figsize=(13, 7.5))

image = ax.imshow(
    heatmap_values,
    aspect="auto",
    cmap="viridis",
    interpolation="nearest",
)

# Axis labels
ax.set_xticks(range(len(METRIC_ORDER)))
ax.set_xticklabels(
    [METRIC_LABELS[m] for m in METRIC_ORDER],
    fontsize=11,
)

ax.set_yticks(range(len(DATASET_ORDER)))
ax.set_yticklabels(
    [DATASET_LABELS[d] for d in DATASET_ORDER],
    fontsize=11,
)

ax.set_xlabel("Evaluation Metric", fontsize=12, labelpad=12)
ax.set_ylabel("Dataset", fontsize=12, labelpad=12)

ax.set_title(
    "Friedman Omnibus Test Results Across Datasets and Metrics",
    fontsize=14,
    fontweight="bold",
    pad=18,
)

# Cell annotations
for i, dataset in enumerate(DATASET_ORDER):
    for j, metric in enumerate(METRIC_ORDER):

        p = p_matrix.loc[dataset, metric]
        statistic = df.loc[
            (df["dataset"] == dataset) &
            (df["metric"] == metric),
            "friedman_statistic"
        ].iloc[0]

        marker = significance_marker(p)

        if p < 0.001:
            p_text = f"{p:.2e}"
        else:
            p_text = f"{p:.4f}"

        annotation = (
            f"{p_text}\n"
            f"{marker}"
        )

        ax.text(
            j,
            i,
            annotation,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="white" if heatmap_values[i, j] > 1.5 else "black",
        )

# Colorbar
cbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.04)

cbar.set_label(
    r"$-\log_{10}(p)$",
    fontsize=11,
    labelpad=12,
)

# Significance reference line
threshold = -np.log10(ALPHA)

cbar.ax.axhline(
    threshold,
    linestyle="--",
    linewidth=1.5,
)

# Grid separators
ax.set_xticks(
    np.arange(-0.5, len(METRIC_ORDER), 1),
    minor=True,
)

ax.set_yticks(
    np.arange(-0.5, len(DATASET_ORDER), 1),
    minor=True,
)

ax.grid(
    which="minor",
    color="white",
    linestyle="-",
    linewidth=2,
)

ax.tick_params(which="minor", bottom=False, left=False)

fig.text(
    0.5,
    0.015,
    "* p < 0.05     ** p < 0.01     *** p < 0.001     ns: not significant",
    ha="center",
    fontsize=10,
)

plt.tight_layout(rect=[0, 0.05, 1, 1])

# Save
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

fig.savefig(
    OUTPUT,
    dpi=DPI,
    bbox_inches="tight",
)

plt.close(fig)

# ============================================================
# REPORT
# ============================================================

print("=" * 65)
print("FRIEDMAN OMNIBUS HEATMAP GENERATED")
print("=" * 65)

print(f"Input:  {INPUT}")
print(f"Output: {OUTPUT}")
print(f"Tests:  {len(df)}")
print(f"Alpha:  {ALPHA}")

print("\nSignificant tests:", int(expected_significance.sum()))
print("Non-significant tests:", int((~expected_significance).sum()))

print("\nNon-significant comparisons:")

for _, row in df.loc[~expected_significance].iterrows():
    print(
        f"  {row['dataset']} | {row['metric']} | "
        f"Friedman statistic={row['friedman_statistic']:.4f} | "
        f"p={row['p_value']:.6f}"
    )

print("\nVerified output:", OUTPUT.exists())
print("=" * 65)
