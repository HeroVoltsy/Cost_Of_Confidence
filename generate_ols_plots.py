
#!/usr/bin/env python3
"""
WAVE: The Cost of Confidence
OLS Diagnostic Visualization Pipeline

Inputs:
    outputs/ols_diagnostics_corrected/
        ols_summary.csv
        vif_results.csv
        residual_diagnostics.csv
        influence_results.csv
        hc3_coefficients.csv
        rank_diagnostics.csv

Outputs:
    outputs/eda/plots/ols_diagnostics/

Notes:
    - Automatically detects common column-name variants.
    - Produces dataset-specific plots when dataset identifiers exist.
    - Does not fabricate observation-level residual plots from summaries.
    - Records skipped plots and column mappings in a manifest.
"""

from pathlib import Path
import re
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(".")
INPUT_DIR = ROOT / "outputs" / "ols_diagnostics_corrected"
OUTPUT_DIR = ROOT / "outputs" / "eda" / "plots" / "ols_diagnostics"

DATASETS = [
    "adult",
    "breast_cancer",
    "diabetes_readmission",
    "bank_marketing",
]

FILES = {
    "ols_summary": "ols_summary.csv",
    "vif": "vif_results.csv",
    "residual": "residual_diagnostics.csv",
    "influence": "influence_results.csv",
    "hc3": "hc3_coefficients.csv",
    "rank": "rank_diagnostics.csv",
}

DPI = 300
TOP_N = 20
FIGSIZE = (10, 6)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.figsize": FIGSIZE,
    "figure.dpi": 120,
    "savefig.dpi": DPI,
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.autolayout": True,
})


# ============================================================
# HELPERS
# ============================================================

manifest = {
    "input_directory": str(INPUT_DIR),
    "output_directory": str(OUTPUT_DIR),
    "generated": [],
    "skipped": [],
    "columns": {},
}


def normalize(value):
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def load_csv(key):
    path = INPUT_DIR / FILES[key]

    if not path.exists():
        manifest["skipped"].append({
            "file": str(path),
            "reason": "File not found",
        })
        print(f"[SKIP] Missing: {path}")
        return None

    try:
        df = pd.read_csv(path)
        df.columns = [str(c).strip() for c in df.columns]
        print(f"[LOAD] {path} | shape={df.shape}")
        return df

    except Exception as exc:
        manifest["skipped"].append({
            "file": str(path),
            "reason": str(exc),
        })
        print(f"[ERROR] {path}: {exc}")
        return None


def find_col(df, candidates):
    normalized = {normalize(c): c for c in df.columns}

    for candidate in candidates:
        key = normalize(candidate)
        if key in normalized:
            return normalized[key]

    # Conservative partial matching.
    for candidate in candidates:
        key = normalize(candidate)
        for normalized_name, original in normalized.items():
            if key and (
                normalized_name.startswith(key)
                or normalized_name.endswith(key)
            ):
                return original

    return None


def dataset_column(df):
    return find_col(
        df,
        ["dataset", "dataset_name", "data", "source_dataset"]
    )


def safe_filename(value):
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value)).strip("_").lower()


def save_figure(fig, filename, description):
    path = OUTPUT_DIR / filename
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

    manifest["generated"].append({
        "file": str(path),
        "description": description,
    })

    print(f"[SAVE] {path}")


def numeric_columns(df):
    return df.select_dtypes(include=np.number).columns.tolist()


def group_datasets(df):
    col = dataset_column(df)

    if col is None:
        return {"all": df}

    result = {}

    for name, group in df.groupby(col, dropna=False):
        name = str(name)

        # Remove additional benchmark variants.
        if "additional" in name.lower():
            continue

        result[name] = group.copy()

    return result


def dataset_label(name):
    labels = {
        "adult": "Adult",
        "breast_cancer": "Breast Cancer",
        "diabetes_readmission": "Diabetes Readmission",
        "bank_marketing": "Bank Marketing",
    }
    return labels.get(normalize(name), str(name).replace("_", " ").title())


def bar_plot(df, x, y, title, ylabel, filename,
             horizontal=False, color_metric=False):
    if x is None or y is None:
        return False

    plot_df = df[[x, y]].copy()
    plot_df[y] = pd.to_numeric(plot_df[y], errors="coerce")
    plot_df = plot_df.dropna(subset=[y])

    if plot_df.empty:
        return False

    plot_df = plot_df.sort_values(y, ascending=not horizontal)

    if horizontal:
        plot_df = plot_df.tail(TOP_N)

    fig, ax = plt.subplots(figsize=FIGSIZE)

    if horizontal:
        ax.barh(
            plot_df[x].astype(str),
            plot_df[y],
        )
        ax.set_xlabel(ylabel)
        ax.set_ylabel("Variable")
    else:
        ax.bar(
            plot_df[x].astype(str),
            plot_df[y],
        )
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=45)

    ax.set_title(title)
    ax.grid(axis="x" if horizontal else "y", alpha=0.2)

    save_figure(fig, filename, title)
    return True


# ============================================================
# 1. OLS SUMMARY
# ============================================================

def plot_ols_summary(df):
    if df is None or df.empty:
        return

    groups = group_datasets(df)

    preferred_metrics = [
        "r_squared",
        "adj_r_squared",
        "adjusted_r_squared",
        "f_statistic",
        "condition_number",
        "n_observations",
    ]

    for dataset, group in groups.items():
        group = group.copy()
        metrics = []

        for metric in preferred_metrics:
            col = find_col(group, [metric])

            if col and pd.to_numeric(
                group[col], errors="coerce"
            ).notna().any():
                metrics.append(col)

        if not metrics:
            metrics = numeric_columns(group)

        if not metrics:
            continue

        values = []

        for col in metrics:
            numeric = pd.to_numeric(group[col], errors="coerce").dropna()
            if not numeric.empty:
                values.append((col, numeric.iloc[0]))

        if not values:
            continue

        fig, ax = plt.subplots(figsize=(10, 5))

        labels = [v[0].replace("_", " ") for v in values]
        numbers = [v[1] for v in values]

        ax.barh(labels, numbers)
        ax.set_title(
            f"OLS Model Summary — {dataset_label(dataset)}"
        )
        ax.set_xlabel("Reported value")
        ax.grid(axis="x", alpha=0.2)

        save_figure(
            fig,
            f"{safe_filename(dataset)}_ols_model_summary.png",
            "OLS model summary",
        )


# ============================================================
# 2. VARIANCE INFLATION FACTORS
# ============================================================

def plot_vif(df):
    if df is None or df.empty:
        return

    variable_col = find_col(
        df,
        ["feature", "variable", "predictor", "term", "column"]
    )
    vif_col = find_col(
        df,
        ["vif", "variance_inflation_factor", "vif_value"]
    )

    if variable_col is None or vif_col is None:
        print("[SKIP] VIF: Could not identify variable and VIF columns.")
        print("       Available:", df.columns.tolist())
        return

    for dataset, group in group_datasets(df).items():
        group = group.copy()
        group[vif_col] = pd.to_numeric(
            group[vif_col], errors="coerce"
        )
        group = group.dropna(subset=[vif_col])

        group = group.replace([np.inf, -np.inf], np.nan)
        group = group.dropna(subset=[vif_col])

        group = group.sort_values(
            vif_col, ascending=True
        ).tail(TOP_N)

        if group.empty:
            continue

        fig, ax = plt.subplots(figsize=(10, 7))

        ax.barh(
            group[variable_col].astype(str),
            group[vif_col],
        )

        ax.axvline(
            5,
            linestyle="--",
            linewidth=1,
            label="VIF = 5",
        )
        ax.axvline(
            10,
            linestyle=":",
            linewidth=1,
            label="VIF = 10",
        )

        ax.set_title(
            f"Variance Inflation Factors — {dataset_label(dataset)}"
        )
        ax.set_xlabel("VIF")
        ax.set_ylabel("Predictor")
        ax.legend()
        ax.grid(axis="x", alpha=0.2)

        save_figure(
            fig,
            f"{safe_filename(dataset)}_vif_diagnostics.png",
            "VIF multicollinearity diagnostics",
        )


# ============================================================
# 3. RESIDUAL / HETEROSCEDASTICITY SUMMARY
# ============================================================

def plot_residual_diagnostics(df):
    if df is None or df.empty:
        return

    numeric = numeric_columns(df)

    if not numeric:
        return

    dataset_col = dataset_column(df)

    # Identify likely test statistics and p-values.
    p_cols = [
        c for c in numeric
        if "p_value" in normalize(c)
        or normalize(c).endswith("_p")
    ]

    stat_cols = [
        c for c in numeric
        if any(
            token in normalize(c)
            for token in ["statistic", "stat", "jb", "breusch", "shapiro"]
        )
        and c not in p_cols
    ]

    selected = p_cols + stat_cols

    if not selected:
        selected = numeric

    for metric in selected:
        plot_df = df.copy()
        plot_df[metric] = pd.to_numeric(
            plot_df[metric], errors="coerce"
        )

        if dataset_col:
            plot_df = plot_df.groupby(
                dataset_col, as_index=False
            )[metric].mean()

            x = dataset_col
        else:
            x = find_col(
                plot_df,
                ["test", "diagnostic", "metric", "name"]
            )

        if x is None:
            continue

        plot_df = plot_df.dropna(subset=[metric])

        if plot_df.empty:
            continue

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.bar(
            plot_df[x].astype(str),
            plot_df[metric],
        )

        if "p_value" in normalize(metric) or normalize(metric).endswith("_p"):
            ax.axhline(
                0.05,
                linestyle="--",
                linewidth=1,
                label="p = 0.05",
            )
            ax.set_ylabel("p-value")
            ax.legend()
        else:
            ax.set_ylabel(metric.replace("_", " ").title())

        ax.set_title(
            f"Residual Diagnostic: {metric.replace('_', ' ').title()}"
        )
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.2)

        save_figure(
            fig,
            f"residual_{safe_filename(metric)}.png",
            f"Residual diagnostic metric: {metric}",
        )


# ============================================================
# 4. INFLUENCE DIAGNOSTICS
# ============================================================

def plot_influence(df):
    if df is None or df.empty:
        return

    numeric = numeric_columns(df)
    dataset_col = dataset_column(df)

    metric_candidates = [
        "cooks_distance",
        "cooks_d",
        "cook_distance",
        "leverage",
        "hat_value",
        "studentized_residual",
        "standardized_residual",
    ]

    metrics = []

    for candidate in metric_candidates:
        col = find_col(df, [candidate])
        if col and col not in metrics:
            metrics.append(col)

    if not metrics:
        metrics = [
            c for c in numeric
            if any(
                term in normalize(c)
                for term in ["cook", "leverage", "student", "hat"]
            )
        ]

    if not metrics:
        print("[SKIP] Influence: No recognizable influence metrics.")
        print("       Available:", df.columns.tolist())
        return

    for metric in metrics:
        for dataset, group in group_datasets(df).items():
            values = pd.to_numeric(
                group[metric], errors="coerce"
            ).replace([np.inf, -np.inf], np.nan).dropna()

            if values.empty:
                continue

            values = values.sort_values(ascending=False).head(100)

            fig, ax = plt.subplots(figsize=(10, 5))

            ax.scatter(
                np.arange(len(values)),
                values.values,
                s=22,
            )

            ax.set_title(
                f"{metric.replace('_', ' ').title()} — "
                f"{dataset_label(dataset)}"
            )
            ax.set_xlabel("Observations (sorted by metric)")
            ax.set_ylabel(metric.replace("_", " ").title())
            ax.grid(alpha=0.2)

            if "cook" in normalize(metric):
                ax.axhline(
                    4 / max(len(group), 1),
                    linestyle="--",
                    label="4/n reference",
                )
                ax.legend()

            save_figure(
                fig,
                f"{safe_filename(dataset)}_{safe_filename(metric)}.png",
                f"Influence diagnostic: {metric}",
            )


# ============================================================
# 5. HC3-ROBUST COEFFICIENTS
# ============================================================

def plot_hc3(df):
    if df is None or df.empty:
        return

    term_col = find_col(
        df,
        ["term", "feature", "variable", "predictor", "coefficient_name"]
    )
    coef_col = find_col(
        df,
        ["coef", "coefficient", "estimate", "beta"]
    )
    low_col = find_col(
        df,
        ["ci_lower", "lower_ci", "conf_low", "lower", "ci_low"]
    )
    high_col = find_col(
        df,
        ["ci_upper", "upper_ci", "conf_high", "upper", "ci_high"]
    )
    se_col = find_col(
        df,
        ["hc3_se", "robust_se", "std_err", "standard_error"]
    )

    if term_col is None or coef_col is None:
        print("[SKIP] HC3: Missing term or coefficient columns.")
        print("       Available:", df.columns.tolist())
        return

    for dataset, group in group_datasets(df).items():
        group = group.copy()
        group[coef_col] = pd.to_numeric(
            group[coef_col], errors="coerce"
        )
        group = group.dropna(subset=[coef_col])

        if low_col and high_col:
            lower = pd.to_numeric(
                group[low_col], errors="coerce"
            )
            upper = pd.to_numeric(
                group[high_col], errors="coerce"
            )
        elif se_col:
            se = pd.to_numeric(
                group[se_col], errors="coerce"
            )
            lower = group[coef_col] - 1.96 * se
            upper = group[coef_col] + 1.96 * se
        else:
            print(
                f"[SKIP] HC3 CI unavailable for {dataset_label(dataset)}"
            )
            continue

        group["_lower"] = lower
        group["_upper"] = upper
        group = group.dropna(subset=["_lower", "_upper"])

        group["_abs_coef"] = group[coef_col].abs()
        group = group.sort_values(
            "_abs_coef", ascending=True
        ).tail(TOP_N)

        if group.empty:
            continue

        fig, ax = plt.subplots(figsize=(10, 7))

        errors = np.vstack([
            group[coef_col] - group["_lower"],
            group["_upper"] - group[coef_col],
        ])

        ax.errorbar(
            group[coef_col],
            group[term_col].astype(str),
            xerr=errors,
            fmt="o",
            capsize=3,
        )

        ax.axvline(0, linestyle="--", linewidth=1)
        ax.set_title(
            f"HC3-Robust Coefficient Estimates — "
            f"{dataset_label(dataset)}"
        )
        ax.set_xlabel("Coefficient estimate with 95% CI")
        ax.set_ylabel("Predictor")
        ax.grid(axis="x", alpha=0.2)

        save_figure(
            fig,
            f"{safe_filename(dataset)}_hc3_coefficients.png",
            "HC3 robust coefficient estimates",
        )


# ============================================================
# 6. RANK AND CONDITIONING DIAGNOSTICS
# ============================================================

def plot_rank_diagnostics(df):
    if df is None or df.empty:
        return

    numeric = numeric_columns(df)
    dataset_col = dataset_column(df)

    preferred = [
        c for c in numeric
        if any(
            token in normalize(c)
            for token in [
                "rank",
                "condition",
                "singular",
                "dependent",
                "deficient",
                "tolerance",
            ]
        )
    ]

    if not preferred:
        print("[SKIP] Rank diagnostics: No recognized numeric metrics.")
        print("       Available:", df.columns.tolist())
        return

    for metric in preferred:
        plot_df = df.copy()
        plot_df[metric] = pd.to_numeric(
            plot_df[metric], errors="coerce"
        )
        plot_df = plot_df.dropna(subset=[metric])

        if plot_df.empty:
            continue

        x = dataset_col or find_col(
            plot_df,
            ["metric", "diagnostic", "name", "type"]
        )

        if x is None:
            x = plot_df.index.astype(str)
            plot_df = plot_df.copy()
            plot_df["_index"] = x
            x = "_index"

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.bar(
            plot_df[x].astype(str),
            plot_df[metric],
        )

        ax.set_title(
            f"Rank Diagnostic: {metric.replace('_', ' ').title()}"
        )
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.2)

        save_figure(
            fig,
            f"rank_{safe_filename(metric)}.png",
            f"Rank diagnostic: {metric}",
        )


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 72)
    print("WAVE | OLS DIAGNOSTIC VISUALIZATION")
    print("=" * 72)

    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Input directory does not exist: {INPUT_DIR}"
        )

    data = {
        key: load_csv(key)
        for key in FILES
    }

    plot_ols_summary(data["ols_summary"])
    plot_vif(data["vif"])
    plot_residual_diagnostics(data["residual"])
    plot_influence(data["influence"])
    plot_hc3(data["hc3"])
    plot_rank_diagnostics(data["rank"])

    manifest_path = OUTPUT_DIR / "ols_plot_manifest.json"

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "=" * 72)
    print("GENERATION COMPLETE")
    print("=" * 72)
    print(f"Generated: {len(manifest['generated'])}")
    print(f"Skipped:   {len(manifest['skipped'])}")
    print(f"Output:    {OUTPUT_DIR.resolve()}")
    print(f"Manifest:  {manifest_path.resolve()}")


if __name__ == "__main__":
    main()
