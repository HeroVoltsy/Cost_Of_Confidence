from pathlib import Path
import re

ROOT = Path(".")
OUT = ROOT / "appendix" / "additional_plots.tex"

# Representative SHAP beeswarm figures already used in the main paper.
MAIN_PAPER_SHAP = {
    "adult_xgboost_shap_beeswarm.png",
    "breast_cancer_catboost_shap_beeswarm.png",
    "diabetes_readmission_lightgbm_shap_beeswarm.png",
    "bank_marketing_xgboost_shap_beeswarm.png",
}

GROUPS = [
    {
        "title": "Supplementary Predictive Performance",
        "description": (
            "This section presents model-level predictive performance "
            "visualizations across the four datasets. Individual receiver "
            "operating characteristic curves, precision--recall curves, "
            "confusion matrices, and supplementary metric comparisons are "
            "provided to document differences in classifier behaviour."
        ),
        "patterns": [
            "outputs/model_benchmarking/plots/*_roc.png",
            "outputs/model_benchmarking/plots/*_pr.png",
            "outputs/model_benchmarking/plots/*_confusion_matrix.png",
            "outputs/model_benchmarking/plots/*_accuracy_comparison.png",
            "outputs/model_benchmarking/plots/*_f1_comparison.png",
            "outputs/model_benchmarking/plots/*_roc_auc_comparison.png",
        ],
    },
    {
        "title": "Supplementary Feature-Importance Analysis",
        "description": (
            "These figures provide additional model-specific feature "
            "importance results. They illustrate differences in predictor "
            "rankings across datasets and learning algorithms. Feature "
            "importance is model-dependent and does not establish causal "
            "influence."
        ),
        "patterns": [
            "outputs/model_benchmarking/feature_importance/*.png",
            "outputs/feature_engineering/mi_rfr_xgb/plots/*.png",
        ],
    },
    {
        "title": "Supplementary SHAP Explanations",
        "description": (
            "The following figures extend the SHAP analyses reported in "
            "the main manuscript. Both global importance summaries and "
            "observation-level attribution distributions are included "
            "where available. These explanations describe model behaviour "
            "under the selected attribution procedure and should not be "
            "interpreted as causal effects."
        ),
        "patterns": [
            "outputs/explainability/shap_analysis/plots/*_shap_bar.png",
            "outputs/explainability/shap_analysis/plots/*_shap_beeswarm.png",
        ],
    },
    {
        "title": "Noise and Missingness Perturbations",
        "description": (
            "This section presents supplementary sensitivity analyses "
            "under controlled noise and missingness perturbations. "
            "The figures characterize model responses to the implemented "
            "input degradation conditions and do not establish "
            "generalization to arbitrary real-world distribution shifts."
        ),
        "patterns": [
            "outputs/stress_testing/*_noise_stress.png",
            "outputs/stress_testing/*_missingness_stress.png",
        ],
    },
    {
        "title": "Categorical Perturbation Experiments",
        "description": (
            "These visualizations document classifier sensitivity to "
            "controlled changes in categorical input information. "
            "The results are specific to the implemented perturbation "
            "procedures and severity conditions."
        ),
        "patterns": [
            "outputs/stress_testing/*_categorical_stress.png",
        ],
    },
    {
        "title": "Information Destruction and Feature Dependency",
        "description": (
            "These experiments examine changes in model behaviour when "
            "predictive information is removed or feature dependencies "
            "are disrupted. They provide supplementary evidence about "
            "sensitivity to input information and structure, without "
            "independently establishing causal relationships."
        ),
        "patterns": [
            "outputs/statistical_analysis/impossibility_testing/*.png",
        ],
    },
    {
        "title": "Exploratory Data Analysis and OLS Diagnostics",
        "description": (
            "The following figures supplement the exploratory data "
            "analysis and linear probability model diagnostics. They "
            "include model summaries, multicollinearity diagnostics, "
            "residual-test summaries, influence and leverage summaries, "
            "and effective-rank assessments. These diagnostics concern "
            "the fitted linear models and should not be interpreted as "
            "assumptions or diagnostics for every classifier."
        ),
        "patterns": [
            "outputs/eda/plots/ols_diagnostics/*.png",
        ],
    },
]

def latex_escape(text):
    replacements = {
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
    }
    return "".join(replacements.get(c, c) for c in text)

def figure_title(path):
    name = path.stem
    name = re.sub(r"^(adult|bank_marketing|breast_cancer|diabetes_readmission)_", "", name)
    name = name.replace("_", " ").replace("-", " ")
    return name.title()

def dataset_name(path):
    name = path.stem
    for key, label in {
        "adult": "Adult",
        "bank_marketing": "Bank Marketing",
        "breast_cancer": "Breast Cancer",
        "diabetes_readmission": "Diabetes Readmission",
    }.items():
        if name.startswith(key + "_"):
            return label
    return None

def make_caption(path):
    dataset = dataset_name(path)
    title = figure_title(path)
    if dataset:
        return f"{dataset}: {title}"
    return title

def collect(patterns):
    found = set()
    for pattern in patterns:
        found.update(ROOT.glob(pattern))

    files = sorted(p for p in found if p.is_file())

    # Exclude representative SHAP figures already used in the main paper.
    files = [
        p for p in files
        if p.name not in MAIN_PAPER_SHAP
    ]

    return files

lines = [
    r"\section{Additional Experimental Visualizations}",
    r"\label{app:additional_visualizations}",
    "",
    "This appendix provides an expanded visual record of the "
    "experiments conducted in WAVE. The figures supplement the "
    "principal results and provide additional detail concerning "
    "predictive performance, feature attribution, controlled "
    "perturbations, and statistical diagnostics.",
    "",
]

total = 0

for group_index, group in enumerate(GROUPS, start=1):
    files = collect(group["patterns"])

    if not files:
        print(f"[SKIP] {group['title']}: no matching plots")
        continue

    lines += [
        rf"\subsection{{{group['title']}}}",
        "",
        group["description"],
        "",
    ]

    # Two plots per figure environment.
    for start in range(0, len(files), 2):
        pair = files[start:start + 2]

        lines += [
            r"\begin{figure}[p]",
            r"    \centering",
        ]

        for path in pair:
            relative = path.as_posix()
            caption = latex_escape(make_caption(path))
            safe_label = re.sub(r"[^a-zA-Z0-9]+", "_", relative).strip("_").lower()

            lines += [
                r"    \begin{subfigure}{0.48\textwidth}",
                r"        \centering",
                rf"        \includegraphics[width=\linewidth]{{{relative}}}",
                rf"        \caption{{{caption}}}",
                rf"        \label{{fig:app_{safe_label}}}",
                r"    \end{subfigure}",
            ]

        lines += [
            r"    \caption{Supplementary experimental results: "
            + latex_escape(group["title"]) + ".}",
            rf"    \label{{fig:app_group_{group_index}_{start // 2 + 1}}}",
            r"\end{figure}",
            "",
        ]

        total += len(pair)

    lines.append(r"\clearpage")
    lines.append("")

OUT.write_text("\n".join(lines), encoding="utf-8")

print("=" * 65)
print("WAVE APPENDIX GENERATION")
print("=" * 65)

for group in GROUPS:
    files = collect(group["patterns"])
    print(f"{group['title']:<48} {len(files):>3} plots")

print("-" * 65)
print(f"TOTAL INCLUDED: {total} plots")
print(f"OUTPUT: {OUT}")
print("=" * 65)
