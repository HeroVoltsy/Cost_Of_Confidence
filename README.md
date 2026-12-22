# The Cost of Confidence

### A Multi-Dimensional Evaluation of Predictive Reliability, Uncertainty, and Explainability in Classical Machine Learning

## 1. Overview

**WAVE (The Cost of Confidence)** is a multi-dimensional empirical research project investigating whether predictive performance alone provides an adequate assessment of classical machine learning reliability.

Traditional machine learning benchmarking frequently emphasizes predictive metrics such as accuracy, precision, recall, F1-score, and ROC-AUC. However, strong predictive performance does not necessarily imply reliable confidence estimates, stable behavior under perturbations, robust generalization, or interpretable model decisions.

WAVE addresses this evaluation gap by examining classical machine learning models across multiple dimensions:

- Predictive performance
- Statistical uncertainty and comparative inference
- Confidence and selective prediction
- Robustness and stress testing
- Model explainability and feature attribution
- Explanation and feature-importance analysis
- Multi-objective optimization and Pareto efficiency
- Information destruction and feature dependency

The project adopts a reproducible, multi-dataset experimental framework to investigate the trade-offs between predictive capability, confidence, robustness, and interpretability.

## 2. Research Objectives

The primary objective is to establish a more comprehensive empirical evaluation framework for classical machine learning models.

Specific objectives include:

1. Benchmark classical machine learning algorithms across heterogeneous classification datasets.
2. Evaluate discrimination, classification performance, and probabilistic prediction quality.
3. Investigate relationships between model confidence and prediction errors.
4. Examine selective prediction through risk–coverage analysis.
5. Evaluate model sensitivity to controlled perturbations, including noise, missingness, and categorical alterations.
6. Investigate feature contributions through model-specific importance measures and SHAP.
7. Compare models using statistical inference and uncertainty estimation.
8. Examine trade-offs between competing evaluation objectives through Pareto analysis.
9. Investigate information dependence through information destruction and feature dependency experiments.
10. Assess the limitations of relying exclusively on conventional predictive performance metrics.

## 3. Research Questions

WAVE is organized around the following research questions:

**RQ1 — Predictive Performance:** How do classical machine learning algorithms compare across heterogeneous classification datasets?

**RQ2 — Confidence and Reliability:** Does higher predictive confidence consistently correspond to lower prediction error?

**RQ3 — Selective Prediction:** Can selective prediction reduce error rates by allowing models to abstain from uncertain predictions, and what coverage trade-offs result?

**RQ4 — Robustness:** How sensitive are classical machine learning models to controlled perturbations of their input data?

**RQ5 — Explainability:** How do model-specific feature attribution methods characterize predictive behavior, and how consistent are these explanations?

**RQ6 — Statistical Differences:** Are observed differences between benchmark models supported by statistical evidence and uncertainty estimates?

**RQ7 — Multi-Objective Evaluation:** Which models represent non-dominated trade-offs across predictive performance and other evaluation objectives?

**RQ8 — Information Dependence:** How does predictive behavior change when informative input information or feature relationships are disrupted?

## 4. Datasets

The experimental framework uses four binary classification datasets.

| Dataset | Observations | Features | Positive-class prevalence |
|---|---:|---:|---:|
| Adult Census Income | 48,842 | 14 | 23.93% |
| Wisconsin Diagnostic Breast Cancer | 569 | 30 | 36.84% |
| Diabetes 130-US Hospitals | 101,766 | 47 | 11.55% |
| Bank Marketing | 45,211 | 16 | 11.70% |

### 4.1 Adult Census Income

A demographic and socioeconomic classification dataset used to predict income category. It provides mixed numerical and categorical predictors.

### 4.2 Wisconsin Diagnostic Breast Cancer

A diagnostic classification dataset containing numerical measurements derived from breast mass characteristics. Its relatively small sample size requires cautious interpretation of evaluation results.

### 4.3 Diabetes 130-US Hospitals

A hospital encounter dataset used to investigate diabetes-related readmission classification. Its repeated-patient structure introduces important considerations for data partitioning and potential information leakage.

### 4.4 Bank Marketing

A marketing classification dataset used to predict whether a client subscribes to a term deposit. Its imbalanced target distribution makes precision, recall, F1-score, and average precision particularly relevant.

## 5. Machine Learning Models

The primary benchmark includes six classical machine learning algorithms:

| Model | General approach |
|---|---|
| Logistic Regression | Linear probabilistic classification |
| Extra Trees | Randomized ensemble of decision trees |
| Random Forest | Bootstrap-based tree ensemble |
| XGBoost | Gradient-boosted decision trees |
| LightGBM | Histogram-based gradient boosting |
| CatBoost | Gradient boosting with categorical-feature support |

The benchmark combines linear and nonlinear approaches to investigate differences in predictive behavior across datasets with varying feature structures.

## 6. Experimental Methodology

### 6.1 Data Preparation and Exploratory Analysis

The project examines dataset dimensions, target distributions, feature distributions, missing values, duplicates, categorical variables, correlations, and structural characteristics.

Data preparation is performed with attention to:
- Feature and target separation.
- Categorical and numerical feature handling.
- Missing-value treatment.
- Duplicate-record inspection.
- Dataset-specific preprocessing requirements.
- Potential leakage from repeated observations.

Exploratory analysis is descriptive and does not establish causal relationships.

### 6.2 Experimental Partitioning

The primary benchmark uses an 80:20 stratified training–testing partition with random state 42.

The main evaluation threshold is 0.5.

Repeated cross-validation is also used for comparative evaluation. Fold dependence is considered when interpreting statistical inference.

For the diabetes dataset, patient-level grouping is an important validation requirement because multiple encounters may belong to the same individual.

### 6.3 Predictive Performance Evaluation

Models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision
- Brier score
- Log loss

These metrics capture different aspects of predictive performance. In particular, discrimination and probabilistic prediction quality are not interchangeable.

### 6.4 Statistical Uncertainty and Comparative Inference

The statistical evaluation includes:
- Bootstrap confidence intervals.
- Paired bootstrap comparisons.
- Corrected repeated cross-validation comparisons.
- Friedman omnibus testing.
- Nemenyi post-hoc comparisons.
- Wilcoxon signed-rank testing with Holm correction.
- McNemar comparisons.
- Quantile regression analysis.
- Confidence-stratified error analysis.
- Effect-size estimation.

Statistical results are interpreted with consideration for sample size, repeated-measure dependence, multiple comparisons, and the limitations of the underlying tests.

### 6.5 Confidence and Selective Prediction

WAVE investigates whether prediction confidence provides useful information about model errors.

The analysis includes confidence–error association and risk–coverage evaluation.

Risk–coverage analysis examines how prediction risk changes as the model abstains from increasingly uncertain predictions.

This evaluates the practical trade-off between prediction coverage and error reduction.

Importantly, confidence–error association is not equivalent to probability calibration.

### 6.6 Robustness and Stress Testing

Controlled perturbation experiments investigate model sensitivity to:

- Numerical noise.
- Missing input values.
- Categorical feature perturbations.
- Combined input perturbations.

These experiments examine performance degradation under predefined synthetic conditions.

They should not be interpreted as direct evidence of robustness against every real-world distribution shift.

### 6.7 Explainability and Feature Attribution

The explainability component examines feature contributions using:

- Model-specific feature importance.
- Mutual information.
- Random Forest-based importance.
- XGBoost-based feature ranking.
- SHAP feature attribution.
- SHAP summary and feature-importance visualizations.

The project also investigates teacher–student surrogate models to evaluate how accurately a simpler model approximates the predictive behavior of a more complex teacher.

Surrogate fidelity is treated as agreement with the teacher, not proof of predictive correctness, causal validity, or explanation correctness.

### 6.8 Impossibility Testing

The project includes two complementary diagnostic experiments:

**Information Destruction**

Examines model behavior when informative input information is deliberately disrupted or removed.

**Feature Dependency**

Examines predictive behavior under controlled disruptions to feature relationships.

These experiments investigate the dependence of predictive behavior on available information and input structure. They do not establish universal impossibility results or causal relationships.

### 6.9 Multi-Objective Evaluation

Pareto analysis investigates trade-offs among selected predictive objectives.

A model is considered Pareto-optimal when no other evaluated model improves one selected objective without worsening at least one other objective.

Pareto optimality is conditional on the objectives, evaluation data, and models included in the comparison. It does not establish a universally superior model.

## 7. Project Structure

The repository organizes datasets, experiments, statistical outputs, visualizations, and manuscript materials.

```text
WAVE/
│
├── data/
│   └── raw/
│       ├── adult/
│       ├── breast_cancer/
│       ├── diabetes_readmission/
│       └── bank_marketing/
│
├── outputs/
│   │
│   ├── eda/
│   │   └── plots/
│   │       └── ols_diagnostics/
│   │
│   ├── feature_engineering/
│   │   └── mi_rfr_xgb/
│   │       └── plots/
│   │
│   ├── model_benchmarking/
│   │   ├── feature_importance/
│   │   ├── pareto_analysis/
│   │   ├── plots/
│   │   └── predictions/
│   │
│   ├── statistical_analysis/
│   │   └── impossibility_testing/
│   │
│   ├── selective_prediction/
│   │
│   ├── stress_testing/
│   │
│   └── explainability/
│       ├── shap_analysis/
│       │   └── plots/
│       └── subgroup_fairness/
│           └── plots/
│
├── appendix/
│   ├── generate_appendix.py
│   └── additional_plots.tex
│
├── WAVE_Cost_of_Confidence_Manuscript.tex
├── README.md
└── requirements.txt
```

*Note: This is a high-level representation of the experimental directory structure; individual scripts and additional output files may exist.*

## 8. Outputs and Visualizations

The project generates experimental outputs intended to support reproducibility and manuscript reporting.

### Predictive Benchmarking
- Combined ROC curves.
- Individual ROC curves.
- Precision–Recall curves.
- Confusion matrices.
- Accuracy, F1, ROC-AUC, and average-precision comparisons.

### Statistical Analysis
- Bootstrap confidence intervals.
- Pairwise model comparisons.
- Corrected repeated-CV results.
- Friedman and post-hoc statistical results.
- McNemar comparisons.
- Quantile regression results.

### Confidence and Selective Prediction
- Risk–coverage curves.
- Confidence-stratified error results.
- Confidence-related statistical summaries.

### Robustness
- Combined stress-test visualizations.
- Noise perturbation results.
- Missingness perturbation results.
- Categorical perturbation results.

### Explainability
- SHAP bar plots.
- SHAP beeswarm plots.
- Model-specific feature importance.
- Teacher–student surrogate results.

### Impossibility Testing
- Information destruction visualizations.
- Feature dependency visualizations.

### Multi-Objective Analysis
- Dataset-specific Pareto frontier visualizations.

## 9. Reproducibility

Reproducibility is a central consideration in WAVE.

The project uses controlled experimental configurations, fixed random seeds where applicable, structured output directories, and saved result artifacts.

The main benchmark uses random state 42 and a predefined 80:20 stratified partition.

For reproducible execution, the following should be preserved:

1. Original dataset versions and their provenance.
2. Preprocessing configurations.
3. Training and testing partition definitions.
4. Model hyperparameters.
5. Random seeds.
6. Cross-validation configurations.
7. Evaluation thresholds.
8. Statistical test configurations.
9. Prediction outputs.
10. Generated figures and result tables.
11. Python and dependency versions.
12. Hardware and execution environment information.

Saved predictions and intermediate outputs should be retained where possible to support independent verification of reported metrics.

## 10. Research Limitations

Several limitations must be considered when interpreting the results.

- Four datasets cannot represent every real-world classification problem.
- Dataset-specific characteristics limit direct comparisons of raw metric values across domains.
- Small test samples, particularly for breast cancer, can produce uncertain estimates.
- Class imbalance can make threshold-dependent metrics sensitive to the decision threshold.
- Repeated cross-validation estimates are dependent and require appropriate statistical treatment.
- Controlled synthetic perturbations do not reproduce every real-world distribution shift.
- SHAP and feature importance describe model behavior rather than causal effects.
- Teacher–student fidelity does not independently establish predictive validity.
- Subgroup fairness results require separate implementation and validation before supporting fairness claims.
- Pareto-optimality depends on the selected objectives and evaluated model set.
- Information destruction and feature dependency experiments provide controlled diagnostic evidence rather than universal impossibility proofs.

## 11. Research Contribution

WAVE contributes an empirical framework for evaluating classical machine learning beyond conventional predictive performance.

Rather than treating accuracy or discrimination as sufficient indicators of reliability, the project examines how predictive performance interacts with uncertainty, confidence, selective prediction, robustness, explainability, statistical evidence, and multi-objective trade-offs.

Its central premise is that the value of a predictive model should be assessed not only through the correctness of its predictions, but also through the conditions under which those predictions remain useful, interpretable, and dependable.

## 12. Manuscript

The accompanying research manuscript is:

**WAVE: The Cost of Confidence — A Multi-Dimensional Evaluation of Predictive Reliability, Uncertainty, and Explainability in Classical Machine Learning.**

The manuscript documents the research motivation, related literature, experimental methodology, empirical results, discussion, limitations, and supplementary experimental visualizations.

## 13. Citation and Attribution

Please cite the original dataset sources and relevant software libraries when reproducing or extending the experiments.

A formal citation for WAVE should be added once the manuscript has an established publication or preprint record.

## 14. Project Status

WAVE is an empirical research project with an implemented multi-dataset benchmark and a collection of supplementary analyses.

The scope of the project is to investigate predictive reliability through complementary experimental dimensions, while explicitly distinguishing measured evidence from broader claims about trustworthiness, causality, or generalization.

---

**WAVE — The Cost of Confidence**

*Predictive performance tells us how well a model predicts. Reliability requires asking what happens when confidence, information, and conditions change.*
