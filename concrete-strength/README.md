# Concrete Mix Strength Predictor

This project studies whether concrete ingredient quantities and curing age can help estimate laboratory compressive strength. A site engineer can explore mix proportions and see an indicative screen against a chosen grade benchmark. The model is an educational decision-support demonstration. Concrete acceptance, mix design and safety decisions require the project specification, appropriate testing and qualified engineering judgment.

## Results at a glance

The selected XGBoost pipeline achieved **5.38 MPa RMSE**, **3.63 MPa MAE** and **0.911 R²** on 215 held-out laboratory observations. The split held out entire exact ingredient mixes, including all their curing ages. Training used 815 observations. These figures describe one fixed split of this dataset, not a guarantee for field concrete.

| Model | Training CV stage | RMSE (MPa) | Fold SD (MPa) | MAE (MPa) | R² |
|---|---|---:|---:|---:|---:|
| Mean baseline | Baseline | 16.373 | 0.884 | 13.165 | -0.025 |
| Ridge | Initial | 7.042 | 0.493 | 5.568 | 0.810 |
| Random Forest | Initial | 5.783 | 0.858 | 4.088 | 0.872 |
| XGBoost | Initial | 5.653 | 0.983 | 4.109 | 0.877 |
| LightGBM | Initial | 5.600 | 0.935 | 3.918 | 0.880 |
| LightGBM | Tuned | 5.568 | 1.048 | 3.900 | 0.880 |
| **XGBoost** | **Tuned, selected** | **5.434** | **0.827** | **3.851** | **0.886** |

Values are rounded from `reports/model_comparison.csv`. Metrics are averages of five validation-fold metrics, and the standard deviation describes fold-to-fold variation. The tuned scores were used to choose hyperparameters and the model, so the holdout is the independent evaluation within this experiment. A new split or software environment may give different results.

![Model comparison](reports/figures/model_comparison.png)

Boosted models had lower grouped validation RMSE than Ridge in this experiment. The error bars describe variation across the five folds.

## Engineering observations

![Strength against water-to-binder ratio](reports/figures/strength_vs_wb_ratio.png)

Within the training data, low water-to-binder ratios often coincide with higher measured strengths, while curing age and other ingredients also vary. This is an observational plot, and it does not specify a suitable ratio for a project.

![Actual and predicted strength](reports/figures/actual_vs_predicted.png)

Most held-out estimates lie near the diagonal, with substantial exceptions. The shaded ±5 MPa band is an illustrative prediction-error reference, not an acceptance tolerance.

| Holdout age | Samples | RMSE (MPa) | MAE (MPa) | Mean error (MPa) |
|---:|---:|---:|---:|---:|
| 7 days | 30 | 4.312 | 2.953 | 0.155 |
| 14 days | 11 | 4.759 | 4.296 | 3.293 |
| 28 days | 86 | 6.390 | 4.109 | -0.582 |
| 90 days | 9 | 1.674 | 1.329 | -0.874 |

Mean error is prediction minus measured strength. These small age-specific subsets are uncertain, especially the nine 90-day samples. Results for all recorded ages appear in `reports/age_error_analysis.csv`. The largest observed absolute error was 24.63 MPa, an underprediction for a 28-day sample with measured strength 81.75 MPa. Several of the largest errors occur at 28 days, including high-strength mixes. Differences in materials, test conditions and other unrecorded factors could contribute, but the dataset cannot establish the cause of an individual error. See `reports/worst_cases.csv` for the observations.

![SHAP summary](reports/figures/shap_summary.png)

For the sampled training mixes, the model attributes substantial variation in its predictions to cement, age, slag and water. SHAP explanations describe the fitted model relative to a training background. They are approximate associations, not causal effects. Independent feature substitutions can create unrealistic mix combinations.

![SHAP dependence on water](reports/figures/shap_dependence.png)

The water dependence figure shows the model attribution for water across a training sample. Other ingredients vary among points, so it should not be interpreted as the effect of changing water alone.

## Data and methodology

The [UCI Concrete Compressive Strength dataset](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) contains 1,030 observations with seven ingredient quantities, specimen age and measured strength. Cite the original dataset as Yeh, I. (1998), *Concrete Compressive Strength*, UCI Machine Learning Repository, [doi:10.24432/C5PK67](https://doi.org/10.24432/C5PK67). UCI identifies the dataset license as CC BY 4.0. The supplied source CSV remains in `data/raw/`.

The audit found no missing values, 25 duplicate rows beyond the first occurrence, and nine groups of identical inputs with differing strengths. All rows are retained because the available record does not establish whether identical entries are independent replicates or duplicated records. An exploratory near-duplicate screen found 132 same-age pairs where each ingredient differs by at most 1 kg/m³ and at least one differs. Of those pairs, 65 have different strengths. This threshold is a heuristic, not proof that the rows came from the same batch. The audit and ratio-range flags are in `reports/data_audit.json`.

Ingredient quantities define exact mix groups without using the target or age. A seeded grouped split assigns 341 groups to training and 86 to the holdout, with zero exact group overlap. All preprocessing and engineering features are inside the fitted pipeline. Five-fold GroupKFold compares a mean baseline, Ridge, Random Forest, XGBoost and LightGBM. The best two initial candidates receive a seeded, bounded search using the same training groups. The selected pipeline is fitted on the training partition and evaluated on the holdout after selection. Near-identical but nonidentical mixes can cross the split, so performance on truly different formulations may be lower.

Engineered features include water/cement, water/binder and aggregate/binder ratios, total binder, fine aggregate fraction, `log1p(age)` and ingredient-presence indicators. The transformer rejects negative quantities, invalid ages and zero denominators. The raw-input SHAP explanation covers the full pipeline so derived features are not double-counted as independent ingredients.

## Run locally

Use Python 3.12. The pinned dependency file records the versions used for this run. From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.train
ruff check src tests app
pytest -q
streamlit run app/streamlit_app.py
```

On macOS or Linux, activate with `source .venv/bin/activate`. Training regenerates the model, metrics, audit, error tables and figures. The interactive app expects the trained model, training ranges and explanation background in `models/`.

The app shows PASS, MARGINAL or FAIL only for a 28-day numerical benchmark when inputs pass its basic range checks. Its ±10% demonstration band is arbitrary. Required average strength margins depend on production variability and the governing specification, as discussed by the [American Concrete Institute](https://www.concrete.org/frequentlyaskedquestions/faqid/739.aspx). A prediction does not establish characteristic strength or grade compliance.

## Scope and limitations

The dataset represents laboratory observations with limited information about materials, testing and curing. It does not capture local aggregate properties, field curing, placement, workability, durability or batch variability. The model has no calibrated prediction interval and has not been validated on independent field projects. Input values within individual training ranges can still form an unfamiliar combination. The app's feature contributions depend on its background sample and may involve unrealistic substituted mixes. Use the results to frame questions for engineering review and testing.
