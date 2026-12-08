# Nalchik Spatial ML | Mapping Housing Adaptations

Spatial data analysis and tabular machine learning on original field survey data from the Iskozh neighborhood of Nalchik, Russia (2025–2026).

## Problem

Visible extensions to apartments can be missed by building-footprint data. Our research team represented residential facades as grids of window/balcony positions and coded the form, observed function and material connections of each position. The additional ML experiment asks whether basic building characteristics and facade geometry can rank positions for manual review when survey resources are limited.

**The target is the presence of an existing volumetric extension, not future construction, legal status or structural safety.**

## Data

| Survey / modeling sample | Count |
|---|---:|
| Valid facade-cell records | 26,881 |
| Cells with at least one extension | 3,982 (14.8%) |
| Address groups | 97 |
| Form flags across four types (non-exclusive) | 4,653 |
| Stairwell positions excluded from ML | 2,223 |
| ML observations | 24,658 |
| Positive ML examples | 3,978 (16.1%) |

The wider team study also included 76 interviews. They were not used as ML features. The ML experiment uses the cleaned worksheet `обработанное (2)`; earlier research summaries may report different counts.

**Data are not publicly available for ethical reasons.** The original workbook contains precise residential addresses and window-level facade coding that could identify individual apartments or households. Only aggregated results, non-identifying figures and code are released. See [data access and ethics](data/README.md) and [the data dictionary](docs/data_dictionary.md).

## Spatial EDA

![Mean Moran's I by extension type](results/06_moran.png)

Room extensions show stronger positive spatial autocorrelation (mean Moran's I = 0.304 and 0.239) than balcony forms (0.089 and 0.092). Room forms therefore tend to be more spatially clustered. This is a descriptive result, not proof of neighbor influence.

These values are reported in the team research materials; they have not been independently recalculated on the cleaned ML dataset. See [spatial methods and provenance](research/README.md). Further survey-based EDA: [extension types](results/01_forms.png), [floor distribution](results/02_floors.png), [facade sides](results/03_facades.png).

Data audit of the cleaned worksheet: 32 repeated position keys (33 excess records), 33 contradictory contact flags and 111 modified cells without a positive contact flag. These were flagged, not silently deleted or repaired. Building IDs need additional validation.

## ML experiment

- Binary classification: any of the four added/enlarged balcony/room flags is positive.
- Nine input features: floor, building height, construction year, apartment count, facade side, material, row index, relative floor and normalized horizontal position.
- Address is used only for grouping. Extension form, function, support and contact flags are excluded from model inputs to prevent target leakage. Building condition is excluded due to inconsistent codes.
- Logistic regression with train-fold median imputation, scaling and one-hot encoding; CatBoost with native categorical features and the original numeric missing-value sentinel.
- Five-fold `GroupKFold` by address group. All observations from a given address group stay together; each record receives an out-of-fold (OOF) score. No independent external test district or hyperparameter search was used.

## Results

| Metric | Random selection (expected) | Logistic regression | CatBoost |
|---|---:|---:|---:|
| ROC-AUC | 0.500 | 0.642 | **0.690** |
| Average Precision | 0.161 | 0.214 | **0.272** |
| Precision@20% | 16.1% | 22.7% | **29.8%** |
| Recall@20% | 20.0% | 28.1% | **37.0%** |
| Lift@20% | 1.00 | 1.41 | **1.85** |

![Precision at 20 percent review budget](results/07_precision_at_20.png)

At a fixed review budget of 20% of cells, CatBoost ranks cells with the highest scores first. In pooled OOF evaluation, 29.8% of selected cells contain extensions versus an expected 16.1% for random selection. This corresponds to **1.85x as many detected cells at the same inspection count**, or approximately 37% of all positive cells found by inspecting 20% of the sample. This is an offline estimate, not a demonstrated field cost reduction. The baseline uses class prevalence rather than an actual trained random classifier.

CatBoost ROC-AUC ranges from 0.600 to 0.738 across held-out address folds. The full fold metrics, Brier scores and exploratory feature importances are in [results/metrics.json](results/metrics.json). [Ranking across inspection budgets](results/05_model.png) and [feature importance](results/04_features.png) are also available. Pooled OOF ranking combines scores from five separately trained models; score comparability and calibration require additional checking for deployment.

## Limitations and next steps

The model captures architectural and positional associations only. Household financial resources, neighbor tolerance/objections and official permissions are not available as cell-level predictors. A cross-sectional survey cannot establish construction timing or causal mechanisms. The study covers a single neighborhood, address groups are not yet verified physical building IDs, and field codes may contain ambiguous observations. The facade layout must be known before ranking. No claim is made about legality or safety.

Next steps: verify physical building IDs and duplicate keys, compare against simple floor/side heuristics, assess score calibration and error patterns, and validate on a new district. Any further data collection and use should be ethically reviewed.

## Contribution

- **Individual research:** quantitative spatial analysis, including Moran's I, facade asymmetry, vertical center of mass and other quantitative metrics.
- **Team:** field survey, facade coding and initial data cleaning, within the collaborative Iskozh research project.
- **Additional ML experiment:** AI-assisted implementation and repository preparation based on the team's dataset, separate from the original field study. The spatial helper functions are reference implementations of documented methods, not recovered original scripts.

## Run locally

Python 3.13.5 was used for the verified run. From the repository root:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

**Public review:** open [`analysis.ipynb`](analysis.ipynb) on GitHub to inspect the results without private data. To execute the notebook locally, install `jupyter` separately and open it from the repository root.

**Authorized local reproduction only:** place the private workbook in the ignored `data/` directory, named `private.xlsx`, or supply an external path.

```bash
python -m nalchik_ml --input data/private.xlsx --output outputs
```

The script loads the named worksheet, audits it, constructs features, trains the models with grouped CV and writes only aggregate metrics and figures to `outputs/` (ignored by Git). The checked-in `results/` folder contains the verified aggregate run. Private data and trained artifacts are not included. Full independent retraining cannot be performed without authorized access to the workbook.

## Repository structure

```text
nalchik_ml/       # Input parsing, audit, features, modeling, spatial helpers, reporting
analysis.ipynb    # Public review notebook with saved aggregate results
research/        # Reported spatial statistics and provenance
results/         # Verified aggregate metrics and plots
data/README.md   # Data ethics and local access instructions
docs/             # Data dictionary
tests/            # Tests using fictional inputs only
requirements.txt  # Direct dependencies used in the verified environment
.gitignore        # Excludes local raw data and experiment outputs
```

Research context: team presentation *Словарик самостроя: чтение неформальной адаптации в постсоветском массовом жилье* and working manuscript *Фасадные пристройки в постсоциалистическом массовом жилье: неравномерные изменения и практическая допустимость в Нальчике*. The source materials are not redistributed here. No open-data or software license is asserted without agreement on the team's publication rights.
