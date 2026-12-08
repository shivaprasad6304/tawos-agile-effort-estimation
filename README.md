# Machine Learning-Based Agile Effort Estimation on the TAWOS Dataset

A Comparative and Cross-Project Analysis Using the TAWOS Story-Point Dataset (MSc Advanced Software Engineering dissertation artefact, Coventry University).

This repository contains a reproducible, leakage-free machine learning pipeline that predicts the story-point effort of agile software issues. Five regression models are compared against simple baselines under three generalisation regimes, and feature importance and SHAP analysis are used to explain which issue attributes drive the predictions.

## Research Questions

1. To what extent can machine learning models predict story-point effort, and are they significantly more accurate than simple baselines (mean, median and random guessing)?
2. Which regression algorithm gives the most accurate and consistent predictions across projects?
3. How well do models trained on one set of projects generalise to unseen projects, and does training on combined multi-project data perform better or worse than project-specific training?
4. Which attributes, textual or structured, have the greatest influence on predicted effort?

## Dataset

The study uses the TAWOS dataset of agile open-source projects (Tawosi et al., 2022), which covers issues from organisations such as Atlassian, Apache, Appcelerator, MongoDB and Hyperledger.

The dataset is not included in this repository because of its size (a 4.1 GB MySQL dump). Download `TAWOS.sql.zip` from the authors' repository at https://github.com/SOLAR-group/TAWOS and place it in your Google Drive at `MyDrive/Dataset/TAWOS.sql.zip`.

After extraction and cleaning, the analysis uses 60,039 issues from 36 projects.

## Pipeline

| Step | Description |
|---|---|
| Data import | The SQL dump is restored into a local MySQL 8.0 server in Colab and queried with SQLAlchemy. The extract is cached to Drive as a Parquet file, so the import runs only once. |
| Cleaning | Story points outside the range 1 to 100 are removed as data-entry errors (2,460 issues). Projects with fewer than 200 labelled issues are excluded. HTML, Jira markup and URLs are stripped from the text. |
| Exploratory analysis | Story-point distribution, effort by issue type and priority, issues per project, text length and issue volume over time. |
| Feature engineering | TF-IDF of the title and description (1,000 terms), one-hot encoding of issue type and priority, and a binary bag of components. All transformers are fitted on the training data only. |
| Baselines | Mean, median and random guessing. |
| Models | Linear Regression, Decision Tree, Random Forest, linear Support Vector Regression and XGBoost, trained on the log of the story point. Predictions are converted back to the original scale and clipped to the training range. |
| Tuning | Light hyperparameter tuning of Random Forest and XGBoost on a chronological validation slice. |
| Evaluation | MAE, RMSE, MdAE, R², MMRE, MdMRE, PRED(25) and Standardised Accuracy, with Wilcoxon signed-rank tests on per-project MAE. |
| Interpretability | XGBoost feature importance and SHAP summary plots. |

Issues are always split chronologically by creation date, so models never learn from issues created after the ones they are tested on.

## Experimental Regimes

| Regime | Training data | Test data |
|---|---|---|
| Within-project | The oldest 70% of issues in one project | The newest 30% of the same project |
| Cross-project | All other projects (sampled to 5,000 issues) | One held-out project |
| Combined-project | The oldest 70% of all issues pooled | The newest 30% of all issues |

## Key Results

| Regime | Best model | MAE | SA (%) | Median baseline MAE | Median baseline SA (%) |
|---|---|---|---|---|---|
| Within-project | Median baseline | 2.17 | 25.5 | 2.17 | 25.5 |
| Cross-project | Random Forest | 2.59 | -1.0 | 2.59 | -4.4 |
| Combined-project | SVR | 2.77 | 49.2 | 3.40 | 37.5 |

The main findings are as follows.

- When trained on pooled multi-project data, all five models clearly outperform every baseline, with Standardised Accuracy around 49% compared with 37.5% for the median.
- Within single projects, the median baseline is the most accurate estimator. Random Forest and XGBoost significantly beat the mean baseline, but no model significantly beats the median.
- Transfer to unseen projects is weak, and no model achieves a positive Standardised Accuracy in the cross-project regime.
- Issue type (especially Epic), priority and project-specific components are the most influential features.

## Repository Structure

```
.
├── TAWOS_Agile_Effort_Estimation.ipynb   # Full pipeline notebook
├── results/                              # Result tables exported by the notebook
│   ├── within_project.csv
│   ├── within_summary.csv
│   ├── cross_project.csv
│   ├── cross_summary.csv
│   ├── combined_summary.csv
│   └── feature_importance_top50.csv
├── requirements.txt
└── README.md
```

## How to Run

1. Open `TAWOS_Agile_Effort_Estimation.ipynb` in Google Colab. A standard CPU runtime is sufficient.
2. Upload `TAWOS.sql.zip` to `MyDrive/Dataset/` in your Google Drive.
3. Run the cells in order. The first run installs MySQL, imports the dump (about 10 to 15 minutes) and caches the extract to Drive. Later runs load the cached Parquet file directly.
4. Results are saved to `MyDrive/Dataset/results/`.

The cross-project experiment is the slowest step, taking roughly three minutes per held-out project (about two hours in total).

### Configuration

The main settings are defined near the top of the cleaning section.

| Parameter | Default | Purpose |
|---|---|---|
| `MIN_ISSUES` | 200 | Minimum labelled issues for a project to be included |
| `MAX_SP` | 100 | Upper limit for a plausible story point |
| `USE_STABLE_SP` | False | Keep only issues whose story point was not changed after estimation |
| `CROSS_MAX_TRAIN` | 5000 | Training sample size for each cross-project run |

### Running Locally

The notebook is written for Colab, but it can run locally if you replace the Drive paths and install MySQL 8.0 yourself.

```bash
pip install -r requirements.txt
```

## Requirements

```
pandas
numpy
scikit-learn
xgboost
scipy
shap
sqlalchemy
pymysql
pyarrow
matplotlib
seaborn
```

## Reproducibility

All models and sampling steps use a fixed random seed (`random_state = 0`). Vectorisers and encoders are fitted only on training data, and every split is chronological to prevent temporal leakage.

## Citation

If you use the dataset, please cite the original authors.

> Tawosi, V., Al-Subaihin, A., Moussa, R. and Sarro, F. (2022) 'A versatile dataset of agile open source software projects', *Proceedings of the 19th International Conference on Mining Software Repositories (MSR '22)*, pp. 707–711. https://doi.org/10.1145/3524842.3528029

## Acknowledgements

This project was completed as part of the MSc Advanced Software Engineering at Coventry University, under the supervision of Dr Hany Atlam.
