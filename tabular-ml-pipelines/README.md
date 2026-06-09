# Tabular ML Pipelines

Three end-to-end scikit-learn pipelines covering the canonical supervised learning tasks on real-world tabular data: regression, binary classification, and multi-class classification.

Each notebook walks through the same workflow:

1. **Data exploration** — types, missing values, distributions, correlation analysis, geographic visualization (where applicable).
2. **Preprocessing** — train/val/test split (60/20/20), `ColumnTransformer` with per-feature pipelines: KNN imputation, log-scaling for skewed features, `StandardScaler`, `OneHotEncoder`, custom feature engineering.
3. **Modeling** — multiple model families compared, manual hyperparameter sweep visualized as a learning curve, then automated tuning with `GridSearchCV` (5-fold CV).
4. **Export** — the best estimator is wrapped with the preprocessing pipeline into a single `joblib`-serialized artifact ready for inference.

## Notebooks

### `california_housing_regression.ipynb`
Predicting median block-level home value from the 1990 California census housing dataset (~20K rows).

| Step | What it does |
|---|---|
| Feature engineering | `MinDistanceFromAnchors` — custom transformer computing Euclidean distance to nearest anchor city (Bay Area, LA, San Diego), capturing the strong "coast premium" trend visible on the lat/long scatter map |
| Skew handling | Log-transform of `total_rooms` (heavy right tail) before standardization |
| Imputation | KNN imputer (k=10, distance-weighted) for `total_bedrooms` |
| Models | `LinearRegression` baseline → `KNeighborsRegressor` (manual sweep `k = 1..20`) → `GridSearchCV` over `n_neighbors × weights` |

**Final pipeline**: `KNeighborsRegressor(n_neighbors=19, weights='distance')`
**Test MAE: ≈ $44,084**  •  **Test RMSE: ≈ $64,343**

### `diabetes_binary_classification.ipynb`
Binary classification of prediabetes/diabetes risk on a 70K-row, class-balanced subset of the CDC BRFSS 2015 survey. 21 features mixing binary (lifestyle), ordinal (general health, education, income), and one continuous (BMI).

| Step | What it does |
|---|---|
| Preprocessing | `StandardScaler` on BMI only; pass-through for the 12 binary/ordinal features kept after correlation filtering |
| Models | `DecisionTreeClassifier`, `KNeighborsClassifier`, `LogisticRegression` |
| Diagnostics | Per-class confusion matrices on train + validation; depth-vs-accuracy curve showing the over/under-fitting regions of the decision tree |
| Tuning | `GridSearchCV` over decision-tree `max_depth ∈ [2, 28]` |

**Final pipeline**: `DecisionTreeClassifier(max_depth=8)`
**Test accuracy: ≈ 0.74** (validation: logistic regression ties at 0.74)

### `dry_bean_multiclass_classification.ipynb`
Seven-class classification on the UCI Dry Bean dataset — 13,611 bean instances described by 16 geometric features extracted from computer-vision pre-processing (area, perimeter, axis lengths, eccentricity, shape factors).

| Step | What it does |
|---|---|
| EDA | Correlation heatmap to identify redundant geometric features; violin plots per class to find the most discriminative ones |
| Preprocessing | Log-transform on `Area` (right-skewed), `StandardScaler` on selected features |
| Models | `DecisionTreeClassifier`, `KNeighborsClassifier`, `LogisticRegression` |
| Tuning | `GridSearchCV` over decision-tree `max_depth` |

**Final pipeline**: `DecisionTreeClassifier(max_depth=8)`
**Test accuracy: ≈ 0.90**  •  Hardest classes: SIRA vs. DERMASON (similar small flat shape).

## Layout

```
tabular-ml-pipelines/
├── california_housing_regression.ipynb
├── diabetes_binary_classification.ipynb
├── dry_bean_multiclass_classification.ipynb
├── data/
│   ├── housing/housing.csv
│   ├── diabetes/diabetes_binary_5050split_health_indicators_BRFSS2015.csv
│   └── dry_bean/Dry_Bean_Dataset.csv
└── pipelines/
    ├── house_price_pipeline.joblib
    ├── diabetes_pipeline.joblib
    └── dry_bean_pipeline.joblib
```

## Running

```bash
pip install -r requirements.txt
jupyter notebook              # open any of the three .ipynb files
```

To use an exported pipeline for inference without re-training:

```python
import joblib, pandas as pd
pipe = joblib.load('pipelines/house_price_pipeline.joblib')
preds = pipe.predict(pd.read_csv('your_new_data.csv'))
```
