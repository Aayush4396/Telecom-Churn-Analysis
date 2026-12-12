# Telecom Churn Analysis (Logistic Regression)

Predicts customer churn across 7,043 telecom accounts by joining customer demographics, internet add-on subscriptions, and billing/churn records ([`Telecom Churn Data Dictionary.csv`](Telecom%20Churn%20Data%20Dictionary.csv)).

## Issues Found & Fixed

1. **Pandas 2.x & Statsmodels compatibility fixes in the notebook:**
   - Replaced deprecated positional axis `df.drop(..., 1)` / `Index.drop(..., 1)` calls (which raise `TypeError` in Pandas 2.0+) with keyword `columns=...` / `Index.drop(...)`.
   - Passed `dtype=int` to `pd.get_dummies(...)` so boolean dummy columns no longer crash `statsmodels.GLM` or `variance_inflation_factor`.
   - Updated `.corr()` to use `numeric_only=True` so string `customerID` columns no longer cause `ValueError` in Pandas 2.0+.
   - Increased `LogisticRegression(max_iter=1000)` for `RFE` convergence and added `stratify=y` on the 70/30 train-test split.
2. **Metric & documentation bug fixes:**
   - **False Negative Rate formula (Cell 138):** Fixed `FN / (TN + FN)` (False Omission Rate) to `FN / (TP + FN)`.
   - **Stale cutoff metrics (Cells 151–152):** Updated `precision_score` / `recall_score` checks to evaluate `final_predicted` (`0.3` cutoff) instead of stale `predicted` (`0.5` cutoff).
   - **Stale VIF markdown comment (Cell 85):** Fixed comment saying `'PhoneService'` had the highest VIF to match `'MonthlyCharges'` (`VIF = 14.85`) actually dropped in the next cell.
   - **Test-set ROC-AUC:** Added test-set `roc_auc_score` alongside cutoff accuracy, sensitivity, and specificity.
3. **Reusable pipeline, tests & clean notebook:** Added [`telecom_churn.py`](telecom_churn.py), regression tests in [`tests/test_telecom_churn.py`](tests/test_telecom_churn.py), [`requirements.txt`](requirements.txt), and [`.gitignore`](.gitignore).

## Recorded Baseline Results (Original Notebook Run)

- **Clean records:** `7,032` customers (`11` rows dropped for blank `TotalCharges`; `5,163` retained / `1,869` churned = `26.58%` churn rate)
- **Test set (`0.3` probability cutoff):** Accuracy `74.08%`, Sensitivity `71.99%`, Specificity `74.87%` (`TN=1144, FP=384, FN=163, TP=419`)

## Usage

### Run Unit & Dataset Integrity Tests (Stdlib)

```bash
python -m unittest discover -s tests -v
```

### Run Full ML Training Pipeline or Notebook

```bash
pip install -r requirements.txt
python telecom_churn.py --cutoff 0.3
```

Or open [`Logistic+Regression+-+Telecom+Churn+Case+Study.ipynb`](Logistic+Regression+-+Telecom+Churn+Case+Study.ipynb) in Jupyter.
