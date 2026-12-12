"""Telecom customer churn preprocessing, metric evaluation, and logistic-regression pipeline."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Mapping, Sequence

BINARY_YES_NO_COLUMNS: tuple[str, ...] = (
    "PhoneService",
    "PaperlessBilling",
    "Churn",
    "Partner",
    "Dependents",
)

CONTINUOUS_COLUMNS: tuple[str, ...] = ("tenure", "MonthlyCharges", "TotalCharges")

REDUNDANT_NO_SERVICE_COLUMNS: tuple[str, ...] = (
    "MultipleLines_No phone service",
    "OnlineSecurity_No internet service",
    "OnlineBackup_No internet service",
    "DeviceProtection_No internet service",
    "TechSupport_No internet service",
    "StreamingTV_No internet service",
    "StreamingMovies_No internet service",
    "MultipleLines_No",
    "OnlineSecurity_No",
    "OnlineBackup_No",
    "DeviceProtection_No",
    "TechSupport_No",
    "StreamingTV_No",
    "StreamingMovies_No",
)

ONE_HOT_MULTI_COLUMNS: tuple[str, ...] = (
    "Contract",
    "PaymentMethod",
    "gender",
    "InternetService",
)

SERVICE_LEVEL_COLUMNS: tuple[str, ...] = (
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)


def parse_total_charges(raw_value: Any) -> float | None:
    """Parse `TotalCharges` into float, returning `None` for blank or missing entries."""
    if raw_value is None:
        return None
    if isinstance(raw_value, (int, float)):
        val = float(raw_value)
        return None if val != val else val
    text = str(raw_value).strip()
    if text == "":
        return None
    return float(text)


def map_binary_flag(raw_value: Any) -> int:
    """Convert `'Yes'`/`'No'` (or `1`/`0`) strings into integer binary flags."""
    if isinstance(raw_value, bool):
        return int(raw_value)
    if isinstance(raw_value, int) and raw_value in (0, 1):
        return raw_value
    normalized = str(raw_value).strip().lower()
    if normalized == "yes":
        return 1
    if normalized == "no":
        return 0
    raise ValueError(f"Unexpected binary value: {raw_value!r}")


def _read_csv_by_customer(csv_path: Path) -> dict[str, dict[str, str]]:
    """Load a CSV keyed by `customerID`, failing cleanly on missing/duplicate IDs."""
    records: dict[str, dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "customerID" not in reader.fieldnames:
            raise ValueError(f"{csv_path.name} must include a 'customerID' column.")
        for row in reader:
            cid = (row.get("customerID") or "").strip()
            if not cid:
                raise ValueError(f"{csv_path.name} contains an empty customerID.")
            if cid in records:
                raise ValueError(f"Duplicate customerID {cid!r} in {csv_path.name}.")
            records[cid] = row
    return records


def merge_raw_telecom_tables(
    data_dir: str | Path = ".",
    drop_missing_total_charges: bool = True,
) -> list[dict[str, Any]]:
    """Inner-join the three raw CSV datasets on `customerID` and normalize core fields."""
    base = Path(data_dir)
    churn_map = _read_csv_by_customer(base / "churn_data.csv")
    customer_map = _read_csv_by_customer(base / "customer_data.csv")
    internet_map = _read_csv_by_customer(base / "internet_data.csv")

    merged: list[dict[str, Any]] = []
    for cid, churn_row in churn_map.items():
        if cid not in customer_map or cid not in internet_map:
            continue
        combined: dict[str, Any] = {}
        combined.update(churn_row)
        combined.update(customer_map[cid])
        combined.update(internet_map[cid])

        total_charges = parse_total_charges(combined.get("TotalCharges"))
        if drop_missing_total_charges and total_charges is None:
            continue

        combined["TotalCharges"] = total_charges
        combined["MonthlyCharges"] = float(combined["MonthlyCharges"])
        combined["tenure"] = int(combined["tenure"])
        combined["SeniorCitizen"] = int(combined["SeniorCitizen"])
        for col in BINARY_YES_NO_COLUMNS:
            combined[col] = map_binary_flag(combined[col])
        merged.append(combined)

    return merged


def _safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def compute_classification_metrics(
    y_true: Sequence[int],
    y_probs: Sequence[float],
    cutoff: float = 0.5,
) -> dict[str, float | int]:
    """Compute confusion counts and classification metrics (fixing FNR = FN / (TP + FN))."""
    if len(y_true) != len(y_probs):
        raise ValueError(f"y_true ({len(y_true)}) and y_probs ({len(y_probs)}) lengths differ.")
    if not y_true:
        raise ValueError("y_true must not be empty.")
    if not 0.0 <= cutoff <= 1.0:
        raise ValueError(f"cutoff {cutoff} must lie in [0.0, 1.0].")

    tp = tn = fp = fn = 0
    for actual_raw, prob_raw in zip(y_true, y_probs):
        actual = int(actual_raw)
        pred = 1 if float(prob_raw) > cutoff else 0
        if actual == 1 and pred == 1:
            tp += 1
        elif actual == 0 and pred == 0:
            tn += 1
        elif actual == 0 and pred == 1:
            fp += 1
        elif actual == 1 and pred == 0:
            fn += 1
        else:
            raise ValueError(f"Binary targets must be 0 or 1, got {actual_raw!r}.")

    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    specificity = _safe_divide(tn, tn + fp)
    f1 = _safe_divide(2.0 * precision * recall, precision + recall)

    return {
        "cutoff": float(cutoff),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": _safe_divide(tp + tn, len(y_true)),
        "precision": precision,
        "recall": recall,
        "sensitivity": recall,
        "specificity": specificity,
        "fpr": _safe_divide(fp, tn + fp),
        "fnr": _safe_divide(fn, tp + fn),
        "f1": f1,
    }


def find_optimal_cutoff(
    y_true: Sequence[int],
    y_probs: Sequence[float],
    candidates: Sequence[float] = tuple(i / 10.0 for i in range(1, 10)),
) -> dict[str, float | int]:
    """Select the probability cutoff minimizing `|sensitivity - specificity|`."""
    evaluations = [compute_classification_metrics(y_true, y_probs, cutoff=c) for c in candidates]
    return min(
        evaluations,
        key=lambda m: (abs(float(m["sensitivity"]) - float(m["specificity"])), -float(m["f1"])),
    )


def prepare_telecom_dataframe(data_dir: str | Path = ".") -> tuple[Any, Any]:
    """Build Pandas `(X, y)` feature/target tables compatible with Pandas 2.x and Statsmodels."""
    import pandas as pd

    rows = merge_raw_telecom_tables(data_dir=data_dir, drop_missing_total_charges=True)
    df = pd.DataFrame(rows)

    multi_dummies = pd.get_dummies(
        df[list(ONE_HOT_MULTI_COLUMNS)],
        drop_first=True,
        dtype=int,
    )
    service_dummies = [
        pd.get_dummies(df[col], prefix=col, dtype=int)
        for col in SERVICE_LEVEL_COLUMNS
    ]

    df = pd.concat([df, multi_dummies, *service_dummies], axis=1)
    drop_cols = [
        "customerID",
        "Churn",
        *ONE_HOT_MULTI_COLUMNS,
        *SERVICE_LEVEL_COLUMNS,
        *REDUNDANT_NO_SERVICE_COLUMNS,
    ]
    existing_drop_cols = [col for col in drop_cols if col in df.columns]
    X = df.drop(columns=existing_drop_cols).astype(float)
    y = df["Churn"].astype(int)
    return X, y


def train_and_evaluate(
    data_dir: str | Path = ".",
    n_features: int = 13,
    cutoff: float = 0.3,
    random_state: int = 100,
) -> dict[str, Any]:
    """Train stratified logistic regression (RFE + Statsmodels GLM) and evaluate train/test metrics."""
    import statsmodels.api as sm
    from sklearn.feature_selection import RFE
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    X, y = prepare_telecom_dataframe(data_dir=data_dir)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        train_size=0.7,
        test_size=0.3,
        random_state=random_state,
        stratify=y,
    )

    scaler = StandardScaler()
    scale_cols = list(CONTINUOUS_COLUMNS)
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[scale_cols] = scaler.fit_transform(X_train[scale_cols])
    X_test[scale_cols] = scaler.transform(X_test[scale_cols])

    estimator = LogisticRegression(max_iter=1000, random_state=random_state)
    selector = RFE(estimator=estimator, n_features_to_select=n_features)
    selector.fit(X_train, y_train)
    selected_cols = list(X_train.columns[selector.support_])

    X_train_sm = sm.add_constant(X_train[selected_cols], has_constant="add")
    X_test_sm = sm.add_constant(X_test[selected_cols], has_constant="add")
    model = sm.GLM(y_train, X_train_sm, family=sm.families.Binomial()).fit()

    train_probs = model.predict(X_train_sm).to_numpy()
    test_probs = model.predict(X_test_sm).to_numpy()

    return {
        "selected_features": selected_cols,
        "recommended_cutoff": find_optimal_cutoff(y_train.tolist(), train_probs.tolist()),
        "train_metrics": {
            **compute_classification_metrics(y_train.tolist(), train_probs.tolist(), cutoff=cutoff),
            "roc_auc": float(roc_auc_score(y_train, train_probs)),
        },
        "test_metrics": {
            **compute_classification_metrics(y_test.tolist(), test_probs.tolist(), cutoff=cutoff),
            "roc_auc": float(roc_auc_score(y_test, test_probs)),
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI parser for training and evaluating the telecom churn pipeline."""
    parser = argparse.ArgumentParser(description="Telecom Churn Logistic Regression pipeline.")
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--n-features", type=int, default=13)
    parser.add_argument("--cutoff", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=100)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args(argv)
    summary = train_and_evaluate(
        data_dir=args.data_dir,
        n_features=args.n_features,
        cutoff=args.cutoff,
        random_state=args.seed,
    )
    test_m = summary["test_metrics"]
    print(f"Selected features ({len(summary['selected_features'])}): {', '.join(summary['selected_features'])}")
    print(
        f"Test @ cutoff={args.cutoff:.2f} -> "
        f"Accuracy={test_m['accuracy']:.4f}, Sensitivity={test_m['sensitivity']:.4f}, "
        f"Specificity={test_m['specificity']:.4f}, ROC-AUC={test_m['roc_auc']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
