"""
Preprocess LendingClub accepted loan data for supervised and offline RL tasks.

Steps:
1) Load CSV lazily with Polars to avoid memory blow-up.
2) Filter to completed outcomes (Fully Paid vs default-like).
3) Select a focused feature set and basic cleaning.
4) Encode categoricals (one-hot), impute missing numerics, scale.
5) Emit train/test parquet files plus metadata (feature list, target mapping).

This script purposefully samples a configurable number of rows to keep runtime reasonable.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import polars as pl
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import numpy as np


COMPLETED_LABELS: Dict[str, int] = {
    "Fully Paid": 0,
    "Charged Off": 1,
    "Default": 1,
    "Does not meet the credit policy. Status:Charged Off": 1,
    "Late (31-120 days)": 1,
}

# keep small, business-relevant, non-leaky features
NUMERIC_FEATURES: List[str] = [
    "loan_amnt",
    "int_rate",
    "installment",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "mort_acc",
    "pub_rec_bankruptcies",
]

CATEGORICAL_FEATURES: List[str] = [
    "term",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "verification_status",
    "purpose",
    "addr_state",
    "application_type",
]

FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_sample(path: Path, sample_size: int) -> pl.DataFrame:
    lf = (
        pl.scan_csv(path)
        .filter(pl.col("loan_status").is_in(list(COMPLETED_LABELS.keys())))
        .select(["loan_status"] + FEATURES)
    )
    df = lf.collect()
    if sample_size > 0 and sample_size < len(df):
        df = df.sample(n=sample_size, with_replacement=False, seed=42)
    return df


def preprocess(df: pl.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], Pipeline]:
    df = df.with_columns(
        [
            pl.col("loan_status").replace_strict(COMPLETED_LABELS).alias("target"),
            pl.when(pl.col("loan_status") == "Fully Paid")
            .then(pl.col("int_rate") / 100.0 * pl.col("loan_amnt"))
            .otherwise(-pl.col("loan_amnt"))
            .alias("reward"),
        ]
    )

    y = df["target"].to_numpy()
    rewards = df["reward"].to_numpy()
    X_df = df.drop(["loan_status", "reward", "target"]).to_pandas()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "ohe",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        )
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        sparse_threshold=0.0,
    )

    pipeline = Pipeline([("prep", preprocessor)])
    X = pipeline.fit_transform(X_df)
    X = np.asarray(X, dtype=np.float32)
    feature_names = preprocessor.get_feature_names_out().tolist()
    return X, y, rewards, feature_names, pipeline


def save_split(
    X: np.ndarray,
    y: np.ndarray,
    rewards: np.ndarray,
    feature_names: List[str],
    out_dir: Path,
    test_size: float = 0.2,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test, r_train, r_test = train_test_split(
        X, y, rewards, test_size=test_size, random_state=42, stratify=y
    )
    np.save(out_dir / "X_train.npy", X_train)
    np.save(out_dir / "X_test.npy", X_test)
    np.save(out_dir / "y_train.npy", y_train)
    np.save(out_dir / "y_test.npy", y_test)
    np.save(out_dir / "r_train.npy", r_train)
    np.save(out_dir / "r_test.npy", r_test)
    (out_dir / "features.txt").write_text("\n".join(feature_names))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("Dataset/archive (1)/accepted_2007_to_2018q4.csv/accepted_2007_to_2018Q4.csv"),
        help="Path to accepted loans CSV",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=300_000,
        help="Number of rows to sample for processing (0 = all)",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("artifacts/processed"), help="Output directory"
    )
    args = parser.parse_args()

    print(f"Loading sample (size={args.sample_size}) from {args.data_path} ...")
    df = load_sample(args.data_path, args.sample_size)
    print(df.head())
    print("Class balance:", df["loan_status"].value_counts())

    X, y, rewards, feature_names, pipeline = preprocess(df)
    save_split(X, y, rewards, feature_names, args.out_dir)

    # Save fitted pipeline for inference consistency
    import joblib

    joblib.dump(pipeline, args.out_dir / "preprocess.joblib")
    print("Saved artifacts to", args.out_dir)


if __name__ == "__main__":
    main()

