import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from micromlgen import port
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

REQUIRED_COLS = ["acc_std", "acc_peak", "gyro_std", "session_id", "label"]


def make_synthetic_data() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    rows_per_session = 15

    # Sessions 1-4: normal (label = 0)
    for session_id in range(1, 5):
        for _ in range(rows_per_session):
            acc_std = round(float(np.clip(rng.normal(0.25, 0.12), 0.05, 0.70)), 3)
            acc_peak = round(float(np.clip(acc_std * 2.6 + rng.normal(0.0, 0.15), 0.20, 1.80)), 3)
            gyro_std = round(float(np.clip(rng.normal(0.16, 0.08), 0.03, 0.45)), 3)
            rows.append([acc_std, acc_peak, gyro_std, session_id, 0])

    # Sessions 5-8: tremor (label = 1)
    for session_id in range(5, 9):
        for _ in range(rows_per_session):
            acc_std = round(float(np.clip(rng.normal(1.48, 0.22), 0.95, 2.20)), 3)
            acc_peak = round(float(np.clip(acc_std * 2.55 + rng.normal(0.0, 0.25), 2.20, 5.50)), 3)
            gyro_std = round(float(np.clip(rng.normal(1.92, 0.25), 1.20, 2.80)), 3)
            rows.append([acc_std, acc_peak, gyro_std, session_id, 1])

    return pd.DataFrame(rows, columns=REQUIRED_COLS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("glove_data.csv"))
    parser.add_argument("--out", type=Path, default=Path("TremorModel.h"))
    args = parser.parse_args()

    if args.data.exists():
        data = pd.read_csv(args.data)
        missing = [c for c in REQUIRED_COLS if c not in data.columns]
        if missing:
            raise ValueError(f"{args.data} is missing columns: {missing}")
        data = data[REQUIRED_COLS].dropna().copy()
        print(f"Loaded {len(data)} rows from {args.data}")
    else:
        data = make_synthetic_data()
        print(f"{args.data} not found yet; using {len(data)} synthetic rows for testing.")

    features = ["acc_std", "acc_peak", "gyro_std"]
    X = data[features]
    y = data["label"].astype(int)
    groups = data["session_id"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))

    model = RandomForestClassifier(
        n_estimators=20,
        max_depth=5,
        random_state=42,
    )
    model.fit(X.iloc[train_idx], y.iloc[train_idx])

    preds = model.predict(X.iloc[test_idx])
    print("\nConfusion Matrix:\n", confusion_matrix(y.iloc[test_idx], preds, labels=[0, 1]))
    print("\nReport:\n", classification_report(y.iloc[test_idx], preds, labels=[0, 1], zero_division=0))

    c_code = port(model, classmap={0: "normal", 1: "tremor"})
    args.out.write_text(c_code)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
