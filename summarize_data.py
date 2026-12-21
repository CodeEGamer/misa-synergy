from pathlib import Path
import pandas as pd

CSV_PATH = Path("glove_data.csv")
REQUIRED_COLS = ["acc_std", "acc_peak", "gyro_std", "session_id", "label"]

def main():
    if not CSV_PATH.exists():
        print(f"{CSV_PATH} does not exist yet. Log sessions with log_serial.py first.")
        return
    df = pd.read_csv(CSV_PATH)[REQUIRED_COLS].dropna().copy()
    if df.empty:
        print(f"{CSV_PATH} has no rows yet.")
        return
    print("Label counts (0=normal, 1=tremor):")
    print(df["label"].value_counts().sort_index())
    summary = df.groupby(["session_id", "label"], as_index=False).agg(rows=("acc_std", "count"), acc_std_mean=("acc_std", "mean"), acc_peak_mean=("acc_peak", "mean"), gyro_std_mean=("gyro_std", "mean")).round(3)
    print("\nPer-session summary:")
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()
