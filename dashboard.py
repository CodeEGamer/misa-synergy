from pathlib import Path
from flask import Flask
import pandas as pd

app = Flask(__name__)
CSV_PATH = Path("glove_data.csv")
REQUIRED_COLS = ["acc_std", "acc_peak", "gyro_std", "session_id", "label"]


@app.route("/")
def index():
    if not CSV_PATH.exists():
        return (
            "<h2>Misa Synergy Tracker</h2>"
            "<p><code>glove_data.csv</code> not found yet. "
            "Log sessions with <code>log_serial.py</code> first.</p>"
        )

    df = pd.read_csv(CSV_PATH)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        return f"<h2>Missing columns</h2><p>{missing}</p>", 400

    df = df[REQUIRED_COLS].dropna().copy()
    counts = df["label"].value_counts().sort_index().to_dict()
    normal_count = counts.get(0, 0)
    tremor_count = counts.get(1, 0)

    summary = (
        df.groupby(["session_id", "label"], as_index=False)
        .agg(
            rows=("acc_std", "count"),
            acc_std_mean=("acc_std", "mean"),
            acc_peak_mean=("acc_peak", "mean"),
            gyro_std_mean=("gyro_std", "mean"),
        )
        .round(3)
    )

    table_html = summary.to_html(index=False)
    return f"""
    <!doctype html>
    <html>
    <head>
      <title>Misa Synergy Tracker</title>
      <style>
        body {{ font-family: Arial, sans-serif; margin: 24px; }}
        table {{ border-collapse: collapse; margin-top: 12px; }}
        th, td {{ border: 1px solid #ccc; padding: 6px 10px; text-align: left; }}
      </style>
    </head>
    <body>
      <h1>Misa Synergy Session Tracker</h1>
      <p><strong>Normal (0):</strong> {normal_count} &nbsp;|&nbsp; <strong>Tremor (1):</strong> {tremor_count}</p>
      {table_html}
    </body>
    </html>
    """


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
