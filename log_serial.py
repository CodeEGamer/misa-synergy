import csv
from pathlib import Path
import sys
import serial

CSV_PATH = Path("glove_data.csv")
HEADER = ["acc_std", "acc_peak", "gyro_std", "session_id", "label"]
EXPECTED_LINE = ",".join(HEADER)


def parse_csv_row(line: str):
    parts = [p.strip() for p in line.strip().split(",")]
    if len(parts) != 5:
        return None
    try:
        acc_std = float(parts[0])
        acc_peak = float(parts[1])
        gyro_std = float(parts[2])
        session_id = int(parts[3])
        label = int(parts[4])
    except ValueError:
        return None

    if label not in (0, 1):
        return None
    return [acc_std, acc_peak, gyro_std, session_id, label]


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 log_serial.py /dev/ttyUSB0 [115200]")
        sys.exit(1)

    port_name = sys.argv[1]
    baud = int(sys.argv[2]) if len(sys.argv) > 2 else 115200

    file_exists = CSV_PATH.exists() and CSV_PATH.stat().st_size > 0
    with CSV_PATH.open("a", newline="") as f_csv:
        writer = csv.writer(f_csv)
        if not file_exists:
            writer.writerow(HEADER)
            f_csv.flush()

        print(f"Logging from {port_name} @ {baud} baud -> {CSV_PATH} (Ctrl+C to stop)")
        with serial.Serial(port_name, baud, timeout=2) as ser:
            while True:
                raw = ser.readline()
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line or line == EXPECTED_LINE:
                    continue

                row = parse_csv_row(line)
                if row is not None:
                    writer.writerow(row)
                    f_csv.flush()
                    print("Saved:", row)
                else:
                    print("Skipped:", line)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped logging.")
