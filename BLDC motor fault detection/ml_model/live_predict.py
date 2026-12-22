"""
BLDC Motor Fault Detection — Live Prediction from Hardware (MySQL / Serial / CLI)
================================================================================
Team 2 | Real-time fault percentage from ESP32 → MySQL / CLI → ML Model

Connect this to Team 1's MySQL database or test directly with CLI arguments.
It reads the latest sensor row(s) and runs the ML ensemble model to output
calibrated multi-class fault probabilities.
"""

import os
import sys
import time
import json
import joblib
import numpy as np

# Add ml_model dir to path for predict function
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from train_model import predict_fault_percentage, MODEL_DIR

# ─── MySQL Config ─────────────────────────────────────────────────────────────
DB_CONFIG = {
    'host'    : 'localhost',
    'user'    : 'root',
    'password': '',           # ← change to Team 1's MySQL password
    'database': 'motor_monitoring',
}
TABLE_NAME  = 'motor_data'
POLL_EVERY  = 2   # seconds between live reads


# ─── Load model once ──────────────────────────────────────────────────────────
def load_model():
    model_path = os.path.join(MODEL_DIR, 'fault_model.pkl')
    le_path    = os.path.join(MODEL_DIR, 'label_encoder.pkl')
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "Model not found! Run train_model.py first:\n"
            "  .venv/bin/python3 ml_model/train_model.py"
        )
    model = joblib.load(model_path)
    le    = joblib.load(le_path)
    print("✔  ML model loaded.")
    return model, le


# ─── Database fetch ───────────────────────────────────────────────────────────
def fetch_latest_from_db(cursor, n=1):
    """Fetch the n most recent rows from Team 1's table."""
    cursor.execute(f"""
        SELECT time, temperature, sound, ir_status
        FROM {TABLE_NAME}
        ORDER BY id DESC
        LIMIT {n}
    """)
    return cursor.fetchall()


def row_to_sensor(row) -> dict:
    """Map a DB row (time, temperature, sound, ir_status, [motor_status]) → sensor dict."""
    temperature = float(row[1])
    sound       = float(row[2])
    ir_status   = row[3]

    if isinstance(ir_status, str):
        ir_detection = 1 if ir_status.upper() in ('RUNNING', '1', 'ROTATING') else 0
    else:
        ir_detection = int(ir_status)

    if len(row) > 4 and row[4]:
        motor_status = str(row[4]).strip().upper()
    else:
        motor_status = 'ROTATING' if ir_detection == 1 else 'STATIC'

    return {
        'temperature' : temperature,
        'sound'       : sound,
        'ir_detection': ir_detection,
        'motor_status': motor_status,
    }


# ─── Display helper ───────────────────────────────────────────────────────────
def print_result(sensor: dict, result: dict, timestamp=None):
    top_fault = list(result.keys())[0]
    top_pct   = list(result.values())[0]

    print("\n" + "─" * 50)
    if timestamp:
        print(f"  Timestamp   : {timestamp}")
    print(f"  Temp (°C)   : {sensor['temperature']:.2f}")
    print(f"  Sound ADC   : {sensor['sound']:.0f}")
    print(f"  IR status   : {sensor.get('ir_detection', 1)}")
    print(f"  Motor Status: {sensor.get('motor_status', 'ROTATING')}")
    print(f"\n  ⚡ FAULT PROBABILITIES:")
    for fault, pct in result.items():
        bar = '█' * int(pct / 5)
        flag = ' ← DETECTED' if pct == top_pct and pct > 50 else ''
        print(f"    {fault:<20} {pct:6.2f}%  {bar}{flag}")
    print(f"\n  🔍 Primary: {top_fault}  ({top_pct:.1f}% confidence)")
    print("─" * 50)


# ─── Live loop ────────────────────────────────────────────────────────────────
def live_predict_loop():
    """Continuously read from MySQL and predict fault percentages."""
    try:
        import mysql.connector
    except ImportError:
        print("❌ mysql-connector-python not installed.")
        print("   Run: pip install mysql-connector-python")
        sys.exit(1)

    model, le = load_model()

    print(f"\nConnecting to MySQL ({DB_CONFIG['host']}/{DB_CONFIG['database']})...")
    conn   = mysql.connector.connect(**DB_CONFIG)
    cursor = conn.cursor()
    print("✔  Connected. Starting live prediction loop (Ctrl+C to stop).\n")

    last_processed_id = None

    try:
        while True:
            # Fetch latest row
            cursor.execute(f"""
                SELECT id, time, temperature, sound, ir_status
                FROM {TABLE_NAME}
                ORDER BY id DESC
                LIMIT 1
            """)
            row = cursor.fetchone()

            if row is None:
                print("  (No data yet in database...)")
                time.sleep(POLL_EVERY)
                continue

            row_id = row[0]
            if row_id == last_processed_id:
                # No new data yet
                time.sleep(POLL_EVERY)
                continue

            last_processed_id = row_id
            sensor    = row_to_sensor(row[1:])   # skip id
            result    = predict_fault_percentage(sensor, model, le)
            timestamp = row[1]

            print_result(sensor, result, timestamp)

            # Write result back to DB
            top_fault = list(result.keys())[0]
            top_pct   = list(result.values())[0]
            try:
                cursor.execute(f"""
                    UPDATE {TABLE_NAME}
                    SET predicted_fault='{top_fault}',
                        fault_confidence={top_pct:.2f}
                    WHERE id={row_id}
                """)
                conn.commit()
            except Exception:
                pass   # Columns may not exist yet — that's OK

            time.sleep(POLL_EVERY)

    except KeyboardInterrupt:
        print("\n\n⏹  Stopped by user.")
    finally:
        cursor.close()
        conn.close()


# ─── Single-shot prediction (for testing without DB) ─────────────────────────
def predict_single(temperature: float, sound: float, ir_detection: int = 1, motor_status: str = 'ROTATING'):
    """Predict fault percentages for a single reading (no DB needed)."""
    model, le = load_model()
    sensor = {
        'temperature' : temperature,
        'sound'       : sound,
        'ir_detection': ir_detection,
        'motor_status': motor_status,
    }
    result = predict_fault_percentage(sensor, model, le)
    print_result(sensor, result)
    return result


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='BLDC Fault Live Predictor')
    parser.add_argument('--live',   action='store_true', help='Connect to MySQL and predict live')
    parser.add_argument('--temp',   type=float, default=None, help='Temperature for single test (°C)')
    parser.add_argument('--sound',  type=float, default=None, help='Sound ADC for single test')
    parser.add_argument('--ir',     type=int,   default=1,    help='IR detection (1/0) for single test')
    parser.add_argument('--status', type=str,   default='ROTATING', help='Motor status: ROTATING or STATIC')
    args = parser.parse_args()

    if args.live:
        live_predict_loop()
    elif args.temp is not None:
        predict_single(args.temp, args.sound or 18, args.ir, args.status)
    else:
        print("Usage examples:")
        print("  # Single test (Normal):")
        print("  .venv/bin/python3 ml_model/live_predict.py --temp 35.5 --sound 18 --status ROTATING")
        print()
        print("  # Single test (Overheating):")
        print("  .venv/bin/python3 ml_model/live_predict.py --temp 39.5 --sound 20 --status ROTATING")
        print()
        print("  # Single test (Rotation Fault):")
        print("  .venv/bin/python3 ml_model/live_predict.py --temp 35.0 --sound 18 --status STATIC")
        print()
        print("  # Single test (Mechanical):")
        print("  .venv/bin/python3 ml_model/live_predict.py --temp 36.5 --sound 85 --status ROTATING")
        print()
        print("  # Live MySQL loop:")
        print("  .venv/bin/python3 ml_model/live_predict.py --live")
