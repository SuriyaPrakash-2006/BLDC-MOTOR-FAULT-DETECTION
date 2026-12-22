"""
BLDC Motor Fault Detection — Flask Web Dashboard
=================================================
Team 2 | Real-time fault % visualization

Sources (auto-detected, in priority order):
  1. ESP32 USB Serial (/dev/ttyUSB0) — live hardware
  2. MySQL database     — Team 1's pipeline
  3. Demo mode         — simulated data (no hardware needed)

Run:
  .venv/bin/python3 web_dashboard/app.py

Then open:  http://localhost:5000
"""

import os, sys, json, time, random, threading
from datetime import datetime
from flask import Flask, render_template, jsonify
from flask_cors import CORS

# ── Add ml_model to path ───────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR   = os.path.dirname(BASE_DIR)
MODEL_DIR  = os.path.join(PROJ_DIR, 'ml_model', 'saved_model')
sys.path.insert(0, PROJ_DIR)

import joblib, numpy as np
from ml_model.train_model import predict_fault_percentage

app  = Flask(__name__)
CORS(app)

# ── Config ─────────────────────────────────────────────────────────────────────
SERIAL_PORT  = '/dev/ttyUSB0'
SERIAL_BAUD  = 115200          # detected from ESP32

DB_CONFIG = {
    'host'    : 'localhost',
    'user'    : 'root',
    'password': '',            # ← update with Team 1's password
    'database': 'motor_monitoring',
}

# ── Load model once ────────────────────────────────────────────────────────────
try:
    _model = joblib.load(os.path.join(MODEL_DIR, 'fault_model.pkl'))
    _le    = joblib.load(os.path.join(MODEL_DIR, 'label_encoder.pkl'))
    print("✔  ML model loaded.")
except Exception as e:
    _model = _le = None
    print(f"⚠  Model not loaded: {e}")

# ── Shared state updated by serial reader thread ───────────────────────────────
_latest_serial = None          # dict with last parsed serial reading
_serial_lock   = threading.Lock()
_serial_status = 'disconnected'   # 'connected' | 'error' | 'disconnected'

# ── Serial CSV format from Team 1's ESP32 ─────────────────────────────────────
# Expected line: time,temperature,sound,ir_status,fault
# Example:      12345,23.50,15,RUNNING,NORMAL
def parse_serial_line(line: str) -> dict | None:
    """Parse one CSV line from ESP32. Returns sensor dict or None."""
    line = line.strip()
    if not line or line.startswith('#') or line.lower().startswith('time'):
        return None   # skip headers / blank lines
    parts = line.split(',')
    if len(parts) < 4:
        return None
    try:
        temperature  = float(parts[1])
        sound        = float(parts[2])
        # parts[3] = IR detection integer (1 or 0)
        ir_detection = int(float(parts[3]))
        # parts[4] = motor_status string (ROTATING/STATIC or RUNNING/STOPPED)
        motor_status = parts[4].strip() if len(parts) > 4 else ('ROTATING' if ir_detection == 1 else 'STATIC')
        # parts[5] = fault label from ESP32 threshold logic
        team1_fault  = parts[5].strip() if len(parts) > 5 else (parts[4].strip() if len(parts) > 4 else '')
        return {
            'temperature' : temperature,
            'sound'       : sound,
            'ir_detection': ir_detection,
            'motor_status': motor_status,
            'team1_fault' : team1_fault,
        }
    except (ValueError, IndexError):
        return None

# ── Background thread: keep serial port open and read continuously ─────────────
def serial_reader_thread():
    global _latest_serial, _serial_status
    import serial
    while True:
        try:
            print(f"  [Serial] Connecting to {SERIAL_PORT} @ {SERIAL_BAUD} baud…")
            with serial.Serial(SERIAL_PORT, SERIAL_BAUD, timeout=2) as ser:
                _serial_status = 'connected'
                print(f"  [Serial] ✔ Connected to {SERIAL_PORT}")
                while True:
                    raw = ser.readline()
                    if not raw:
                        continue
                    line = raw.decode('utf-8', errors='ignore')
                    parsed = parse_serial_line(line)
                    if parsed:
                        with _serial_lock:
                            _latest_serial = parsed
        except Exception as e:
            _serial_status = 'error'
            print(f"  [Serial] ✘ {e}  — retrying in 3s…")
            time.sleep(3)

# Start serial reader in background
_serial_thread = threading.Thread(target=serial_reader_thread, daemon=True)
_serial_thread.start()

# ── Helper: fetch from MySQL ───────────────────────────────────────────────────
def fetch_from_db() -> dict | None:
    try:
        import mysql.connector
        conn   = mysql.connector.connect(**DB_CONFIG)
        cursor = conn.cursor(dictionary=True)
        cursor.execute("""
            SELECT time, temperature, sound, ir_status, fault
            FROM motor_data ORDER BY id DESC LIMIT 1
        """)
        row = cursor.fetchone()
        cursor.close(); conn.close()
        if not row:
            return None
        ir = 1 if str(row.get('ir_status', '1')).upper() in ('1', 'RUNNING', 'ROTATING') else 0
        motor_status = 'ROTATING' if ir == 1 else 'STATIC'
        return {
            'temperature' : float(row['temperature']),
            'sound'       : float(row['sound']),
            'ir_detection': ir,
            'motor_status': motor_status,
            'team1_fault' : row.get('fault', ''),
        }
    except Exception:
        return None

# ── Demo scenarios ─────────────────────────────────────────────────────────────
_demo_pool = [
    {'temperature': 35.5, 'sound': 18, 'ir_detection': 1, 'motor_status': 'ROTATING', 'team1_fault': 'NORMAL'},
    {'temperature': 36.1, 'sound': 19, 'ir_detection': 0, 'motor_status': 'ROTATING', 'team1_fault': 'NORMAL'},
    {'temperature': 39.5, 'sound': 20, 'ir_detection': 1, 'motor_status': 'ROTATING', 'team1_fault': 'OVERHEATING'},
    {'temperature': 41.2, 'sound': 16, 'ir_detection': 0, 'motor_status': 'ROTATING', 'team1_fault': 'OVERHEATING'},
    {'temperature': 36.5, 'sound': 85, 'ir_detection': 1, 'motor_status': 'ROTATING', 'team1_fault': 'MECHANICAL'},
    {'temperature': 35.0, 'sound': 18, 'ir_detection': 1, 'motor_status': 'STATIC',   'team1_fault': 'ROTATION_FAULT'},
    {'temperature': 34.3, 'sound': 17, 'ir_detection': 1, 'motor_status': 'STATIC',   'team1_fault': 'ROTATION_FAULT'},
]
_demo_idx = 0

def get_demo() -> dict:
    global _demo_idx
    sc = _demo_pool[_demo_idx % len(_demo_pool)]
    _demo_idx += 1
    return {
        'temperature' : round(sc['temperature'] + random.uniform(-0.2, 0.2), 2),
        'sound'       : max(0, int(sc['sound'] + random.randint(-2, 2))),
        'ir_detection': sc['ir_detection'],
        'motor_status': sc['motor_status'],
        'team1_fault' : sc['team1_fault'],
    }

# ── History buffer ─────────────────────────────────────────────────────────────
_history = []

# ── API: latest prediction ─────────────────────────────────────────────────────
@app.route('/api/predict')
def api_predict():
    global _history

    # Priority: Serial → MySQL → Demo
    sensor = None
    source = 'demo'

    with _serial_lock:
        if _latest_serial is not None:
            sensor = dict(_latest_serial)
            source = 'serial'

    if sensor is None:
        db_row = fetch_from_db()
        if db_row:
            sensor = db_row
            source = 'mysql'

    if sensor is None:
        sensor = get_demo()
        source = 'demo'

    team1_fault = sensor.pop('team1_fault', '')

    # Run ML model
    if _model:
        proba = predict_fault_percentage(sensor, _model, _le)
    else:
        proba = {'NORMAL': 100.0, 'OVERHEATING': 0.0,
                 'MECHANICAL': 0.0, 'ROTATION_FAULT': 0.0}

    primary_fault = list(proba.keys())[0]
    primary_pct   = list(proba.values())[0]
    health        = round(proba.get('NORMAL', 0), 1)

    result = {
        'timestamp'    : datetime.now().strftime('%H:%M:%S'),
        'sensor'       : sensor,
        'probabilities': proba,
        'primary_fault': primary_fault,
        'primary_pct'  : primary_pct,
        'health'       : health,
        'source'       : source,
        'serial_status': _serial_status,
        'team1_fault'  : team1_fault,
    }

    _history.append({
        'time'  : result['timestamp'],
        'health': health,
        'fault' : primary_fault,
        'temp'  : sensor['temperature'],
        'sound' : sensor['sound'],
    })
    if len(_history) > 60:
        _history = _history[-60:]

    return jsonify(result)

# ── API: history ───────────────────────────────────────────────────────────────
@app.route('/api/history')
def api_history():
    return jsonify(_history[-30:])

# ── API: serial connection status ──────────────────────────────────────────────
@app.route('/api/serial-status')
def api_serial_status():
    with _serial_lock:
        has_data = _latest_serial is not None
    return jsonify({
        'port'    : SERIAL_PORT,
        'baud'    : SERIAL_BAUD,
        'status'  : _serial_status,
        'has_data': has_data,
    })

# ── Pages ──────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict')
def predict_page():
    return render_template('predict.html')

if __name__ == '__main__':
    print("\n🚀  BLDC Fault Dashboard")
    print(f"   Serial : {SERIAL_PORT} @ {SERIAL_BAUD} baud")
    print("   Open   : http://localhost:5000")
    print("   Predict: http://localhost:5000/predict")
    print("   Press Ctrl+C to stop.\n")
    app.run(host='0.0.0.0', port=5000, debug=False)
