"""
BLDC Motor Fault Detection - ML Model Training
==============================================
Team 2 | Fault Percentage Prediction using ML

Dataset columns:
  1. Time_ms      - timestamp (ms, 1000 ms intervals)
  2. Temperature_C - surface temperature (°C)
  3. Sound_ADC     - acoustic sensor ADC reading
  4. IR_Raw        - IR optical sensor detection (1 or 0)
  5. Motor_Status  - ROTATING / STATIC
  6. Fault         - NORMAL / OVERHEATING / ROTATION_FAULT / MECHANICAL

Algorithm: Random Forest + XGBoost soft-voting ensemble with SMOTE
"""

import os, sys, warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib')

import zipfile, xml.etree.ElementTree as ET
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay, accuracy_score
)
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR    = os.path.abspath(os.path.join(BASE_DIR, '..'))
DATA_DIR    = os.path.join(PROJ_DIR, 'data')
MODEL_DIR   = os.path.join(BASE_DIR, 'saved_model')
PLOT_DIR    = os.path.join(BASE_DIR, 'plots')
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR,  exist_ok=True)

# ─── Load dataset ─────────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    """Load dataset from CSV or XLSX and standardize column names."""
    if path.endswith('.csv'):
        df = pd.read_csv(path)
    else:
        try:
            df = pd.read_excel(path, engine='openpyxl')
        except Exception:
            df = pd.read_excel(path)

    # Standardize column mapping
    col_map = {}
    for col in df.columns:
        c_low = str(col).strip().lower()
        if c_low in ('time_ms', 'seconds', 'time', 'timestamp'):
            col_map[col] = 'seconds'
        elif c_low in ('temperature_c', 'temperature', 'temp'):
            col_map[col] = 'temperature'
        elif c_low in ('sound_adc', 'sound', 'acoustic'):
            col_map[col] = 'sound'
        elif c_low in ('ir_raw', 'irdetection', 'ir_detection', 'ir'):
            col_map[col] = 'ir_detection'
        elif c_low in ('motor_status', 'motor_state', 'status'):
            col_map[col] = 'motor_status'
        elif c_low in ('fault', 'fault_label', 'faultlabel', 'label'):
            col_map[col] = 'fault_label'

    df = df.rename(columns=col_map)
    # Ensure expected columns exist
    if 'ir_detection' in df.columns:
        df['ir_detection'] = pd.to_numeric(df['ir_detection'], errors='coerce').fillna(0).astype(int)
    if 'temperature' in df.columns:
        df['temperature'] = pd.to_numeric(df['temperature'], errors='coerce').fillna(0.0).astype(float)
    if 'sound' in df.columns:
        df['sound'] = pd.to_numeric(df['sound'], errors='coerce').fillna(0.0).astype(float)
    if 'motor_status' in df.columns:
        df['motor_status'] = df['motor_status'].astype(str).str.strip().str.upper()
    if 'fault_label' in df.columns:
        df['fault_label'] = df['fault_label'].astype(str).str.strip().str.upper()

    return df


# ─── Feature Engineering ──────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Motor status / rotation state feature
    if 'is_rotating' not in df.columns:
        if 'motor_status' in df.columns:
            df['is_rotating'] = df['motor_status'].astype(str).str.upper().isin(['ROTATING', 'RUNNING', '1']).astype(int)
        else:
            df['is_rotating'] = df['ir_detection'].astype(int)

    # Physical domain features for BLDC condition monitoring
    df['sound_log']          = np.log1p(df['sound'])
    df['temp_above_37']      = (df['temperature'] >= 37.0).astype(int)
    df['temp_above_38']      = (df['temperature'] >= 38.0).astype(int)
    df['temp_above_40']      = (df['temperature'] >= 40.0).astype(int)
    df['sound_above_50']     = (df['sound'] >= 50.0).astype(int)
    df['sound_above_100']    = (df['sound'] >= 100.0).astype(int)
    df['temp_x_rotating']    = df['temperature'] * df['is_rotating']
    df['sound_x_rotating']   = df['sound_log'] * df['is_rotating']
    df['temp_sound_product'] = df['temperature'] * df['sound_log']

    return df


FEATURE_COLS = [
    'temperature', 'sound', 'ir_detection', 'is_rotating',
    'sound_log', 'temp_above_37', 'temp_above_38', 'temp_above_40',
    'sound_above_50', 'sound_above_100',
    'temp_x_rotating', 'sound_x_rotating', 'temp_sound_product'
]


# ─── Main Training ────────────────────────────────────────────────────────────
def train(data_path: str):
    print("=" * 60)
    print("  BLDC Motor Fault Detection — ML Training")
    print("=" * 60)
    print(f"Loading dataset from: {data_path}")

    # 1. Load
    df = load_data(data_path)
    print(f"\n✔  Loaded {len(df)} rows from dataset")
    print(f"   Label distribution:\n{df['fault_label'].value_counts().to_string()}")

    # 2. Feature engineering
    df = engineer_features(df)

    X = df[FEATURE_COLS].values
    y = df['fault_label'].values

    # 3. Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    classes = le.classes_
    print(f"\n   Classes: {list(classes)}")

    # 4. Train/test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.20, random_state=42, stratify=y_enc
    )

    # 5. SMOTE to balance minority classes (only on train set)
    min_samples = Counter(y_train).most_common()[-1][1]
    k_neighbors = min(5, min_samples - 1) if min_samples > 1 else 1
    if k_neighbors > 0 and min_samples > 1:
        sm = SMOTE(random_state=42, k_neighbors=k_neighbors)
        X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)
        print(f"\n   After SMOTE class distribution: {Counter(y_train_sm)}")
    else:
        X_train_sm, y_train_sm = X_train, y_train

    # 6. Build ensemble
    rf_clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=1,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )

    xgb_clf = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='mlogloss',
        random_state=42,
        verbosity=0
    )

    ensemble = VotingClassifier(
        estimators=[('rf', rf_clf), ('xgb', xgb_clf)],
        voting='soft',
        weights=[1, 1]
    )

    # 7. Cross-validation
    print("\n   Running 5-fold cross-validation...")
    cv_scores = cross_val_score(
        ensemble, X_train_sm, y_train_sm,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring='accuracy', n_jobs=-1
    )
    print(f"   CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # 8. Fit final model
    print("\n   Training final ensemble model...")
    ensemble.fit(X_train_sm, y_train_sm)

    # 9. Evaluate
    y_pred  = ensemble.predict(X_test)
    y_proba = ensemble.predict_proba(X_test)
    acc     = accuracy_score(y_test, y_pred)
    print(f"\n   Test Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print("\n   Classification Report:")
    print(classification_report(y_test, y_pred, target_names=classes))

    # 10. Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(ax=ax, colorbar=True, cmap='Blues')
    ax.set_title('Confusion Matrix — BLDC Fault Detection\n(Test Set)', fontsize=13)
    plt.tight_layout()
    cm_path = os.path.join(PLOT_DIR, 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"   Saved confusion matrix → plots/confusion_matrix.png")

    # 11. Feature importance (from RF)
    rf_importances = ensemble.estimators_[0].feature_importances_
    feat_df = pd.DataFrame({'feature': FEATURE_COLS, 'importance': rf_importances})
    feat_df = feat_df.sort_values('importance', ascending=False)
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    sns.barplot(data=feat_df, x='importance', y='feature', ax=ax2, palette='viridis')
    ax2.set_title('Feature Importance (Random Forest)', fontsize=13)
    plt.tight_layout()
    feat_path = os.path.join(PLOT_DIR, 'feature_importance.png')
    plt.savefig(feat_path, dpi=150)
    plt.close()
    print(f"   Saved feature importance → plots/feature_importance.png")

    # 12. Save model + label encoder
    model_file = os.path.join(MODEL_DIR, 'fault_model.pkl')
    le_file    = os.path.join(MODEL_DIR, 'label_encoder.pkl')
    joblib.dump(ensemble, model_file)
    joblib.dump(le,       le_file)
    print(f"\n   ✔  Model saved → ml_model/saved_model/fault_model.pkl")
    print(f"   ✔  Encoder saved → ml_model/saved_model/label_encoder.pkl")

    # 13. Quick sample inference demo
    print("\n" + "=" * 60)
    print("  DEMO: Fault Percentage Prediction")
    print("=" * 60)
    demo_samples = [
        ("NORMAL",         {'temperature': 35.5, 'sound': 18, 'ir_detection': 1, 'motor_status': 'ROTATING'}),
        ("OVERHEATING",    {'temperature': 39.5, 'sound': 20, 'ir_detection': 1, 'motor_status': 'ROTATING'}),
        ("ROTATION_FAULT", {'temperature': 35.0, 'sound': 18, 'ir_detection': 1, 'motor_status': 'STATIC'}),
        ("MECHANICAL",     {'temperature': 36.5, 'sound': 85, 'ir_detection': 1, 'motor_status': 'ROTATING'}),
    ]
    for expected, raw in demo_samples:
        proba = predict_fault_percentage(raw, ensemble, le)
        print(f"\n  [Expected: {expected}]")
        for fault, pct in proba.items():
            bar = '█' * int(pct / 5)
            print(f"    {fault:<20} {pct:6.2f}%  {bar}")

    return ensemble, le


# ─── Live Prediction Function ─────────────────────────────────────────────────
def predict_fault_percentage(
    raw_sensor: dict,
    model=None,
    le: LabelEncoder = None
) -> dict:
    """
    Given a dict with keys: temperature, sound, ir_detection, and optionally motor_status / is_rotating
    Returns a dict: {fault_name: percentage, ...}
    """
    if model is None:
        model = joblib.load(os.path.join(MODEL_DIR, 'fault_model.pkl'))
    if le is None:
        le = joblib.load(os.path.join(MODEL_DIR, 'label_encoder.pkl'))

    temp  = float(raw_sensor['temperature'])
    sound = float(raw_sensor['sound'])
    ir    = int(raw_sensor.get('ir_detection', 1))

    # Resolve rotation state
    if 'is_rotating' in raw_sensor:
        is_rot = int(raw_sensor['is_rotating'])
    elif 'motor_status' in raw_sensor:
        status = str(raw_sensor['motor_status']).strip().upper()
        is_rot = 1 if status in ('ROTATING', 'RUNNING', '1') else 0
    else:
        is_rot = 1 if ir == 1 else 0

    sound_log          = np.log1p(sound)
    temp_above_37      = int(temp >= 37.0)
    temp_above_38      = int(temp >= 38.0)
    temp_above_40      = int(temp >= 40.0)
    sound_above_50     = int(sound >= 50.0)
    sound_above_100    = int(sound >= 100.0)
    temp_x_rot         = temp * is_rot
    sound_x_rot        = sound_log * is_rot
    temp_sound_prod    = temp * sound_log

    features = np.array([[
        temp, sound, ir, is_rot,
        sound_log, temp_above_37, temp_above_38, temp_above_40,
        sound_above_50, sound_above_100,
        temp_x_rot, sound_x_rot, temp_sound_prod
    ]])

    proba   = model.predict_proba(features)[0]
    classes = le.classes_

    result = {cls: round(float(p) * 100, 2) for cls, p in zip(classes, proba)}
    return dict(sorted(result.items(), key=lambda x: -x[1]))


# ─── Entry Point ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    CANDIDATES = [
        os.path.join(DATA_DIR, 'motor_data.csv'),
        os.path.join(DATA_DIR, 'motor_data.xlsx'),
    ]
    DATA_PATH = None
    for p in CANDIDATES:
        if os.path.exists(p):
            DATA_PATH = p
            break

    if DATA_PATH is None:
        raise FileNotFoundError(f"Could not find dataset in {DATA_DIR}")

    train(DATA_PATH)
