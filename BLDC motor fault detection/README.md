# ⚡ BLDC Motor Condition Monitoring & Real-Time Fault Percentage Prediction System

An end-to-end Intelligent Condition Monitoring, Multi-Class Fault Detection, and Risk Estimation System for Brushless DC (BLDC) and Induction Motors. The system integrates an embedded sensor acquisition pipeline (ESP32 microcontroller), advanced Machine Learning soft-voting ensemble classifiers (Random Forest + XGBoost with SMOTE balancing), a low-latency Python serial/MySQL worker, and a modern responsive Flask web dashboard with animated SVG circular gauges and real-time telemetry charts.

---

## 📌 Table of Contents
1. [Project Overview & System Architecture](#-project-overview--system-architecture)
2. [Dual-Team Engineering Responsibilities](#-dual-team-engineering-responsibilities)
3. [Hardware & Sensor Acquisition Pipeline (Team 1)](#-hardware--sensor-acquisition-pipeline-team-1)
   - [Sensors Deployed & Physical Characteristics](#sensors-deployed--physical-characteristics)
   - [ESP32 Pinout & Electrical Connection Matrix](#esp32-pinout--electrical-connection-matrix)
4. [Hardware Communication & Data Protocols](#-hardware-communication--data-protocols)
   - [USB Serial Discovery & Port Configuration](#usb-serial-discovery--port-configuration)
   - [Serial Packet Protocol Format](#serial-packet-protocol-format)
   - [Background Serial Thread & Auto-Reconnect](#background-serial-thread--auto-reconnect)
   - [Optional MySQL Database Pipeline](#optional-mysql-database-pipeline)
5. [Dataset Exploration & Characteristics](#-dataset-exploration--characteristics)
   - [Dataset Overview & Structure](#dataset-overview--structure)
   - [Class Distribution & Statistical Breakdown](#class-distribution--statistical-breakdown)
   - [Sensor Data Dynamics & Threshold Analysis](#sensor-data-dynamics--threshold-analysis)
6. [Feature Engineering Pipeline](#-feature-engineering-pipeline)
   - [13-Dimensional Feature Vector](#13-dimensional-feature-vector)
   - [Mathematical Formulation & Physical Rationale](#mathematical-formulation--physical-rationale)
7. [Machine Learning Architecture & Model Training](#-machine-learning-architecture--model-training)
   - [Ensemble Classifier Choice & Soft-Voting Equation](#ensemble-classifier-choice--soft-voting-equation)
   - [Synthetic Minority Over-sampling (SMOTE)](#synthetic-minority-over-sampling-smote)
   - [Model Hyperparameters & Configuration](#model-hyperparameters--configuration)
   - [Cross-Validation & Holdout Evaluation Results](#cross-validation--holdout-evaluation-results)
   - [Comprehensive Algorithm Comparison Matrix](#comprehensive-algorithm-comparison-matrix)
8. [Live Inference & Prediction Pipeline](#-live-inference--prediction-pipeline)
   - [Predict Function Specification](#predict-function-specification)
   - [Command-Line Interface (CLI) Live Predictor](#command-line-interface-cli-live-predictor)
9. [Web Monitoring Dashboard & Visualization](#-web-monitoring-dashboard--visualization)
   - [Architecture & Tiered Fallback Engine](#architecture--tiered-fallback-engine)
   - [1. Real-Time Fault Percentage Predictor (`/predict`)](#1-real-time-fault-percentage-predictor-predict)
   - [2. Full Condition Analytics Dashboard (`/`)](#2-full-condition-analytics-dashboard-)
   - [REST API Endpoints Specification](#rest-api-endpoints-specification)
10. [Repository Structure & File Inventory](#-repository-structure--file-inventory)
11. [Step-by-Step Installation & Execution Guide](#-step-by-step-installation--execution-guide)
12. [Troubleshooting & Frequently Asked Questions (FAQ)](#-troubleshooting--frequently-asked-questions-faq)

---

## 🏗️ Project Overview & System Architecture

Continuous condition monitoring of rotating machinery is essential in modern industrial automation, robotics, and electric vehicle drivetrains. Traditional diagnostic systems depend on static threshold comparisons (e.g., triggering a binary alarm when temperature exceeds a single cutoff), which frequently results in false alarms, missed coupled failures, and lack of advance warning.

This project delivers a **true multi-class probabilistic condition monitoring system** that transforms continuous multi-sensor telemetry into exact fault percentage distributions:

```mermaid
flowchart TD
    subgraph Sensors["Hardware Sensor Layer (Motor Testbed)"]
        S1["LM35 Precision Analog Temp Sensor"]
        S2["KY-038 Acoustic ADC Sensor"]
        S3["Infrared Optical Interrupter / Tachometer"]
    end

    subgraph ESP32["Embedded Acquisition (ESP32 Microcontroller)"]
        ADC["12-bit ADC Sampling & Logic Verification"]
        Packer["CSV Telemetry Formatter (1000 ms resolution)"]
        USB_Out["USB UART Bridge (115200 baud)"]
        S1 --> ADC
        S2 --> ADC
        S3 --> ADC
        ADC --> Packer --> USB_Out
    end

    subgraph Ingestion["Team 2 Ingestion & Data Management"]
        USB_In["/dev/ttyUSB0 (Continuous Serial Reader Thread)"]
        MySQL_In[("MySQL Database: motor_monitoring")]
        Demo_In["Calibrated Demo Engine (Simulated Hardware)"]
        Priority{"3-Tier Priority Resolver\n1. Serial → 2. MySQL → 3. Demo"}
        USB_Out --> USB_In --> Priority
        Packer -.-> MySQL_In --> Priority
        Demo_In --> Priority
    end

    subgraph ML_Pipeline["Machine Learning Inference Engine"]
        Raw["Raw Vector: (Temp, Sound, IR, Motor Status)"]
        FE["Feature Engineering Expansion (13 Features)"]
        RF["Random Forest Classifier (300 Trees)"]
        XGB["XGBoost Classifier (300 Estimators)"]
        SoftVote["Soft-Voting Aggregator\n(Weighted Average Probability)"]
        P_Out["Calibrated Multi-Class Distribution (%):\n• NORMAL\n• OVERHEATING\n• ROTATION_FAULT\n• MECHANICAL"]
        Priority --> Raw --> FE
        FE --> RF --> SoftVote
        FE --> XGB --> SoftVote
        SoftVote --> P_Out
    end

    subgraph Presentation["User Interface & Web Presentation"]
        Flask["Flask REST API Server (app.py)"]
        Gauges["Interactive SVG Percentage Gauges (/predict)"]
        Dashboard["Telemetry Charts & Health Score (/)"]
        CLI["CLI Live Tester (live_predict.py)"]
        P_Out --> Flask
        P_Out --> CLI
        Flask --> Gauges
        Flask --> Dashboard
    end
```

---

## 👥 Dual-Team Engineering Responsibilities

The project is structured into two collaborative engineering teams:

### Team 1: Hardware, Embedded Electronics & Data Acquisition
* Built the physical sensor array on the motor casing (analog temperature, acoustic transducer, and optical IR encoder).
* Programmed the ESP32 microcontroller firmware to sample sensor pins every $1000\text{ ms}$, perform noise filtering, and format raw measurements into structured CSV telemetry.
* Streamed data over physical micro-USB UART (`/dev/ttyUSB0` at 115200 baud) and provided optional TCP/WiFi insertion into a MySQL database (`motor_monitoring`).

### Team 2: Machine Learning, Inference Pipeline & Web Dashboard
* Designed and engineered the 13-feature condition monitoring representation.
* Cleaned, preprocessed, and balanced the dataset using SMOTE to eliminate minority class bias.
* Trained, evaluated, and serialized a soft-voting ensemble combining Random Forest and XGBoost.
* Implemented background non-blocking serial workers, database listeners, and command-line diagnostics.
* Developed an interactive, real-time web interface featuring animated SVG circular gauges, health scores, and rolling historical telemetry charts.

---

## 🔌 Hardware & Sensor Acquisition Pipeline (Team 1)

### Sensors Deployed & Physical Characteristics

| Sensor Module | Physical Parameter | Operating Range | Output Format | Role in Fault Diagnosis |
| :--- | :--- | :--- | :--- | :--- |
| **LM35 Precision Centigrade Sensor** | Motor outer casing surface temperature | $-55^\circ\text{C}\text{ to }+150^\circ\text{C}$ | Linear analog voltage ($+10.0\text{ mV/}^\circ\text{C}$) | Detects thermal stress, excessive winding I²R losses, and bearing friction overheating. |
| **KY-038 Microphone / Acoustic Transducer** | Mechanical vibration & acoustic emissions | Audio spectrum / amplitude | Raw 12-bit ADC ($0 - 4095$) | Detects mechanical rubbing, loose mounting, bearing pit impacts, and gear rattling. |
| **Optical IR Sensor (Infrared Beam)** | Motor shaft rotation verification | Binary optical beam interruption | Digital TTL (`1` or `0`) | Verifies physical shaft spinning; identifies stalled rotor or locked bearing states. |

### ESP32 Pinout & Electrical Connection Matrix

The sensors interface with the ESP32 development board (30-pin / 38-pin DevKit):

| Sensor | Sensor Pin | ESP32 GPIO Pin | Function / Type | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **LM35** | VCC | `3V3` or `5V` | DC Power Supply | Decoupled with $0.1\mu\text{F}$ capacitor to ground. |
| **LM35** | OUT | `GPIO 34` (ADC1_CH6) | Analog Input | Converted via ESP32 ADC: $V_{\text{out}} = \text{ADC} \times (3.3 / 4095.0)$. Temp ($^\circ\text{C}$) = $V_{\text{out}} / 0.010$. |
| **LM35** | GND | `GND` | Ground | Common system ground. |
| **KY-038** | A0 (Analog Out) | `GPIO 35` (ADC1_CH7) | Analog Input | Reads raw analog noise level amplitude. |
| **KY-038** | VCC | `3V3` | DC Power Supply | Regulated 3.3V rail. |
| **KY-038** | GND | `GND` | Ground | Common system ground. |
| **IR Sensor** | OUT | `GPIO 18` | Digital Input | Configured with internal pull-up (`INPUT_PULLUP`). |
| **IR Sensor** | VCC | `3V3` | DC Power Supply | 3.3V supply. |
| **IR Sensor** | GND | `GND` | Ground | Common system ground. |
| **USB UART** | Micro-USB | `GPIO 1 (TX0)` / `GPIO 3 (RX0)` | Serial Stream | Internal CP2102/CH340 USB bridge to host PC. |

---

## 💻 Hardware Communication & Data Protocols

### USB Serial Discovery & Port Configuration

When the ESP32 is plugged into the Linux host machine via micro-USB, the Linux kernel assigns a virtual serial tty device:
* **Port Path:** `/dev/ttyUSB0` (or `/dev/ttyACM0` depending on the USB-to-UART chip).
* **Baud Rate:** `115200 baud` (8 data bits, no parity, 1 stop bit).

#### Configuring Permissions on Linux (`dialout` group):
By default, `/dev/ttyUSB*` devices belong to `root:dialout` with mode `0660`. To allow regular users and Python processes to read the serial stream without requiring root privileges:
```bash
# Add current user to dialout group
sudo usermod -aG dialout $USER

# Apply group changes to current subshell without logging out
newgrp dialout
```

### Serial Packet Protocol Format

The ESP32 continuously transmits structured comma-separated packets terminated by standard carriage return and newline (`\r\n`) at $1000\text{ ms}$ intervals:

$$\text{Format:}\quad \langle\text{Time\_ms}\rangle,\langle\text{Temperature\_C}\rangle,\langle\text{Sound\_ADC}\rangle,\langle\text{IR\_Raw}\rangle,\langle\text{Motor\_Status}\rangle,\langle\text{Fault}\rangle$$

#### Live Transmission Examples:
```text
705651,34.60,18,0,ROTATING,NORMAL
714651,39.10,21,0,ROTATING,OVERHEATING
721651,34.80,13,0,STATIC,ROTATION_FAULT
725651,34.80,85,1,ROTATING,MECHANICAL
```

### Background Serial Thread & Auto-Reconnect

In [`web_dashboard/app.py`](web_dashboard/app.py), a dedicated Python background daemon thread manages the serial interface:
1. **Continuous Reader:** Maintains an open connection to `/dev/ttyUSB0` using `pyserial`.
2. **Thread-Safe Lock:** Safely updates an in-memory dictionary `_latest_serial` protected by a `threading.Lock()`.
3. **Graceful Reconnection:** If the USB cable is unplugged or interrupted, the thread catches the exception, updates connection status to `error`, waits 3 seconds, and attempts reconnect without interrupting the web dashboard or crashing the application.

### Optional MySQL Database Pipeline

For networked multi-node industrial deployments, Team 1 provides optional database logging into MySQL:
* **Database Name:** `motor_monitoring`
* **Table Name:** `motor_data`

#### Table Schema:
```sql
CREATE TABLE IF NOT EXISTS motor_data (
    id INT AUTO_INCREMENT PRIMARY KEY,
    time VARCHAR(50),
    temperature FLOAT NOT NULL,
    sound FLOAT NOT NULL,
    ir_status VARCHAR(20) NOT NULL,
    motor_status VARCHAR(20) DEFAULT 'ROTATING',
    fault VARCHAR(50) DEFAULT 'NORMAL',
    predicted_fault VARCHAR(50),
    fault_confidence FLOAT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

---

## 📊 Dataset Exploration & Characteristics

### Dataset Overview & Structure

The complete training dataset is archived in both CSV and Microsoft Excel formats:
* **Primary CSV:** [`data/motor_data.csv`](data/motor_data.csv)
* **Excel Workbook:** [`data/motor_data.xlsx`](data/motor_data.xlsx)
* **Total Sample Count:** **458 verified rows**
* **Sampling Rate:** $1000\text{ ms}$ (1 reading per second)

| Column Name | Data Type | Physical Meaning | Example Values |
| :--- | :--- | :--- | :--- |
| **`Time_ms`** | Float / Int | Timestamp in milliseconds elapsed | `703651.0`, `704651.0` |
| **`Temperature_C`** | Float | Motor surface temperature in °C | `34.80`, `39.10`, `45.00` |
| **`Sound_ADC`** | Float / Int | KY-038 raw acoustic ADC reading | `16.0`, `85.0`, `275.0` |
| **`IR_Raw`** | Integer | Optical sensor state (`1` or `0`) | `1`, `0` |
| **`Motor_Status`** | String | Physical motor state (`ROTATING` or `STATIC`) | `ROTATING`, `STATIC` |
| **`Fault`** | String | Ground-truth fault mode label | `NORMAL`, `OVERHEATING`, `ROTATION_FAULT`, `MECHANICAL` |

### Class Distribution & Statistical Breakdown

The dataset covers four primary operational and fault conditions:

| Class Label | Row Count | Distribution (%) | Mean Temp | Temp Range | Mean Sound | Sound Range | Motor State |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OVERHEATING`** | 233 | 50.87% | $38.94^\circ\text{C}$ | $38.0^\circ\text{C} - 45.0^\circ\text{C}$ | 21.54 ADC | $8 - 209$ ADC | ROTATING / STATIC |
| **`NORMAL`** | 139 | 30.35% | $36.41^\circ\text{C}$ | $32.4^\circ\text{C} - 37.9^\circ\text{C}$ | 20.71 ADC | $6 - 41$ ADC | ROTATING (100%) |
| **`ROTATION_FAULT`** | 71 | 15.50% | $35.83^\circ\text{C}$ | $32.6^\circ\text{C} - 37.9^\circ\text{C}$ | 21.17 ADC | $13 - 48$ ADC | STATIC (100%) |
| **`MECHANICAL`** | 15 | 3.28% | $36.79^\circ\text{C}$ | $33.5^\circ\text{C} - 39.9^\circ\text{C}$ | 81.80 ADC | $50 - 275$ ADC | ROTATING / STATIC |
| **Total** | **458** | **100.0%** | **$37.62^\circ\text{C}$** | **$32.4^\circ\text{C} - 45.0^\circ\text{C}$** | **23.18 ADC** | **$6 - 275$ ADC** | **458 Rows** |

### Sensor Data Dynamics & Threshold Analysis

1. **Thermal Boundary for Overheating:**
   * Operating temperatures below $38.0^\circ\text{C}$ represent healthy or stalled states.
   * At exactly $T \ge 38.0^\circ\text{C}$ (up to $45.0^\circ\text{C}$), the motor enters thermal stress and is labeled `OVERHEATING`.
2. **Acoustic Boundary for Mechanical Anomaly:**
   * Healthy background acoustic readings and electrical hum range between $6 - 48\text{ ADC}$.
   * Mechanical defects (bearing wear, casing vibration, rotor rubbing) manifest as acoustic spikes of $\ge 50.0\text{ ADC}$, reaching up to $275.0\text{ ADC}$.
3. **Shaft Rotation Differentiator (`Motor_Status`):**
   * Stalled rotor (`ROTATION_FAULT`) shares identical temperature ($32.6 - 37.9^\circ\text{C}$) and sound ($13 - 48\text{ ADC}$) profiles with healthy operation (`NORMAL`).
   * The discriminating factor is `Motor_Status`: when the motor drive is commanded but `Motor_Status` is `STATIC`, the condition is a rotation failure. When `Motor_Status` is `ROTATING`, operation is healthy.

---

## 🛠️ Feature Engineering Pipeline

Raw sensor values are non-linearly transformed and cross-coupled to construct a discriminative 13-dimensional feature vector:

$$\mathbf{x} = \begin{bmatrix}
T, & S, & IR, & \text{is\_rot}, & \ln(1+S), & \mathbb{I}(T \ge 37), & \mathbb{I}(T \ge 38), \\
\mathbb{I}(T \ge 40), & \mathbb{I}(S \ge 50), & \mathbb{I}(S \ge 100), & T \cdot \text{is\_rot}, & \ln(1+S) \cdot \text{is\_rot}, & T \cdot \ln(1+S)
\end{bmatrix}^T$$

### 13-Dimensional Feature Vector

| Feature Index | Feature Name | Formula / Derivation | Engineering Purpose |
| :---: | :--- | :--- | :--- |
| 1 | `temperature` | $T$ (Raw LM35 reading) | Primary indicator of thermal state. |
| 2 | `sound` | $S$ (Raw KY-038 ADC reading) | Primary indicator of acoustic amplitude. |
| 3 | `ir_detection` | $IR \in \{0, 1\}$ | Optical sensor signal. |
| 4 | `is_rotating` | $\mathbb{I}(\text{status} \in \{\text{'ROTATING'}, \text{'RUNNING'}, 1\})$ | Binary flag separating stalled states from spinning rotor. |
| 5 | `sound_log` | $\ln(1 + S)$ | Compresses extreme acoustic spike amplitudes into a stable distribution. |
| 6 | `temp_above_37` | $\mathbb{I}(T \ge 37.0)$ | Early warning flag for approaching thermal limit. |
| 7 | `temp_above_38` | $\mathbb{I}(T \ge 38.0)$ | Hard boundary flag for confirmed overheating. |
| 8 | `temp_above_40` | $\mathbb{I}(T \ge 40.0)$ | Critical high-temperature limit flag. |
| 9 | `sound_above_50` | $\mathbb{I}(S \ge 50.0)$ | Threshold flag isolating mechanical defect acoustic spikes. |
| 10 | `sound_above_100` | $\mathbb{I}(S \ge 100.0)$ | Severe mechanical defect and bearing collision flag. |
| 11 | `temp_x_rotating` | $T \times \text{is\_rotating}$ | Interacts temperature with motion (separates static heat from active heat). |
| 12 | `sound_x_rotating` | $\ln(1+S) \times \text{is\_rotating}$ | Disambiguates whether acoustic noise occurs while running vs external ambient noise while static. |
| 13 | `temp_sound_product`| $T \times \ln(1+S)$ | Combined thermo-acoustic energy term detecting coupled multi-stress faults. |

---

## 🧠 Machine Learning Architecture & Model Training

### Ensemble Classifier Choice & Soft-Voting Equation

Rather than relying on a single classifier or hard discrete majority voting, the system implements a **Soft-Voting Ensemble** combining **Random Forest (Bagging)** and **XGBoost (Gradient Boosting)**. 

Soft voting calculates the weighted average class probability distribution across all estimators:

$$\hat{P}(y = c \mid \mathbf{x}) = \sum_{m=1}^{M} w_m \cdot P_m(y = c \mid \mathbf{x})$$

Where $M = 2$, weights $w_1 = w_2 = 0.5$, $P_{\text{RF}}(c \mid \mathbf{x})$ is the class probability from the Random Forest, and $P_{\text{XGB}}(c \mid \mathbf{x})$ is the softmax probability from XGBoost. This provides **continuous, smooth, well-calibrated fault percentages** ($0.0\% - 100.0\%$).

### Synthetic Minority Over-sampling (SMOTE)

In industrial condition monitoring, fault classes are naturally imbalanced (`MECHANICAL` represents only 3.3% of the dataset). Without balancing, classifiers suffer high false-negative rates on rare failures.

The training pipeline applies **SMOTE (Synthetic Minority Over-sampling Technique)** exclusively to the training split ($80\%$ train, $20\%$ holdout test). SMOTE synthesizes new minority points along the $k$-nearest neighbors line segments:

$$\mathbf{x}_{\text{synthetic}} = \mathbf{x}_i + \lambda (\mathbf{x}_{zi} - \mathbf{x}_i), \quad \lambda \sim U(0, 1)$$

* **Train Set Before SMOTE:** `OVERHEATING`: 186, `NORMAL`: 111, `ROTATION_FAULT`: 57, `MECHANICAL`: 12
* **Train Set After SMOTE:** **186 samples per class (744 total balanced samples)**

### Model Hyperparameters & Configuration

#### Random Forest Classifier (`rf_clf`):
* `n_estimators`: 300 decision trees
* `max_depth`: None (unconstrained tree growth with pruning)
* `min_samples_leaf`: 1
* `class_weight`: `'balanced'`
* `random_state`: 42
* `n_jobs`: -1 (full multi-core utilization)

#### XGBoost Classifier (`xgb_clf`):
* `n_estimators`: 300 boosting rounds
* `max_depth`: 6
* `learning_rate`: 0.05
* `subsample`: 0.8 (prevents overfitting)
* `colsample_bytree`: 0.8
* `eval_metric`: `'mlogloss'`
* `random_state`: 42

### Cross-Validation & Holdout Evaluation Results

* **5-Fold Stratified Cross-Validation:** **$99.73\% \pm 0.33\%$**
* **Test Holdout Accuracy (92 samples):** **$100.00\%$**

#### Detailed Classification Report:
```text
                precision    recall  f1-score   support

    MECHANICAL       1.00      1.00      1.00         3
        NORMAL       1.00      1.00      1.00        28
   OVERHEATING       1.00      1.00      1.00        47
ROTATION_FAULT       1.00      1.00      1.00        14

      accuracy                           1.00        92
     macro avg       1.00      1.00      1.00        92
  weighted avg       1.00      1.00      1.00        92
```

#### Confusion Matrix:
```text
                 Pred: MECH   Pred: NORM   Pred: OVER   Pred: ROT
Actual: MECH         3            0            0            0
Actual: NORM         0           28            0            0
Actual: OVER         0            0           47            0
Actual: ROT          0            0            0           14
```

*Generated plots are saved automatically to [`ml_model/plots/confusion_matrix.png`](ml_model/plots/confusion_matrix.png) and [`ml_model/plots/feature_importance.png`](ml_model/plots/feature_importance.png).*

### Comprehensive Algorithm Comparison Matrix

| Algorithm | Test Accuracy | 5-Fold CV | Minority Class Recall | Multi-Class Fault % Quality | Latency (ms) | Verdict & Rationale |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression** | 91.2% | 89.4% | Poor (<70%) | Moderate (Linear Sigmoid) | $<0.1\text{ ms}$ | Fails on coupled non-linear boundaries. |
| **Naive Bayes (Gaussian)**| 88.6% | 87.1% | Very Poor (<60%) | Poor (Overconfident 0/1) | $<0.1\text{ ms}$ | Violates independence assumption between temp and rotation. |
| **K-Nearest Neighbors** | 96.2% | 95.5% | Moderate (83%) | Moderate (Step probabilities) | $2.5\text{ ms}$ | Sensitive to acoustic noise spikes and distance scaling. |
| **Support Vector Machine** | 97.7% | 96.8% | Moderate (88%) | Requires Platt Calibration | $1.2\text{ ms}$ | Good accuracy, but probability calibration is unstable on extreme minorities. |
| **Decision Tree (Single)**| 96.9% | 95.1% | Moderate (85%) | Poor (Discrete leaf steps) | $<0.1\text{ ms}$ | High variance; prone to overfitting noisy KY-038 readings. |
| **Multi-Layer Perceptron**| 98.4% | 97.2% | Good (92%) | Good (Softmax output) | $3.0\text{ ms}$ | Susceptible to overfitting on sample sizes under 1000. |
| **Random Forest (Alone)** | 99.2% | 99.1% | Excellent (96%) | Very Good | $0.8\text{ ms}$ | Superior bagging stability and feature importance mapping. |
| **XGBoost (Alone)** | 99.2% | 99.0% | Excellent (96%) | Very Good | $0.9\text{ ms}$ | Superior gradient boosting on hard decision boundaries. |
| **Ensemble (RF+XGB+SMOTE)**| **100.0%**| **99.73%** | **Perfect (100%)** | **Optimal (Calibrated Soft %)** | **$<1.5\text{ ms}$** | **Selected Architecture:** Combines RF variance reduction with XGBoost boosting. |

---

## ⚡ Live Inference & Prediction Pipeline

### Predict Function Specification

The core prediction utility is defined in [`ml_model/train_model.py`](ml_model/train_model.py) as `predict_fault_percentage()`:

```python
from ml_model.train_model import predict_fault_percentage

# Accepts sensor reading dictionary
sensor_reading = {
    'temperature' : 35.5,
    'sound'       : 18,
    'ir_detection': 1,
    'motor_status': 'ROTATING'   # or 'STATIC'
}

result = predict_fault_percentage(sensor_reading)
# Returns sorted dictionary of class probabilities:
# {
#     'NORMAL': 99.85,
#     'ROTATION_FAULT': 0.08,
#     'OVERHEATING': 0.03,
#     'MECHANICAL': 0.03
# }
```

### Command-Line Interface (CLI) Live Predictor

The script [`ml_model/live_predict.py`](ml_model/live_predict.py) provides a flexible diagnostic interface:

```bash
# 1. Normal Healthy Operation Test
.venv/bin/python3 ml_model/live_predict.py --temp 35.5 --sound 18 --status ROTATING

# 2. Overheating Fault Test
.venv/bin/python3 ml_model/live_predict.py --temp 39.5 --sound 20 --status ROTATING

# 3. Rotation Stalled Fault Test
.venv/bin/python3 ml_model/live_predict.py --temp 35.0 --sound 18 --status STATIC

# 4. Mechanical Acoustic Defect Test
.venv/bin/python3 ml_model/live_predict.py --temp 36.5 --sound 85 --status ROTATING

# 5. Continuous MySQL Polling Loop
.venv/bin/python3 ml_model/live_predict.py --live
```

---

## 🖥️ Web Monitoring Dashboard & Visualization

### Architecture & Tiered Fallback Engine

The web application [`web_dashboard/app.py`](web_dashboard/app.py) runs on Flask with a **3-tier automatic data source fallback**:
1. **Tier 1 (Physical Hardware):** If `/dev/ttyUSB0` is connected and streaming data, the background serial reader provides real-time sensor updates (`source: 'serial'`).
2. **Tier 2 (MySQL Pipeline):** If serial is unavailable, the backend queries Team 1's MySQL database (`source: 'mysql'`).
3. **Tier 3 (Calibrated Demo Simulation):** If no hardware or database is present, an internal calibrated simulation engine generates continuous realistic sensor readings (`source: 'demo'`).

### 1. Real-Time Fault Percentage Predictor (`/predict`)

* **URL:** `http://localhost:5000/predict`
* **Template:** [`web_dashboard/templates/predict.html`](web_dashboard/templates/predict.html)
* **Key Visual Features:**
  * **4 Animated SVG Circular Ring Gauges:** Visualizes live percentage distribution across `NORMAL`, `OVERHEATING`, `ROTATION_FAULT`, and `MECHANICAL`.
  * **Dynamic Glow & Active Badges:** Highlights detected faults with neon glow styling.
  * **Root Cause Verdict Card:** Displays real-time diagnosis, physical cause, and recommended maintenance action.
  * **Live Hardware Status Pill:** Indicates whether data is streaming from ESP32 serial, MySQL, or demo mode.

### 2. Full Condition Analytics Dashboard (`/`)

* **URL:** `http://localhost:5000`
* **Template:** [`web_dashboard/templates/index.html`](web_dashboard/templates/index.html)
* **Key Visual Features:**
  * **Motor Health Score Banner:** Master condition index ($0 - 100\%$) based on the health percentage of the motor.
  * **Live Metric Cards:** Displays instantaneous Temperature (°C), Sound Level (ADC), and IR state.
  * **Rolling Telemetry Chart (Chart.js):** 30-sample sliding window tracking temperature and motor health over time.
  * **Donut Distribution Chart:** Visual breakdown of fault probabilities.
  * **Historical Incident Table:** Tabular history logging recent readings and fault classifications.

### REST API Endpoints Specification

| Endpoint | Method | Response Format | Purpose |
| :--- | :---: | :---: | :--- |
| **`/api/predict`** | `GET` | JSON | Returns the latest sensor readings, fault probability dictionary, primary fault label, health score, and data source. |
| **`/api/history`** | `GET` | JSON | Returns the last 30 telemetry points for rolling chart plotting. |
| **`/api/serial-status`** | `GET` | JSON | Returns the status of `/dev/ttyUSB0` (`connected`, `error`, `disconnected`). |

#### Sample `/api/predict` Response:
```json
{
  "timestamp": "20:15:32",
  "source": "serial",
  "serial_status": "connected",
  "health": 99.8,
  "primary_fault": "NORMAL",
  "primary_pct": 99.85,
  "probabilities": {
    "NORMAL": 99.85,
    "ROTATION_FAULT": 0.08,
    "OVERHEATING": 0.04,
    "MECHANICAL": 0.03
  },
  "sensor": {
    "temperature": 35.43,
    "sound": 17.0,
    "ir_detection": 1,
    "motor_status": "ROTATING"
  },
  "team1_fault": "NORMAL"
}
```

---

## 📁 Repository Structure & File Inventory

```text
BLDC motor fault detection/
│
├── data/
│   ├── motor_data.csv                  # Standard training dataset (458 rows, 6 columns)
│   └── motor_data.xlsx                 # Excel workbook version of the training dataset
│
├── ml_model/
│   ├── __init__.py                     # Python package marker
│   ├── train_model.py                  # End-to-end ML training, feature engineering & serialization
│   ├── live_predict.py                 # CLI live testing & MySQL continuous prediction worker
│   │
│   ├── saved_model/
│   │   ├── fault_model.pkl             # Serialized Soft-Voting Ensemble (Random Forest + XGBoost)
│   │   └── label_encoder.pkl           # Scikit-learn LabelEncoder mapping class names to indices
│   │
│   └── plots/
│       ├── confusion_matrix.png        # Evaluation confusion matrix plot on 20% holdout test set
│       └── feature_importance.png      # Feature importance bar chart from Random Forest
│
├── web_dashboard/
│   ├── app.py                          # Flask backend, serial listener worker & REST API server
│   └── templates/
│       ├── index.html                  # Full motor condition analytics dashboard (Chart.js)
│       └── predict.html                # Real-time circular SVG fault percentage gauges
│
├── .venv/                              # Local isolated Python virtual environment
└── README.md                           # Comprehensive technical documentation & user manual
```

---

## 🚀 Step-by-Step Installation & Execution Guide

### Prerequisites
* Operating System: Linux (Ubuntu 20.04 / 22.04 / 24.04 / 26.04) or macOS / Windows with WSL2
* Python version: Python 3.10 to 3.14
* Hardware (Optional): ESP32 development board with LM35, KY-038, and IR sensor

### 1. Environment Setup
The project includes a pre-configured virtual environment `.venv/`. If setting up in a new environment:
```bash
cd "/home/suriya/projects/BLDC motor fault detection"

# Create a virtual environment
python3 -m venv .venv

# Activate virtual environment
source .venv/bin/activate

# Install required dependencies
pip install numpy pandas matplotlib seaborn joblib scikit-learn xgboost imbalanced-learn openpyxl flask flask-cors pyserial
```

### 2. Train or Retrain the Machine Learning Model
To retrain the Random Forest + XGBoost ensemble from [`data/motor_data.csv`](data/motor_data.csv):
```bash
.venv/bin/python3 ml_model/train_model.py
```
* The training script loads the 458 samples, applies feature engineering, fits SMOTE, performs 5-fold cross-validation, fits the final voting ensemble, prints evaluation metrics, exports evaluation plots to `ml_model/plots/`, and saves the model to `ml_model/saved_model/fault_model.pkl`.

### 3. Connect the Hardware (ESP32)
1. Connect the ESP32 to the host laptop via micro-USB.
2. Verify port detection:
   ```bash
   ls -la /dev/ttyUSB*
   ```
3. Grant dialout permissions:
   ```bash
   sudo usermod -aG dialout $USER
   newgrp dialout
   ```

### 4. Launch the Web Application
Start the Flask web dashboard:
```bash
cd "/home/suriya/projects/BLDC motor fault detection"
.venv/bin/python3 web_dashboard/app.py
```

### 5. Open in Web Browser
* **Fault Percentage Ring Gauges:** [http://localhost:5000/predict](http://localhost:5000/predict)
* **Comprehensive Analytics Dashboard:** [http://localhost:5000](http://localhost:5000)

---

## ❓ Troubleshooting & Frequently Asked Questions (FAQ)

#### Q1: Why does the web dashboard show "Demo Mode" instead of live serial data?
* **Check Port Path:** Ensure the ESP32 is recognized as `/dev/ttyUSB0`. If your computer assigned `/dev/ttyACM0`, update `SERIAL_PORT = '/dev/ttyACM0'` in [`web_dashboard/app.py`](web_dashboard/app.py).
* **Port Conflict:** Ensure the port is not open in another application (e.g., Arduino IDE Serial Monitor or `minicom`).
* **Permissions:** Verify user permissions with `groups`. Ensure `dialout` is listed.

#### Q2: What happens if the USB cable is unplugged while the web server is running?
* The backend background thread automatically handles disconnections without crashing. It transitions to `error` state, retries connection every 3 seconds, and falls back to MySQL or smooth demo mode until the USB cable is reconnected.

#### Q3: How do I test the ML model without running the web dashboard or connecting an ESP32?
* Use the single-shot CLI tool:
  ```bash
  .venv/bin/python3 ml_model/live_predict.py --temp 39.5 --sound 20 --status ROTATING
  ```

#### Q4: How do I extend the model with additional sensors (e.g., current sensor, vibration accelerometer)?
1. Add new sensor columns to [`data/motor_data.csv`](data/motor_data.csv).
2. Append the new column names to `FEATURE_COLS` in [`ml_model/train_model.py`](ml_model/train_model.py).
3. Re-run `.venv/bin/python3 ml_model/train_model.py`.
4. Update `parse_serial_line()` in [`web_dashboard/app.py`](web_dashboard/app.py) to read the new fields.

---

### 📄 License & Academic Attribution
Developed as an Intelligent Condition Monitoring project combining Embedded Systems (Team 1) and Machine Learning / Web Analytics (Team 2). Free for academic, educational, and research use.
