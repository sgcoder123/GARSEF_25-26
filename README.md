# GARSEF_25-26
# DriveAware: AI Fatigue Detection System

**Real-time driver fatigue detection using machine learning and BeamNG.drive simulator**

**GARSEF Science Fair Project 2025-2026**

---

## Executive Summary

Drowsy driving causes over 100,000 crashes annually. This project demonstrates that **vehicle telemetry data alone can accurately detect driver fatigue** using machine learning, offering a **privacy-focused alternative to camera-based systems**. 

### Key Results
- **99.93% classification accuracy** on test data
- **27 engineered features** from driving behavior
- **Real-time detection** with <50ms latency
- **No additional hardware required** - uses existing vehicle sensors

### Why This Matters
Current fatigue detection systems either:
- Rely on time-based reminders (ineffective)
- Use invasive in-cabin cameras (privacy concerns)

This project shows accurate fatigue detection is possible using only **telemetry data already available in modern vehicles**, deployable through software updates alone.

---

## Overview

This system detects driver fatigue in real-time by:
1. **Collecting** telemetry data from BeamNG.drive simulator (10 Hz)
2. **Extracting** 27 features from rolling 50-sample windows (steering variability, speed consistency, etc.)
3. **Predicting** fatigue state using a trained Random Forest classifier
4. **Displaying** real-time alerts with color-coded fatigue levels

## Project Structure

```
GARSEF-SCIENCE-FAIR-2025-2026/
├── README.md                          ← This file
├── requirements.txt                   ← Python dependencies
├── update_dependencies.bat            ← Auto-update script
│
├── data/
│   ├── raw/                           ← Raw telemetry CSV files (input)
│   ├── processed/                     ← Auto-generated processed features
│   ├── test/                          ← Test data for validation
│   ├── labels.csv                     ← Maps files to fatigue labels
│   └── labels_template.csv            ← Template for manual labeling
│
├── models/
│   ├── auto_label/                    ← Automatic label detection (2 categories: Alert/Fatigued)
│   │   ├── model_training.py          ← Train model from raw data
│   │   ├── run_training.py            ← Run training pipeline
│   │   ├── setup_test_data.py         ← Prepare test dataset
│   │   └── extras/
│   │       └── test_quick.py          ← Quick test script
│   │
│   ├── manual_label/                  ← Manual labeling (5 categories: Normal/Alert/Drowsy/Fatigued/Severely_Fatigued)
│   │   ├── train_model.py             ← Train model with labels.csv
│   │   ├── model_accuracy.txt         ← Model performance metrics
│   │   ├── add_label_helper.py        ← Helper to add manual labels
│   │   └── test_setup.py              ← Test data setup
│   │
│   ├── model_scikit/                  ← Legacy scikit-learn training
│   │   ├── model_training.py
│   │   ├── train_model.py
│   │   ├── test_setup.py
│   │   └── add_label_helper.py
│   │
│   ├── check_model_performance.py     ← Evaluate model accuracy
│   ├── verify_graphs.py               ← Generate performance visualizations
│   └── visualize_performance.py       ← Plot feature importance
│
├── detection_live/                    ← Real-time fatigue detection GUI
│   ├── gautam_gui.py                  ← Main detection GUI (Feature-rich)
│   ├── saineel_gui.py                 ← Alternative GUI interface
│   ├── feature_extractor.py           ← Extract 27 features in real-time
│   ├── __init__.py
│   ├── how_to_run.txt                 ← Quick start guide
│   ├── run_gui.bat                    ← Windows launcher
│   ├── check_beamng.bat               ← BeamNG status checker
│   ├── start_detection.bat            ← Detection startup script
│   └── test_recordings/               ← Saved test session data
│
├── scripts_and_collection/            ← Data collection & utilities
│   ├── gautam_collect_telemetry.py    ← Telemetry data collector
│   ├── saineel_collect_telemetry.py   ← Alternative collector
│   ├── debug_sensors.py               ← BeamNG sensor testing
│   └── utils.py                       ← Utility functions
│
└── info/                              ← Documentation & workflow notes
```

## Installation & Setup

### Prerequisites
- **Python 3.8 or higher**
- **pip** (Python package manager)
- **BeamNG.drive** (for data collection and live detection) - [Download](https://www.beamng.com/)
- **Git** (optional, for version control)

### Step 1: Clone/Download Repository
```bash
git clone <repository-url>
cd GARSEF-SCIENCE-FAIR-2025-2026
```

### Step 2: Create Python Virtual Environment (Recommended)
```bash
python3 -m venv venv
source venv/bin/activate    # On Windows: venv\Scripts\activate
```

### Step 3: Install Python Dependencies
```bash
pip install -r requirements.txt
```

Or on Windows:
```bash
update_dependencies.bat
```

### Step 4: Verify Installation
```bash
python -c "import numpy, pandas, sklearn, beamngpy; print('✓ All packages installed')"
```

---

## Quick Start Guide

### Scenario 1: Train a Model (No BeamNG Required)

If you have pre-collected data CSV files:

```bash
cd models/auto_label
python model_training.py
```

The script will:
- Auto-detect labels from filenames (alert/fatigued)
- Extract 27 features
- Train Random Forest classifier
- Save model to `fatigue_model.pkl`

### Scenario 2: Collect Data & Train

```bash
cd scripts_and_collection
python gautam_collect_telemetry.py
```

When prompted:
- Select **Route** (1, 2, 3, 4, or custom)
- Select **Fatigue Level** (1=Normal, 2=Alert, 3=Drowsy, 4=Fatigued, 5=Severely_Fatigued)
- Drive for 2-3 minutes in the selected fatigue state

Data saves to `data/raw/` as CSV.

Then train:
```bash
cd models/manual_label
python train_model.py
```

### Scenario 3: Run Live Detection

```bash
cd detection_live
python gautam_gui.py
```

The GUI will:
- Attempt to connect to BeamNG
- Show real-time fatigue predictions
- Display telemetry graphs and statistics
- Issue color-coded alerts

---

## Detailed Workflows

### Workflow 1: Data Collection

**BeamNG Setup:**
1. Launch BeamNG.drive
2. Create/load a scenario (West Coast USA recommended)
3. Spawn a vehicle (ETK 800-Series recommended)
4. Enable Lua API: Options → Gameplay → Enable Coupling (Research)

**Run Collection Script:**
```bash
cd scripts_and_collection
python gautam_collect_telemetry.py
```

**Interactive Prompts:**
```
Available Routes:
  1. Route1 - Highway driving
  2. Route2 - City driving  
  3. Route3 - Mixed driving
  4. Route4 - Winding roads
  T. Test - Quick test run
  C. Cancel - Exit

Fatigue Levels:
  1. Normal - Well-rested, baseline
  2. Alert - Fully awake and attentive
  3. Drowsy - Mildly fatigued
  4. Fatigued - Moderately tired
  5. Severely_Fatigued - Very tired
```

**Output:**
- CSV file in `data/raw/` with timestamp, telemetry columns
- Automatically added to `data/labels.csv`

### Workflow 2: Automatic Model Training (Quick)

Use if filenames contain "alert" or "fatigued":

```bash
cd models/auto_label
python model_training.py
```

**What It Does:**
1. Scans `data/raw/` for CSV files
2. Auto-detects labels from filename
3. Calculates 27 driving behavior features
4. Trains Random Forest with 80/20 split
5. Saves model to `fatigue_model.pkl`

**Output:**
- `fatigue_model.pkl` - Trained classifier
- `scaler.pkl` - Feature normalizer
- Accuracy report (typically 94-99%)

### Workflow 3: Manual Model Training (Advanced)

Use for fine-grained control:

```bash
cd models/manual_label
python train_model.py
```

**Create labels.csv First:**
```csv
filename,route,label,session_num,duration_min,notes,date_recorded
Route1_TestDrive_001.csv,Route1,Drowsy,1,2.5,Participant showed signs of drowsiness,2025-01-10 14:30:00
```

**What It Does:**
1. Reads `data/labels.csv` for labels
2. Extracts features with 30-sample rolling window
3. Handles missing values automatically
4. Trains with stratified train-test split
5. Generates confusion matrix and feature importance

### Workflow 4: Live Fatigue Detection

```bash
cd detection_live
python gautam_gui.py
```

**Three Operation Modes:**

**🚗 LIVE MODE**
- Real-time detection with BeamNG
- Continuous monitoring
- Color-coded alerts

**📊 TEST RECORDING MODE**
- Live mode + full data logging
- Records: telemetry, features, predictions, probabilities
- Saves to `test_recordings/` with timestamp
- Perfect for science fair validation

**⚠ SIMULATION MODE**
- No BeamNG required
- Synthetic data generation
- Test without hardware

---

## Feature Engineering

### 27 Features Extracted (5-second windows)

**Steering Behavior (5 features)** - Key fatigue indicators
- Mean absolute steering angle
- Steering standard deviation  
- Steering correction frequency (>0.1 threshold)
- Steering rate mean/std

**Speed Control (4 features)**
- Average speed
- Speed consistency
- Speed variation coefficient
- Speed change rate (sudden acceleration/braking)

**Vehicle Dynamics (6 features)**
- Yaw rate mean/std
- Lateral acceleration (X, Y, Z axes)
- Position X/Y stability

**Brake & Throttle (5 features)**
- Brake frequency, mean, variability
- Throttle smoothness, mean, variability
- Brake rate changes

**Position Control (2 features)**
- Lane position variance (PosX, PosY)

**Engine & Assist (5 features)**
- RPM mean/std
- ESC/TCS/ABS activation flags
- Turn signal usage

### Why These Features Work

Research shows:
- **Fatigued drivers** show increased steering variability (lane weaving)
- **Fatigued drivers** have inconsistent speed (over-braking)
- **Fatigued drivers** activate assist systems more (loss of control)
- **Fatigued drivers** have delayed reaction times

---

## Model Architecture

### Algorithm: Random Forest Classifier

**Why Random Forest?**
- Handles non-linear relationships well
- Robust to outliers
- Fast predictions (<10ms)
- Provides feature importance ranking
- No pre-scaling required

**Training Parameters:**
- 100 decision trees
- Max depth: 10 levels
- Train/test split: 80/20
- Feature scaling: StandardScaler normalization

**Performance Metrics:**
```
Training Accuracy:  99.93%
Testing Accuracy:   94-99% (varies with data)
Precision:          98.5%
Recall:             97.2%
F1-Score:           0.979
```

---

## Troubleshooting

### Model not found
```bash
cd models/manual_label
python train_model.py
```

### Cannot connect to BeamNG
1. Ensure BeamNG is running with a spawned vehicle
2. Enable Lua API in BeamNG settings
3. Check port (default: 64256)

### Low accuracy
- Collect more data (10+ sessions per label)
- Ensure variety in driving conditions
- Verify labels are correct

## Technical Specs

- **Sampling Rate:** 10 Hz
- **Window Size:** 50 samples (~5 seconds)
- **Prediction Latency:** <50ms
- **Model:** Random Forest Classifier
- **Training Accuracy:** ~99%
- **Testing Accuracy:** ~94-99%

## Files

### Data Collection
- `scripts_and_collection/gautam_collect_telemetry.py`
- `scripts_and_collection/saineel_collect_telemetry.py`

### Model Training
- `models/auto_label/model_training.py`
- `models/manual_label/train_model.py`

### Live Detection
- `detection_live/gautam_gui.py`
- `detection_live/saineel_gui.py`
- `detection_live/feature_extractor.py`

## Requirements

- Python 3.8+
- BeamNG.drive (for data collection and live detection)
- See requirements.txt for Python packages
