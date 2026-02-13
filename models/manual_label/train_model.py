
import sys
import io

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


def calculate_features(df):
    """
    Calculate processed features from raw telemetry data.

    This function transforms raw sensor readings into meaningful features
    that indicate driving patterns associated with fatigue.

    Args:
        df: DataFrame with raw telemetry columns

    Returns:
        DataFrame with calculated features for model training
    """

    data = df.copy()


    window_size = 50

    features = {}


    features['speed_mean'] = data['Speed'].rolling(window=window_size, min_periods=1).mean()
    features['speed_std'] = data['Speed'].rolling(window=window_size, min_periods=1).std()
    features['speed_variation'] = features['speed_std'] / (features['speed_mean'] + 1e-6)


    features['speed_change_rate'] = data['Speed'].diff().abs().rolling(window=window_size, min_periods=1).mean()


    features['steering_mean_abs'] = data['Steering'].abs().rolling(window=window_size, min_periods=1).mean()
    features['steering_std'] = data['Steering'].rolling(window=window_size, min_periods=1).std()
    features['steering_rate_mean'] = data['SteeringRate'].abs().rolling(window=window_size, min_periods=1).mean()
    features['steering_rate_std'] = data['SteeringRate'].rolling(window=window_size, min_periods=1).std()
    features['steering_reversals'] = (data['Steering'].diff().abs() > 0.1).rolling(window=window_size, min_periods=1).sum()


    features['throttle_mean'] = data['Throttle'].rolling(window=window_size, min_periods=1).mean()
    features['throttle_std'] = data['Throttle'].rolling(window=window_size, min_periods=1).std()
    features['brake_mean'] = data['Brake'].rolling(window=window_size, min_periods=1).mean()
    features['brake_std'] = data['Brake'].rolling(window=window_size, min_periods=1).std()


    features['throttle_rate_mean'] = data['ThrottleRate'].abs().rolling(window=window_size, min_periods=1).mean()
    features['brake_rate_mean'] = data['BrakeRate'].abs().rolling(window=window_size, min_periods=1).mean()


    features['yaw_rate_mean'] = data['YawRate'].abs().rolling(window=window_size, min_periods=1).mean()
    features['yaw_rate_std'] = data['YawRate'].rolling(window=window_size, min_periods=1).std()


    features['accel_x_std'] = data['AccelX'].rolling(window=window_size, min_periods=1).std()
    features['accel_y_std'] = data['AccelY'].rolling(window=window_size, min_periods=1).std()
    features['accel_z_std'] = data['AccelZ'].rolling(window=window_size, min_periods=1).std()


    features['pos_x_std'] = data['PosX'].rolling(window=window_size, min_periods=1).std()
    features['pos_y_std'] = data['PosY'].rolling(window=window_size, min_periods=1).std()


    features['rpm_mean'] = data['RPM'].rolling(window=window_size, min_periods=1).mean()
    features['rpm_std'] = data['RPM'].rolling(window=window_size, min_periods=1).std()


    features['esc_active'] = data['ESC'].rolling(window=window_size, min_periods=1).sum()
    features['tcs_active'] = data['TCS'].rolling(window=window_size, min_periods=1).sum()
    features['abs_active'] = data['ABS'].rolling(window=window_size, min_periods=1).sum()


    feature_df = pd.DataFrame(features)


    feature_df = feature_df.fillna(0)

    return feature_df


def load_and_process_data(data_folder):
    """
    Load all raw CSV files and their labels, then process into features.
    Saves processed features to DATA/PROCESSED/ folder for inspection.

    Args:
        data_folder: Path to DATA folder

    Returns:
        X: Feature matrix (processed features)
        y: Labels (Normal, Alert, Fatigued)
        feature_names: List of feature column names
    """
    data_path = Path(data_folder)
    raw_path = data_path / "RAW"
    processed_path = data_path / "PROCESSED"
    labels_path = data_path / "labels.csv"


    processed_path.mkdir(parents=True, exist_ok=True)


    if not labels_path.exists():
        raise FileNotFoundError(
            f"Labels file not found: {labels_path}\n"
            "Please create labels.csv with columns: filename, route, label, session_num, duration_min, notes, date_recorded"
        )


    labels_df = pd.read_csv(labels_path)
    print(f"✓ Loaded labels: {len(labels_df)} sessions")
    print(f"  Label distribution:\n{labels_df['label'].value_counts()}\n")


    if not raw_path.exists():
        raise FileNotFoundError(
            f"RAW data folder not found: {raw_path}\n"
            "Please create DATA/RAW/ folder and add your CSV files there"
        )


    all_features = []
    all_labels = []

    for _, row in labels_df.iterrows():
        filename = row['filename']
        label = row['label']
        csv_path = raw_path / filename

        if not csv_path.exists():
            print(f"⚠ Warning: File not found: {csv_path}, skipping...")
            continue


        print(f"Processing: {filename} ({label})...")
        raw_data = pd.read_csv(csv_path)


        features = calculate_features(raw_data)


        features['label'] = label


        processed_filename = filename.replace('.csv', '_PROCESSED.csv')
        processed_file_path = processed_path / processed_filename
        features.to_csv(processed_file_path, index=False)
        print(f"  → Saved processed features to: {processed_filename}")

        all_features.append(features)
        all_labels.extend([label] * len(features))

    if not all_features:
        raise ValueError(
            "No data files found! Please ensure:\n"
            "1. CSV files are in DATA/RAW/ folder\n"
            "2. Filenames in labels.csv match actual files\n"
            "3. Files are not empty"
        )


    print(f"\n✓ Processed {len(all_features)} sessions")
    combined_df = pd.concat(all_features, ignore_index=True)


    combined_processed_path = processed_path / "ALL_SESSIONS_PROCESSED.csv"
    combined_df.to_csv(combined_processed_path, index=False)
    print(f"✓ Saved all processed data to: {combined_processed_path}\n")


    X = combined_df.drop('label', axis=1)
    y = combined_df['label']

    print(f"✓ Total samples: {len(X)}")
    print(f"✓ Features per sample: {len(X.columns)}")
    print(f"✓ Label distribution:\n{y.value_counts()}\n")

    return X, y, X.columns.tolist()


def train_model(X, y, feature_names):
    """
    Train a Random Forest classifier for fatigue detection.

    Args:
        X: Feature matrix
        y: Labels
        feature_names: List of feature names

    Returns:
        model: Trained classifier
        scaler: Fitted data scaler
        metrics: Dictionary of performance metrics
    """
    print("=" * 50)
    print("TRAINING MODEL")
    print("=" * 50)


    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}\n")


    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)


    print("Training Random Forest classifier...")
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=30,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        bootstrap=True,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    model.fit(X_train_scaled, y_train)
    print("✓ Training complete!\n")


    print("=" * 50)
    print("MODEL EVALUATION")
    print("=" * 50)


    train_pred = model.predict(X_train_scaled)
    train_acc = accuracy_score(y_train, train_pred)
    print(f"\nTraining Accuracy: {train_acc:.4f} ({train_acc:.2%})")


    test_pred = model.predict(X_test_scaled)
    test_acc = accuracy_score(y_test, test_pred)
    print(f"Testing Accuracy:  {test_acc:.4f} ({test_acc:.2%})")
    print(f"\n>>> FINAL MODEL ACCURACY: {test_acc:.4f} ({test_acc:.2%}) <<<\n")


    print("Classification Report:")
    print(classification_report(y_test, test_pred))


    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, test_pred)
    labels = sorted(y.unique())


    print(f"\n{'':12}", end='')
    for label in labels:
        print(f"{label:12}", end='')
    print()
    for i, label in enumerate(labels):
        print(f"{label:12}", end='')
        for j in range(len(labels)):
            print(f"{cm[i][j]:12}", end='')
        print()
    print()


    print("Top 10 Most Important Features:")
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    for idx, row in feature_importance.head(10).iterrows():
        print(f"  {row['feature']:30} {row['importance']:.4f}")

    metrics = {
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'feature_importance': feature_importance
    }

    return model, scaler, metrics


def save_model(model, scaler, feature_names, save_dir, metrics=None):
    """
    Save trained model, scaler, and metadata.

    Args:
        model: Trained classifier
        scaler: Fitted scaler
        feature_names: List of feature names
        save_dir: Directory to save model files
        metrics: Dictionary with training metrics (optional)
    """
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)


    model_path = save_path / "fatigue_model.pkl"
    joblib.dump(model, model_path)
    print(f"\n✓ Model saved to: {model_path}")


    scaler_path = save_path / "scaler.pkl"
    joblib.dump(scaler, scaler_path)
    print(f"✓ Scaler saved to: {scaler_path}")


    features_path = save_path / "feature_names.pkl"
    joblib.dump(feature_names, features_path)
    print(f"✓ Feature names saved to: {features_path}")


    if metrics and 'test_accuracy' in metrics:
        accuracy_path = save_path / "model_accuracy.txt"
        with open(accuracy_path, 'w') as f:
            f.write(f"{metrics['test_accuracy']:.6f}")
        print(f"✓ Model accuracy saved to: {accuracy_path}")

    print(f"\n{'=' * 50}")
    print("MODEL TRAINING COMPLETE!")
    print(f"{'=' * 50}")
    if metrics and 'test_accuracy' in metrics:
        print(f"\nFINAL TESTING ACCURACY: {metrics['test_accuracy']:.4f} ({metrics['test_accuracy']:.2%})")
    print(f"\nYour model is ready to use for real-time fatigue detection.")
    print(f"Model files are in: {save_path}")


def main():
    print("\n" + "=" * 50)
    print("FATIGUE DETECTION MODEL TRAINING")
    print("=" * 50 + "\n")


    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent
    data_folder = project_root / "DATA"
    model_save_dir = script_dir

    print(f"Project root: {project_root}")
    print(f"Data folder: {data_folder}")
    print(f"Model save location: {model_save_dir}\n")

    try:

        print("=" * 50)
        print("LOADING AND PROCESSING DATA")
        print("=" * 50 + "\n")
        X, y, feature_names = load_and_process_data(data_folder)


        model, scaler, metrics = train_model(X, y, feature_names)


        save_model(model, scaler, feature_names, model_save_dir, metrics)

    except FileNotFoundError as e:
        print(f"\n❌ ERROR: {e}")
        print("\nPlease ensure your project structure looks like this:")
        print("""
AI FATIGUE DETECTION/
├── DATA/
│   ├── RAW/
│   │   ├── Route1_Normal_001.csv
│   │   ├── Route1_Alert_001.csv
│   │   ├── Route1_Fatigued_001.csv
│   │   └── ...
│   └── labels.csv
├── MODELS/
│   └── MODEL_SCIKIT/
│       └── train_model.py (this file)
└── SCRIPTS_AND_COLLECTION/
        """)
    except ValueError as e:
        print(f"\n❌ ERROR: {e}")
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
