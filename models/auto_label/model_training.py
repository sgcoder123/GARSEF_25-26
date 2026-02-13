
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


def calculate_features(df, window_size=30):
    """
    Calculate processed features from raw telemetry that indicate fatigue.

    Features calculated:
    - Steering variability (weaving)
    - Steering correction frequency
    - Speed consistency
    - Lateral movement patterns
    - Brake frequency
    - Throttle smoothness
    - And more driving behavior metrics

    Args:
        df: DataFrame with raw telemetry (speed, steering, throttle, brake, etc.)
        window_size: Rolling window size (default: 30 data points)

    Returns:
        DataFrame with calculated features
    """
    print(f"  Calculating features with window size: {window_size}")


    data = df.copy()


    data.columns = data.columns.str.lower()


    column_mapping = {
        'posx': 'position_x',
        'posy': 'position_y',
        'posz': 'position_z'
    }
    data = data.rename(columns=column_mapping)


    required_cols = ['speed', 'steering', 'throttle', 'brake', 'position_x', 'position_y']
    missing_cols = [col for col in required_cols if col not in data.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    features = {}


    print("    - Calculating steering features...")
    features['steering_variability'] = data['steering'].rolling(window=window_size, min_periods=1).std()
    features['steering_mean_abs'] = data['steering'].abs().rolling(window=window_size, min_periods=1).mean()


    steering_changes = data['steering'].diff().abs()
    features['steering_corrections'] = (steering_changes > 0.1).rolling(window=window_size, min_periods=1).sum()


    features['steering_rate_mean'] = steering_changes.rolling(window=window_size, min_periods=1).mean()
    features['steering_rate_std'] = steering_changes.rolling(window=window_size, min_periods=1).std()


    print("    - Calculating speed features...")
    features['speed_mean'] = data['speed'].rolling(window=window_size, min_periods=1).mean()
    features['speed_consistency'] = data['speed'].rolling(window=window_size, min_periods=1).std()
    features['speed_variation'] = features['speed_consistency'] / (features['speed_mean'] + 1e-6)


    print("    - Calculating lateral movement features...")
    position_y_changes = data['position_y'].diff().abs()
    features['lateral_movement_mean'] = position_y_changes.rolling(window=window_size, min_periods=1).mean()
    features['lateral_movement_std'] = position_y_changes.rolling(window=window_size, min_periods=1).std()
    features['position_y_variability'] = data['position_y'].rolling(window=window_size, min_periods=1).std()


    print("    - Calculating brake features...")
    features['brake_frequency'] = (data['brake'] > 0.1).rolling(window=window_size, min_periods=1).sum()
    features['brake_mean'] = data['brake'].rolling(window=window_size, min_periods=1).mean()
    features['brake_variability'] = data['brake'].rolling(window=window_size, min_periods=1).std()


    print("    - Calculating throttle features...")
    throttle_changes = data['throttle'].diff().abs()
    features['throttle_smoothness'] = throttle_changes.rolling(window=window_size, min_periods=1).mean()
    features['throttle_variability'] = data['throttle'].rolling(window=window_size, min_periods=1).std()
    features['throttle_mean'] = data['throttle'].rolling(window=window_size, min_periods=1).mean()


    print("    - Calculating position features...")
    features['position_x_std'] = data['position_x'].rolling(window=window_size, min_periods=1).std()


    if 'wheel_speed' in data.columns:
        features['wheel_speed_mean'] = data['wheel_speed'].rolling(window=window_size, min_periods=1).mean()
        features['wheel_speed_std'] = data['wheel_speed'].rolling(window=window_size, min_periods=1).std()

    if 'rpm' in data.columns:
        features['rpm_mean'] = data['rpm'].rolling(window=window_size, min_periods=1).mean()
        features['rpm_std'] = data['rpm'].rolling(window=window_size, min_periods=1).std()


    features['driving_duration'] = np.arange(len(data))


    feature_df = pd.DataFrame(features)


    print("    - Cleaning NaN and infinite values...")
    feature_df = feature_df.replace([np.inf, -np.inf], np.nan)
    feature_df = feature_df.fillna(0)

    print(f"  [OK] Calculated {len(feature_df.columns)} features")

    return feature_df


def load_and_process_data(data_folder, window_size=30):
    """
    Load all CSV files from data folder with automatic label detection.

    Files with "alert" in name -> label = 0 (Alert/Normal)
    Files with "fatigued" in name -> label = 1 (Fatigued)

    Args:
        data_folder: Path to folder containing CSV files
        window_size: Rolling window size for feature calculation

    Returns:
        X: Feature matrix (processed features)
        y: Labels (0=Alert, 1=Fatigued)
        feature_names: List of feature column names
    """
    data_path = Path(data_folder)

    if not data_path.exists():
        raise FileNotFoundError(f"Data folder not found: {data_path}")


    csv_files = list(data_path.glob("*.csv"))

    if not csv_files:
        raise ValueError(f"No CSV files found in {data_path}")

    print(f"\n{'='*60}")
    print(f"LOADING DATA FROM: {data_path}")
    print(f"{'='*60}")
    print(f"Found {len(csv_files)} CSV files\n")

    all_features = []
    all_labels = []
    file_stats = {'alert': 0, 'fatigued': 0, 'unknown': 0}

    for csv_file in csv_files:
        filename = csv_file.name.lower()






        if 'normal' in filename or 'alert' in filename:
            label = 0
            label_name = 'Alert/Normal'
            file_stats['alert'] += 1
        elif 'drowsy' in filename or 'fatigued' in filename or 'severely' in filename or 'tired' in filename:
            label = 1
            label_name = 'Fatigued'
            file_stats['fatigued'] += 1
        else:
            print(f"[WARN] Warning: Cannot auto-detect label for {csv_file.name}, skipping...")
            file_stats['unknown'] += 1
            continue

        print(f"Processing: {csv_file.name} -> Label: {label_name} ({label})")

        try:

            raw_data = pd.read_csv(csv_file)


            raw_data.columns = raw_data.columns.str.lower()

            print(f"  Loaded {len(raw_data)} rows")


            features = calculate_features(raw_data, window_size=window_size)


            labels = np.full(len(features), label)

            all_features.append(features)
            all_labels.extend(labels)

            print(f"  [OK] Processed successfully\n")

        except Exception as e:
            print(f"  [ERROR] Error processing {csv_file.name}: {e}\n")
            continue

    if not all_features:
        raise ValueError(
            "No valid data files processed!\n"
            "Ensure CSV files have 'alert' or 'fatigued' in their names\n"
            "And contain required columns: speed, steering, throttle, brake, position_x, position_y"
        )


    print(f"{'='*60}")
    print("DATA SUMMARY")
    print(f"{'='*60}")
    print(f"Files processed:")
    print(f"  Alert/Normal: {file_stats['alert']}")
    print(f"  Fatigued: {file_stats['fatigued']}")
    print(f"  Skipped (unknown): {file_stats['unknown']}")

    combined_df = pd.concat(all_features, ignore_index=True)
    y = np.array(all_labels)

    print(f"\nTotal samples: {len(combined_df)}")
    print(f"Features per sample: {len(combined_df.columns)}")
    print(f"Label distribution:")
    print(f"  Alert (0): {np.sum(y == 0)} samples ({100*np.sum(y==0)/len(y):.1f}%)")
    print(f"  Fatigued (1): {np.sum(y == 1)} samples ({100*np.sum(y==1)/len(y):.1f}%)")
    print()


    unique_labels = np.unique(y)
    if len(unique_labels) < 2:
        if 0 in unique_labels:
            raise ValueError(
                "\n[ERROR] Only Alert/Normal data found!\n"
                "You need BOTH Alert/Normal AND Fatigued data to train.\n\n"
                "Collect more data with these fatigue levels:\n"
                "  - Drowsy (mildly fatigued)\n"
                "  - Fatigued (moderately tired)\n"
                "  - Severely_Fatigued (very tired)\n\n"
                "Run: python gautam_collect_telemetry.py\n"
                "And choose fatigue levels 3, 4, or 5"
            )
        else:
            raise ValueError(
                "\n[ERROR] Only Fatigued data found!\n"
                "You need BOTH Alert/Normal AND Fatigued data to train.\n\n"
                "Collect more data with these fatigue levels:\n"
                "  - Normal (well-rested, baseline)\n"
                "  - Alert (fully awake and attentive)\n\n"
                "Run: python gautam_collect_telemetry.py\n"
                "And choose fatigue levels 1 or 2"
            )

    return combined_df.values, y, combined_df.columns.tolist()


def backup_existing_model(model_path, backup_folder):
    """
    Backup existing model with timestamp before overwriting.

    Args:
        model_path: Path to existing model
        backup_folder: Path to backup folder
    """
    if not model_path.exists():
        return

    backup_path = Path(backup_folder)
    backup_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_name = f"{model_path.stem}_{timestamp}{model_path.suffix}"
    backup_file = backup_path / backup_name


    import shutil
    shutil.copy2(model_path, backup_file)

    print(f"[OK] Backed up existing model to: {backup_file}")


def train_model(X, y, feature_names):
    """
    Train Random Forest classifier with specified parameters.

    Args:
        X: Feature matrix
        y: Labels
        feature_names: List of feature names

    Returns:
        model: Trained classifier
        scaler: Fitted scaler
        metrics: Dictionary of performance metrics
    """
    print(f"{'='*60}")
    print("TRAINING MODEL")
    print(f"{'='*60}\n")


    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Train label distribution: Alert={np.sum(y_train==0)}, Fatigued={np.sum(y_train==1)}")
    print(f"Test label distribution: Alert={np.sum(y_test==0)}, Fatigued={np.sum(y_test==1)}\n")


    print("Normalizing features with StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("[OK] Normalization complete\n")


    print("Training Random Forest classifier...")
    print("  Parameters: n_estimators=100, max_depth=10")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
        verbose=0
    )

    model.fit(X_train_scaled, y_train)
    print("[OK] Training complete!\n")


    print(f"{'='*60}")
    print("MODEL EVALUATION")
    print(f"{'='*60}\n")


    train_pred = model.predict(X_train_scaled)
    test_pred = model.predict(X_test_scaled)


    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)

    print(f"Training Accuracy: {train_acc:.4f} ({train_acc*100:.2f}%)")
    print(f"Testing Accuracy:  {test_acc:.4f} ({test_acc*100:.2f}%)\n")


    print("Classification Report:")
    unique_labels = sorted(np.unique(y))
    label_names = []
    for label in unique_labels:
        if label == 0:
            label_names.append('Alert')
        else:
            label_names.append('Fatigued')

    print(classification_report(y_test, test_pred, labels=unique_labels, target_names=label_names))


    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, test_pred, labels=unique_labels)


    if len(unique_labels) == 2:
        print(f"                Predicted Alert  Predicted Fatigued")
        print(f"Actual Alert           {cm[0][0]:6d}          {cm[0][1]:6d}")
        print(f"Actual Fatigued        {cm[1][0]:6d}          {cm[1][1]:6d}")
    elif 0 in unique_labels:
        print(f"                Predicted Alert")
        print(f"Actual Alert           {cm[0][0]:6d}")
    else:
        print(f"                Predicted Fatigued")
        print(f"Actual Fatigued        {cm[0][0]:6d}")
    print()


    print("Feature Importance Ranking (Top 15):")
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    for idx, (_, row) in enumerate(feature_importance.head(15).iterrows(), 1):
        print(f"  {idx:2d}. {row['feature']:30s} {row['importance']:.6f}")

    metrics = {
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'confusion_matrix': cm,
        'feature_importance': feature_importance
    }

    return model, scaler, metrics


def save_model(model, scaler, feature_names, save_dir):
    """
    Save trained model, scaler, and feature names with backups.

    Args:
        model: Trained classifier
        scaler: Fitted scaler
        feature_names: List of feature names
        save_dir: Directory to save model files
    """
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    backup_path = save_path / "backups"

    print(f"\n{'='*60}")
    print("SAVING MODEL")
    print(f"{'='*60}\n")


    model_file = save_path / "fatigue_model.pkl"
    scaler_file = save_path / "scaler.pkl"
    features_file = save_path / "feature_names.pkl"


    if model_file.exists():
        print("Backing up existing models...")
        backup_existing_model(model_file, backup_path)
        backup_existing_model(scaler_file, backup_path)
        backup_existing_model(features_file, backup_path)
        print()


    print("Saving new model files...")
    joblib.dump(model, model_file)
    print(f"[OK] Model saved: {model_file}")

    joblib.dump(scaler, scaler_file)
    print(f"[OK] Scaler saved: {scaler_file}")

    joblib.dump(feature_names, features_file)
    print(f"[OK] Feature names saved: {features_file}")

    print(f"\n{'='*60}")
    print("MODEL TRAINING COMPLETE!")
    print(f"{'='*60}")
    print(f"\nModel files saved to: {save_path}")
    print(f"Backups saved to: {backup_path}")


def predict_fatigue(csv_file, model_path, scaler_path, features_path, window_size=30):
    """
    Predict fatigue probability from a new CSV file.

    Args:
        csv_file: Path to CSV file with driving data
        model_path: Path to trained model
        scaler_path: Path to scaler
        features_path: Path to feature names
        window_size: Rolling window size (should match training)

    Returns:
        predictions: Array of predictions (0=Alert, 1=Fatigued)
        probabilities: Array of fatigue probabilities
    """
    print(f"\n{'='*60}")
    print("PREDICTING FATIGUE")
    print(f"{'='*60}\n")


    print("Loading model components...")
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    feature_names = joblib.load(features_path)
    print("[OK] Model loaded\n")


    print(f"Processing: {csv_file}")
    raw_data = pd.read_csv(csv_file)
    raw_data.columns = raw_data.columns.str.lower()

    print(f"  Loaded {len(raw_data)} rows")


    features = calculate_features(raw_data, window_size=window_size)


    features = features[feature_names]


    features_scaled = scaler.transform(features.values)


    predictions = model.predict(features_scaled)
    probabilities = model.predict_proba(features_scaled)


    fatigue_prob = probabilities[:, 1]
    avg_fatigue_prob = np.mean(fatigue_prob)
    max_fatigue_prob = np.max(fatigue_prob)

    print(f"\n{'='*60}")
    print("PREDICTION RESULTS")
    print(f"{'='*60}")
    print(f"Total predictions: {len(predictions)}")
    print(f"Alert predictions: {np.sum(predictions == 0)} ({100*np.sum(predictions==0)/len(predictions):.1f}%)")
    print(f"Fatigued predictions: {np.sum(predictions == 1)} ({100*np.sum(predictions==1)/len(predictions):.1f}%)")
    print(f"\nFatigue Probability:")
    print(f"  Average: {avg_fatigue_prob:.4f} ({avg_fatigue_prob*100:.2f}%)")
    print(f"  Maximum: {max_fatigue_prob:.4f} ({max_fatigue_prob*100:.2f}%)")

    if avg_fatigue_prob > 0.6:
        print(f"\n[WARN] WARNING: High fatigue detected!")
    elif avg_fatigue_prob > 0.4:
        print(f"\n[CAUTION] CAUTION: Moderate fatigue levels")
    else:
        print(f"\n[OK] Alert state detected")

    return predictions, probabilities


def main():
    print("\n" + "="*60)
    print("DRIVER FATIGUE DETECTION MODEL TRAINING")
    print("8th Grade Science Fair Project")
    print("="*60 + "\n")


    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent


    data_folder = project_root / "DATA" / "RAW"


    model_save_dir = script_dir


    processed_folder = project_root / "DATA" / "PROCESSED"
    processed_folder.mkdir(parents=True, exist_ok=True)

    print(f"Configuration:")
    print(f"  Data folder: {data_folder}")
    print(f"  Model save location: {model_save_dir}")
    print(f"  Processed data folder: {processed_folder}")

    try:

        X, y, feature_names = load_and_process_data(data_folder, window_size=30)


        print(f"{'='*60}")
        print("SAVING PROCESSED DATA")
        print(f"{'='*60}\n")
        processed_df = pd.DataFrame(X, columns=feature_names)
        processed_df['label'] = y
        processed_file = processed_folder / "ALL_SESSIONS_PROCESSED.csv"
        processed_df.to_csv(processed_file, index=False)
        print(f"[OK] Saved processed data to: {processed_file}\n")


        model, scaler, metrics = train_model(X, y, feature_names)


        save_model(model, scaler, feature_names, model_save_dir)

        print("\n" + "="*60)
        print("NEXT STEPS")
        print("="*60)
        print("\nTo predict fatigue on a new CSV file, use:")
        print("  from model_training import predict_fatigue")
        print("  predictions, probs = predict_fatigue(")
        print("      'path/to/new_data.csv',")
        print("      'fatigue_model.pkl',")
        print("      'scaler.pkl',")
        print("      'feature_names.pkl'")
        print("  )")

    except FileNotFoundError as e:
        print(f"\n[ERROR] ERROR: {e}")
        print("\nPlease ensure:")
        print("  1. DATA/RAW/ folder exists")
        print("  2. CSV files are in DATA/RAW/")
        print("  3. Filenames contain 'alert' or 'fatigued'")
        print("  4. CSV files have required columns:")
        print("     - timestamp, speed, steering, throttle, brake")
        print("     - position_x, position_y, wheel_speed, rpm")
    except ValueError as e:
        print(f"\n[ERROR] ERROR: {e}")
    except Exception as e:
        print(f"\n[ERROR] UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
