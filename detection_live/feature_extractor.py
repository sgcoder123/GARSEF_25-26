
import numpy as np
import pandas as pd
from collections import deque


class FeatureExtractor:

    def __init__(self, window_size=50):
        """
        Initialize feature extractor

        Args:
            window_size: Number of samples to use for feature calculation (default: 50 = ~5 seconds at 10Hz)
        """
        self.window_size = window_size
        self.data_buffer = deque(maxlen=window_size)
        self.sample_count = 0

    def add_sample(self, telemetry_data):
        """
        Add a new telemetry sample to the buffer

        Args:
            telemetry_data: Dictionary with keys: Speed, Steering, Throttle, Brake, RPM, etc.
        """

        sanitized_data = {}
        for key, value in telemetry_data.items():
            try:

                float_val = float(value)

                if not np.isfinite(float_val):
                    float_val = 0.0
                sanitized_data[key] = float_val
            except (ValueError, TypeError):

                sanitized_data[key] = 0.0

        self.data_buffer.append(sanitized_data)
        self.sample_count += 1

    def is_ready(self):
        return len(self.data_buffer) >= self.window_size

    def extract_features(self):
        """
        Calculate 27 features from current data buffer

        Returns:
            Dictionary with feature names and values, or None if not enough data
        """
        if not self.is_ready():
            return None


        df = pd.DataFrame(list(self.data_buffer))

        features = {}


        if 'Steering' in df.columns:
            steering = df['Steering'].values
            features['steering_mean_abs'] = np.mean(np.abs(steering))
            features['steering_std'] = np.std(steering)
            features['steering_rate_mean'] = np.mean(np.abs(np.diff(steering)))
            features['steering_rate_std'] = np.std(np.diff(steering))

            features['steering_reversals'] = np.sum(np.abs(np.diff(steering)) > 0.1)
        else:
            features['steering_mean_abs'] = 0.0
            features['steering_std'] = 0.0
            features['steering_rate_mean'] = 0.0
            features['steering_rate_std'] = 0.0
            features['steering_reversals'] = 0.0


        if 'Speed' in df.columns:
            speed = df['Speed'].values
            features['speed_mean'] = np.mean(speed)
            features['speed_std'] = np.std(speed)
            speed_mean = features['speed_mean']
            features['speed_variation'] = features['speed_std'] / speed_mean if speed_mean > 0 else 0.0

            features['speed_change_rate'] = np.mean(np.abs(np.diff(speed)))
        else:
            features['speed_mean'] = 0.0
            features['speed_std'] = 0.0
            features['speed_variation'] = 0.0
            features['speed_change_rate'] = 0.0


        if 'PosX' in df.columns:
            features['pos_x_std'] = np.std(df['PosX'].values)
        else:
            features['pos_x_std'] = 0.0

        if 'PosY' in df.columns:
            features['pos_y_std'] = np.std(df['PosY'].values)
        else:
            features['pos_y_std'] = 0.0


        if 'Brake' in df.columns:
            brake = df['Brake'].values
            features['brake_mean'] = np.mean(brake)
            features['brake_std'] = np.std(brake)
        else:
            features['brake_mean'] = 0.0
            features['brake_std'] = 0.0


        if 'Throttle' in df.columns:
            throttle = df['Throttle'].values
            features['throttle_mean'] = np.mean(throttle)
            features['throttle_std'] = np.std(throttle)
            throttle_rate = np.abs(np.diff(throttle))
            features['throttle_rate_mean'] = np.mean(throttle_rate)
            features['throttle_rate_std'] = np.std(throttle_rate)
        else:
            features['throttle_mean'] = 0.0
            features['throttle_std'] = 0.0
            features['throttle_rate_mean'] = 0.0
            features['throttle_rate_std'] = 0.0


        if 'RPM' in df.columns:
            rpm = df['RPM'].values
            features['rpm_mean'] = np.mean(rpm)
            features['rpm_std'] = np.std(rpm)
        else:
            features['rpm_mean'] = 0.0
            features['rpm_std'] = 0.0


        if 'AccelX' in df.columns:
            features['accel_x_std'] = np.std(df['AccelX'].values)
        else:
            features['accel_x_std'] = 0.0

        if 'AccelY' in df.columns:
            features['accel_y_std'] = np.std(df['AccelY'].values)
        else:
            features['accel_y_std'] = 0.0

        if 'AccelZ' in df.columns:
            features['accel_z_std'] = np.std(df['AccelZ'].values)
        else:
            features['accel_z_std'] = 0.0


        if 'YawRate' in df.columns:
            yaw_rate = df['YawRate'].values
            features['yaw_rate_mean'] = np.mean(np.abs(yaw_rate))
            features['yaw_rate_std'] = np.std(yaw_rate)
        else:
            features['yaw_rate_mean'] = 0.0
            features['yaw_rate_std'] = 0.0


        if 'Brake' in df.columns:
            brake_rate = np.abs(np.diff(df['Brake'].values))
            features['brake_rate_mean'] = np.mean(brake_rate)
        else:
            features['brake_rate_mean'] = 0.0



        features['esc_active'] = 0.0
        features['tcs_active'] = 0.0
        features['abs_active'] = 0.0


        for key in features:
            if not np.isfinite(features[key]):
                features[key] = 0.0

        return features

    def get_feature_vector(self):
        """
        Get features as a list in the correct order for model prediction

        Returns:
            List of 27 feature values, or None if not ready
        """
        features = self.extract_features()
        if features is None:
            return None


        feature_order = [
            'speed_mean', 'speed_std', 'speed_variation', 'speed_change_rate',
            'steering_mean_abs', 'steering_std', 'steering_rate_mean', 'steering_rate_std', 'steering_reversals',
            'throttle_mean', 'throttle_std', 'brake_mean', 'brake_std',
            'throttle_rate_mean', 'brake_rate_mean',
            'yaw_rate_mean', 'yaw_rate_std',
            'accel_x_std', 'accel_y_std', 'accel_z_std',
            'pos_x_std', 'pos_y_std',
            'rpm_mean', 'rpm_std',
            'esc_active', 'tcs_active', 'abs_active'
        ]

        return [features.get(f, 0.0) for f in feature_order]

    def reset(self):
        self.data_buffer.clear()
        self.sample_count = 0
