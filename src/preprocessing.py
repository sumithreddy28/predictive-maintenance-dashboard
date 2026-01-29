"""
Data preprocessing module for cleaning, validation, and normalization.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from typing import Tuple, Optional, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Handles data cleaning, validation, and normalization.
    """
    
    def __init__(self, scaler_type: str = 'standard'):
        """
        Initialize preprocessor.
        
        Args:
            scaler_type: Type of scaler ('standard' or 'minmax')
        """
        self.scaler_type = scaler_type
        self.scaler = None
        self.mean_values = None
        self.std_values = None
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean dataset by handling missing values and removing irrelevant columns.
        
        Args:
            df: Input DataFrame
        
        Returns:
            Cleaned DataFrame
        """
        df = df.copy()
        
        # Log missing values before cleaning
        missing_count = df.isnull().sum().sum()
        if missing_count > 0:
            logger.info(f"Found {missing_count} missing values before cleaning")
        
        # Fill missing values with forward fill then backward fill
        df = df.ffill().bfill()
        
        # Identify constant columns (columns with only one unique value)
        constant_cols = [col for col in df.columns if df[col].nunique() <= 1]
        if constant_cols:
            logger.info(f"Removing constant columns: {constant_cols}")
            df = df.drop(columns=constant_cols)
        
        # Remove columns with extremely low variance (less than 1% variation)
        low_variance_cols = []
        for col in df.select_dtypes(include=[np.number]).columns:
            if col not in ['unit_number', 'cycle', 'rul']:
                if df[col].std() == 0 or df[col].std() / (df[col].max() - df[col].min() + 1e-10) < 0.01:
                    low_variance_cols.append(col)
        
        if low_variance_cols:
            logger.info(f"Removing low-variance columns: {low_variance_cols}")
            df = df.drop(columns=low_variance_cols)
        
        # Remove duplicates
        initial_len = len(df)
        df = df.drop_duplicates()
        if len(df) < initial_len:
            logger.info(f"Removed {initial_len - len(df)} duplicate rows")
        
        logger.info(f"Data shape after cleaning: {df.shape}")
        return df
    
    def handle_missing_values(self, df: pd.DataFrame, method: str = 'forward_fill') -> pd.DataFrame:
        """
        Handle missing values in the dataset.
        
        Args:
            df: Input DataFrame
            method: Method to handle missing values ('forward_fill', 'backward_fill', 'mean', 'drop')
        
        Returns:
            DataFrame with missing values handled
        """
        df = df.copy()
        
        if method == 'forward_fill':
            df = df.ffill().bfill()
        elif method == 'backward_fill':
            df = df.bfill().ffill()
        elif method == 'mean':
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                df[col].fillna(df[col].mean(), inplace=True)
        elif method == 'drop':
            df = df.dropna()
        
        return df
    
    def normalize_sensors(self, df: pd.DataFrame, fit: bool = False, 
                         sensor_cols: list = None) -> pd.DataFrame:
        """
        Normalize sensor columns (standardization).
        
        Args:
            df: Input DataFrame
            fit: Whether to fit the scaler (True for training data)
            sensor_cols: List of sensor column names to normalize
        
        Returns:
            DataFrame with normalized sensor values
        """
        df = df.copy()
        
        if sensor_cols is None:
            sensor_cols = [col for col in df.columns if col.startswith('sensor')]
        
        if not sensor_cols:
            logger.warning("No sensor columns found for normalization")
            return df
        
        if fit:
            if self.scaler_type == 'standard':
                self.scaler = StandardScaler()
            else:
                self.scaler = MinMaxScaler()
            
            df[sensor_cols] = self.scaler.fit_transform(df[sensor_cols])
            logger.info(f"Fitted scaler on {len(sensor_cols)} sensor columns")
        else:
            if self.scaler is None:
                raise ValueError("Scaler not fitted. Call with fit=True first on training data.")
            df[sensor_cols] = self.scaler.transform(df[sensor_cols])
        
        return df
    
    def normalize_settings(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """
        Normalize operating settings (standardization).
        
        Args:
            df: Input DataFrame
            fit: Whether to fit the scaler
        
        Returns:
            DataFrame with normalized settings
        """
        df = df.copy()
        setting_cols = [col for col in df.columns if col.startswith('setting')]
        
        if not setting_cols:
            return df
        
        # Settings typically have discrete levels, normalize to [0, 1]
        if fit:
            self.scaler_settings = StandardScaler()
            df[setting_cols] = self.scaler_settings.fit_transform(df[setting_cols])
        else:
            if not hasattr(self, 'scaler_settings'):
                raise ValueError("Settings scaler not fitted.")
            df[setting_cols] = self.scaler_settings.transform(df[setting_cols])
        
        return df
    
    def remove_outliers_iqr(self, df: pd.DataFrame, columns: list = None, 
                            multiplier: float = 1.5) -> pd.DataFrame:
        """
        Remove outliers using Interquartile Range (IQR) method.
        
        Args:
            df: Input DataFrame
            columns: Columns to check for outliers (default: numeric columns)
            multiplier: IQR multiplier for outlier detection (default: 1.5)
        
        Returns:
            DataFrame with outliers removed
        """
        df = df.copy()
        
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns
        
        initial_len = len(df)
        
        for col in columns:
            if col in df.columns:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - multiplier * IQR
                upper_bound = Q3 + multiplier * IQR
                
                df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
        
        removed = initial_len - len(df)
        if removed > 0:
            logger.info(f"Removed {removed} rows with outliers")
        
        return df
    
    @staticmethod
    def validate_data(df: pd.DataFrame) -> Dict[str, any]:
        """
        Validate data quality and consistency.
        
        Args:
            df: DataFrame to validate
        
        Returns:
            Dictionary with validation results
        """
        issues = []
        
        # Check for required columns
        required_cols = ['unit_number', 'cycle']
        for col in required_cols:
            if col not in df.columns:
                issues.append(f"Missing required column: {col}")
        
        # Check for missing values
        missing = df.isnull().sum()
        if missing.sum() > 0:
            issues.append(f"Found {missing.sum()} missing values")
        
        # Check data types
        if 'unit_number' in df.columns and not np.issubdtype(df['unit_number'].dtype, np.integer):
            issues.append("unit_number should be integer type")
        
        # Check for negative cycles
        if 'cycle' in df.columns and (df['cycle'] < 0).any():
            issues.append("Negative cycle values found")
        
        # Check for duplicate rows
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            issues.append(f"Found {duplicates} duplicate rows")
        
        return {
            'valid': len(issues) == 0,
            'issues': issues,
            'row_count': len(df),
            'column_count': df.shape[1],
            'missing_values': int(df.isnull().sum().sum()),
        }
    
    @staticmethod
    def get_sensor_statistics(df: pd.DataFrame) -> pd.DataFrame:
        """
        Get statistics for sensor columns.
        
        Args:
            df: Input DataFrame with sensor columns
        
        Returns:
            DataFrame with sensor statistics
        """
        sensor_cols = [col for col in df.columns if col.startswith('sensor')]
        
        stats = df[sensor_cols].describe().T
        stats['variance'] = df[sensor_cols].var()
        stats['skewness'] = df[sensor_cols].skew()
        stats['kurtosis'] = df[sensor_cols].kurtosis()
        
        return stats.sort_values('std', ascending=False)


class DataPreprocessingPipeline:
    """
    Complete preprocessing pipeline for the C-MAPSS dataset.
    """
    
    def __init__(self, scaler_type: str = 'standard'):
        """Initialize the preprocessing pipeline."""
        self.preprocessor = DataPreprocessor(scaler_type)
        self.is_fitted = False
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit preprocessing steps on training data and transform.
        
        Args:
            df: Training DataFrame
        
        Returns:
            Transformed DataFrame
        """
        df = self.preprocessor.clean_data(df)
        df = self.preprocessor.handle_missing_values(df)
        df = self.preprocessor.normalize_sensors(df, fit=True)
        
        self.is_fitted = True
        logger.info("Preprocessing pipeline fitted on training data")
        
        return df
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using fitted pipeline.
        
        Args:
            df: DataFrame to transform
        
        Returns:
            Transformed DataFrame
        """
        if not self.is_fitted:
            raise ValueError("Pipeline not fitted. Call fit_transform first.")
        
        df = self.preprocessor.clean_data(df)
        df = self.preprocessor.handle_missing_values(df)
        df = self.preprocessor.normalize_sensors(df, fit=False)
        
        return df


if __name__ == "__main__":
    # Example usage
    import sys
    from data_loading import CMapssDataLoader
    
    loader = CMapssDataLoader()
    train_data = loader.load_train_data('FD001')
    
    # Test preprocessing
    preprocessor = DataPreprocessor()
    
    print("Original data shape:", train_data.shape)
    print("\nValidation before cleaning:")
    validation = preprocessor.validate_data(train_data)
    print(validation)
    
    cleaned = preprocessor.clean_data(train_data)
    print("\nData shape after cleaning:", cleaned.shape)
    
    print("\nSensor statistics:")
    print(preprocessor.get_sensor_statistics(cleaned))
