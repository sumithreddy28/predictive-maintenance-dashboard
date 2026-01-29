"""
Feature engineering module for creating advanced features from time-series sensor data.
Implements rolling statistics, lag features, and feature selection.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.feature_selection import RFE, SelectKBest, f_regression, f_classif
from typing import Tuple, List, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Creates advanced features from raw sensor and operational data.
    """
    
    # Key sensors for feature engineering (can be customized)
    KEY_SENSORS = ['sensor2', 'sensor3', 'sensor4', 'sensor7', 'sensor8', 
                   'sensor9', 'sensor11', 'sensor12', 'sensor13', 'sensor14', 'sensor15']
    
    def __init__(self, key_sensors: list = None):
        """
        Initialize feature engineer.
        
        Args:
            key_sensors: List of sensor columns to focus on
        """
        self.key_sensors = key_sensors or self.KEY_SENSORS
        self.feature_scaler = None
        self.selected_features = None
    
    def create_rolling_features(self, df: pd.DataFrame, 
                               windows: list = None,
                               columns: list = None) -> pd.DataFrame:
        """
        Create rolling mean and std features for selected columns.
        
        Args:
            df: DataFrame grouped by unit (must include 'unit_number' and 'cycle')
            windows: Window sizes for rolling features (default: [5, 10, 20])
            columns: Columns to compute rolling features for
        
        Returns:
            DataFrame with added rolling features
        """
        if windows is None:
            windows = [5, 10, 20]
        
        if columns is None:
            columns = self.key_sensors
        
        df = df.copy()
        
        # Compute rolling features for each unit separately
        rolling_features = pd.DataFrame(index=df.index)
        
        for unit_id in df['unit_number'].unique():
            unit_mask = df['unit_number'] == unit_id
            unit_df = df[unit_mask].copy()
            
            for col in columns:
                if col not in unit_df.columns:
                    continue
                
                for window in windows:
                    # Rolling mean
                    rolling_features.loc[unit_mask, f'{col}_rmean_{window}'] = (
                        unit_df[col].rolling(window=window, min_periods=1).mean().values
                    )
                    
                    # Rolling std
                    rolling_features.loc[unit_mask, f'{col}_rstd_{window}'] = (
                        unit_df[col].rolling(window=window, min_periods=1).std().fillna(0).values
                    )
        
        # Combine original and rolling features
        df = pd.concat([df, rolling_features], axis=1)
        
        logger.info(f"Created {rolling_features.shape[1]} rolling features")
        return df
    
    def create_lag_features(self, df: pd.DataFrame, 
                           lags: list = None,
                           columns: list = None) -> pd.DataFrame:
        """
        Create lag features (previous cycle values).
        
        Args:
            df: DataFrame grouped by unit
            lags: Lag values (default: [1, 3, 5])
            columns: Columns to create lags for
        
        Returns:
            DataFrame with added lag features
        """
        if lags is None:
            lags = [1, 3, 5]
        
        if columns is None:
            columns = self.key_sensors
        
        df = df.copy()
        lag_features = pd.DataFrame(index=df.index)
        
        for unit_id in df['unit_number'].unique():
            unit_mask = df['unit_number'] == unit_id
            unit_df = df[unit_mask].copy()
            
            for col in columns:
                if col not in unit_df.columns:
                    continue
                
                for lag in lags:
                    lag_features.loc[unit_mask, f'{col}_lag_{lag}'] = (
                        unit_df[col].shift(lag).values
                    )
        
        df = pd.concat([df, lag_features], axis=1)
        logger.info(f"Created {lag_features.shape[1]} lag features")
        
        return df
    
    def create_difference_features(self, df: pd.DataFrame,
                                  columns: list = None) -> pd.DataFrame:
        """
        Create features showing deviation from rolling mean.
        
        Args:
            df: DataFrame (should already have rolling features)
            columns: Sensor columns to create differences for
        
        Returns:
            DataFrame with added difference features
        """
        if columns is None:
            columns = self.key_sensors
        
        df = df.copy()
        diff_features = pd.DataFrame(index=df.index)
        
        for col in columns:
            if col not in df.columns:
                continue
            
            # Use rolling mean as baseline (default window 10)
            rolling_col = f'{col}_rmean_10'
            
            if rolling_col in df.columns:
                diff_features[f'{col}_diff_mean'] = df[col] - df[rolling_col]
            else:
                # If rolling features not yet created, use mean of all values for this unit
                for unit_id in df['unit_number'].unique():
                    unit_mask = df['unit_number'] == unit_id
                    unit_mean = df.loc[unit_mask, col].mean()
                    diff_features.loc[unit_mask, f'{col}_diff_mean'] = (
                        df.loc[unit_mask, col] - unit_mean
                    )
        
        df = pd.concat([df, diff_features], axis=1)
        logger.info(f"Created {diff_features.shape[1]} difference features")
        
        return df
    
    def select_features_importance(self, X: pd.DataFrame, y: pd.Series,
                                   n_features: int = 20,
                                   model_type: str = 'regression') -> List[str]:
        """
        Select top features using statistical importance (fast method).
        
        Args:
            X: Feature matrix
            y: Target variable
            n_features: Number of features to select
            model_type: 'regression' or 'classification'
        
        Returns:
            List of selected feature names
        """
        # Remove features that are ID/cycle columns
        exclude_cols = ['unit_number', 'cycle', 'rul']
        feature_cols = [col for col in X.columns if col not in exclude_cols]
        X_features = X[feature_cols].fillna(0)
        
        try:
            # Use fast statistical feature selection instead of Random Forest
            if model_type == 'regression':
                from sklearn.feature_selection import f_regression
                scores, _ = f_regression(X_features, y)
            else:
                from sklearn.feature_selection import f_classif
                scores, _ = f_classif(X_features, y)
            
            # Get top features by score
            importances = pd.DataFrame({
                'feature': feature_cols,
                'score': scores
            }).sort_values('score', ascending=False)
            
            selected = importances.head(n_features)['feature'].tolist()
            
            logger.info(f"Selected {n_features} features using statistical scores")
            logger.info(f"Top features: {selected[:5]}")
            
            return selected
        
        except Exception as e:
            logger.error(f"Error in feature importance selection: {e}")
            return feature_cols[:n_features]
    
    def select_features_rfe(self, X: pd.DataFrame, y: pd.Series,
                            n_features: int = 20,
                            model_type: str = 'regression',
                            step: int = 1) -> List[str]:
        """
        Select features using Recursive Feature Elimination (RFE).
        
        Args:
            X: Feature matrix
            y: Target variable
            n_features: Number of features to select
            model_type: 'regression' or 'classification'
            step: Number of features to remove at each iteration
        
        Returns:
            List of selected feature names
        """
        exclude_cols = ['unit_number', 'cycle', 'rul']
        feature_cols = [col for col in X.columns if col not in exclude_cols]
        X_features = X[feature_cols].fillna(0)
        
        try:
            if model_type == 'regression':
                model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            else:
                model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            
            rfe = RFE(estimator=model, n_features_to_select=n_features, step=step)
            rfe.fit(X_features, y)
            
            selected = [col for col, selected in zip(feature_cols, rfe.support_) if selected]
            
            logger.info(f"Selected {len(selected)} features using RFE")
            
            return selected
        
        except Exception as e:
            logger.error(f"Error in RFE feature selection: {e}")
            return feature_cols[:n_features]
    
    def select_features_statistical(self, X: pd.DataFrame, y: pd.Series,
                                    n_features: int = 20,
                                    model_type: str = 'regression') -> List[str]:
        """
        Select features using statistical tests (f_regression/f_classif).
        
        Args:
            X: Feature matrix
            y: Target variable
            n_features: Number of features to select
            model_type: 'regression' or 'classification'
        
        Returns:
            List of selected feature names
        """
        exclude_cols = ['unit_number', 'cycle', 'rul']
        feature_cols = [col for col in X.columns if col not in exclude_cols]
        X_features = X[feature_cols].fillna(0)
        
        try:
            if model_type == 'regression':
                selector = SelectKBest(score_func=f_regression, k=min(n_features, len(feature_cols)))
            else:
                selector = SelectKBest(score_func=f_classif, k=min(n_features, len(feature_cols)))
            
            selector.fit(X_features, y)
            selected = [col for col, selected in zip(feature_cols, selector.get_support()) if selected]
            
            logger.info(f"Selected {len(selected)} features using statistical tests")
            
            return selected
        
        except Exception as e:
            logger.error(f"Error in statistical feature selection: {e}")
            return feature_cols[:n_features]
    
    @staticmethod
    def handle_nan_features(df: pd.DataFrame, method: str = 'drop') -> pd.DataFrame:
        """
        Handle NaN values created by rolling window operations.
        
        Args:
            df: DataFrame with potential NaN values
            method: 'drop' to remove NaN rows, 'forward_fill' or 'bfill'
        
        Returns:
            DataFrame with NaNs handled
        """
        if method == 'drop':
            initial_len = len(df)
            df = df.dropna()
            removed = initial_len - len(df)
            if removed > 0:
                logger.info(f"Dropped {removed} rows with NaN values")
        elif method == 'forward_fill':
            df = df.fillna(method='ffill')
        elif method == 'bfill':
            df = df.fillna(method='bfill')
        
        return df
    
    @staticmethod
    def get_feature_statistics(df: pd.DataFrame) -> pd.DataFrame:
        """
        Get statistics for engineered features.
        
        Args:
            df: DataFrame with features
        
        Returns:
            DataFrame with feature statistics
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        stats = df[numeric_cols].describe().T
        stats['variance'] = df[numeric_cols].var()
        stats['missing_pct'] = (df[numeric_cols].isnull().sum() / len(df) * 100)
        
        return stats.sort_values('std', ascending=False)


class FeatureEngineeringPipeline:
    """
    Complete feature engineering pipeline.
    """
    
    def __init__(self, key_sensors: list = None):
        """Initialize feature engineering pipeline."""
        self.engineer = FeatureEngineer(key_sensors)
        self.selected_features = None
    
    def fit_transform(self, df: pd.DataFrame, y: pd.Series = None,
                     use_rolling: bool = True,
                     use_lag: bool = True,
                     use_diff: bool = True,
                     feature_selection: str = 'importance',
                     n_features: int = 30) -> pd.DataFrame:
        """
        Apply full feature engineering pipeline on training data.
        
        Args:
            df: Input DataFrame
            y: Target variable (for feature selection)
            use_rolling: Whether to create rolling features
            use_lag: Whether to create lag features
            use_diff: Whether to create difference features
            feature_selection: Method for feature selection ('importance', 'rfe', 'statistical')
            n_features: Number of features to select
        
        Returns:
            DataFrame with engineered features
        """
        df = df.copy()
        
        if use_rolling:
            df = self.engineer.create_rolling_features(df)
        
        if use_lag:
            df = self.engineer.create_lag_features(df)
        
        if use_diff:
            df = self.engineer.create_difference_features(df)
        
        # Handle NaN values from rolling operations
        df = self.engineer.handle_nan_features(df, method='drop')
        
        # Feature selection if target provided
        if y is not None:
            # Align y with df after dropping NaN rows
            y_aligned = y[df.index]
            
            if feature_selection == 'importance':
                self.selected_features = self.engineer.select_features_importance(
                    df, y_aligned, n_features, model_type='regression'
                )
            elif feature_selection == 'rfe':
                self.selected_features = self.engineer.select_features_rfe(
                    df, y_aligned, n_features, model_type='regression'
                )
            elif feature_selection == 'statistical':
                self.selected_features = self.engineer.select_features_statistical(
                    df, y_aligned, n_features, model_type='regression'
                )
        
        logger.info(f"Feature engineering completed. Shape: {df.shape}")
        return df
    
    def transform(self, df: pd.DataFrame,
                 use_rolling: bool = True,
                 use_lag: bool = True,
                 use_diff: bool = True) -> pd.DataFrame:
        """
        Apply feature engineering to new data using the same transformations.
        
        Args:
            df: Input DataFrame
            use_rolling: Whether to create rolling features
            use_lag: Whether to create lag features
            use_diff: Whether to create difference features
        
        Returns:
            DataFrame with engineered features
        """
        df = df.copy()
        
        if use_rolling:
            df = self.engineer.create_rolling_features(df)
        
        if use_lag:
            df = self.engineer.create_lag_features(df)
        
        if use_diff:
            df = self.engineer.create_difference_features(df)
        
        df = self.engineer.handle_nan_features(df, method='drop')
        
        return df
    
    def get_selected_features(self) -> List[str]:
        """Get list of selected features."""
        if self.selected_features is None:
            raise ValueError("Feature selection not performed. Run fit_transform with feature selection enabled.")
        return self.selected_features


if __name__ == "__main__":
    # Example usage
    import sys
    from data_loading import CMapssDataLoader
    from preprocessing import DataPreprocessingPipeline
    
    loader = CMapssDataLoader()
    train_data = loader.load_train_data('FD001')
    train_data = CMapssDataLoader.add_rul_column(train_data)
    
    # Preprocess
    preproc = DataPreprocessingPipeline()
    train_data = preproc.fit_transform(train_data)
    
    # Feature engineering
    y = train_data['rul']
    fe_pipeline = FeatureEngineeringPipeline()
    engineered = fe_pipeline.fit_transform(train_data, y, n_features=20)
    
    print("Original shape:", train_data.shape)
    print("Engineered shape:", engineered.shape)
    print("\nEngineered features:", fe_pipeline.get_selected_features()[:10])
