"""
Fast training pipeline - skips slow models, trains only essential models
"""

import sys
import os
import pandas as pd
import numpy as np
import joblib
import logging
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Setup paths
BASE_DIR = Path(__file__).parent.parent
SRC_DIR = BASE_DIR / "src"
DATA_DIR = BASE_DIR / "data" / "CMaps"
MODELS_DIR = BASE_DIR / "models"

sys.path.insert(0, str(BASE_DIR))

# Import custom modules
from src.data_loading import CMapssDataLoader
from src.preprocessing import DataPreprocessingPipeline
from src.feature_engineering import FeatureEngineeringPipeline
from src.label_construction import LabelConstructor
from src.evaluation import EDAVisualizer, ModelEvaluationVisualizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

MODELS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    """Fast training pipeline."""
    logger.info("="*70)
    logger.info("FAST PREDICTIVE MAINTENANCE TRAINING PIPELINE")
    logger.info("="*70)
    
    # 1. Load data
    logger.info("\n1. Loading data...")
    loader = CMapssDataLoader(data_dir=str(DATA_DIR))
    train_data = loader.load_train_data('FD001')
    train_data = CMapssDataLoader.add_rul_column(train_data)
    
    test_data = loader.load_test_data('FD001')
    rul_series = loader.load_rul_data('FD001')
    test_data = CMapssDataLoader.add_rul_column(test_data, rul_series)
    
    logger.info(f"Train: {train_data.shape}, Test: {test_data.shape}")
    
    # 2. Preprocess
    logger.info("\n2. Preprocessing data...")
    preproc_pipeline = DataPreprocessingPipeline(scaler_type='standard')
    train_processed = preproc_pipeline.fit_transform(train_data)
    test_processed = preproc_pipeline.transform(test_data)
    
    joblib.dump(preproc_pipeline.preprocessor.scaler, MODELS_DIR / 'scaler.pkl')
    logger.info(f"Scaler saved")
    
    # Create labels early
    logger.info("\n3a. Creating labels...")
    label_constructor = LabelConstructor()
    y_train_rul_all = label_constructor.create_rul_labels(train_processed)
    y_test_rul_all = label_constructor.create_rul_labels(test_processed)
    logger.info(f"  Train RUL (before FE): mean={y_train_rul_all.mean():.1f}, max={y_train_rul_all.max():.1f}")
    logger.info(f"  Test RUL (before FE):  mean={y_test_rul_all.mean():.1f}, max={y_test_rul_all.max():.1f}")
    
    # 3. Feature engineering (fast)
    logger.info("\n3b. Engineering features...")
    fe_pipeline = FeatureEngineeringPipeline()
    
    X_train_fe = fe_pipeline.fit_transform(
        train_processed,
        y=y_train_rul_all,
        use_rolling=True,
        use_lag=True,
        use_diff=True,
        feature_selection='statistical',  # Fast!
        n_features=20
    )
    X_test_fe = fe_pipeline.transform(test_processed)
    logger.info(f"Features: Train {X_train_fe.shape}, Test {X_test_fe.shape}")
    
    # Align labels with features (feature engineering drops some rows)
    y_train_rul = y_train_rul_all.iloc[X_train_fe.index]
    y_test_rul = y_test_rul_all.iloc[X_test_fe.index]
    logger.info(f"  Train RUL (after FE): shape={y_train_rul.shape}")
    logger.info(f"  Test RUL (after FE): shape={y_test_rul.shape}")
    
    # 5. Train fast models only
    logger.info("\n5. Training models...")
    logger.info("-" * 60)
    
    # Random Forest (fast)
    logger.info("Training Random Forest...")
    rf_model = RandomForestRegressor(
        n_estimators=50,
        max_depth=15,
        n_jobs=-1,
        random_state=42,
        verbose=0
    )
    rf_model.fit(X_train_fe, y_train_rul)
    rf_pred = rf_model.predict(X_test_fe)
    rf_rmse = np.sqrt(mean_squared_error(y_test_rul, rf_pred))
    rf_mae = mean_absolute_error(y_test_rul, rf_pred)
    rf_r2 = r2_score(y_test_rul, rf_pred)
    logger.info(f"  RMSE: {rf_rmse:.4f}, MAE: {rf_mae:.4f}, R²: {rf_r2:.4f}")
    joblib.dump(rf_model, MODELS_DIR / 'rul_model.pkl')
    logger.info("  ✓ Saved as rul_model.pkl")
    
    # Ridge (very fast baseline)
    logger.info("Training Ridge Regression...")
    ridge_model = Ridge(alpha=1.0)
    ridge_model.fit(X_train_fe, y_train_rul)
    ridge_pred = ridge_model.predict(X_test_fe)
    ridge_rmse = np.sqrt(mean_squared_error(y_test_rul, ridge_pred))
    ridge_mae = mean_absolute_error(y_test_rul, ridge_pred)
    ridge_r2 = r2_score(y_test_rul, ridge_pred)
    logger.info(f"  RMSE: {ridge_rmse:.4f}, MAE: {ridge_mae:.4f}, R²: {ridge_r2:.4f}")
    joblib.dump(ridge_model, MODELS_DIR / 'ridge_model.pkl')
    logger.info("  ✓ Saved as ridge_model.pkl")
    
    # 6. Save metadata
    logger.info("\n6. Saving metadata...")
    metadata = {
        'dataset': 'FD001',
        'models': ['Random Forest (rul_model.pkl)', 'Ridge (ridge_model.pkl)'],
        'features': len(X_train_fe.columns),
        'train_samples': X_train_fe.shape[0],
        'test_samples': X_test_fe.shape[0],
        'rf_rmse': float(rf_rmse),
        'ridge_rmse': float(ridge_rmse),
        'timestamp': pd.Timestamp.now().isoformat()
    }
    
    import json
    with open(MODELS_DIR / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    logger.info("  ✓ Metadata saved")
    
    logger.info("\n" + "="*70)
    logger.info("✅ TRAINING COMPLETE")
    logger.info("="*70)
    logger.info(f"Models saved in: {MODELS_DIR}")
    logger.info(f"  - rul_model.pkl (Random Forest)")
    logger.info(f"  - ridge_model.pkl (Ridge)")
    logger.info(f"  - scaler.pkl (StandardScaler)")
    logger.info(f"  - metadata.json")
    
    return True


if __name__ == '__main__':
    try:
        success = main()
        exit(0 if success else 1)
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        exit(1)
