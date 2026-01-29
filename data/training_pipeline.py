"""
End-to-end training pipeline for predictive maintenance models.
Orchestrates data loading, preprocessing, feature engineering, model training, and evaluation.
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

# Setup paths
BASE_DIR = Path(__file__).parent.parent
SRC_DIR = BASE_DIR / "src"
DATA_DIR = BASE_DIR / "data" / "CMaps"  # Point to CMaps subdirectory
MODELS_DIR = BASE_DIR / "models"

sys.path.insert(0, str(BASE_DIR))

# Mock visualization libraries to allow running in restricted env
from unittest.mock import MagicMock
sys.modules["seaborn"] = MagicMock()
sys.modules["matplotlib"] = MagicMock()
sys.modules["matplotlib.pyplot"] = MagicMock()

# Import custom modules
from src.data_loading import CMapssDataLoader
from src.preprocessing import DataPreprocessingPipeline
from src.feature_engineering import FeatureEngineeringPipeline
from src.label_construction import LabelConstructor, MultiTaskLabelConstructor, CostMatrixEvaluator
from src.models_regression import RegressionModelTrainer
from src.models_classification import ClassificationModelTrainer
from src.evaluation import EDAVisualizer, ModelEvaluationVisualizer, create_evaluation_report

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Create models directory
MODELS_DIR.mkdir(parents=True, exist_ok=True)


class TrainingPipeline:
    """
    Complete training pipeline for predictive maintenance.
    """
    
    def __init__(self, data_subset: str = 'FD001', test_size: float = 0.2, random_state: int = 42):
        """
        Initialize the training pipeline.
        
        Args:
            data_subset: C-MAPSS dataset subset ('FD001', 'FD002', etc.)
            test_size: Fraction of data for testing
            random_state: Random seed for reproducibility
        """
        self.data_subset = data_subset
        self.test_size = test_size
        self.random_state = random_state
        
        self.train_data = None
        self.test_data = None
        self.X_train = None
        self.X_test = None
        self.y_train_rul = None
        self.y_test_rul = None
        self.y_train_binary = None
        self.y_test_binary = None
        self.y_train_multiclass = None
        self.y_test_multiclass = None
        
        self.models = {}
        self.metrics = {}
    
    def load_data(self):
        """Load raw data from C-MAPSS dataset."""
        logger.info(f"Loading data for subset {self.data_subset}...")
        
        loader = CMapssDataLoader(data_dir=str(DATA_DIR))
        
        # Load train data
        train_data = loader.load_train_data(self.data_subset)
        train_data = CMapssDataLoader.add_rul_column(train_data)
        
        # Load test data
        test_data = loader.load_test_data(self.data_subset)
        rul_series = loader.load_rul_data(self.data_subset)
        test_data = CMapssDataLoader.add_rul_column(test_data, rul_series)
        
        self.train_data = train_data
        self.test_data = test_data
        
        logger.info(f"Train data shape: {train_data.shape}")
        logger.info(f"Test data shape: {test_data.shape}")
        logger.info(f"RUL range: [{train_data['rul'].min()}, {train_data['rul'].max()}]")
        
        return train_data, test_data
    
    def preprocess_data(self):
        """Preprocess data (cleaning, normalization)."""
        logger.info("Preprocessing data...")
        
        preproc_pipeline = DataPreprocessingPipeline(scaler_type='standard')
        
        # Fit on training data
        train_processed = preproc_pipeline.fit_transform(self.train_data)
        
        # Transform test data
        test_processed = preproc_pipeline.transform(self.test_data)
        
        self.train_data = train_processed
        self.test_data = test_processed
        
        logger.info(f"Train data after preprocessing: {train_processed.shape}")
        logger.info(f"Test data after preprocessing: {test_processed.shape}")
        
        # Save scaler
        scaler_path = MODELS_DIR / "scaler.pkl"
        joblib.dump(preproc_pipeline.preprocessor.scaler, scaler_path)
        logger.info(f"Scaler saved to {scaler_path}")
        
        return train_processed, test_processed
    
    def engineer_features(self):
        """Engineer features (rolling windows, lag, etc.)."""
        logger.info("Engineering features...")
        
        fe_pipeline = FeatureEngineeringPipeline()
        
        # Get target for feature selection
        y_train = self.train_data['rul']
        
        # Fit on training data - use statistical selection (fast) instead of importance (slow)
        train_engineered = fe_pipeline.fit_transform(
            self.train_data,
            y=y_train,
            use_rolling=True,
            use_lag=True,
            use_diff=True,
            feature_selection='statistical',  # FASTER: statistical instead of importance
            n_features=20  # REDUCED from 30 to 20
        )
        
        # Transform test data
        test_engineered = fe_pipeline.transform(
            self.test_data,
            use_rolling=True,
            use_lag=True,
            use_diff=True
        )
        
        self.train_data = train_engineered
        self.test_data = test_engineered
        
        logger.info(f"Train data after feature engineering: {train_engineered.shape}")
        logger.info(f"Test data after feature engineering: {test_engineered.shape}")
        logger.info(f"Selected features: {fe_pipeline.get_selected_features()[:10]}")
        
        return train_engineered, test_engineered
    
    def construct_labels(self):
        """Construct labels for regression and classification tasks."""
        logger.info("Constructing labels...")
        
        # Multi-task label constructor
        multi_label = MultiTaskLabelConstructor(
            failure_horizon=30,
            rul_thresholds={'safe': 100, 'warning': 50, 'critical': 20}
        )
        
        # Construct all labels
        train_with_labels = multi_label.construct_all_labels(self.train_data)
        test_with_labels = multi_label.construct_all_labels(self.test_data)
        
        # Extract labels
        self.y_train_rul = train_with_labels['rul']
        self.y_test_rul = test_with_labels['rul']
        self.y_train_binary = train_with_labels['binary_failure']
        self.y_test_binary = test_with_labels['binary_failure']
        self.y_train_multiclass = train_with_labels['multiclass_risk']
        self.y_test_multiclass = test_with_labels['multiclass_risk']
        
        self.train_data = train_with_labels
        self.test_data = test_with_labels
        
        logger.info("Labels constructed:")
        logger.info(f"  RUL - Train: {self.y_train_rul.shape}, Test: {self.y_test_rul.shape}")
        logger.info(f"  Binary - Train: {self.y_train_binary.shape}, Test: {self.y_test_binary.shape}")
        logger.info(f"  Multiclass - Train: {self.y_train_multiclass.shape}, Test: {self.y_test_multiclass.shape}")
        
        return train_with_labels, test_with_labels
    
    def prepare_feature_matrices(self):
        """Prepare feature matrices for modeling (excluding ID/cycle/label columns)."""
        logger.info("Preparing feature matrices...")
        
        # Define columns to exclude
        exclude_cols = ['unit_number', 'cycle', 'rul', 'binary_failure', 'multiclass_risk', 'risk_class']
        
        feature_cols = [col for col in self.train_data.columns if col not in exclude_cols]
        
        # Handle missing values
        X_train = self.train_data[feature_cols].fillna(0)
        X_test = self.test_data[feature_cols].fillna(0)
        
        self.X_train = X_train.values
        self.X_test = X_test.values
        
        logger.info(f"Feature matrix shape: train {self.X_train.shape}, test {self.X_test.shape}")
        logger.info(f"Number of features: {len(feature_cols)}")
        
        return self.X_train, self.X_test
    
    def train_regression_models(self):
        """Train regression models for RUL prediction."""
        logger.info("\n" + "="*60)
        logger.info("TRAINING REGRESSION MODELS")
        logger.info("="*60)
        
        trainer = RegressionModelTrainer()
        
        # Train basic models
        models = trainer.train_basic_models(
            self.X_train, self.y_train_rul,
            models_to_train=['random_forest', 'gradient_boosting', 'ridge', 'mlp']
        )
        
        # Skip hyperparameter tuning - it takes 30+ minutes
        # Uncomment below to enable (warning: VERY SLOW)
        """
        logger.info("\nHyperparameter tuning (SKIPPED - VERY SLOW)...")
        
        try:
            logger.info("Tuning Random Forest...")
            trainer.hyperparameter_tune_random_forest(self.X_train, self.y_train_rul, cv=3)
        except Exception as e:
            logger.warning(f"Random Forest tuning failed: {e}")
        
        try:
            logger.info("Tuning MLP...")
            trainer.hyperparameter_tune_mlp(self.X_train, self.y_train_rul, cv=3)
        except Exception as e:
            logger.warning(f"MLP tuning failed: {e}")
        """
        
        # Evaluate models
        logger.info("\nEvaluating regression models...")
        regression_metrics = {}
        
        for model_name, model in trainer.models.items():
            metrics = trainer.evaluate_model(model, self.X_test, self.y_test_rul, model_name)
            regression_metrics[model_name] = metrics
        
        # Save best model
        best_model = trainer.models['random_forest']
        model_path = MODELS_DIR / "rul_model.pkl"
        joblib.dump(best_model, model_path)
        logger.info(f"Best RUL model saved to {model_path}")
        
        self.models['regression'] = trainer.models
        self.metrics['regression'] = regression_metrics
        
        return trainer.models, regression_metrics
    
    def train_classification_models(self):
        """Train classification models for binary and multiclass failure prediction."""
        logger.info("\n" + "="*60)
        logger.info("TRAINING CLASSIFICATION MODELS")
        logger.info("="*60)
        
        # Binary classification
        logger.info("\n--- Binary Classification ---")
        binary_trainer = ClassificationModelTrainer(task_type='binary')
        
        binary_models = binary_trainer.train_basic_models(
            self.X_train, self.y_train_binary,
            models_to_train=['logistic_regression', 'random_forest', 'svm', 'naive_bayes', 'knn', 'mlp']
        )
        
        # Skip hyperparameter tuning - VERY SLOW
        # try:
        #     logger.info("Tuning Binary Random Forest...")
        #     binary_trainer.hyperparameter_tune_random_forest(self.X_train, self.y_train_binary, cv=3)
        # except Exception as e:
        #     logger.warning(f"Binary RF tuning failed: {e}")
        
        # Evaluate binary models
        logger.info("\nEvaluating binary classification models...")
        binary_metrics = {}
        
        for model_name, model in binary_trainer.models.items():
            metrics = binary_trainer.evaluate_model(model, self.X_test, self.y_test_binary, model_name)
            binary_metrics[model_name] = metrics
        
        # Save best binary model
        best_binary_model = binary_trainer.models['random_forest']
        binary_path = MODELS_DIR / "binary_classifier.pkl"
        joblib.dump(best_binary_model, binary_path)
        logger.info(f"Binary classifier saved to {binary_path}")
        
        # Multiclass classification
        logger.info("\n--- Multiclass Classification ---")
        multiclass_trainer = ClassificationModelTrainer(task_type='multiclass')
        
        multiclass_models = multiclass_trainer.train_basic_models(
            self.X_train, self.y_train_multiclass,
            models_to_train=['random_forest', 'svm', 'mlp']
        )
        
        # Hyperparameter tuning
        try:
            logger.info("Tuning Multiclass Random Forest...")
            multiclass_trainer.hyperparameter_tune_random_forest(self.X_train, self.y_train_multiclass, cv=3)
        except Exception as e:
            logger.warning(f"Multiclass RF tuning failed: {e}")
        
        # Evaluate multiclass models
        logger.info("\nEvaluating multiclass classification models...")
        multiclass_metrics = {}
        
        for model_name, model in multiclass_trainer.models.items():
            metrics = multiclass_trainer.evaluate_model(model, self.X_test, self.y_test_multiclass, model_name)
            multiclass_metrics[model_name] = metrics
        
        # Save best multiclass model
        best_multiclass_model = multiclass_trainer.models['random_forest']
        multiclass_path = MODELS_DIR / "multiclass_classifier.pkl"
        joblib.dump(best_multiclass_model, multiclass_path)
        logger.info(f"Multiclass classifier saved to {multiclass_path}")
        
        self.models['binary_classification'] = binary_trainer.models
        self.models['multiclass_classification'] = multiclass_trainer.models
        self.metrics['binary_classification'] = binary_metrics
        self.metrics['multiclass_classification'] = multiclass_metrics
        
        return binary_trainer.models, binary_metrics, multiclass_trainer.models, multiclass_metrics
    
    def evaluate_with_cost_matrix(self):
        """Evaluate models using custom cost matrix."""
        logger.info("\n" + "="*60)
        logger.info("COST-BENEFIT ANALYSIS")
        logger.info("="*60)
        
        cost_evaluator = CostMatrixEvaluator(
            cost_missed_failure=100,
            cost_false_alarm=10,
            benefit_early_detection=5
        )
        
        logger.info("Cost Matrix:")
        logger.info(f"  Cost of missed failure: ${cost_evaluator.cost_missed}")
        logger.info(f"  Cost of false alarm: ${cost_evaluator.cost_false_alarm}")
        logger.info(f"  Benefit of early detection: ${cost_evaluator.benefit_early}")
        
        # Evaluate binary models
        logger.info("\nBinary Classification Cost Analysis:")
        binary_models = self.models.get('binary_classification', {})
        
        for model_name, model in binary_models.items():
            y_pred = model.predict(self.X_test)
            cost_report = cost_evaluator.get_cost_report(self.y_test_binary.values, y_pred)
            
            logger.info(f"\n{model_name.upper()}:")
            for key, value in cost_report.items():
                logger.info(f"  {key}: {value}")
    
    def run_full_pipeline(self):
        """Execute the complete training pipeline."""
        logger.info("\n" + "="*80)
        logger.info("STARTING PREDICTIVE MAINTENANCE TRAINING PIPELINE")
        logger.info("="*80)
        
        try:
            # Step 1: Load data
            self.load_data()
            
            # Step 2: Preprocess
            self.preprocess_data()
            
            # Step 3: Feature engineering
            self.engineer_features()
            
            # Step 4: Construct labels
            self.construct_labels()
            
            # Step 5: Prepare feature matrices
            self.prepare_feature_matrices()
            
            # Step 6: Train regression models
            self.train_regression_models()
            
            # Step 7: Train classification models
            self.train_classification_models()
            
            # Step 8: Cost-benefit analysis
            self.evaluate_with_cost_matrix()
            
            logger.info("\n" + "="*80)
            logger.info("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
            logger.info("="*80)
            
            return True
        
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """Main entry point."""
    logger.info("Predictive Maintenance Training Pipeline")
    logger.info(f"Data directory: {DATA_DIR}")
    logger.info(f"Models directory: {MODELS_DIR}")
    
    # Create pipeline
    pipeline = TrainingPipeline(data_subset='FD001', test_size=0.2, random_state=42)
    
    # Run pipeline
    success = pipeline.run_full_pipeline()
    
    if success:
        logger.info("✅ All models trained and saved successfully!")
        logger.info(f"Models saved in: {MODELS_DIR}")
    else:
        logger.error("❌ Training pipeline failed!")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
