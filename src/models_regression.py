"""
Regression models for RUL (Remaining Useful Life) prediction.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_validate
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Tuple, Dict, Any, Optional
import logging
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RegressionModelFactory:
    """
    Factory for creating and managing regression models for RUL prediction.
    """
    
    @staticmethod
    def create_random_forest(n_estimators: int = 100,
                            max_depth: int = 20,
                            random_state: int = 42) -> RandomForestRegressor:
        """Create a Random Forest regressor."""
        return RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
            verbose=0
        )
    
    @staticmethod
    def create_gradient_boosting(n_estimators: int = 100,
                                learning_rate: float = 0.1,
                                max_depth: int = 5,
                                random_state: int = 42) -> GradientBoostingRegressor:
        """Create a Gradient Boosting regressor."""
        return GradientBoostingRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=random_state,
            verbose=0
        )
    
    @staticmethod
    def create_ridge_regression(alpha: float = 1.0) -> Ridge:
        """Create a Ridge regression model."""
        return Ridge(alpha=alpha)
    
    @staticmethod
    def create_polynomial_regression(degree: int = 2,
                                    alpha: float = 1.0) -> tuple:
        """
        Create a polynomial regression model.
        
        Returns:
            Tuple of (PolynomialFeatures, Ridge)
        """
        poly_features = PolynomialFeatures(degree=degree, include_bias=False)
        ridge = Ridge(alpha=alpha)
        return poly_features, ridge
    
    @staticmethod
    def create_mlp_regressor(hidden_layer_sizes: tuple = (100, 50),
                            activation: str = 'relu',
                            max_iter: int = 500,
                            random_state: int = 42) -> MLPRegressor:
        """Create an MLP (Neural Network) regressor."""
        return MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            max_iter=max_iter,
            random_state=random_state,
            early_stopping=True,
            validation_fraction=0.1,
            verbose=0
        )


class RegressionModelTrainer:
    """
    Trains and evaluates regression models.
    """
    
    def __init__(self):
        """Initialize trainer."""
        self.models = {}
        self.cv_results = {}
        self.best_params = {}
    
    def train_basic_models(self, X_train: np.ndarray, y_train: np.ndarray,
                          models_to_train: list = None) -> Dict[str, Any]:
        """
        Train basic regression models without hyperparameter tuning.
        
        Args:
            X_train: Training features
            y_train: Training target
            models_to_train: List of models to train
                           (default: all)
        
        Returns:
            Dictionary of trained models
        """
        if models_to_train is None:
            models_to_train = ['random_forest', 'gradient_boosting', 'ridge', 'mlp']
        
        models = {}
        
        if 'random_forest' in models_to_train:
            logger.info("Training Random Forest Regressor...")
            model = RegressionModelFactory.create_random_forest()
            model.fit(X_train, y_train)
            models['random_forest'] = model
            logger.info("✓ Random Forest trained")
        
        if 'gradient_boosting' in models_to_train:
            logger.info("Training Gradient Boosting Regressor...")
            model = RegressionModelFactory.create_gradient_boosting()
            model.fit(X_train, y_train)
            models['gradient_boosting'] = model
            logger.info("✓ Gradient Boosting trained")
        
        if 'ridge' in models_to_train:
            logger.info("Training Ridge Regression...")
            model = RegressionModelFactory.create_ridge_regression(alpha=1.0)
            model.fit(X_train, y_train)
            models['ridge'] = model
            logger.info("✓ Ridge Regression trained")
        
        if 'mlp' in models_to_train:
            logger.info("Training MLP Regressor...")
            model = RegressionModelFactory.create_mlp_regressor()
            model.fit(X_train, y_train)
            models['mlp'] = model
            logger.info("✓ MLP Regressor trained")
        
        self.models = models
        return models
    
    def hyperparameter_tune_random_forest(self, X_train: np.ndarray,
                                         y_train: np.ndarray,
                                         cv: int = 5) -> Tuple[RandomForestRegressor, Dict]:
        """
        Tune Random Forest hyperparameters using GridSearchCV.
        
        Args:
            X_train: Training features
            y_train: Training target
            cv: Number of cross-validation folds
        
        Returns:
            Tuple of (best_model, best_params)
        """
        logger.info("Tuning Random Forest hyperparameters...")
        
        param_grid = {
            'n_estimators': [50, 100, 150],
            'max_depth': [10, 15, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2']
        }
        
        base_model = RegressionModelFactory.create_random_forest()
        
        grid_search = GridSearchCV(
            base_model, param_grid, cv=cv, scoring='r2', n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        self.best_params['random_forest'] = grid_search.best_params_
        self.models['random_forest'] = grid_search.best_estimator_
        
        logger.info(f"Best R² score: {grid_search.best_score_:.4f}")
        logger.info(f"Best parameters: {grid_search.best_params_}")
        
        return grid_search.best_estimator_, grid_search.best_params_
    
    def hyperparameter_tune_mlp(self, X_train: np.ndarray,
                               y_train: np.ndarray,
                               cv: int = 5) -> Tuple[MLPRegressor, Dict]:
        """
        Tune MLP hyperparameters using RandomizedSearchCV.
        
        Args:
            X_train: Training features
            y_train: Training target
            cv: Number of cross-validation folds
        
        Returns:
            Tuple of (best_model, best_params)
        """
        logger.info("Tuning MLP hyperparameters...")
        
        param_dist = {
            'hidden_layer_sizes': [
                (50,), (100,), (50, 25), (100, 50), (100, 50, 25)
            ],
            'activation': ['relu', 'tanh'],
            'alpha': [0.0001, 0.001, 0.01, 0.1],
            'learning_rate': ['constant', 'adaptive'],
        }
        
        base_model = RegressionModelFactory.create_mlp_regressor()
        
        random_search = RandomizedSearchCV(
            base_model, param_dist, n_iter=20, cv=cv, scoring='r2',
            n_jobs=-1, verbose=1, random_state=42
        )
        
        random_search.fit(X_train, y_train)
        
        self.best_params['mlp'] = random_search.best_params_
        self.models['mlp'] = random_search.best_estimator_
        
        logger.info(f"Best R² score: {random_search.best_score_:.4f}")
        logger.info(f"Best parameters: {random_search.best_params_}")
        
        return random_search.best_estimator_, random_search.best_params_
    
    def evaluate_model(self, model: Any, X_test: np.ndarray,
                      y_test: np.ndarray, model_name: str = "") -> Dict[str, float]:
        """
        Evaluate a regression model.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test target
            model_name: Name of the model (for logging)
        
        Returns:
            Dictionary with evaluation metrics
        """
        y_pred = model.predict(X_test)
        
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Mean Absolute Percentage Error (MAPE)
        mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1e-10))) * 100
        
        metrics = {
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'mape': mape,
        }
        
        if model_name:
            logger.info(f"\n{model_name} Evaluation:")
            logger.info(f"  RMSE: {rmse:.4f}")
            logger.info(f"  MAE:  {mae:.4f}")
            logger.info(f"  R²:   {r2:.4f}")
            logger.info(f"  MAPE: {mape:.2f}%")
        
        return metrics
    
    def cross_validate_model(self, model: Any, X_train: np.ndarray,
                            y_train: np.ndarray, cv: int = 5) -> Dict[str, np.ndarray]:
        """
        Perform cross-validation on a model.
        
        Args:
            model: Model to validate
            X_train: Training features
            y_train: Training target
            cv: Number of folds
        
        Returns:
            Dictionary with cross-validation scores
        """
        scoring = {
            'r2': 'r2',
            'neg_mse': 'neg_mean_squared_error',
            'neg_mae': 'neg_mean_absolute_error'
        }
        
        cv_results = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring)
        
        return cv_results
    
    def get_feature_importance(self, model_name: str = 'random_forest') -> pd.DataFrame:
        """
        Get feature importance from tree-based models.
        
        Args:
            model_name: Name of the model
        
        Returns:
            DataFrame with feature importances
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found in trained models")
        
        model = self.models[model_name]
        
        if not hasattr(model, 'feature_importances_'):
            raise ValueError(f"Model '{model_name}' does not support feature importance")
        
        importances = pd.DataFrame({
            'feature_index': range(len(model.feature_importances_)),
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importances
    
    def save_model(self, model_name: str, file_path: str):
        """
        Save a trained model to disk.
        
        Args:
            model_name: Name of the model
            file_path: Path to save the model
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found")
        
        joblib.dump(self.models[model_name], file_path)
        logger.info(f"Model saved to {file_path}")
    
    def load_model(self, model_name: str, file_path: str):
        """
        Load a trained model from disk.
        
        Args:
            model_name: Name to assign to the model
            file_path: Path to load the model from
        """
        self.models[model_name] = joblib.load(file_path)
        logger.info(f"Model loaded from {file_path}")


if __name__ == "__main__":
    # Example usage
    from sklearn.datasets import make_regression
    from sklearn.model_selection import train_test_split
    
    # Generate sample data
    X, y = make_regression(n_samples=1000, n_features=20, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train models
    trainer = RegressionModelTrainer()
    models = trainer.train_basic_models(X_train, y_train)
    
    # Evaluate models
    print("\n" + "="*50)
    print("Model Evaluation on Test Set:")
    print("="*50)
    
    for model_name, model in models.items():
        metrics = trainer.evaluate_model(model, X_test, y_test, model_name.upper())
