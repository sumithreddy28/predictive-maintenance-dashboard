"""
Classification models for failure prediction and risk assessment.
Includes binary and multiclass classification models.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, auc, roc_curve, classification_report
)
from typing import Tuple, Dict, Any, Optional
import logging
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ClassificationModelFactory:
    """
    Factory for creating classification models for failure prediction.
    """
    
    @staticmethod
    def create_logistic_regression(C: float = 1.0, max_iter: int = 1000) -> LogisticRegression:
        """Create a Logistic Regression classifier."""
        return LogisticRegression(C=C, max_iter=max_iter, random_state=42, n_jobs=-1)
    
    @staticmethod
    def create_random_forest(n_estimators: int = 100,
                            max_depth: int = 15,
                            random_state: int = 42) -> RandomForestClassifier:
        """Create a Random Forest classifier."""
        return RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
            verbose=0
        )
    
    @staticmethod
    def create_gradient_boosting(n_estimators: int = 100,
                                learning_rate: float = 0.1,
                                max_depth: int = 5) -> GradientBoostingClassifier:
        """Create a Gradient Boosting classifier."""
        return GradientBoostingClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=42
        )
    
    @staticmethod
    def create_svm(kernel: str = 'rbf', C: float = 1.0, gamma: str = 'scale') -> SVC:
        """Create an SVM classifier."""
        return SVC(kernel=kernel, C=C, gamma=gamma, probability=True, random_state=42)
    
    @staticmethod
    def create_naive_bayes() -> GaussianNB:
        """Create a Gaussian Naive Bayes classifier."""
        return GaussianNB()
    
    @staticmethod
    def create_knn(n_neighbors: int = 5) -> KNeighborsClassifier:
        """Create a KNN classifier."""
        return KNeighborsClassifier(n_neighbors=n_neighbors, n_jobs=-1)
    
    @staticmethod
    def create_mlp_classifier(hidden_layer_sizes: tuple = (100, 50),
                             activation: str = 'relu',
                             max_iter: int = 500) -> MLPClassifier:
        """Create an MLP classifier."""
        return MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            max_iter=max_iter,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            verbose=0
        )


class ClassificationModelTrainer:
    """
    Trains and evaluates classification models.
    """
    
    def __init__(self, task_type: str = 'binary'):
        """
        Initialize trainer.
        
        Args:
            task_type: 'binary' or 'multiclass'
        """
        self.task_type = task_type
        self.models = {}
        self.best_params = {}
    
    def train_basic_models(self, X_train: np.ndarray, y_train: np.ndarray,
                          models_to_train: list = None) -> Dict[str, Any]:
        """
        Train basic classification models without hyperparameter tuning.
        
        Args:
            X_train: Training features
            y_train: Training target
            models_to_train: List of models to train
        
        Returns:
            Dictionary of trained models
        """
        if models_to_train is None:
            models_to_train = ['logistic_regression', 'random_forest', 'svm', 'naive_bayes', 'knn', 'mlp']
        
        models = {}
        
        if 'logistic_regression' in models_to_train:
            logger.info("Training Logistic Regression...")
            model = ClassificationModelFactory.create_logistic_regression()
            model.fit(X_train, y_train)
            models['logistic_regression'] = model
            logger.info("✓ Logistic Regression trained")
        
        if 'random_forest' in models_to_train:
            logger.info("Training Random Forest Classifier...")
            model = ClassificationModelFactory.create_random_forest()
            model.fit(X_train, y_train)
            models['random_forest'] = model
            logger.info("✓ Random Forest trained")
        
        if 'gradient_boosting' in models_to_train:
            logger.info("Training Gradient Boosting Classifier...")
            model = ClassificationModelFactory.create_gradient_boosting()
            model.fit(X_train, y_train)
            models['gradient_boosting'] = model
            logger.info("✓ Gradient Boosting trained")
        
        if 'svm' in models_to_train:
            logger.info("Training SVM...")
            model = ClassificationModelFactory.create_svm()
            model.fit(X_train, y_train)
            models['svm'] = model
            logger.info("✓ SVM trained")
        
        if 'naive_bayes' in models_to_train:
            logger.info("Training Naive Bayes...")
            model = ClassificationModelFactory.create_naive_bayes()
            model.fit(X_train, y_train)
            models['naive_bayes'] = model
            logger.info("✓ Naive Bayes trained")
        
        if 'knn' in models_to_train:
            logger.info("Training KNN...")
            model = ClassificationModelFactory.create_knn()
            model.fit(X_train, y_train)
            models['knn'] = model
            logger.info("✓ KNN trained")
        
        if 'mlp' in models_to_train:
            logger.info("Training MLP Classifier...")
            model = ClassificationModelFactory.create_mlp_classifier()
            model.fit(X_train, y_train)
            models['mlp'] = model
            logger.info("✓ MLP Classifier trained")
        
        self.models = models
        return models
    
    def hyperparameter_tune_random_forest(self, X_train: np.ndarray,
                                         y_train: np.ndarray,
                                         cv: int = 5) -> Tuple[RandomForestClassifier, Dict]:
        """Tune Random Forest hyperparameters."""
        logger.info("Tuning Random Forest hyperparameters...")
        
        param_grid = {
            'n_estimators': [50, 100, 150],
            'max_depth': [10, 15, 20],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2']
        }
        
        base_model = ClassificationModelFactory.create_random_forest()
        
        grid_search = GridSearchCV(
            base_model, param_grid, cv=cv, scoring='f1_weighted', n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        self.best_params['random_forest'] = grid_search.best_params_
        self.models['random_forest'] = grid_search.best_estimator_
        
        logger.info(f"Best F1 score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_, grid_search.best_params_
    
    def hyperparameter_tune_svm(self, X_train: np.ndarray,
                               y_train: np.ndarray,
                               cv: int = 5) -> Tuple[SVC, Dict]:
        """Tune SVM hyperparameters."""
        logger.info("Tuning SVM hyperparameters...")
        
        param_grid = {
            'kernel': ['rbf', 'poly'],
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.001, 0.01],
        }
        
        base_model = ClassificationModelFactory.create_svm()
        
        grid_search = GridSearchCV(
            base_model, param_grid, cv=cv, scoring='f1_weighted', n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        self.best_params['svm'] = grid_search.best_params_
        self.models['svm'] = grid_search.best_estimator_
        
        logger.info(f"Best F1 score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_, grid_search.best_params_
    
    def hyperparameter_tune_mlp(self, X_train: np.ndarray,
                               y_train: np.ndarray,
                               cv: int = 5) -> Tuple[MLPClassifier, Dict]:
        """Tune MLP hyperparameters."""
        logger.info("Tuning MLP hyperparameters...")
        
        param_dist = {
            'hidden_layer_sizes': [(50,), (100,), (50, 25), (100, 50), (100, 50, 25)],
            'activation': ['relu', 'tanh'],
            'alpha': [0.0001, 0.001, 0.01, 0.1],
            'learning_rate': ['constant', 'adaptive'],
        }
        
        base_model = ClassificationModelFactory.create_mlp_classifier()
        
        random_search = RandomizedSearchCV(
            base_model, param_dist, n_iter=20, cv=cv, scoring='f1_weighted',
            n_jobs=-1, verbose=1, random_state=42
        )
        
        random_search.fit(X_train, y_train)
        
        self.best_params['mlp'] = random_search.best_params_
        self.models['mlp'] = random_search.best_estimator_
        
        logger.info(f"Best F1 score: {random_search.best_score_:.4f}")
        
        return random_search.best_estimator_, random_search.best_params_
    
    def evaluate_model(self, model: Any, X_test: np.ndarray,
                      y_test: np.ndarray, model_name: str = "") -> Dict[str, Any]:
        """
        Evaluate a classification model.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test target
            model_name: Name of the model
        
        Returns:
            Dictionary with evaluation metrics
        """
        y_pred = model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred, zero_division=0)
        }
        
        # ROC-AUC for binary classification
        if self.task_type == 'binary' and len(np.unique(y_test)) == 2:
            try:
                y_proba = model.predict_proba(X_test)[:, 1]
                roc_auc = roc_auc_score(y_test, y_proba)
                metrics['roc_auc'] = roc_auc
                fpr, tpr, _ = roc_curve(y_test, y_proba)
                metrics['roc_curve'] = {'fpr': fpr, 'tpr': tpr}
            except:
                pass
        
        if model_name:
            logger.info(f"\n{model_name} Evaluation:")
            logger.info(f"  Accuracy:  {accuracy:.4f}")
            logger.info(f"  Precision: {precision:.4f}")
            logger.info(f"  Recall:    {recall:.4f}")
            logger.info(f"  F1-Score:  {f1:.4f}")
            if 'roc_auc' in metrics:
                logger.info(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
        
        return metrics
    
    def get_feature_importance(self, model_name: str = 'random_forest') -> pd.DataFrame:
        """Get feature importance from tree-based models."""
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found")
        
        model = self.models[model_name]
        
        if not hasattr(model, 'feature_importances_'):
            raise ValueError(f"Model '{model_name}' does not support feature importance")
        
        importances = pd.DataFrame({
            'feature_index': range(len(model.feature_importances_)),
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importances
    
    def save_model(self, model_name: str, file_path: str):
        """Save a trained model to disk."""
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found")
        
        joblib.dump(self.models[model_name], file_path)
        logger.info(f"Model saved to {file_path}")
    
    def load_model(self, model_name: str, file_path: str):
        """Load a trained model from disk."""
        self.models[model_name] = joblib.load(file_path)
        logger.info(f"Model loaded from {file_path}")


if __name__ == "__main__":
    # Example usage
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    
    # Generate sample data
    X, y = make_classification(n_samples=1000, n_features=20, n_informative=15,
                               n_redundant=5, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train models
    trainer = ClassificationModelTrainer(task_type='binary')
    models = trainer.train_basic_models(X_train, y_train)
    
    # Evaluate
    print("\n" + "="*50)
    print("Model Evaluation:")
    print("="*50)
    
    for model_name, model in models.items():
        metrics = trainer.evaluate_model(model, X_test, y_test, model_name.upper())
