"""
Model evaluation and visualization module.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import learning_curve, validation_curve
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc
)
from typing import Dict, Tuple, List, Optional
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style for plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class EDAVisualizer:
    """
    Creates exploratory data analysis visualizations.
    """
    
    @staticmethod
    def plot_rul_distribution(df: pd.DataFrame, save_path: str = None):
        """Plot RUL distribution."""
        if 'rul' not in df.columns:
            logger.warning("RUL column not found")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        axes[0].hist(df['rul'], bins=50, edgecolor='black', alpha=0.7)
        axes[0].set_xlabel('Remaining Useful Life (RUL) - Cycles')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('RUL Distribution')
        axes[0].grid(True, alpha=0.3)
        
        # Box plot
        axes[1].boxplot(df['rul'])
        axes[1].set_ylabel('RUL (Cycles)')
        axes[1].set_title('RUL Box Plot')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved RUL distribution plot to {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_sensor_trends(df: pd.DataFrame, unit_ids: list = None,
                          sensors: list = None, save_path: str = None):
        """Plot sensor trends over cycles for sample engines."""
        if sensors is None:
            sensors = [col for col in df.columns if col.startswith('sensor')][:4]
        
        if unit_ids is None:
            unit_ids = df['unit_number'].unique()[:3]
        
        fig, axes = plt.subplots(len(sensors), 1, figsize=(14, 3*len(sensors)))
        if len(sensors) == 1:
            axes = [axes]
        
        for idx, sensor in enumerate(sensors):
            for unit_id in unit_ids:
                unit_data = df[df['unit_number'] == unit_id].sort_values('cycle')
                axes[idx].plot(unit_data['cycle'], unit_data[sensor], 
                             label=f'Unit {unit_id}', marker='o', markersize=3)
            
            axes[idx].set_xlabel('Cycle')
            axes[idx].set_ylabel(f'{sensor} Reading')
            axes[idx].set_title(f'{sensor} Trend Over Cycles')
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved sensor trends plot to {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_correlation_matrix(df: pd.DataFrame, save_path: str = None):
        """Plot correlation heatmap between sensors and RUL."""
        # Select numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        corr_matrix = df[numeric_cols].corr()
        
        # Focus on correlations with RUL if available
        if 'rul' in corr_matrix.columns:
            rul_corr = corr_matrix['rul'].sort_values(ascending=False)
            
            fig, axes = plt.subplots(1, 2, figsize=(16, 5))
            
            # Full correlation matrix
            sns.heatmap(corr_matrix.iloc[:25, :25], ax=axes[0], cmap='coolwarm',
                       center=0, cbar_kws={'label': 'Correlation'})
            axes[0].set_title('Correlation Matrix (First 25 features)')
            
            # RUL correlations
            rul_corr[1:20].plot(kind='barh', ax=axes[1])
            axes[1].set_xlabel('Correlation with RUL')
            axes[1].set_title('Top Features Correlated with RUL')
            axes[1].grid(True, alpha=0.3)
        
        else:
            sns.heatmap(corr_matrix, cmap='coolwarm', center=0)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved correlation matrix to {save_path}")
        
        plt.show()


class ModelEvaluationVisualizer:
    """
    Creates model evaluation visualizations.
    """
    
    @staticmethod
    def plot_learning_curve(model, X_train: np.ndarray, y_train: np.ndarray,
                           cv: int = 5, scoring: str = 'r2',
                           save_path: str = None):
        """
        Plot learning curve for a model.
        
        Args:
            model: Estimator object
            X_train: Training features
            y_train: Training target
            cv: Cross-validation folds
            scoring: Scoring metric
            save_path: Path to save the plot
        """
        train_sizes, train_scores, val_scores = learning_curve(
            model, X_train, y_train, cv=cv, scoring=scoring,
            train_sizes=np.linspace(0.1, 1.0, 10), n_jobs=-1
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        plt.figure(figsize=(10, 6))
        
        plt.plot(train_sizes, train_mean, 'o-', label='Training Score', color='blue')
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1)
        
        plt.plot(train_sizes, val_mean, 'o-', label='Validation Score', color='red')
        plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1)
        
        plt.xlabel('Training Set Size')
        plt.ylabel(f'{scoring.upper()} Score')
        plt.title('Learning Curve')
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved learning curve to {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_validation_curve(model, X_train: np.ndarray, y_train: np.ndarray,
                             param_name: str, param_range: list,
                             cv: int = 5, scoring: str = 'r2',
                             save_path: str = None):
        """Plot validation curve for hyperparameter tuning."""
        train_scores, val_scores = validation_curve(
            model, X_train, y_train, param_name=param_name,
            param_range=param_range, cv=cv, scoring=scoring, n_jobs=-1
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        plt.figure(figsize=(10, 6))
        
        plt.plot(param_range, train_mean, 'o-', label='Training Score')
        plt.fill_between(range(len(param_range)), train_mean - train_std, train_mean + train_std, alpha=0.1)
        
        plt.plot(param_range, val_mean, 'o-', label='Validation Score')
        plt.fill_between(range(len(param_range)), val_mean - val_std, val_mean + val_std, alpha=0.1)
        
        plt.xlabel(param_name)
        plt.ylabel(f'{scoring.upper()} Score')
        plt.title(f'Validation Curve: {param_name}')
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved validation curve to {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_roc_curves(models: Dict, X_test: np.ndarray, y_test: np.ndarray,
                       save_path: str = None):
        """
        Plot ROC curves for binary classification models.
        
        Args:
            models: Dictionary of model name -> model object
            X_test: Test features
            y_test: Test target
            save_path: Path to save the plot
        """
        plt.figure(figsize=(10, 8))
        
        for model_name, model in models.items():
            try:
                y_proba = model.predict_proba(X_test)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, y_proba)
                roc_auc = auc(fpr, tpr)
                
                plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.3f})')
            except Exception as e:
                logger.warning(f"Could not plot ROC for {model_name}: {e}")
        
        # Diagonal line (random classifier)
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves for Binary Classification Models')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved ROC curves to {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_confusion_matrices(models: Dict, X_test: np.ndarray, y_test: np.ndarray,
                               save_path: str = None):
        """Plot confusion matrices for classification models."""
        n_models = len(models)
        fig, axes = plt.subplots(2, (n_models + 1) // 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for idx, (model_name, model) in enumerate(models.items()):
            y_pred = model.predict(X_test)
            cm = confusion_matrix(y_test, y_pred)
            
            sns.heatmap(cm, annot=True, fmt='d', ax=axes[idx], cmap='Blues',
                       cbar=False, annot_kws={'size': 16})
            axes[idx].set_title(f'{model_name}')
            axes[idx].set_ylabel('True Label')
            axes[idx].set_xlabel('Predicted Label')
        
        # Hide unused subplots
        for idx in range(len(models), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved confusion matrices to {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_feature_importance(models: Dict, top_n: int = 15,
                               save_path: str = None):
        """Plot feature importance from tree-based models."""
        n_models = len(models)
        fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 8))
        if n_models == 1:
            axes = [axes]
        
        for idx, (model_name, model) in enumerate(models.items()):
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                indices = np.argsort(importances)[-top_n:]
                
                axes[idx].barh(range(len(indices)), importances[indices])
                axes[idx].set_yticks(range(len(indices)))
                axes[idx].set_yticklabels([f'Feature {i}' for i in indices])
                axes[idx].set_xlabel('Importance')
                axes[idx].set_title(f'{model_name} - Top {top_n} Features')
                axes[idx].grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved feature importance plots to {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_predictions_vs_actual(y_test: np.ndarray, y_pred: np.ndarray,
                                  model_name: str = "", save_path: str = None):
        """Plot predictions vs actual values (for regression)."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Scatter plot
        axes[0].scatter(y_test, y_pred, alpha=0.5)
        axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        axes[0].set_xlabel('Actual Values')
        axes[0].set_ylabel('Predicted Values')
        axes[0].set_title(f'{model_name} - Predictions vs Actual')
        axes[0].grid(True, alpha=0.3)
        
        # Residuals plot
        residuals = y_test - y_pred
        axes[1].scatter(y_pred, residuals, alpha=0.5)
        axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[1].set_xlabel('Predicted Values')
        axes[1].set_ylabel('Residuals')
        axes[1].set_title('Residual Plot')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved predictions vs actual plot to {save_path}")
        
        plt.show()


def create_evaluation_report(results: Dict, output_path: str = None) -> str:
    """
    Create a comprehensive evaluation report.
    
    Args:
        results: Dictionary with evaluation results from all models
        output_path: Path to save the report
    
    Returns:
        Report as string
    """
    report = "=" * 80 + "\n"
    report += "MODEL EVALUATION REPORT\n"
    report += "=" * 80 + "\n\n"
    
    for model_name, metrics in results.items():
        report += f"\n{model_name.upper()}\n"
        report += "-" * 40 + "\n"
        
        for metric_name, metric_value in metrics.items():
            if metric_name not in ['confusion_matrix', 'classification_report', 'roc_curve']:
                report += f"  {metric_name}: {metric_value:.4f}\n"
        
        if 'classification_report' in metrics:
            report += f"\n{metrics['classification_report']}\n"
    
    if output_path:
        with open(output_path, 'w') as f:
            f.write(report)
        logger.info(f"Evaluation report saved to {output_path}")
    
    return report


if __name__ == "__main__":
    # Example usage with dummy data
    from sklearn.datasets import make_regression
    
    X_dummy = np.random.randn(100, 20)
    y_dummy = np.random.randn(100)
    
    print("EDAVisualizer and ModelEvaluationVisualizer modules loaded successfully")
