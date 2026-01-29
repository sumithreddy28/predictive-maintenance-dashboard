"""
Label construction for regression and classification tasks.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LabelConstructor:
    """
    Constructs labels for different prediction tasks.
    """
    
    def __init__(self, failure_horizon: int = 30):
        """
        Initialize label constructor.
        
        Args:
            failure_horizon: Cycles ahead to consider as failure for binary classification
        """
        self.failure_horizon = failure_horizon
    
    def create_rul_labels(self, df: pd.DataFrame) -> pd.Series:
        """
        Create Remaining Useful Life (RUL) labels for regression.
        
        RUL = max_cycle - current_cycle for each unit.
        
        Args:
            df: DataFrame with 'unit_number' and 'cycle' columns
        
        Returns:
            Series with RUL values
        """
        rul = df.groupby('unit_number')['cycle'].transform(
            lambda x: x.max() - x
        )
        
        rul = rul.clip(lower=0)  # RUL cannot be negative
        
        logger.info(f"Created RUL labels. Mean: {rul.mean():.2f}, Max: {rul.max():.2f}")
        
        return rul
    
    def create_binary_labels(self, df: pd.DataFrame, 
                            failure_horizon: int = None) -> pd.Series:
        """
        Create binary labels for failure prediction.
        
        Label = 1 if engine will fail within failure_horizon cycles, else 0.
        
        Args:
            df: DataFrame with 'unit_number' and 'cycle' columns
            failure_horizon: Cycles to look ahead (default: self.failure_horizon)
        
        Returns:
            Series with binary labels (0=Safe, 1=Will Fail)
        """
        if failure_horizon is None:
            failure_horizon = self.failure_horizon
        
        df = df.copy()
        
        # Calculate RUL for each row
        rul = df.groupby('unit_number')['cycle'].transform(
            lambda x: x.max() - x
        )
        
        # Binary label: 1 if RUL <= failure_horizon (will fail soon)
        labels = (rul <= failure_horizon).astype(int)
        
        fail_count = labels.sum()
        safe_count = len(labels) - fail_count
        
        logger.info(f"Binary labels created. Safe: {safe_count}, Will Fail: {fail_count}")
        logger.info(f"Class balance: {safe_count/(safe_count+fail_count)*100:.1f}% Safe / {fail_count/(safe_count+fail_count)*100:.1f}% Failure")
        
        return labels
    
    def create_multiclass_labels(self, df: pd.DataFrame,
                                thresholds: Dict[str, int] = None) -> Tuple[pd.Series, Dict]:
        """
        Create multiclass labels based on RUL thresholds.
        
        Args:
            df: DataFrame with 'unit_number' and 'cycle' columns
            thresholds: Dictionary with class thresholds
                       Default: {'safe': 100, 'warning': 50, 'critical': 20}
                       Maps to classes: 0=Safe, 1=Warning, 2=Critical
        
        Returns:
            Tuple of (labels Series, class mapping dict)
        """
        if thresholds is None:
            thresholds = {'safe': 100, 'warning': 50, 'critical': 20}
        
        df = df.copy()
        
        # Calculate RUL
        rul = df.groupby('unit_number')['cycle'].transform(
            lambda x: x.max() - x
        )
        
        # Create multiclass labels
        labels = np.zeros(len(rul), dtype=int)
        
        # Critical: RUL < critical threshold (class 2)
        labels[rul < thresholds['critical']] = 2
        
        # Warning: critical <= RUL < warning threshold (class 1)
        labels[(rul >= thresholds['critical']) & (rul < thresholds['warning'])] = 1
        
        # Safe: RUL >= warning threshold (class 0)
        labels[rul >= thresholds['warning']] = 0
        
        labels = pd.Series(labels, index=df.index)
        
        class_map = {
            0: 'Safe',
            1: 'Warning',
            2: 'Critical'
        }
        
        # Log distribution
        for class_id, class_name in class_map.items():
            count = (labels == class_id).sum()
            pct = count / len(labels) * 100
            logger.info(f"{class_name} (class {class_id}): {count} samples ({pct:.1f}%)")
        
        return labels, class_map
    
    @staticmethod
    def create_weighted_labels(labels: pd.Series, weights: Dict[int, float] = None) -> np.ndarray:
        """
        Create sample weights for imbalanced classification.
        
        Args:
            labels: Series with class labels
            weights: Dictionary mapping class to weight
                    Default: automatically balanced
        
        Returns:
            Array of sample weights
        """
        if weights is None:
            # Compute balanced weights
            unique_classes = np.unique(labels)
            class_counts = {cls: (labels == cls).sum() for cls in unique_classes}
            total = len(labels)
            weights = {cls: total / (len(unique_classes) * class_counts[cls]) 
                      for cls in unique_classes}
        
        sample_weights = np.array([weights[label] for label in labels])
        
        logger.info(f"Created sample weights. Min: {sample_weights.min():.4f}, Max: {sample_weights.max():.4f}")
        
        return sample_weights
    
    @staticmethod
    def get_label_statistics(labels: pd.Series, name: str = "labels") -> Dict:
        """
        Get statistics about the labels.
        
        Args:
            labels: Series with labels
            name: Name of the label variable
        
        Returns:
            Dictionary with statistics
        """
        unique_values = labels.nunique()
        value_counts = labels.value_counts()
        
        return {
            'name': name,
            'total_samples': len(labels),
            'unique_classes': unique_values,
            'class_distribution': value_counts.to_dict(),
            'class_distribution_pct': (value_counts / len(labels) * 100).to_dict(),
            'min_value': labels.min(),
            'max_value': labels.max(),
            'mean_value': labels.mean() if labels.dtype in [float, int] else None,
            'std_value': labels.std() if labels.dtype in [float, int] else None,
        }


class MultiTaskLabelConstructor:
    """
    Constructs labels for multiple prediction tasks simultaneously.
    """
    
    def __init__(self, failure_horizon: int = 30,
                 rul_thresholds: Dict[str, int] = None):
        """
        Initialize multi-task label constructor.
        
        Args:
            failure_horizon: Cycles ahead to consider as failure
            rul_thresholds: Thresholds for RUL classification
        """
        self.constructor = LabelConstructor(failure_horizon)
        self.rul_thresholds = rul_thresholds or {'safe': 100, 'warning': 50, 'critical': 20}
    
    def construct_all_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Construct all label types simultaneously.
        
        Args:
            df: Input DataFrame
        
        Returns:
            DataFrame with all label columns added
        """
        df = df.copy()
        
        # RUL labels (regression target)
        df['rul'] = self.constructor.create_rul_labels(df)
        
        # Binary labels (failure within horizon)
        df['binary_failure'] = self.constructor.create_binary_labels(df)
        
        # Multiclass labels (risk levels)
        multiclass_labels, class_map = self.constructor.create_multiclass_labels(
            df, self.rul_thresholds
        )
        df['multiclass_risk'] = multiclass_labels
        df['risk_class'] = df['multiclass_risk'].map({0: 'Safe', 1: 'Warning', 2: 'Critical'})
        
        logger.info("Constructed all label types")
        
        return df
    
    def get_label_summary(self, df: pd.DataFrame) -> Dict:
        """
        Get summary of all labels in a DataFrame.
        
        Args:
            df: DataFrame with labels
        
        Returns:
            Dictionary with label summaries
        """
        summary = {}
        
        if 'rul' in df.columns:
            summary['rul'] = LabelConstructor.get_label_statistics(df['rul'], 'rul')
        
        if 'binary_failure' in df.columns:
            summary['binary_failure'] = LabelConstructor.get_label_statistics(
                df['binary_failure'], 'binary_failure'
            )
        
        if 'multiclass_risk' in df.columns:
            summary['multiclass_risk'] = LabelConstructor.get_label_statistics(
                df['multiclass_risk'], 'multiclass_risk'
            )
        
        return summary


class CostMatrixEvaluator:
    """
    Evaluates predictions using a custom cost matrix.
    """
    
    def __init__(self, cost_missed_failure: float = 100,
                 cost_false_alarm: float = 10,
                 benefit_early_detection: float = 5):
        """
        Initialize cost matrix evaluator.
        
        Args:
            cost_missed_failure: Cost of not detecting a failure (worst case)
            cost_false_alarm: Cost of a false positive alarm
            benefit_early_detection: Benefit of correctly predicting failure early
        """
        self.cost_missed = cost_missed_failure
        self.cost_false_alarm = cost_false_alarm
        self.benefit_early = benefit_early_detection
    
    def compute_expected_cost(self, y_true: np.ndarray, 
                             y_pred: np.ndarray) -> float:
        """
        Compute expected cost for binary predictions.
        
        Args:
            y_true: True labels (0=safe, 1=will fail)
            y_pred: Predicted labels
        
        Returns:
            Total expected cost
        """
        # True positives (correct failure prediction)
        tp = np.sum((y_true == 1) & (y_pred == 1))
        # False negatives (missed failures)
        fn = np.sum((y_true == 1) & (y_pred == 0))
        # False positives (false alarms)
        fp = np.sum((y_true == 0) & (y_pred == 1))
        # True negatives (correct safe prediction)
        tn = np.sum((y_true == 0) & (y_pred == 0))
        
        total_cost = (
            fn * self.cost_missed +  # Cost of missed failures
            fp * self.cost_false_alarm -  # Cost of false alarms
            tp * self.benefit_early  # Benefit of early detection
        )
        
        return total_cost
    
    def compute_expected_profit(self, y_true: np.ndarray,
                               y_pred: np.ndarray) -> float:
        """
        Compute expected profit (negative of cost).
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
        
        Returns:
            Total expected profit
        """
        return -self.compute_expected_cost(y_true, y_pred)
    
    def get_cost_report(self, y_true: np.ndarray, 
                       y_pred: np.ndarray) -> Dict:
        """
        Get detailed cost report.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
        
        Returns:
            Dictionary with cost breakdown
        """
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        
        return {
            'true_positives': int(tp),
            'false_negatives': int(fn),
            'false_positives': int(fp),
            'true_negatives': int(tn),
            'cost_missed_failures': float(fn * self.cost_missed),
            'cost_false_alarms': float(fp * self.cost_false_alarm),
            'benefit_early_detection': float(tp * self.benefit_early),
            'total_cost': float(
                fn * self.cost_missed + fp * self.cost_false_alarm - tp * self.benefit_early
            ),
        }


if __name__ == "__main__":
    # Example usage
    import sys
    from data_loading import CMapssDataLoader
    
    loader = CMapssDataLoader()
    train_data = loader.load_train_data('FD001')
    
    constructor = LabelConstructor(failure_horizon=30)
    
    print("Creating RUL labels...")
    rul = constructor.create_rul_labels(train_data)
    print(f"RUL stats: min={rul.min()}, max={rul.max()}, mean={rul.mean():.2f}")
    
    print("\nCreating binary labels...")
    binary = constructor.create_binary_labels(train_data)
    print(f"Binary distribution:\n{binary.value_counts()}")
    
    print("\nCreating multiclass labels...")
    multiclass, class_map = constructor.create_multiclass_labels(train_data)
    print(f"Multiclass distribution:\n{multiclass.value_counts()}")
