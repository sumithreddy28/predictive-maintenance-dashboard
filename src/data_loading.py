"""
Data loading module for NASA C-MAPSS turbofan engine dataset.
Supports loading train, test, and RUL files from FD001-FD004.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CMapssDataLoader:
    """
    Loader for NASA C-MAPSS (Turbofan Engine Degradation Simulation) dataset.
    
    Dataset structure:
    - Train files: train_FD001.txt through train_FD004.txt
    - Test files: test_FD001.txt through test_FD004.txt
    - RUL files: RUL_FD001.txt through RUL_FD004.txt
    
    Each row format: unit_number cycle setting1 setting2 setting3 s1 s2 ... s21
    """
    
    # Column names for the dataset
    COLUMN_NAMES = (
        ['unit_number', 'cycle'] +
        ['setting1', 'setting2', 'setting3'] +
        [f'sensor{i}' for i in range(1, 22)]  # 21 sensors
    )
    
    SENSOR_NAMES = [f'sensor{i}' for i in range(1, 22)]
    SETTING_NAMES = ['setting1', 'setting2', 'setting3']
    
    def __init__(self, data_dir: str = None):
        """
        Initialize the data loader.
        
        Args:
            data_dir: Directory containing the dataset files.
                     If None, looks in common locations.
        """
        self.data_dir = Path(data_dir) if data_dir else self._find_data_dir()
        if not self.data_dir.exists():
            logger.warning(f"Data directory not found: {self.data_dir}")
    
    def _find_data_dir(self) -> Path:
        """Find data directory in common locations."""
        common_paths = [
            Path.cwd() / 'data' / 'CMaps',
            Path.cwd() / 'predictive-maintenance' / 'data' / 'CMaps',
            Path.cwd() / 'data',
            Path.cwd() / 'datasets',
            Path.home() / 'data' / 'cmapss',
        ]
        for path in common_paths:
            if path.exists():
                return path
        return Path.cwd() / 'data' / 'CMaps'
    
    def load_train_data(self, subset: str = 'FD001') -> pd.DataFrame:
        """
        Load training data for a specific subset.
        
        Args:
            subset: Dataset subset (FD001, FD002, FD003, or FD004)
        
        Returns:
            DataFrame with loaded data
        """
        # Check both CMaps/ and current data_dir
        file_path = self.data_dir / f'train_{subset}.txt'
        if not file_path.exists():
            # Try parent directory if in CMaps subdirectory
            alt_path = self.data_dir.parent / f'train_{subset}.txt'
            if alt_path.exists():
                file_path = alt_path
        return self._load_file(file_path)
    
    def load_test_data(self, subset: str = 'FD001') -> pd.DataFrame:
        """
        Load test data for a specific subset.
        
        Args:
            subset: Dataset subset (FD001, FD002, FD003, or FD004)
        
        Returns:
            DataFrame with loaded data
        """
        # Check both CMaps/ and current data_dir
        file_path = self.data_dir / f'test_{subset}.txt'
        if not file_path.exists():
            # Try parent directory if in CMaps subdirectory
            alt_path = self.data_dir.parent / f'test_{subset}.txt'
            if alt_path.exists():
                file_path = alt_path
        return self._load_file(file_path)
    
    def load_rul_data(self, subset: str = 'FD001') -> pd.Series:
        """
        Load RUL (Remaining Useful Life) for test data.
        
        Args:
            subset: Dataset subset (FD001, FD002, FD003, or FD004)
        
        Returns:
            Series with RUL values indexed by unit_number
        """
        file_path = self.data_dir / f'RUL_{subset}.txt'
        rul_df = pd.read_csv(file_path, header=None, names=['rul'])
        rul_df.index.name = 'unit_number'
        rul_df.index = rul_df.index + 1  # Unit numbers are 1-indexed
        return rul_df['rul']
    
    def _load_file(self, file_path: Path) -> pd.DataFrame:
        """
        Load a single data file.
        
        Args:
            file_path: Path to the file
        
        Returns:
            DataFrame with loaded data
        """
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        try:
            df = pd.read_csv(
                file_path,
                sep=r'\s+',  # Flexible whitespace separator
                header=None,
                names=self.COLUMN_NAMES,
                engine='python'
            )
            logger.info(f"Loaded {file_path.name}: {df.shape[0]} rows, {df.shape[1]} columns")
            return df
        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
            raise
    
    def load_all_subsets(self, subsets: list = None) -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame, pd.Series]]:
        """
        Load train, test, and RUL data for multiple subsets.
        
        Args:
            subsets: List of subsets to load (default: all four)
        
        Returns:
            Dictionary with structure: {subset: (train_df, test_df, rul_series)}
        """
        if subsets is None:
            subsets = ['FD001', 'FD002', 'FD003', 'FD004']
        
        data = {}
        for subset in subsets:
            try:
                train_df = self.load_train_data(subset)
                test_df = self.load_test_data(subset)
                rul_series = self.load_rul_data(subset)
                data[subset] = (train_df, test_df, rul_series)
                logger.info(f"Successfully loaded {subset}")
            except Exception as e:
                logger.error(f"Failed to load {subset}: {e}")
        
        return data
    
    @staticmethod
    def add_rul_column(df: pd.DataFrame, rul_series: pd.Series = None) -> pd.DataFrame:
        """
        Add RUL (Remaining Useful Life) column to test data.
        
        Args:
            df: DataFrame (typically test data with unit_number and cycle)
            rul_series: Series with initial RUL values indexed by unit_number
        
        Returns:
            DataFrame with added 'rul' column
        """
        df = df.copy()
        
        if rul_series is not None:
            # For test data: RUL = test_RUL - (current_cycle - last_train_cycle)
            df['rul'] = df['unit_number'].map(rul_series)
        else:
            # For train data: RUL = max_cycle - current_cycle
            df['rul'] = df.groupby('unit_number')['cycle'].transform(
                lambda x: x.max() - x
            )
        
        return df
    
    @staticmethod
    def get_dataset_info(df: pd.DataFrame) -> Dict:
        """
        Get basic information about a dataset.
        
        Args:
            df: DataFrame to analyze
        
        Returns:
            Dictionary with dataset information
        """
        return {
            'shape': df.shape,
            'units': df['unit_number'].nunique(),
            'cycles_per_unit': df.groupby('unit_number')['cycle'].max().mean(),
            'total_cycles': len(df),
            'features': df.shape[1] - 2,  # Exclude unit_number and cycle
            'missing_values': df.isnull().sum().sum(),
        }


if __name__ == "__main__":
    # Example usage
    loader = CMapssDataLoader()
    
    try:
        # Load single subset
        train_fd001 = loader.load_train_data('FD001')
        print("Train data shape:", train_fd001.shape)
        print("\nFirst few rows:")
        print(train_fd001.head())
        
        # Load all subsets
        print("\n" + "="*50)
        print("Loading all subsets...")
        all_data = loader.load_all_subsets()
        for subset, (train, test, rul) in all_data.items():
            print(f"\n{subset}:")
            print(f"  Train shape: {train.shape}")
            print(f"  Test shape: {test.shape}")
            print(f"  RUL values: {len(rul)}")
    
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please ensure NASA C-MAPSS dataset files are in the 'data' directory.")
