import sys
import os
import pandas as pd
from pathlib import Path
from unittest.mock import MagicMock

# Mock visualization libraries
sys.modules["seaborn"] = MagicMock()
sys.modules["matplotlib"] = MagicMock()
sys.modules["matplotlib.pyplot"] = MagicMock()


# Setup paths (same as training_pipeline.py)
BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.data_loading import CMapssDataLoader
# training_pipeline.py is in data/, not src/
from data.training_pipeline import TrainingPipeline

# Mock pipeline to access helper methods or just import class
# We will subclass to override run_full_pipeline or just call methods

pipeline = TrainingPipeline(data_subset='FD001')
print("Loading data...")

pipeline.load_data()
# print("Columns in train_data:", pipeline.train_data.columns.tolist())

print("Preprocessing...")
pipeline.preprocess_data()

# ... (previous code) ...
print("Engineering features...")
pipeline.engineer_features()

print("\nRunning prepare_feature_matrices logic...")
exclude_cols = ['unit_number', 'cycle', 'rul', 'binary_failure', 'multiclass_risk', 'risk_class']
feature_cols = [col for col in pipeline.train_data.columns if col not in exclude_cols]

with open('features_list.txt', 'w') as f:
    f.write(str(feature_cols))
    
print(f"Features written to features_list.txt ({len(feature_cols)} features)")

# Check specifically for 'rul'
if 'rul' in feature_cols:
    print("CRITICAL: 'rul' is IN feature_cols")
else:
    print("PASS: 'rul' is EXCLUDED")

if 'unit_number' in feature_cols:
    print("CRITICAL: 'unit_number' is IN feature_cols")
    
# Also check if any other variation of RUL exists
for col in feature_cols:
    if 'rul' in col.lower():
        print(f"WARNING: Suspicious column found: {col}")
