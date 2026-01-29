# Predictive Maintenance for Aircraft Engines - Complete Implementation

A comprehensive machine learning system for predicting Remaining Useful Life (RUL) of turbofan engines using the NASA C-MAPSS dataset.

## 📋 Project Overview

This project implements an end-to-end predictive maintenance pipeline including:

- **Data Processing**: Loading, cleaning, and normalizing C-MAPSS turbofan engine data
- **Feature Engineering**: Rolling statistics, lag features, and automated feature selection
- **Model Development**: Multiple regression and classification models with hyperparameter tuning
- **Model Evaluation**: Comprehensive metrics, cost-benefit analysis, and visualizations
- **REST API**: Flask-based backend for real-time predictions
- **Dashboard**: Web UI for batch predictions and monitoring
- **Alert System**: Threshold-based alerting for maintenance scheduling

## 🏗️ Project Structure

```
predictive-maintenance/
├── backend/
│   ├── app.py              # Original Flask app (basic)
│   ├── api.py              # Enhanced Flask API with all endpoints
│   ├── config.py           # Configuration management
│   └── requirements.txt    # Python dependencies
├── data/
│   ├── train_model.py      # Basic training script
│   └── training_pipeline.py # Complete end-to-end pipeline
├── frontend/
│   ├── index.html          # Dashboard UI
│   ├── css/
│   │   └── style.css       # Styling
│   └── js/
│       └── script.js       # Frontend logic
├── models/
│   ├── rul_model.pkl       # Trained RUL regression model
│   ├── binary_classifier.pkl # Failure prediction model
│   ├── multiclass_classifier.pkl # Risk level classification
│   ├── scaler.pkl          # Feature scaler
│   └── metadata.json       # Model metadata
├── src/
│   ├── __init__.py
│   ├── data_loading.py          # C-MAPSS data loader
│   ├── preprocessing.py          # Data cleaning & normalization
│   ├── feature_engineering.py    # Feature creation & selection
│   ├── label_construction.py     # Label generation (RUL, binary, multiclass)
│   ├── models_regression.py      # Regression models (Random Forest, Ridge, MLP)
│   ├── models_classification.py  # Classification models (RF, SVM, NB, KNN, MLP)
│   ├── evaluation.py             # Evaluation metrics & visualizations
│   ├── alert_system.py           # Alert management & notifications
│   └── prediction.py             # Unified prediction interface
└── README.md
```

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- pip or conda
- NASA C-MAPSS dataset (FD001-FD004) in `data/` directory

### Installation

1. **Clone/Navigate to Project**
   ```bash
   cd predictive-maintenance
   ```

2. **Create Virtual Environment**
   ```bash
   # Using venv
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r backend/requirements.txt
   ```

4. **Download Dataset**
   - Get NASA C-MAPSS data from official source
   - Place files in `data/` directory:
     - `train_FD001.txt`, `train_FD002.txt`, etc.
     - `test_FD001.txt`, `test_FD002.txt`, etc.
     - `RUL_FD001.txt`, `RUL_FD002.txt`, etc.

### Training Models

```bash
# Run the complete training pipeline
python data/training_pipeline.py

# This will:
# 1. Load C-MAPSS data
# 2. Preprocess and normalize features
# 3. Engineer features (rolling windows, lag, differences)
# 4. Construct labels (RUL, binary, multiclass)
# 5. Train regression models (Random Forest, Gradient Boosting, Ridge, MLP)
# 6. Train classification models (Logistic Regression, SVM, NB, KNN, MLP)
# 7. Hyperparameter tune key models (RF, MLP)
# 8. Evaluate with cost-benefit analysis
# 9. Save models to models/ directory
```

### Running the API

```bash
# Start Flask API server
python backend/api.py

# Server runs on http://localhost:5000
# Health check: http://localhost:5000/health
# API info: http://localhost:5000/api/info
```

### Running the Dashboard

Open in web browser:
```
file:///path/to/predictive-maintenance/frontend/index.html
```

Or serve with Python:
```bash
cd frontend
python -m http.server 8000
# Open http://localhost:8000
```

## 📊 Model Architecture

### Regression Models (RUL Prediction)
- **Random Forest Regressor**: Ensemble of decision trees with bagging
- **Gradient Boosting Regressor**: Sequential tree ensemble
- **Ridge Regression**: Linear model with L2 regularization
- **MLP Regressor**: Neural network (100x50 hidden units)

### Classification Models (Failure Prediction)

#### Binary Classification (Will Fail Within 30 Cycles?)
- Logistic Regression
- Random Forest Classifier
- SVM (RBF kernel)
- Gaussian Naive Bayes
- K-Nearest Neighbors
- MLP Classifier

#### Multiclass Classification (Risk Levels)
- Random Forest (Safe/Warning/Critical)
- SVM with multiclass support
- MLP Classifier with softmax

## 🔧 Feature Engineering

### Rolling Statistics
- Rolling mean (windows: 5, 10, 20 cycles)
- Rolling standard deviation (windows: 5, 10, 20 cycles)

### Lag Features
- Previous values (lags: 1, 3, 5 cycles)

### Derived Features
- Deviation from rolling mean
- Difference features

### Feature Selection
- Model-based importance (Random Forest)
- Recursive Feature Elimination (RFE)
- Statistical tests (f_regression, f_classif)

## 📈 Evaluation Metrics

### Regression (RUL Prediction)
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **R²**: Coefficient of determination
- **MAPE**: Mean Absolute Percentage Error

### Classification
- **Accuracy**: Fraction of correct predictions
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under the receiver operating characteristic curve
- **Confusion Matrix**: Detailed classification results

### Cost-Benefit Analysis
- **Cost of Missed Failure**: $100 (worst case)
- **Cost of False Alarm**: $10
- **Benefit of Early Detection**: $5

## 🚨 Alert System

### Thresholds
- **CRITICAL**: RUL < 20 cycles (immediate maintenance)
- **WARNING**: RUL 20-50 cycles (schedule maintenance)
- **INFO**: RUL 50-100 cycles (monitor closely)
- **OK**: RUL ≥ 100 cycles (normal operation)

### Alert Features
- Real-time alert generation based on predictions
- Alert acknowledgment tracking
- Alert history and logging
- Configurable thresholds
- Notification hooks (email, SMS - placeholder implementation)

## 🌐 API Endpoints

### Health & Info
- `GET /health` - Server health check
- `GET /api/info` - API information

### Predictions
- `POST /api/predict/rul` - Predict RUL for single engine
- `POST /api/predict/failure_risk` - Binary failure prediction
- `POST /api/predict/multiclass` - Multiclass risk prediction
- `POST /api/batch/predict` - Batch predictions

### Alerts
- `GET /api/alerts` - Get all active alerts
- `GET /api/alerts/summary` - Alert statistics
- `GET /api/alerts/critical` - Get critical alerts
- `GET /api/alerts/<engine_id>` - Engine-specific alerts
- `GET /api/alerts/thresholds` - Get current thresholds
- `PUT /api/alerts/thresholds` - Update thresholds

### Statistics
- `GET /api/statistics/predictions` - Prediction statistics

## 📊 Dashboard Features

### Tab 1: CSV Upload & Processing
- Drag-and-drop CSV upload
- Batch RUL prediction
- Real-time progress tracking
- Results display with status badges
- Export predictions to CSV

### Tab 2: Model Information
- Model type and algorithm
- Training performance metrics
- Feature count and types
- Accuracy and error statistics

### Tab 3: Alert Configuration
- Alert threshold levels
- Risk classification scheme
- CSV format requirements
- Feature descriptions

## 🔐 Input Validation

Required CSV format with 25 columns:
```
engine_id, cycle, s1, s2, ..., s20, setting1, setting2, setting3
```

- **engine_id**: Equipment identifier (integer)
- **cycle**: Operating cycle number (integer)
- **s1-s20**: Sensor readings (floats)
- **setting1-3**: Operating settings (floats)

## 💾 Model Persistence

Models are saved using joblib:
```python
joblib.dump(model, 'path/to/model.pkl')
model = joblib.load('path/to/model.pkl')
```

Saved artifacts:
- `rul_model.pkl` - Primary RUL regression model
- `binary_classifier.pkl` - Binary failure classifier
- `multiclass_classifier.pkl` - Risk level classifier
- `scaler.pkl` - Feature normalization scaler
- `metadata.json` - Model metadata

## 🧪 Example Usage

### Python API
```python
from src.data_loading import CMapssDataLoader
from src.preprocessing import DataPreprocessingPipeline
from src.feature_engineering import FeatureEngineeringPipeline
from src.models_regression import RegressionModelTrainer

# Load data
loader = CMapssDataLoader()
train_data = loader.load_train_data('FD001')

# Preprocess
preproc = DataPreprocessingPipeline()
train_data = preproc.fit_transform(train_data)

# Feature engineering
fe = FeatureEngineeringPipeline()
train_data = fe.fit_transform(train_data)

# Train models
trainer = RegressionModelTrainer()
models = trainer.train_basic_models(X_train, y_train)

# Evaluate
metrics = trainer.evaluate_model(models['random_forest'], X_test, y_test)
print(metrics)
```

### REST API
```bash
# Predict RUL for an engine
curl -X POST http://localhost:5000/api/predict/rul \
  -H "Content-Type: application/json" \
  -d '{
    "engine_id": 1,
    "cycle": 100,
    "features": {
      "sensor1": 518.67,
      "sensor2": 641.82,
      ...
      "setting1": 0.0,
      "setting2": 0.0
    }
  }'

# Response:
# {
#   "engine_id": 1,
#   "cycle": 100,
#   "predicted_rul": 142.50,
#   "status": "OK",
#   "timestamp": "2026-01-28T10:30:00"
# }
```

### Web Dashboard
1. Open `frontend/index.html` in browser
2. Drag and drop CSV file with engine sensor data
3. View predictions with color-coded status
4. Download results as CSV

## 📚 Key Components

### Data Loading (`data_loading.py`)
- Loads C-MAPSS dataset subsets (FD001-FD004)
- Handles train, test, and RUL files
- Adds RUL column to data

### Preprocessing (`preprocessing.py`)
- Handles missing values
- Removes constant/low-variance columns
- Applies StandardScaler normalization
- Validation and statistics

### Feature Engineering (`feature_engineering.py`)
- Rolling mean and std over multiple windows
- Lag features from previous cycles
- Difference features from rolling mean
- Automated feature selection with multiple methods

### Label Construction (`label_construction.py`)
- RUL calculation for regression
- Binary failure labels (within horizon)
- Multiclass risk labels (Safe/Warning/Critical)
- Sample weights for imbalanced classification
- Cost-benefit evaluation framework

### Model Training
- **models_regression.py**: RF, GB, Ridge, MLP regressors
- **models_classification.py**: RF, SVM, NB, KNN, Logistic, MLP classifiers
- Hyperparameter tuning with GridSearchCV/RandomizedSearchCV
- Cross-validation for robustness

### Evaluation (`evaluation.py`)
- EDA visualizations (RUL distribution, sensors, correlations)
- Learning curves and validation curves
- ROC curves for binary classification
- Confusion matrices
- Feature importance plots
- Predictions vs actual scatter plots

### Alert System (`alert_system.py`)
- Severity-based alert generation
- Alert acknowledgment and tracking
- Customizable thresholds
- Notification hooks
- Alert export and import

## 🔍 Troubleshooting

### "Model not loaded" error
- Ensure training pipeline completed successfully
- Check `models/` directory for .pkl files
- Run `python data/training_pipeline.py` if models missing

### "Missing features in request" error
- Verify CSV has all 25 required columns
- Check column names match exactly
- Ensure proper CSV formatting

### Server connection failed
- Start Flask API: `python backend/api.py`
- Check port 5000 is available
- Verify firewall settings

### Out of Memory during training
- Use smaller dataset subset
- Reduce cross-validation folds (cv=3)
- Reduce model complexity (fewer trees, smaller NN)

## 📝 Configuration

Edit `backend/config.py` to adjust:
```python
# Alert thresholds (cycles)
ALERT_CRITICAL = 20
ALERT_WARNING = 50
ALERT_INFO = 100

# Model parameters
MODEL_DIR = "models/"
SCALER_PATH = "models/scaler.pkl"
```

## 📄 License & Attribution

This project uses the NASA C-MAPSS dataset from:
"Prognostics Center of Excellence, NASA Ames Research Center"
https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/

## 🤝 Contributing

Improvements welcome:
- Additional ML models
- Enhanced UI/UX
- Performance optimizations
- Additional visualizations
- Extended alert notifications

## 📞 Support

For issues or questions, please refer to individual module docstrings and the evaluation report generated during training.

---

**Last Updated**: January 28, 2026
**Status**: Production Ready ✅
