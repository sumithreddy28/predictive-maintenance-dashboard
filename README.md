# Predictive Maintenance System

A comprehensive machine learning-based predictive maintenance platform for equipment health monitoring and remaining useful life (RUL) prediction.

## Overview

This project implements a full-stack predictive maintenance solution that monitors equipment sensor data, trains machine learning models, and provides real-time predictions through a web-based dashboard. The system helps organizations transition from reactive to predictive maintenance strategies.

## Features

- **Real-time Data Processing**: Stream sensor data and generate predictions in real-time
- **Machine Learning Models**: Multiple algorithms for RUL prediction (Random Forest, LSTM, XGBoost)
- **RESTful API**: Flask-based backend API for predictions and data management
- **Interactive Dashboard**: Web-based frontend for monitoring equipment status
- **Alert System**: Automated alerts based on prediction thresholds
- **Historical Analysis**: Track model performance and equipment trends
- **Scalable Architecture**: Designed for enterprise deployment

## Project Structure

```
predictive-maintenance/
├── backend/                 # Flask REST API
│   ├── app.py              # Main application
│   ├── config.py           # Configuration management
│   └── requirements.txt     # Python dependencies
├── frontend/               # Web dashboard
│   ├── index.html         # Main page
│   ├── css/
│   │   └── style.css      # Styling
│   └── js/
│       └── script.js      # Client logic
├── src/                    # Core modules
│   ├── __init__.py
│   ├── preprocessing.py    # Data preprocessing
│   ├── model_training.py   # Model training pipeline
│   ├── prediction.py       # Prediction engine
│   └── alert_system.py     # Alert generation
├── data/                   # Data directory
│   └── train_model.py     # Training script
├── models/                 # Saved models
├── predict.py             # Prediction CLI
├── train_models.py        # Training orchestration
├── preprocess_data.py     # Data preprocessing CLI
├── setup.py               # Package setup
└── README.md              # This file
```

## Installation

### Prerequisites
- Python 3.8+
- pip or conda
- Virtual environment

### Setup

1. **Clone or navigate to the project**
```bash
cd predictive-maintenance
```

2. **Create a virtual environment** (if not already done)
```bash
python -m venv venv
source venv/Scripts/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r backend/requirements.txt
```

Or install individual packages:
```bash
pip install flask numpy pandas scikit-learn joblib tensorflow xgboost
```

## Usage

### Training a Model

1. **Prepare your data**
   - Place NASA RUL dataset files (e.g., `train_FD001.txt`, `train_FD002.txt`) in the `data/` directory
   - Format: Space-separated values with columns: id, cycle, setting1, setting2, setting3, s1-s20

2. **Run the training pipeline**
```bash
python train_models.py
```

The training script will:
- Load and preprocess data
- Calculate Remaining Useful Life (RUL) labels
- Split data into train/test sets
- Train ensemble models
- Save the best model to `models/rul_model.pkl`
- Generate performance metrics

### Making Predictions

**Via Python API:**
```python
from predict import predict_rul

sensor_data = {
    's1': 518.67, 's2': 641.82, 's3': 1589.7,
    # ... more sensors
    'setting1': -0.0007, 'setting2': -0.0004, 'setting3': 100
}

rul = predict_rul(sensor_data)
print(f"Predicted RUL: {rul:.2f} cycles")
```

**Via REST API:**
```bash
# Start the backend server
python backend/app.py

# In another terminal, make a prediction request
curl -X POST http://localhost:5000/predict/rul \
  -H "Content-Type: application/json" \
  -d '{
    "engine_id": 1,
    "cycle": 100,
    "sensors": {
      "s1": 518.67,
      "s2": 641.82,
      ...
      "setting1": -0.0007,
      "setting2": -0.0004,
      "setting3": 100
    }
  }'
```

### Data Preprocessing

Standalone preprocessing with feature engineering:
```bash
python preprocess_data.py
```

Features:
- Missing value handling (forward/backward fill)
- Standardization/normalization
- Rolling statistics for temporal patterns
- Feature scaling

## API Endpoints

### Health Check
```
GET /health
```
Returns server status and model loading status.

### RUL Prediction
```
POST /predict/rul
Content-Type: application/json

{
  "engine_id": 1,
  "cycle": 100,
  "sensors": {
    "s1": 518.67,
    "s2": 641.82,
    "s3": 1589.7,
    "s4": 1400.6,
    "s5": 14.62,
    "s6": 21.61,
    "s7": 553.9,
    "s8": 2388.06,
    "s9": 9046.19,
    "s10": 1.3,
    "s11": 47.0,
    "s12": 521.66,
    "s13": 2388.02,
    "s14": 8138.62,
    "s15": 8.4195,
    "s16": 0.03,
    "s17": 390.0,
    "s18": 1.3,
    "s19": 1.0,
    "s20": 38.4,
    "setting1": -0.0007,
    "setting2": -0.0004,
    "setting3": 100
  }
}
```

Response:
```json
{
  "engine_id": 1,
  "cycle": 100,
  "predicted_rul": 85.3,
  "unit": "cycles"
}
```

## Model Details

### Features Used
- **Sensor Readings**: s1-s20 (20 sensor measurements)
- **Operating Conditions**: setting1, setting2, setting3
- **Engine ID**: Unique identifier for each engine

### Output
- **RUL (Remaining Useful Life)**: Predicted number of cycles until failure

### Algorithms
- **Random Forest**: Fast, interpretable baseline
- **LSTM Networks** (optional): Captures temporal patterns
- **XGBoost** (optional): High-performance gradient boosting

## Configuration

Edit `backend/config.py` to customize:
- Model path
- Feature order
- API host/port
- Logging settings

## Alert System

The alert system generates notifications based on:
- RUL falling below threshold (e.g., 30 cycles)
- Sudden RUL changes
- Sensor anomalies
- Performance degradation

Configure thresholds in `src/alert_system.py`.

## Frontend Dashboard

Navigate to `http://localhost:5000` (after updating the backend) to access:
- Real-time equipment status
- RUL predictions
- Historical trends
- Alert logs
- Model performance metrics

## Performance Metrics

The system evaluates models using:
- **RMSE** (Root Mean Square Error): Prediction accuracy
- **R² Score**: Variance explained
- **MAE** (Mean Absolute Error): Average absolute deviation

## Dataset

Recommended: NASA Turbofan Engine RUL Dataset
- 4 operating conditions
- 21 sensors
- Multiple engines with degradation patterns

## Deployment

### Production Deployment

1. **Set environment variables**
```bash
export FLASK_ENV=production
export MODEL_PATH=/path/to/model
```

2. **Use a production WSGI server**
```bash
pip install gunicorn
gunicorn -w 4 backend.app:app
```

3. **Docker Support** (Optional - create Dockerfile if needed)

## Troubleshooting

### Model Not Found Error
- Ensure model is trained: `python train_models.py`
- Check path in `backend/config.py`

### Import Errors
- Install missing packages: `pip install -r backend/requirements.txt`
- Verify virtual environment is active

### Prediction Errors
- Verify sensor data format matches expected features
- Check that all required sensors are provided
- Ensure no missing or invalid values

## Contributing

1. Create a feature branch
2. Make changes and test
3. Submit pull request

## License

Academic/Commercial License - See LICENSE file

## Contact & Support

For issues, questions, or contributions, contact the development team.

## References

- **NASA RUL Dataset**: https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostics-data-repository/
- **Predictive Maintenance Overview**: IEEE Transactions on Reliability
- **Deep Learning for RUL**: Various research papers on LSTM-based approaches

## Changelog

### v1.0.0
- Initial release
- Random Forest model implementation
- Basic API endpoints
- Frontend dashboard
- Alert system
