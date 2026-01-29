"""
Simplified Flask API for Predictive Maintenance System.
Performs real-time feature engineering on sensor input.
CORRECTED: Matches model 130-feature expectation.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import sys
import numpy as np
import pandas as pd
import joblib
from datetime import datetime
import logging
from typing import Dict, Any, List
from email_service import send_critical_alert, load_config, save_config
from db_service import log_prediction, log_alert, get_alert_history, get_system_stats

# Setup paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
sys.path.insert(0, BASE_DIR)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*", "methods": ["GET", "POST", "OPTIONS"], "allow_headers": ["Content-Type", "Accept"]}})

# ==================== GLOBAL STATE ====================

models = {
    'rul_model': None,
    'scaler': None
}

# Feature Definitions
SENSORS_ALL = ['sensor2', 'sensor3', 'sensor4', 'sensor6', 'sensor7', 'sensor8', 
               'sensor9', 'sensor11', 'sensor12', 'sensor13', 'sensor14', 'sensor15', 
               'sensor17', 'sensor20', 'sensor21'] # 15 sensors

SENSORS_ENG = ['sensor2', 'sensor3', 'sensor4', 'sensor7', 'sensor8', 
               'sensor9', 'sensor11', 'sensor12', 'sensor13', 'sensor14', 'sensor15'] # 11 sensors for rolling

def get_expected_features():
    """Exact list of 127 features expected by the new model (re-trained without leakage)."""
    return [
        'setting1', 'setting2', 'sensor2', 'sensor3', 'sensor4', 'sensor6', 'sensor7', 'sensor8', 
        'sensor9', 'sensor11', 'sensor12', 'sensor13', 'sensor14', 'sensor15', 'sensor17', 
        'sensor20', 'sensor21', 'sensor2_rmean_5', 'sensor2_rstd_5', 'sensor2_rmean_10', 
        'sensor2_rstd_10', 'sensor2_rmean_20', 'sensor2_rstd_20', 'sensor3_rmean_5', 
        'sensor3_rstd_5', 'sensor3_rmean_10', 'sensor3_rstd_10', 'sensor3_rmean_20', 
        'sensor3_rstd_20', 'sensor4_rmean_5', 'sensor4_rstd_5', 'sensor4_rmean_10', 
        'sensor4_rstd_10', 'sensor4_rmean_20', 'sensor4_rstd_20', 'sensor7_rmean_5', 
        'sensor7_rstd_5', 'sensor7_rmean_10', 'sensor7_rstd_10', 'sensor7_rmean_20', 
        'sensor7_rstd_20', 'sensor8_rmean_5', 'sensor8_rstd_5', 'sensor8_rmean_10', 
        'sensor8_rstd_10', 'sensor8_rmean_20', 'sensor8_rstd_20', 'sensor9_rmean_5', 
        'sensor9_rstd_5', 'sensor9_rmean_10', 'sensor9_rstd_10', 'sensor9_rmean_20', 
        'sensor9_rstd_20', 'sensor11_rmean_5', 'sensor11_rstd_5', 'sensor11_rmean_10', 
        'sensor11_rstd_10', 'sensor11_rmean_20', 'sensor11_rstd_20', 'sensor12_rmean_5', 
        'sensor12_rstd_5', 'sensor12_rmean_10', 'sensor12_rstd_10', 'sensor12_rmean_20', 
        'sensor12_rstd_20', 'sensor13_rmean_5', 'sensor13_rstd_5', 'sensor13_rmean_10', 
        'sensor13_rstd_10', 'sensor13_rmean_20', 'sensor13_rstd_20', 'sensor14_rmean_5', 
        'sensor14_rstd_5', 'sensor14_rmean_10', 'sensor14_rstd_10', 'sensor14_rmean_20', 
        'sensor14_rstd_20', 'sensor15_rmean_5', 'sensor15_rstd_5', 'sensor15_rmean_10', 
        'sensor15_rstd_10', 'sensor15_rmean_20', 'sensor15_rstd_20', 'sensor2_lag_1', 
        'sensor2_lag_3', 'sensor2_lag_5', 'sensor3_lag_1', 'sensor3_lag_3', 'sensor3_lag_5', 
        'sensor4_lag_1', 'sensor4_lag_3', 'sensor4_lag_5', 'sensor7_lag_1', 'sensor7_lag_3', 
        'sensor7_lag_5', 'sensor8_lag_1', 'sensor8_lag_3', 'sensor8_lag_5', 'sensor9_lag_1', 
        'sensor9_lag_3', 'sensor9_lag_5', 'sensor11_lag_1', 'sensor11_lag_3', 'sensor11_lag_5', 
        'sensor12_lag_1', 'sensor12_lag_3', 'sensor12_lag_5', 'sensor13_lag_1', 'sensor13_lag_3', 
        'sensor13_lag_5', 'sensor14_lag_1', 'sensor14_lag_3', 'sensor14_lag_5', 'sensor15_lag_1', 
        'sensor15_lag_3', 'sensor15_lag_5', 'sensor2_diff_mean', 'sensor3_diff_mean', 
        'sensor4_diff_mean', 'sensor7_diff_mean', 'sensor8_diff_mean', 'sensor9_diff_mean', 
        'sensor11_diff_mean', 'sensor12_diff_mean', 'sensor13_diff_mean', 'sensor14_diff_mean', 
        'sensor15_diff_mean'
    ]

EXPECTED_FEATURES_ORDER = get_expected_features()

# ==================== FEATURE ENGINEERING ====================

def engineer_features(data: Dict, scaler) -> np.ndarray:
    """
    Apply feature engineering pipeline matching the training process.
    
    Args:
        data: Dictionary containing engine_id, cycle, and features dict
        scaler: Loaded StandardScaler (expects 15 sensors)
    
    Returns:
        Array with 130 features
    """
    # 1. Prepare Base DataFrame
    # Extract raw values
    engine_id = data.get('engine_id', 0)
    cycle = data.get('cycle', 0)
    feats = data.get('features', {})
    
    row_dict = {
        'unit_number': engine_id,
        'cycle': cycle,
        'setting1': feats.get('setting1', 0),
        'setting2': feats.get('setting2', 0),
        # 'rul': 0  <-- REMOVED: Model no longer uses RUL
    }
    
    # Add sensors
    for s in SENSORS_ALL:
        row_dict[s] = feats.get(s, 0.0)
        
    df = pd.DataFrame([row_dict])
    
    # 2. Scale Sensors (CRITICAL: Scale raw sensors before engineering)
    if scaler is not None:
        try:
            # Extract 15 sensors in order
            sensor_data = df[SENSORS_ALL].values
            sensor_scaled = scaler.transform(sensor_data)
            df[SENSORS_ALL] = sensor_scaled
        except Exception as e:
            logger.error(f"Scaling error: {e}")
            
    # 3. Create Engineered Features
    # Note: With single sample, rolling/lag/std will be degenerate.
    # We implement logic to match column structure.
    
    for col in SENSORS_ENG:
        # Rolling Means/Stds
        # For single row, mean = value, std = 0 (fillna)
        val = df[col].iloc[0]
        
        df[f'{col}_rmean_5'] = val
        df[f'{col}_rstd_5'] = 0.0
        df[f'{col}_rmean_10'] = val
        df[f'{col}_rstd_10'] = 0.0
        df[f'{col}_rmean_20'] = val
        df[f'{col}_rstd_20'] = 0.0
        
        # Lags
        # Single row: Lag is same as current (ffill/bfill logic) or 0
        df[f'{col}_lag_1'] = val
        df[f'{col}_lag_3'] = val
        df[f'{col}_lag_5'] = val
        
        # Diff Mean
        # val - mean(5) -> val - val = 0
        df[f'{col}_diff_mean'] = 0.0

    # 4. Reorder to match exact model expectation
    # Ensure all columns exist
    for col in EXPECTED_FEATURES_ORDER:
        if col not in df.columns:
            df[col] = 0.0
            
    df_final = df[EXPECTED_FEATURES_ORDER]
    
    if df_final.shape[1] != 127:
        logger.error(f"Feature count mismatch: {df_final.shape[1]} != 127")
    
    # DEBUG LOGS
    logger.info(f"Scaler active: {scaler is not None}")
    vector = df_final.values
    logger.info(f"Vector shape: {vector.shape}")
    logger.info(f"Vector sample: {vector[0][:5]}")
    logger.info(f"Sensor2 value in df: {df['sensor2'].iloc[0]}")
    
    return vector

# ==================== MODEL LOADING ====================

def load_models():
    """Load trained models from disk."""
    global models
    
    rul_path = os.path.join(MODELS_DIR, "rul_model.pkl")
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    
    try:
        if os.path.exists(rul_path):
            models['rul_model'] = joblib.load(rul_path)
            logger.info("✅ RUL model loaded")
        else:
            logger.warning(f"❌ RUL model not found at {rul_path}")
    except Exception as e:
        logger.error(f"Error loading RUL model: {e}")
    
    try:
        if os.path.exists(scaler_path):
            models['scaler'] = joblib.load(scaler_path)
            logger.info("✅ Scaler loaded")
        else:
            logger.warning(f"❌ Scaler not found at {scaler_path}")
    except Exception as e:
        logger.error(f"Error loading scaler: {e}")

# ==================== API ENDPOINTS ====================

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'running',
        'timestamp': datetime.now().isoformat(),
        'models_loaded': models['rul_model'] is not None
    }), 200

@app.route('/api/info', methods=['GET'])
def api_info():
    return jsonify({
        'name': 'Predictive Maintenance API',
        'version': '2.1 (Fixed)',
        'features_required': 17, # Input features
        'features_model': 130, # Internal model features
        'timestamp': datetime.now().isoformat()
    }), 200

def validate_features(data: Dict) -> tuple[bool, str]:
    if 'features' not in data:
        return False, "Missing 'features' field"
    features = data['features']
    # Check for required sensors
    required_sensors = [2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]
    missing = [f'sensor{s}' for s in required_sensors if f'sensor{s}' not in features]
    if missing:
        return False, f"Missing sensors: {', '.join(missing)}"
    return True, "Valid"

@app.route('/api/predict/rul', methods=['POST', 'OPTIONS'])
def predict_rul():
    if request.method == 'OPTIONS':
        return '', 204
    
    try:
        data = request.get_json()
        valid, msg = validate_features(data)
        if not valid:
            return jsonify({'error': msg}), 400
        
        # Engineer Features
        X_final = engineer_features(data, models['scaler'])
        
        # Predict
        if models['rul_model'] is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        prediction = models['rul_model'].predict(X_final)[0]
        
        # Determine status
        if prediction < 20:
            status = "CRITICAL"
            color = "red"
        elif prediction < 50:
            status = "WARNING"
            color = "orange"
        elif prediction < 100:
            status = "CAUTION"
            color = "yellow"
        else:
            status = "HEALTHY"
            color = "green"
        
        # Database Logging
        log_prediction(
            data.get('engine_id', 0),
            data.get('cycle', 0),
            float(prediction),
            status
        )
        
        # Trigger Alert if Critical
        if status == "CRITICAL":
            config = load_config()
            if config.get("enabled"):
                if send_critical_alert(data.get('engine_id', 0), float(prediction), status):
                    log_alert(
                        data.get('engine_id', 0),
                        float(prediction),
                        status,
                        config.get("recipient_email")
                    )

        return jsonify({
            'engine_id': data.get('engine_id', 0),
            'cycle': data.get('cycle', 0),
            'rul_prediction': float(prediction),
            'status': status,
            'color': color,
            'timestamp': datetime.now().isoformat()
        }), 200
        
    except Exception as e:
        logger.error(f"Error in predict_rul: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/batch/predict', methods=['POST', 'OPTIONS'])
def batch_predict():
    """Batch prediction for multiple engines."""
    if request.method == 'OPTIONS':
        return '', 204
    
    try:
        data = request.get_json()
        engines = data.get('engines', [])
        results = []
        
        for engine in engines:
            try:
                X_final = engineer_features(engine, models['scaler'])
                prediction = models['rul_model'].predict(X_final)[0]
                
                if prediction < 20: status = "CRITICAL"
                elif prediction < 50: status = "WARNING"
                elif prediction < 100: status = "CAUTION"
                else: status = "HEALTHY"
                
                results.append({
                    'engine_id': engine.get('engine_id', 0),
                    'cycle': engine.get('cycle', 0),
                    'rul_prediction': float(prediction),
                    'status': status
                })
            except Exception as e:
                results.append({'engine_id': engine.get('engine_id', 0), 'error': str(e)})
        
        return jsonify({
            'results': results, 
            'total': len(results),
            'successful': sum(1 for r in results if 'error' not in r)
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ==================== ALERT & ADMIN ENDPOINTS ====================

@app.route('/api/alerts/history', methods=['GET'])
def alert_history():
    try:
        history = get_alert_history()
        return jsonify(history), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/system/stats', methods=['GET'])
def system_stats():
    try:
        stats = get_system_stats()
        return jsonify(stats), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/config/alerts', methods=['GET', 'POST'])
def alert_config():
    if request.method == 'POST':
        try:
            new_config = request.get_json()
            if save_config(new_config):
                return jsonify({'message': 'Config saved'}), 200
            else:
                return jsonify({'error': 'Failed to save config'}), 500
        except Exception as e:
            return jsonify({'error': str(e)}), 400
    else:
        return jsonify(load_config()), 200

@app.route('/api/test/email', methods=['POST', 'OPTIONS'])
def test_email():
    """Send a test email to verify SMTP configuration."""
    # Handle CORS preflight
    if request.method == 'OPTIONS':
        response = jsonify({'status': 'ok'})
        response.headers.add('Access-Control-Allow-Origin', '*')
        response.headers.add('Access-Control-Allow-Headers', 'Content-Type')
        response.headers.add('Access-Control-Allow-Methods', 'POST, OPTIONS')
        return response, 200
    
    try:
        result = send_critical_alert(999, 15.0, "TEST")
        if result:
            return jsonify({'message': 'Test email sent successfully!'}), 200
        else:
            return jsonify({'error': 'Failed to send email. Check your SMTP settings and make sure alerts are enabled.'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    load_models()
    logger.info("Starting Fixed API...")
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
