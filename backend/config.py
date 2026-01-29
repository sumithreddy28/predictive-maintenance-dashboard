"""
Configuration management for the Predictive Maintenance API.
"""

import os
from pathlib import Path

class Config:
    """Base configuration."""
    
    # API Settings
    DEBUG = False
    TESTING = False
    FLASK_ENV = "production"
    
    # Model Settings
    MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
    MODEL_PATH = os.path.join(MODEL_DIR, "rul_model.pkl")
    SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
    METADATA_PATH = os.path.join(MODEL_DIR, "metadata.json")
    
    # Feature Configuration
    FEATURES = [
        "s1", "s2", "s3", "s4", "s5",
        "s6", "s7", "s8", "s9", "s10",
        "s11", "s12", "s13", "s14", "s15",
        "s16", "s17", "s18", "s19", "s20",
        "setting1", "setting2", "setting3"
    ]
    
    SENSOR_COUNT = 20
    SETTING_COUNT = 3
    TOTAL_FEATURES = SENSOR_COUNT + SETTING_COUNT
    
    # Alert Thresholds
    ALERT_CRITICAL = 20  # RUL < 20 cycles
    ALERT_WARNING = 50   # RUL < 50 cycles
    ALERT_INFO = 100     # RUL < 100 cycles
    
    # Alert thresholds dictionary
    @property
    def ALERT_THRESHOLDS(self):
        """Get alert thresholds as dictionary"""
        return {
            "critical": self.ALERT_CRITICAL,
            "warning": self.ALERT_WARNING,
            "info": self.ALERT_INFO
        }
    
    # Prediction Settings
    MIN_RUL = 0      # RUL cannot be negative
    MAX_RUL = 500    # Reasonable upper bound
    
    # Logging
    LOG_LEVEL = "INFO"
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # CORS Settings
    CORS_ORIGINS = ["*"]
    
    # Database (if using)
    SQLALCHEMY_TRACK_MODIFICATIONS = False


class DevelopmentConfig(Config):
    """Development configuration."""
    DEBUG = True
    TESTING = False
    FLASK_ENV = "development"
    LOG_LEVEL = "DEBUG"


class TestingConfig(Config):
    """Testing configuration."""
    TESTING = True
    DEBUG = True
    FLASK_ENV = "testing"
    LOG_LEVEL = "DEBUG"


class ProductionConfig(Config):
    """Production configuration."""
    DEBUG = False
    TESTING = False
    FLASK_ENV = "production"
    LOG_LEVEL = "WARNING"
    # Add security headers, rate limiting, etc. for production


def get_config(env: str = None) -> Config:
    """
    Get configuration based on environment.
    
    Args:
        env: Environment name (development, testing, production)
    
    Returns:
        Configuration object
    """
    if env is None:
        env = os.getenv("FLASK_ENV", "production")
    
    configs = {
        "development": DevelopmentConfig,
        "testing": TestingConfig,
        "production": ProductionConfig,
    }
    
    return configs.get(env, ProductionConfig)()


# Export default config
config = get_config()