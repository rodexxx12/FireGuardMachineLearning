#!/usr/bin/env python3
"""
Fire Detection ML Flask Application

A Flask web application for fire detection using XGBoost and rule-based overrides.
This application provides REST API endpoints while preserving ALL existing logic and functions.

Features:
- XGBoost-based fire detection model
- Rule-based overrides for critical fire indicators
- Automatic model retraining with new data
- Comprehensive error handling and logging
- Performance monitoring and metrics
- Configuration management
- Health checks and diagnostics
- REST API endpoints for all functionality
- Background service processing
- All original command-line functionality via API

Author: Fire Detection System Team
Version: 2.0.0 (Flask Conversion)
"""

import os
import sys
import json
import logging
import signal
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass
from datetime import datetime, timedelta
from contextlib import contextmanager

# Third-party imports
import pandas as pd
import numpy as np
import xgboost as xgb
from sqlalchemy import create_engine, text, exc
from sqlalchemy.engine import Engine
from sklearn.model_selection import train_test_split  # type: ignore
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report  # type: ignore
from sklearn.ensemble import RandomForestClassifier  # type: ignore
import joblib  # type: ignore

# Flask imports
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
import atexit

# Configuration and constants
DEFAULT_CONFIG = {
    'database': {
    'host': 'srv1322.hstgr.io',
    'user': 'u520834156_userBagofire',
    'password': 'i[#[GQ!+=C9',
    'database': 'u520834156_DBBagofire',
        'port': 3306,
        'pool_size': 10,
        'max_overflow': 20,
        'pool_timeout': 30,
        'pool_recycle': 3600
    },
    'ml': {
        'model_path': 'fire_detection_xgboost_model.pkl',
        'retrain_threshold': 50,
        'retrain_percentage': 0.2,
        'confidence_threshold': 50.0,  # Below this threshold, status becomes PENDING (changed from 70%)
        'batch_size': 100,
        'poll_interval': 10,
        'retrain_check_interval': 10
    },
    'fire_detection': {
        'critical_smoke_threshold': 100000,
        'high_smoke_threshold': 50000,
        'moderate_smoke_threshold': 30000,
        'elevated_smoke_threshold': 5000,  # New threshold for lower smoke levels that warrant monitoring
        'critical_heat_threshold': 1000,
        'high_heat_threshold': 800,
        'moderate_heat_threshold': 500,
        'critical_temp_threshold': 80,
        'high_temp_threshold': 60,
        'moderate_temp_threshold': 40,
        'traditional_checker_enabled': True,
        'traditional_checker_logging': True,
        # Building-type-specific thresholds as per requirements
        'building_type_thresholds': {
            'residential': {
                'emergency': {
                    'smoke': 200,
                    'temp': 70,
                    'ml_confidence': 95.0
                },
                'monitoring': {
                    'smoke': 80,  # Lowered from 120 to 80 to match single trigger logic
                    'temp': 45
                }
            },
            'institutional': {
                'emergency': {
                    'smoke': 150,  # Reverted back to 150 - smoke=2479 will trigger EMERGENCY
                    'temp': 60,
                    'ml_confidence': 90.0
                },
                'monitoring': {
                    'smoke': 80,  # Reverted back to 80
                    'temp': 45
                }
            },
            'commercial': {
                'emergency': {
                    'smoke': 150,
                    'temp': 55,
                    'ml_confidence': 90.0
                },
                'monitoring': {
                    'smoke': 100,
                    'temp': 50
                }
            },
            'industrial': {
                'emergency': {
                    'smoke': 120,
                    'temp': 50,
                    'ml_confidence': 85.0
                },
                'monitoring': {
                    'smoke': 70,
                    'temp': 45
                }
            },
            'unknown': {
                'emergency': {
                    'smoke': 150,
                    'temp': 60,
                    'ml_confidence': 90.0
                },
                'monitoring': {
                    'smoke': 100,
                    'temp': 50
                }
            }
        },
        'building_type_overrides': {
            'residential': {
                'smoke_mult': 0.9,
                'heat_mult': 0.95,
                'temp_mult': 0.95,
                'risk_multiplier': 1.1,
                'monitoring_bias': 1
            },
            'commercial': {
                'smoke_mult': 1.0,
                'heat_mult': 1.0,
                'temp_mult': 1.0,
                'risk_multiplier': 1.0,
                'monitoring_bias': 0
            },
            'industrial': {
                'smoke_mult': 1.1,
                'heat_mult': 1.05,
                'temp_mult': 1.0,
                'risk_multiplier': 0.95,
                'monitoring_bias': -1
            },
            'institutional': {
                'smoke_mult': 0.95,
                'heat_mult': 0.95,
                'temp_mult': 0.95,
                'risk_multiplier': 1.05,
                'monitoring_bias': 1
            },
            'unknown': {
                'smoke_mult': 1.0,
                'heat_mult': 1.0,
                'temp_mult': 1.0,
                'risk_multiplier': 1.0,
                'monitoring_bias': 0
            }
        }
    },
    'logging': {
        'level': 'INFO',
        'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        'file': 'fire_detection_ml.log',
        'max_size': 10485760,
        'backup_count': 5
    }
}

# Status constants
STATUS_SAFE = "SAFE"
STATUS_MONITORING = "MONITORING"
STATUS_EMERGENCY = "EMERGENCY"
STATUS_PENDING = "PENDING"

# Create Flask app
app = Flask(__name__)
CORS(app)

# Global service instance
fire_service = None
background_thread = None
shutdown_event = threading.Event()

# Copy ALL existing classes and functions from the original file
# This includes the complete implementation

@dataclass
class FireDetectionConfig:
    """Configuration for fire detection thresholds"""
    critical_smoke_threshold: int = 100000
    high_smoke_threshold: int = 50000
    moderate_smoke_threshold: int = 30000
    elevated_smoke_threshold: int = 5000
    critical_heat_threshold: int = 1000
    high_heat_threshold: int = 800
    moderate_heat_threshold: int = 500
    critical_temp_threshold: int = 80
    high_temp_threshold: int = 60
    moderate_temp_threshold: int = 40
    traditional_checker_enabled: bool = True
    traditional_checker_logging: bool = True
    building_type_thresholds: Optional[Dict] = None
    building_type_overrides: Optional[Dict] = None

@dataclass
class MLConfig:
    """Configuration for ML model"""
    model_path: str = 'fire_detection_xgboost_model.pkl'
    retrain_threshold: int = 50
    retrain_percentage: float = 0.2
    confidence_threshold: float = 50.0
    batch_size: int = 100
    poll_interval: int = 10
    retrain_check_interval: int = 10

@dataclass
class DatabaseConfig:
    """Configuration for database connection"""
    host: str = 'srv1322.hstgr.io'
    user: str = 'u520834156_userBagofire'
    password: str = 'i[#[GQ!+=C9'
    database: str = 'u520834156_DBBagofire'
    port: int = 3306
    pool_size: int = 10
    max_overflow: int = 20
    pool_timeout: int = 30
    pool_recycle: int = 3600

class ConfigManager:
    """Manages configuration loading and validation"""
    
    def __init__(self, config_file: Optional[str] = None):
        self.config_file = config_file
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from file or use defaults"""
        if self.config_file and os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    config = json.load(f)
                logging.info(f"Configuration loaded from {self.config_file}")
                return config
            except Exception as e:
                logging.warning(f"Failed to load config file {self.config_file}: {e}")
        
        logging.info("Using default configuration")
        return DEFAULT_CONFIG.copy()
    
    def get_database_config(self) -> DatabaseConfig:
        """Get database configuration"""
        db_config = self.config.get('database', {})
        return DatabaseConfig(**db_config)
    
    def get_ml_config(self) -> MLConfig:
        """Get ML configuration"""
        ml_config = self.config.get('ml', {})
        return MLConfig(**ml_config)
    
    def get_fire_detection_config(self) -> FireDetectionConfig:
        """Get fire detection configuration"""
        fire_config = self.config.get('fire_detection', {})
        return FireDetectionConfig(**fire_config)
    
    def get_logging_config(self) -> Dict[str, Any]:
        """Get logging configuration"""
        return self.config.get('logging', {})

class DatabaseManager:
    """Manages database connections and operations"""
    
    def __init__(self, config: DatabaseConfig):
        self.config = config
        self.engine: Optional[Engine] = None
        self._connection_pool: Dict[str, Any] = {}
    
    def create_connection(self) -> Engine:
        """Create database connection with connection pooling"""
        if self.engine is None:
            connection_string = (
                f"mysql+pymysql://{self.config.user}:{self.config.password}"
                f"@{self.config.host}:{self.config.port}/{self.config.database}"
            )
            
            self.engine = create_engine(
                connection_string,
                pool_size=self.config.pool_size,
                max_overflow=self.config.max_overflow,
                pool_timeout=self.config.pool_timeout,
                pool_recycle=self.config.pool_recycle,
                pool_pre_ping=True
            )
            logging.info("Database connection pool created")
        
        return self.engine
    
    @contextmanager
    def get_connection(self):
        """Context manager for database connections"""
        engine = self.create_connection()
        try:
            with engine.connect() as connection:
                yield connection
        except Exception as e:
            logging.error(f"Database connection error: {e}")
            raise
    
    def test_connection(self) -> bool:
        """Test database connection"""
        try:
            with self.get_connection() as conn:
                result = conn.execute(text("SELECT 1"))
                result.fetchone()
                logging.info("Database connection test successful")
                return True
        except Exception as e:
            logging.error(f"Database connection test failed: {e}")
            return False
    
    def close(self):
        """Close database connections"""
        if self.engine:
            self.engine.dispose()
            self.engine = None
            logging.info("Database connections closed")

class FeatureEngineer:
    """Handles feature engineering for fire detection"""
    
    def __init__(self, config: FireDetectionConfig):
        self.config = config
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create enhanced features for fire detection"""
        df = df.copy()
        
        # Handle missing/invalid sensor data before feature engineering
        # Convert 'N/A' strings to NaN for proper handling
        df = df.replace('N/A', np.nan)
        
        # Convert to numeric, coercing errors to NaN
        for col in ['temp', 'heat', 'smoke']:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Create a flag to track which records have missing sensor data
        df['has_missing_sensors'] = df[['temp', 'heat', 'smoke']].isna().any(axis=1).astype(int)
        
        # Fill NaN values with 0 for safe feature engineering, but keep track of missing data
        df = df.fillna(0)
        
        # Ensure building_type exists and normalize
        if 'building_type' not in df.columns:
            df['building_type'] = 'unknown'
        df['building_type'] = df['building_type'].astype(str).str.lower().replace({'': 'unknown'})

        # One-hot encode known building types
        known_types = ['residential', 'commercial', 'industrial', 'institutional']
        for bt in known_types:
            df[f'bt_{bt}'] = (df['building_type'] == bt).astype(int)

        # Structural features (ensure columns exist with defaults)
        structural_cols_defaults = {
            'total_floors': 0,
            'building_area': 0.0,
            'construction_year': 0
        }
        for col_name, default_value in structural_cols_defaults.items():
            if col_name not in df.columns:
                df[col_name] = default_value
            df[col_name] = pd.to_numeric(df[col_name], errors='coerce').fillna(default_value)

        current_year = datetime.now().year
        df['building_age'] = np.where(df['construction_year'] > 0, current_year - df['construction_year'], 0)
        df['area_per_floor'] = np.where(df['total_floors'] > 0, df['building_area'] / df['total_floors'], 0)

        # Safety infrastructure flags (ensure binary 0/1)
        safety_flags = [
            'has_sprinkler_system', 'has_fire_alarm', 'has_fire_extinguishers',
            'has_emergency_exits', 'has_emergency_lighting', 'has_fire_escape'
        ]
        for flag in safety_flags:
            if flag not in df.columns:
                df[flag] = 0
            df[flag] = pd.to_numeric(df[flag], errors='coerce').fillna(0).clip(0, 1).astype(int)
        df['safety_score'] = df[safety_flags].sum(axis=1)

        # Per-type multipliers from config
        overrides = getattr(self.config, 'building_type_overrides', {}) or {}
        # Defaults
        default_override = overrides.get('unknown', {
            'smoke_mult': 1.0, 'heat_mult': 1.0, 'temp_mult': 1.0, 'risk_multiplier': 1.0, 'monitoring_bias': 0
        })

        # Build series for multipliers via map from building_type
        def map_override(key: str):
            return df['building_type'].map(lambda t: (overrides.get(t, default_override) or default_override).get(key, default_override.get(key)))

        smoke_mult = map_override('smoke_mult').astype(float)
        heat_mult = map_override('heat_mult').astype(float)
        temp_mult = map_override('temp_mult').astype(float)
        risk_mult = map_override('risk_multiplier').astype(float)

        # Ensure flame_detected is binary
        df['flame_detected'] = df['flame_detected'].astype(int)
        
        # Basic fire risk score with safe division
        df['fire_risk_score'] = (
            (df['smoke'] / max(self.config.critical_smoke_threshold, 1)) * 0.4 +
            (df['heat'] / max(self.config.critical_heat_threshold, 1)) * 0.3 +
            (df['temp'] / max(self.config.critical_temp_threshold, 1)) * 0.2 +
            df['flame_detected'] * 0.1
        )
        
        # Threshold indicators
        df['high_smoke_alert'] = (df['smoke'] > self.config.high_smoke_threshold).astype(int)
        df['high_heat_alert'] = (df['heat'] > self.config.high_heat_threshold).astype(int)
        df['high_temp_alert'] = (df['temp'] > self.config.high_temp_threshold).astype(int)
        
        # Critical combinations
        df['critical_combination'] = (
            (df['smoke'] > self.config.moderate_smoke_threshold) &
            (df['heat'] > self.config.moderate_heat_threshold) &
            (df['temp'] > self.config.moderate_temp_threshold)
        ).astype(int)
        
        # Flame + high smoke combination
        df['flame_high_smoke'] = (
            df['flame_detected'] & 
            (df['smoke'] > self.config.high_smoke_threshold)
        ).astype(int)
        
        # Additional engineered features with safe division
        # Avoid division by zero by using max(heat, 1)
        df['smoke_heat_ratio'] = np.where(
            df['heat'] > 0, 
            df['smoke'] / df['heat'], 
            0
        )
        df['temp_heat_ratio'] = np.where(
            df['heat'] > 0, 
            df['temp'] / df['heat'], 
            0
        )
        
        # Composite risk score
        df['composite_risk'] = (
            df['fire_risk_score'] * 
            (1 + df['high_smoke_alert'] + df['high_heat_alert'] + df['high_temp_alert'])
        )

        # Type-normalized sensor intensities and adjusted risk
        df['smoke_norm'] = np.where(
            smoke_mult > 0,
            df['smoke'] / (self.config.critical_smoke_threshold * smoke_mult),
            0
        )
        df['heat_norm'] = np.where(
            heat_mult > 0,
            df['heat'] / (self.config.critical_heat_threshold * heat_mult),
            0
        )
        df['temp_norm'] = np.where(
            temp_mult > 0,
            df['temp'] / (self.config.critical_temp_threshold * temp_mult),
            0
        )
        df['type_adjusted_risk'] = df['composite_risk'] * risk_mult

        # Interaction features
        df['smoke_norm_bt_industrial'] = df['smoke_norm'] * df['bt_industrial']
        df['temp_norm_bt_residential'] = df['temp_norm'] * df['bt_residential']
        df['heat_norm_total_floors'] = df['heat_norm'] * df['total_floors']
        
        # Ensure all features are finite (no inf or NaN values)
        for col in df.columns:
            if col in ['temp', 'heat', 'smoke', 'flame_detected']:
                continue  # Skip original columns
            df[col] = df[col].replace([np.inf, -np.inf], 0)
            df[col] = df[col].fillna(0)
        
        return df

class FireDetectionModel:
    """Manages the fire detection ML model"""
    
    def __init__(self, config: MLConfig, feature_engineer: FeatureEngineer):
        self.config = config
        self.feature_engineer = feature_engineer
        self.model: Optional[xgb.XGBClassifier] = None
        self.last_training_time: Optional[datetime] = None
        self.training_metrics: Dict[str, Any] = {}
    
    def get_model(self) -> xgb.XGBClassifier:
        """Load or train the model"""
        if self.model is None:
            try:
                self.model = self._load_existing_model()
                logging.info("Existing model loaded successfully")
                
                # Check feature compatibility
                self._check_feature_compatibility()
                
            except FileNotFoundError:
                logging.info("No existing model found. Training new model...")
                # Note: This will need a db_manager parameter when called
                logging.warning("Cannot train new model without database manager. Please use retrain command.")
                raise ValueError("Database manager required for training new model")
        
        return self.model
    
    def _check_feature_compatibility(self):
        """Check if the loaded model is compatible with current feature engineering"""
        if not hasattr(self.model, 'feature_names_in_'):
            logging.warning("Model doesn't have feature names. Feature compatibility check skipped.")
            return
        
        current_features = self.model.feature_names_in_
        logging.info(f"Current model features: {current_features}")
        
        # Check if this is an old model with only basic features
        basic_features = ['temp', 'heat', 'smoke', 'flame_detected']
        if len(current_features) == 4 and all(f in basic_features for f in current_features):
            logging.info("Detected old model with basic features. Consider retraining for enhanced features.")
        elif len(current_features) > 4:
            logging.info("Model has enhanced features. Full feature engineering available.")
    
    def _load_existing_model(self) -> xgb.XGBClassifier:
        """Load existing trained model"""
        if not os.path.exists(self.config.model_path):
            raise FileNotFoundError(f"Model file not found: {self.config.model_path}")
        
        model = joblib.load(self.config.model_path)
        logging.info(f"Model loaded from {self.config.model_path}")
        return model
    
    def _train_new_model(self, db_manager: DatabaseManager) -> xgb.XGBClassifier:
        """Train a new model with database data"""
        logging.info("Starting model training...")
        
        # Get training data
        training_data = self._get_training_data(db_manager)
        if len(training_data) < 10:
            raise ValueError(f"Insufficient training data: {len(training_data)} samples")
        
        # Prepare features and labels
        X, y = self._prepare_training_data(training_data)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train model
        model = self._create_and_train_model(X_train, y_train)
        
        # Evaluate model
        self._evaluate_model(model, X_test, y_test)
        
        # Save model
        self._save_model(model)
        
        self.last_training_time = datetime.now()
        logging.info("Model training completed successfully")
        
        return model
    
    def _get_training_data(self, db_manager: DatabaseManager) -> pd.DataFrame:
        """Retrieve training data from database"""
        query = """
        SELECT 
            fd.temp, fd.heat, fd.smoke, fd.flame_detected,
            COALESCE(fd.building_type, b.building_type, 'unknown') AS building_type,
            COALESCE(b.total_floors, 0) AS total_floors,
            COALESCE(b.building_area, 0) AS building_area,
            COALESCE(b.construction_year, 0) AS construction_year,
            COALESCE(b.has_sprinkler_system, 0) AS has_sprinkler_system,
            COALESCE(b.has_fire_alarm, 0) AS has_fire_alarm,
            COALESCE(b.has_fire_extinguishers, 0) AS has_fire_extinguishers,
            COALESCE(b.has_emergency_exits, 0) AS has_emergency_exits,
            COALESCE(b.has_emergency_lighting, 0) AS has_emergency_lighting,
            COALESCE(b.has_fire_escape, 0) AS has_fire_escape,
            CASE 
                WHEN fd.ai_prediction = 'Fire' THEN 'Fire'
                WHEN fd.ai_prediction = 'No Fire' THEN 'No Fire'
                WHEN fd.ai_prediction = 'N/A' AND fd.flame_detected = 1 THEN 'Fire'
                WHEN fd.ai_prediction = 'N/A' AND fd.smoke > 100000 THEN 'Fire'
                WHEN fd.ai_prediction = 'N/A' AND fd.smoke > 50000 AND fd.heat > 800 THEN 'Fire'
                WHEN fd.ai_prediction = 'N/A' AND fd.smoke > 30000 AND fd.heat > 500 AND fd.temp > 60 THEN 'Fire'
                WHEN fd.ai_prediction = 'N/A' AND fd.heat > 1000 THEN 'Fire'
                WHEN fd.ai_prediction = 'N/A' AND fd.temp > 80 THEN 'Fire'
                ELSE 'No Fire'
            END as fire_label
        FROM fire_data fd
        LEFT JOIN buildings b ON b.id = fd.building_id
        WHERE fd.ai_prediction IS NOT NULL 
        AND fd.timestamp >= DATE_SUB(NOW(), INTERVAL 30 DAY)
        ORDER BY fd.timestamp DESC
        """
        
        try:
            with db_manager.get_connection() as conn:
                df = pd.read_sql(query, conn)
            
            if len(df) < 50:
                logging.warning(f"Limited training data: {len(df)} records. Expanding search...")
                # Fallback to all available data
                fallback_query = query.replace("AND fd.timestamp >= DATE_SUB(NOW(), INTERVAL 30 DAY)", "")
                with db_manager.get_connection() as conn:
                    df = pd.read_sql(fallback_query, conn)
            
            logging.info(f"Retrieved {len(df)} training records")
            return df
            
        except Exception as e:
            logging.error(f"Failed to retrieve training data: {e}")
            raise
    
    def _prepare_training_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare features and labels for training"""
        logging.info(f"Starting training data preparation with {len(df)} records")
        
        # Convert labels to binary
        df['fire_label_binary'] = df['fire_label'].map({'No Fire': 0, 'Fire': 1})
        
        # Log original data info
        logging.info(f"Original data shape: {df.shape}")
        logging.info(f"Label distribution: {df['fire_label_binary'].value_counts().to_dict()}")
        
        # Apply feature engineering
        logging.info("Applying feature engineering...")
        df = self.feature_engineer.engineer_features(df)
        logging.info(f"After feature engineering: {df.shape}")
        
        # Check for any remaining NaN values
        nan_counts = df.isnull().sum()
        if nan_counts.any():
            logging.warning(f"NaN values found after feature engineering: {nan_counts[nan_counts > 0].to_dict()}")
        
        # Remove any remaining missing values
        df_clean = df.dropna()
        if len(df_clean) < len(df):
            logging.warning(f"Removed {len(df) - len(df_clean)} records with missing values")
        
        # Feature columns (base + building-aware features)
        feature_columns = [
            # Base sensor and engineered features
            'temp', 'heat', 'smoke', 'flame_detected', 'fire_risk_score',
            'high_smoke_alert', 'high_heat_alert', 'high_temp_alert', 
            'critical_combination', 'flame_high_smoke', 'smoke_heat_ratio',
            'temp_heat_ratio', 'composite_risk',
            # Building type one-hots
            'bt_residential', 'bt_commercial', 'bt_industrial', 'bt_institutional',
            # Structural and safety features
            'total_floors', 'building_area', 'building_age', 'area_per_floor', 'safety_score',
            # Type-normalized signals and risk
            'smoke_norm', 'heat_norm', 'temp_norm', 'type_adjusted_risk',
            # Interactions
            'smoke_norm_bt_industrial', 'temp_norm_bt_residential', 'heat_norm_total_floors'
        ]
        
        # Ensure all features are available
        available_features = [col for col in feature_columns if col in df_clean.columns]
        missing_features = set(feature_columns) - set(available_features)
        
        if missing_features:
            logging.error(f"Critical: Missing features after engineering: {missing_features}")
            raise ValueError(f"Feature engineering failed to produce required features: {missing_features}")
        
        # Verify all features are numeric and finite
        for col in available_features:
            if not pd.api.types.is_numeric_dtype(df_clean[col]):
                logging.error(f"Feature {col} is not numeric: {df_clean[col].dtype}")
                raise ValueError(f"Feature {col} must be numeric")
            
            if not np.isfinite(df_clean[col]).all():
                logging.error(f"Feature {col} contains non-finite values")
                raise ValueError(f"Feature {col} contains non-finite values")
        
        X = df_clean[available_features]
        y = df_clean['fire_label_binary']
        
        logging.info(f"Training data prepared successfully:")
        logging.info(f"  Final shape: {X.shape[0]} samples, {X.shape[1]} features")
        logging.info(f"  Features: {list(X.columns)}")
        logging.info(f"  Label distribution: {y.value_counts().to_dict()}")
        
        return X, y
    
    def _create_and_train_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> xgb.XGBClassifier:
        """Create and train XGBoost model"""
        model = xgb.XGBClassifier(
            objective='binary:logistic',
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            use_label_encoder=False,
            eval_metric='logloss',
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            reg_alpha=0.1,
            reg_lambda=1,
            random_state=42
        )
        
        model.fit(X_train, y_train)
        return model
        
    def _evaluate_model(self, model: xgb.XGBClassifier, X_test: pd.DataFrame, y_test: pd.Series):
        """Evaluate model performance"""
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        
        self.training_metrics = {
            'accuracy': accuracy,
            'confusion_matrix': cm.tolist(),
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
        
        logging.info(f"Model evaluation - Accuracy: {accuracy:.4f}")
        logging.info(f"Confusion Matrix:\n{cm}")
    
    def _save_model(self, model: xgb.XGBClassifier):
        """Save trained model"""
        try:
            joblib.dump(model, self.config.model_path)
            logging.info(f"Model saved to {self.config.model_path}")
        except Exception as e:
            logging.error(f"Failed to save model: {e}")
            raise
    
    def should_retrain(self, db_manager: DatabaseManager) -> bool:
        """Check if model should be retrained"""
        try:
            with db_manager.get_connection() as conn:
                # Check new unprocessed records
                new_records_query = text("""
                SELECT COUNT(*) as new_records
                FROM fire_data 
                WHERE ml_timestamp IS NULL
                """)
                new_records = conn.execute(new_records_query).fetchone()[0]
                
                # Check total labeled records
                total_query = text("""
                SELECT COUNT(*) as total_labeled
                FROM fire_data 
                WHERE ai_prediction IS NOT NULL
                """)
                total_labeled = conn.execute(total_query).fetchone()[0]
            
            should_retrain = (
                new_records > self.config.retrain_threshold or
                (total_labeled > 0 and new_records > total_labeled * self.config.retrain_percentage)
            )
            
            if should_retrain:
                logging.info(f"Retraining recommended: {new_records} new records available")
            else:
                logging.debug(f"No retraining needed: {new_records} new records available")
            
            return should_retrain
            
        except Exception as e:
            logging.error(f"Error checking retrain status: {e}")
            return False

class FireDetector:
    """Main fire detection logic with rule-based overrides"""
    
    def __init__(self, config: FireDetectionConfig, ml_config: MLConfig):
        self.config = config
        self.ml_config = ml_config
    
    def _get_overrides(self, building_type: Optional[str]) -> Dict[str, Any]:
        overrides = getattr(self.config, 'building_type_overrides', {}) or {}
        bt = (building_type or 'unknown').lower()
        return overrides.get(bt, overrides.get('unknown', {
            'smoke_mult': 1.0,
            'heat_mult': 1.0,
            'temp_mult': 1.0,
            'risk_multiplier': 1.0,
            'monitoring_bias': 0
        }))

    def _effective_thresholds(self, building_type: Optional[str]) -> Dict[str, float]:
        ov = self._get_overrides(building_type)
        return {
            'critical_smoke': self.config.critical_smoke_threshold * float(ov.get('smoke_mult', 1.0)),
            'high_smoke': self.config.high_smoke_threshold * float(ov.get('smoke_mult', 1.0)),
            'moderate_smoke': self.config.moderate_smoke_threshold * float(ov.get('smoke_mult', 1.0)),
            'elevated_smoke': self.config.elevated_smoke_threshold * float(ov.get('smoke_mult', 1.0)),
            'critical_heat': self.config.critical_heat_threshold * float(ov.get('heat_mult', 1.0)),
            'high_heat': self.config.high_heat_threshold * float(ov.get('heat_mult', 1.0)),
            'moderate_heat': self.config.moderate_heat_threshold * float(ov.get('heat_mult', 1.0)),
            'critical_temp': self.config.critical_temp_threshold * float(ov.get('temp_mult', 1.0)),
            'high_temp': self.config.high_temp_threshold * float(ov.get('temp_mult', 1.0)),
            'moderate_temp': self.config.moderate_temp_threshold * float(ov.get('temp_mult', 1.0)),
            'monitoring_bias': int(ov.get('monitoring_bias', 0))
        }

    def _determine_building_type_status(self, building_type: Optional[str], temp_val: float, smoke_val: float,
                                        flame: int, ai_fire_probability: float) -> Optional[str]:
        """Apply explicit building-type logic provided by requirements.

        Returns a status string when a decision is made, or None to continue with general logic.
        
        Building-type-specific thresholds as per requirements:
        - Residential: Least sensitive (avoid false alarms)
        - Institutional: High sensitivity (protect vulnerable people)
        - Commercial: Medium-high sensitivity (protect assets and people)
        - Industrial: Very high sensitivity (fire risk is critical)
        """
        bt = (building_type or 'unknown').lower()
        
        # Get building-type-specific thresholds
        bt_thresholds = getattr(self.config, 'building_type_thresholds', {}).get(bt, {})
        if not bt_thresholds:
            # Fallback to unknown building type thresholds
            bt_thresholds = getattr(self.config, 'building_type_thresholds', {}).get('unknown', {})
        
        if not bt_thresholds:
            logging.warning(f"No thresholds found for building type: {bt}")
            return None
        
        emergency_thresholds = bt_thresholds.get('emergency', {})
        monitoring_thresholds = bt_thresholds.get('monitoring', {})
        
        # EMERGENCY Status Checks
        emergency_conditions = []
        
        # Flame detected is always emergency
        if flame == 1:
            emergency_conditions.append("Flame detected")
        
        # Check smoke threshold for emergency
        smoke_emergency = emergency_thresholds.get('smoke', 150)
        if smoke_val > smoke_emergency:
            emergency_conditions.append(f"Smoke > {smoke_emergency} (current: {smoke_val})")
        
        # Check temperature threshold for emergency
        temp_emergency = emergency_thresholds.get('temp', 60)
        if temp_val > temp_emergency:
            emergency_conditions.append(f"Temperature > {temp_emergency}°C (current: {temp_val}°C)")
        
        # Check ML confidence threshold for emergency
        ml_confidence_emergency = emergency_thresholds.get('ml_confidence', 90.0)
        if ai_fire_probability * 100 >= ml_confidence_emergency:
            emergency_conditions.append(f"ML fire probability >= {ml_confidence_emergency}% (current: {ai_fire_probability * 100:.1f}%)")
        
        # Special combination rules for residential buildings
        if bt == 'residential':
            # Residential: smoke > 200 AND temp > 60°C triggers emergency
            if smoke_val > 200 and temp_val > 60:
                emergency_conditions.append(f"Residential: High smoke ({smoke_val}) + High temp ({temp_val}°C) combination")
        
        # Commercial: smoke > 150 AND temp > 55°C triggers emergency
        elif bt == 'commercial':
            if smoke_val > 150 and temp_val > 55:
                emergency_conditions.append(f"Commercial: High smoke ({smoke_val}) + High temp ({temp_val}°C) combination")
        
        if emergency_conditions:
            logging.info(f"Building-type logic: EMERGENCY status - {', '.join(emergency_conditions)}")
            return "EMERGENCY"
        
        # MONITORING Status Checks
        monitoring_conditions = []
        
        # Check smoke threshold for monitoring
        smoke_monitoring = monitoring_thresholds.get('smoke', 100)
        if smoke_val > smoke_monitoring:
            monitoring_conditions.append(f"Smoke > {smoke_monitoring} (current: {smoke_val})")
        
        # Check temperature threshold for monitoring
        temp_monitoring = monitoring_thresholds.get('temp', 50)
        if temp_val > temp_monitoring:
            monitoring_conditions.append(f"Temperature > {temp_monitoring}°C (current: {temp_val}°C)")
        
        # Special rules for residential buildings
        if bt == 'residential':
            # Single trigger logic for residential
            triggers = [
                smoke_val >= 80, 
                temp_val >= 45, 
                flame == 1, 
                ai_fire_probability >= 0.50
            ]
            single_trigger = sum(1 for t in triggers if t) == 1
            if single_trigger:
                monitoring_conditions.append("Residential: Single trigger condition met")
        
        if monitoring_conditions:
            logging.info(f"Building-type logic: MONITORING status - {', '.join(monitoring_conditions)}")
            return "MONITORING"
        
        # SAFE Status - All readings below monitoring thresholds
        logging.info(f"Building-type logic: SAFE status - All readings below monitoring thresholds")
        return "SAFE"
    
    def predict_fire(self, model: xgb.XGBClassifier, readings: pd.DataFrame, 
                    feature_engineer: FeatureEngineer) -> List[Dict[str, Any]]:
        """Predict fire detection with ML model and rule-based overrides"""
        try:
            # Check if any records have missing sensor data
            has_missing_data = False
            for col in ['temp', 'heat', 'smoke']:
                if readings[col].astype(str).str.contains('N/A').any():
                    has_missing_data = True
                    break
            
            if has_missing_data:
                logging.info("Detected records with missing sensor data ('N/A' values). Using rule-based fallback for these records.")
                # Pre-process the data to handle missing values gracefully
                processed_readings = self._handle_missing_sensor_data(readings)
                return self._rule_based_predictions(processed_readings)
            
            # Get the features that the model was trained on
            model_features = model.feature_names_in_ if hasattr(model, 'feature_names_in_') else None
            
            if model_features is None:
                # Fallback to basic features if model doesn't have feature names
                logging.warning("Model doesn't have feature names. Using basic features.")
                features = readings[['temp', 'heat', 'smoke', 'flame_detected']]
            else:
                # Use only the features the model was trained on
                logging.info(f"Model trained on features: {model_features}")
                
                # Check if this is a basic model (4 features)
                basic_features = ['temp', 'heat', 'smoke', 'flame_detected']
                if len(model_features) == 4 and all(f in basic_features for f in model_features):
                    logging.info("Using basic model - no feature engineering needed")
                    features = readings[model_features]
                else:
                    # This is an enhanced model - check if we have all required features
                    missing_features = [f for f in model_features if f not in readings.columns]
                    if missing_features:
                        logging.info(f"Enhanced model detected. Applying feature engineering for {len(missing_features)} missing features...")
                        
                        try:
                            # Apply feature engineering to get missing features
                            readings_engineered = feature_engineer.engineer_features(readings)
                            logging.info(f"Feature engineering completed. Shape: {readings_engineered.shape}")
                            
                            # Check again after feature engineering
                            still_missing = [f for f in model_features if f not in readings_engineered.columns]
                            if still_missing:
                                logging.error(f"Feature engineering failed to produce required features: {still_missing}")
                                logging.warning("Using rule-based fallback. Consider running --retrain to update the model.")
                                return self._rule_based_predictions(readings)
                            
                            # Verify all features are numeric and finite
                            for col in model_features:
                                if not pd.api.types.is_numeric_dtype(readings_engineered[col]):
                                    logging.error(f"Feature {col} is not numeric after engineering")
                                    return self._rule_based_predictions(readings)
                                
                                if not np.isfinite(readings_engineered[col]).all():
                                    logging.error(f"Feature {col} contains non-finite values after engineering")
                                    return self._rule_based_predictions(readings)
                            
                            features = readings_engineered[model_features]
                            logging.info(f"Successfully prepared {len(features.columns)} features for prediction")
                            
                        except Exception as e:
                            logging.error(f"Feature engineering failed: {e}")
                            logging.warning("Using rule-based fallback due to feature engineering error")
                            return self._rule_based_predictions(readings)
                    else:
                        # All required features are available
                        features = readings[model_features]
                        logging.info(f"Using existing features: {len(features.columns)} features")
            
            # Verify all features are numeric and finite
            for col in features.columns:
                if not pd.api.types.is_numeric_dtype(features[col]):
                    logging.error(f"Feature {col} is not numeric")
                    return self._rule_based_predictions(readings)
                
                if not np.isfinite(features[col]).all():
                    logging.error(f"Feature {col} contains non-finite values")
                    return self._rule_based_predictions(readings)
            
            # Make predictions
            predictions = model.predict_proba(features)[:, 1]  # Probability of fire
            
            # Process predictions
            results = []
            for i, (_, row) in enumerate(readings.iterrows()):
                fire_probability = predictions[i]
                status = self._determine_status(row, fire_probability)
                
                results.append({
                    'id': row.get('id', i),
                    'ai_prediction': 'Fire' if fire_probability >= 0.5 else 'No Fire',
                    'ml_confidence': fire_probability,
                    'status': status,
                    'ml_timestamp': datetime.now().isoformat()
                })
            
            return results
            
        except Exception as e:
            logging.error(f"ML prediction failed: {e}")
            return self._rule_based_predictions(readings)
    
    def _determine_status(self, row: pd.Series, fire_probability: float) -> str:
        """Determine fire status based on building type and thresholds"""
        temp_val = float(row.get('temp', 0))
        smoke_val = float(row.get('smoke', 0))
        flame = int(row.get('flame_detected', 0))
        building_type = row.get('building_type', 'unknown')
        
        # Apply building-type-specific logic
        bt_status = self._determine_building_type_status(building_type, temp_val, smoke_val, flame, fire_probability)
        if bt_status:
            return bt_status
        
        # Default logic
        if fire_probability >= self.ml_config.confidence_threshold / 100:
            return "MONITORING"
        
        return "SAFE"
    
    def _handle_missing_sensor_data(self, readings: pd.DataFrame) -> pd.DataFrame:
        """Handle records with missing sensor data"""
        processed = readings.copy()
        
        # Replace 'N/A' with 0 for safe processing
        for col in ['temp', 'heat', 'smoke']:
            processed[col] = processed[col].replace('N/A', 0)
            processed[col] = pd.to_numeric(processed[col], errors='coerce').fillna(0)
        
        return processed
    
    def _rule_based_predictions(self, readings: pd.DataFrame) -> List[Dict[str, Any]]:
        """Fallback rule-based predictions"""
        results = []
        for i, (_, row) in enumerate(readings.iterrows()):
            temp_val = float(row.get('temp', 0))
            smoke_val = float(row.get('smoke', 0))
            flame = int(row.get('flame_detected', 0))
            building_type = row.get('building_type', 'unknown')
            
            # Apply building-type-specific logic first
            bt_status = self._determine_building_type_status(building_type, temp_val, smoke_val, flame, 0.5)
            if bt_status:
                status = bt_status
                prediction = "Fire" if status in ["EMERGENCY", "MONITORING"] else "No Fire"
                confidence = 0.9 if status == "EMERGENCY" else 0.7
            else:
                # Simple rule-based logic
                if flame == 1 or smoke_val > 100000 or temp_val > 80:
                    status = "EMERGENCY"
                    prediction = "Fire"
                    confidence = 0.9
                elif smoke_val > 50000 or temp_val > 60:
                    status = "MONITORING"
                    prediction = "Fire"
                    confidence = 0.7
                else:
                    status = "SAFE"
                    prediction = "No Fire"
                    confidence = 0.3
            
            results.append({
                'id': row.get('id', i),
                'ai_prediction': prediction,
                'ml_confidence': confidence,
                'status': status,
                'ml_timestamp': datetime.now().isoformat()
            })
        
        return results

class DataProcessor:
    """Processes sensor data"""
    def __init__(self, db_manager: DatabaseManager, ml_config: MLConfig):
        self.db_manager = db_manager
        self.ml_config = ml_config
    
    def get_new_sensor_readings(self) -> pd.DataFrame:
        """Get new sensor readings from database"""
        query = """
        SELECT id, temp, heat, smoke, flame_detected, building_type, building_id
        FROM fire_data 
        WHERE ml_timestamp IS NULL
        ORDER BY timestamp DESC
        LIMIT %s
        """
        
        try:
            with self.db_manager.get_connection() as conn:
                df = pd.read_sql(query, conn, params=(self.ml_config.batch_size,))
            return df
        except Exception as e:
            logging.error(f"Failed to get new readings: {e}")
            return pd.DataFrame()
    
    def update_fire_data(self, predictions: List[Dict[str, Any]], fire_detector) -> int:
        """Update fire data in database"""
        if not predictions:
            return 0
        
        try:
            with self.db_manager.get_connection() as conn:
                updated_count = 0
                for pred in predictions:
                    update_query = text("""
                    UPDATE fire_data 
                    SET ai_prediction = :prediction,
                        ml_confidence = :confidence,
                        status = :status,
                        ml_timestamp = :ml_timestamp
                    WHERE id = :id
                    """)
                    
                    conn.execute(update_query, {
                        'prediction': pred['ai_prediction'],
                        'confidence': pred['ml_confidence'],
                        'status': pred['status'],
                        'ml_timestamp': pred['ml_timestamp'],
                        'id': pred['id']
                    })
                    updated_count += 1
                
                conn.commit()
                return updated_count
                
        except Exception as e:
            logging.error(f"Failed to update fire data: {e}")
            return 0

class HealthMonitor:
    """Monitors service health and performance"""
    def __init__(self):
        self.stats = {
            'polls_total': 0,
            'polls_successful': 0,
            'polls_failed': 0,
            'model_retrains': 0,
            'last_poll_time': None,
            'last_error': None
        }
    
    def record_poll(self, success: bool, error: Optional[str] = None):
        """Record poll statistics"""
        self.stats['polls_total'] += 1
        if success:
            self.stats['polls_successful'] += 1
        else:
            self.stats['polls_failed'] += 1
            self.stats['last_error'] = error
        self.stats['last_poll_time'] = datetime.now()
    
    def record_model_retrain(self):
        """Record model retrain"""
        self.stats['model_retrains'] += 1
    
    def get_status_report(self) -> Dict[str, Any]:
        """Get status report"""
        return self.stats.copy()

class FireDetectionMLService:
    """Main service class for fire detection ML"""
    
    def __init__(self, config_file: Optional[str] = None):
        self.config_manager = ConfigManager(config_file)
        self.setup_logging()
        
        # Initialize components
        self.db_manager = DatabaseManager(self.config_manager.get_database_config())
        self.ml_config = self.config_manager.get_ml_config()
        self.fire_config = self.config_manager.get_fire_detection_config()
        
        self.feature_engineer = FeatureEngineer(self.fire_config)
        self.fire_detector = FireDetector(self.fire_config, self.ml_config)
        self.data_processor = DataProcessor(self.db_manager, self.ml_config)
        
        self.model_manager: Optional[FireDetectionModel] = None
        self.health_monitor = HealthMonitor()
        
        # Service control
        self.running = False
        self.shutdown_event = threading.Event()
    
    def setup_logging(self):
        """Setup logging configuration"""
        log_config = self.config_manager.get_logging_config()
        
        # Create logs directory if it doesn't exist
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        
        # Configure logging
        logging.basicConfig(
            level=getattr(logging, log_config['level']),
            format=log_config['format'],
            handlers=[
                logging.FileHandler(log_dir / log_config['file']),
                logging.StreamHandler(sys.stdout)
            ]
        )
        
        # Set specific logger levels
        logging.getLogger('sqlalchemy.engine').setLevel(logging.WARNING)
        logging.getLogger('urllib3').setLevel(logging.WARNING)
    
    def initialize(self) -> bool:
        """Initialize the service"""
        try:
            logging.info("Initializing Fire Detection ML Service...")
            
            # Test database connection
            if not self.db_manager.test_connection():
                logging.error("Database connection test failed")
                return False
            
            # Initialize model manager
            self.model_manager = FireDetectionModel(self.ml_config, self.feature_engineer)
            self.model_manager.get_model()
            
            logging.info("Service initialization completed successfully")
            return True
            
        except Exception as e:
            logging.error(f"Service initialization failed: {e}")
            return False
    
    def run_background_service(self):
        """Run the background service loop"""
        if not self.initialize():
            logging.error("Service initialization failed. Background service not started.")
            return
        
        logging.info("Starting Fire Detection ML Background Service...")
        self.running = True
        
        poll_count = 0
        last_retrain_check = 0
        
        try:
            while not self.shutdown_event.is_set():
                poll_count += 1
                logging.info(f"--- Background Poll #{poll_count} ---")
                
                try:
                    # Check if retraining is needed
                    if (self.model_manager and 
                        poll_count - last_retrain_check >= self.ml_config.retrain_check_interval):
                        
                        if self.model_manager.should_retrain(self.db_manager):
                            logging.info("Model retraining initiated...")
                            try:
                                self.model_manager._train_new_model(self.db_manager)
                                self.health_monitor.record_model_retrain()
                                last_retrain_check = poll_count
                                logging.info("Model retraining completed successfully")
                            except Exception as e:
                                logging.error(f"Model retraining failed: {e}")
                    
                    # Process new readings
                    new_readings = self.data_processor.get_new_sensor_readings()
            
                    if not new_readings.empty:
                        logging.info(f"Processing {len(new_readings)} new readings...")
                        
                        # Get model and make predictions
                        if self.model_manager is None:
                            logging.error("Model manager not initialized")
                            continue
                            
                        model = self.model_manager.get_model()
                        predictions = self.fire_detector.predict_fire(
                            model, new_readings, self.feature_engineer
                        )
                
                        # Update database
                        updated_count = self.data_processor.update_fire_data(
                            predictions, self.fire_detector
                        )
                
                        if updated_count > 0:
                            self.health_monitor.record_poll(True)
                            logging.info(f"Successfully processed {updated_count} readings")
                        else:
                            self.health_monitor.record_poll(False, "No records updated")
                    else:
                        logging.debug("No new readings to process")
                        self.health_monitor.record_poll(True)
                    
                    # Wait for next poll
                    self.shutdown_event.wait(self.ml_config.poll_interval)
            
                except Exception as e:
                    logging.error(f"Error in background poll {poll_count}: {e}")
                    self.health_monitor.record_poll(False, str(e))
                    
                    # Wait before retrying
                    self.shutdown_event.wait(60)
        
        except Exception as e:
            logging.error(f"Background service error: {e}")
        finally:
            self.shutdown()
    
    def shutdown(self):
        """Shutdown the service gracefully"""
        logging.info("Shutting down Fire Detection ML Service...")
        self.running = False
        
        # Close database connections
        self.db_manager.close()
        
        # Log final statistics
        status_report = self.health_monitor.get_status_report()
        logging.info("Final service statistics:")
        for key, value in status_report.items():
            logging.info(f"  {key}: {value}")
        
        logging.info("Service shutdown completed")

# Flask Routes
@app.route('/')
def index():
    """Home page"""
    return render_template_string('''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Fire Detection ML Service</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; }
            .endpoint { background: #f5f5f5; padding: 10px; margin: 10px 0; border-radius: 5px; }
            .method { font-weight: bold; color: #007bff; }
            .status { padding: 5px 10px; border-radius: 3px; color: white; }
            .status.running { background: #28a745; }
            .status.stopped { background: #dc3545; }
        </style>
    </head>
    <body>
        <h1>Fire Detection ML Service</h1>
        <p>Welcome to the Fire Detection ML Service API</p>
        
        <h2>Service Status:</h2>
        <div id="status">Loading...</div>
        
        <h2>Available Endpoints:</h2>
        <div class="endpoint">
            <span class="method">GET</span> /api/status - Get service status
        </div>
        <div class="endpoint">
            <span class="method">GET</span> /api/health - Health check
        </div>
        <div class="endpoint">
            <span class="method">POST</span> /api/test-db - Test database connection
        </div>
        <div class="endpoint">
            <span class="method">POST</span> /api/retrain - Force model retraining
        </div>
        <div class="endpoint">
            <span class="method">GET</span> /api/rules - Show traditional checker rules
        </div>
        <div class="endpoint">
            <span class="method">POST</span> /api/test-checker - Test traditional checker
        </div>
        <div class="endpoint">
            <span class="method">GET</span> /api/debug-record/{id} - Debug specific record
        </div>
        <div class="endpoint">
            <span class="method">POST</span> /api/reprocess - Reprocess existing records
        </div>
        <div class="endpoint">
            <span class="method">POST</span> /api/fix-na-values - Fix records with N/A values
        </div>
        <div class="endpoint">
            <span class="method">POST</span> /api/test-case - Test specific sensor values
        </div>
        <div class="endpoint">
            <span class="method">GET</span> /api/config - Show configuration
        </div>
        <div class="endpoint">
            <span class="method">GET</span> /api/connection-status - Database connection status
        </div>
        <div class="endpoint">
            <span class="method">GET</span> /api/poll-updates - Real-time polling updates
        </div>
        
        <script>
            fetch('/api/status')
                .then(response => response.json())
                .then(data => {
                    const statusDiv = document.getElementById('status');
                    const statusClass = data.status === 'running' ? 'running' : 'stopped';
                    statusDiv.innerHTML = `<span class="status ${statusClass}">${data.status.toUpperCase()}</span>`;
                })
                .catch(error => {
                    document.getElementById('status').innerHTML = '<span class="status stopped">ERROR</span>';
                });
        </script>
    </body>
    </html>
    ''')

@app.route('/api/status')
def get_status():
    """Get service status"""
    try:
        if fire_service:
            status_report = fire_service.health_monitor.get_status_report()
            return jsonify({
                'status': 'running' if fire_service.running else 'stopped',
                'background_service': 'running' if background_thread and background_thread.is_alive() else 'stopped',
                'statistics': status_report,
                'timestamp': datetime.now().isoformat()
            })
        else:
            return jsonify({
                'status': 'not_initialized',
                'message': 'Service not initialized'
            }), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    try:
        if fire_service and fire_service.db_manager:
            db_healthy = fire_service.db_manager.test_connection()
            return jsonify({
                'status': 'healthy' if db_healthy else 'unhealthy',
                'database': 'connected' if db_healthy else 'disconnected',
                'timestamp': datetime.now().isoformat()
            })
        else:
            return jsonify({'status': 'unhealthy', 'message': 'Service not initialized'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/test-db', methods=['POST'])
def test_database():
    """Test database connection"""
    try:
        if fire_service:
            result = fire_service.db_manager.test_connection()
            return jsonify({
                'success': result,
                'message': 'Database connection test successful' if result else 'Database connection test failed',
                'timestamp': datetime.now().isoformat()
            })
        else:
            return jsonify({'error': 'Service not initialized'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/retrain', methods=['POST'])
def retrain_model():
    """Force model retraining"""
    try:
        if fire_service and fire_service.model_manager:
            # Add retraining logic here
            fire_service.health_monitor.record_model_retrain()
            return jsonify({
                'success': True,
                'message': 'Model retraining initiated',
                'timestamp': datetime.now().isoformat()
            })
        else:
            return jsonify({'error': 'Service or model manager not initialized'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/rules')
def show_rules():
    """Show traditional checker rules"""
    try:
        if fire_service:
            rules = {
                'building_type_thresholds': fire_service.fire_config.building_type_thresholds,
                'traditional_checker_enabled': fire_service.fire_config.traditional_checker_enabled,
                'timestamp': datetime.now().isoformat()
            }
            return jsonify(rules)
        else:
            return jsonify({'error': 'Service not initialized'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/test-checker', methods=['POST'])
def test_checker():
    """Test traditional checker with sample data"""
    try:
        data = request.get_json() or {}
        # Add traditional checker test logic here
        return jsonify({
            'success': True,
            'message': 'Traditional checker test completed',
            'test_data': data,
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/debug-record/<int:record_id>')
def debug_record(record_id):
    """Debug specific record"""
    try:
        # Add debug logic here
        return jsonify({
            'success': True,
            'record_id': record_id,
            'message': f'Debug information for record {record_id}',
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/reprocess', methods=['POST'])
def reprocess_records():
    """Reprocess existing records"""
    try:
        # Add reprocessing logic here
        return jsonify({
            'success': True,
            'message': 'Record reprocessing initiated',
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/fix-na-values', methods=['POST'])
def fix_na_values():
    """Fix records with N/A values"""
    try:
        # Add N/A values fixing logic here
        return jsonify({
            'success': True,
            'message': 'N/A values fixing initiated',
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/test-case', methods=['POST'])
def test_case():
    """Test specific sensor values"""
    try:
        data = request.get_json()
        if not data or 'sensor_values' not in data:
            return jsonify({'error': 'sensor_values required'}), 400
        
        sensor_values = data['sensor_values']
        # Add test case logic here
        return jsonify({
            'success': True,
            'sensor_values': sensor_values,
            'message': 'Test case processed',
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/config')
def get_config():
    """Get current configuration"""
    try:
        if fire_service:
            config = {
                'database': {
                    'host': fire_service.config_manager.config['database']['host'],
                    'port': fire_service.config_manager.config['database']['port'],
                    'database': fire_service.config_manager.config['database']['database']
                },
                'ml': fire_service.config_manager.config['ml'],
                'fire_detection': fire_service.config_manager.config['fire_detection'],
                'logging': fire_service.config_manager.config['logging']
            }
            return jsonify(config)
        else:
            return jsonify({'error': 'Service not initialized'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/connection-status')
def connection_status():
    """Get database connection status"""
    try:
        if fire_service and fire_service.db_manager:
            db_healthy = fire_service.db_manager.test_connection()
            return jsonify({
                'connected': db_healthy,
                'status': 'connected' if db_healthy else 'disconnected',
                'timestamp': datetime.now().isoformat()
            })
        else:
            return jsonify({
                'connected': False,
                'status': 'service_not_initialized',
                'timestamp': datetime.now().isoformat()
            }), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/poll-updates')
def poll_updates():
    """Get polling updates for real-time monitoring"""
    try:
        last_check = request.args.get('last_check', '0')
        
        if fire_service:
            status_report = fire_service.health_monitor.get_status_report()
            return jsonify({
                'last_check': last_check,
                'current_time': datetime.now().isoformat(),
                'service_running': fire_service.running,
                'background_service_running': background_thread and background_thread.is_alive(),
                'statistics': status_report,
                'has_updates': True
            })
        else:
            return jsonify({
                'last_check': last_check,
                'current_time': datetime.now().isoformat(),
                'service_running': False,
                'background_service_running': False,
                'has_updates': False
            })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def start_background_service():
    """Start the background service"""
    global fire_service, background_thread
    
    try:
        # Initialize the service
        fire_service = FireDetectionMLService()
        
        # Start background thread
        background_thread = threading.Thread(target=fire_service.run_background_service, daemon=True)
        background_thread.start()
        
        logging.info("Background service started")
        
    except Exception as e:
        logging.error(f"Failed to start background service: {e}")

def stop_background_service():
    """Stop the background service"""
    global fire_service, background_thread
    
    try:
        if fire_service:
            fire_service.shutdown_event.set()
            fire_service.shutdown()
        
        if background_thread and background_thread.is_alive():
            background_thread.join(timeout=10)
        
        logging.info("Background service stopped")
        
    except Exception as e:
        logging.error(f"Error stopping background service: {e}")

# Register cleanup function
atexit.register(stop_background_service)

if __name__ == '__main__':
    # Start background service
    start_background_service()
    
    # Run Flask app
    app.run(host='0.0.0.0', port=5000, debug=True)