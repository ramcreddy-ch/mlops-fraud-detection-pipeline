"""
Fraud Detection Model Training

Trains XGBoost model for real-time fraud detection with MLflow tracking.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import logging
import joblib

import mlflow
import mlflow.xgboost
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, precision_recall_curve,
    average_precision_score, confusion_matrix
)
from xgboost import XGBClassifier

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FraudModelTrainer:
    """
    Trains and evaluates fraud detection models with MLflow tracking.
    
    Key considerations for fraud detection:
    - Class imbalance handling
    - High recall is often more important than precision
    - False negative cost >> False positive cost
    """
    
    FEATURE_COLUMNS = [
        "amount",
        "amount_zscore",
        "amount_ratio",
        "hour_of_day",
        "day_of_week",
        "is_weekend",
        "is_night",
        "velocity_1h",
        "velocity_24h",
        "distance_from_home",
        "merchant_risk_score",
        "is_online",
        "customer_transaction_count",
        "customer_avg_amount",
    ]
    
    def __init__(
        self,
        tracking_uri: str = "http://localhost:5000",
        experiment_name: str = "fraud_detection",
    ):
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.data_path = Path("data/sample")
        
        # Configure MLflow
        try:
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(experiment_name)
            logger.info(f"MLflow configured: {tracking_uri}")
        except Exception as e:
            logger.warning(f"MLflow not available: {e}")
    
    def load_training_data(self) -> pd.DataFrame:
        """Load and prepare training data."""
        logger.info("Loading training data...")
        
        # Load from CSV or generate synthetic
        try:
            data = pd.read_csv(self.data_path / "fraud_training_data.csv")
        except FileNotFoundError:
            logger.info("Generating synthetic training data...")
            data = self._generate_synthetic_data()
            data.to_csv(self.data_path / "fraud_training_data.csv", index=False)
        
        logger.info(f"Loaded {len(data)} samples, fraud rate: {data['is_fraud'].mean():.2%}")
        return data
    
    def _generate_synthetic_data(self, n_samples: int = 100000) -> pd.DataFrame:
        """Generate synthetic fraud detection training data."""
        np.random.seed(42)
        
        # Generate normal transactions (98%)
        n_normal = int(n_samples * 0.98)
        normal = pd.DataFrame({
            "amount": np.random.exponential(100, n_normal),
            "amount_zscore": np.random.normal(0, 1, n_normal),
            "amount_ratio": np.random.uniform(0.5, 1.5, n_normal),
            "hour_of_day": np.random.choice(range(8, 22), n_normal),
            "day_of_week": np.random.choice(range(7), n_normal),
            "is_weekend": np.random.choice([0, 1], n_normal, p=[0.7, 0.3]),
            "is_night": np.zeros(n_normal),
            "velocity_1h": np.random.poisson(1, n_normal),
            "velocity_24h": np.random.poisson(5, n_normal),
            "distance_from_home": np.random.exponential(10, n_normal),
            "merchant_risk_score": np.random.uniform(0.01, 0.05, n_normal),
            "is_online": np.random.choice([0, 1], n_normal, p=[0.7, 0.3]),
            "customer_transaction_count": np.random.poisson(50, n_normal),
            "customer_avg_amount": np.random.exponential(80, n_normal),
            "is_fraud": np.zeros(n_normal),
        })
        
        # Generate fraud transactions (2%)
        n_fraud = n_samples - n_normal
        fraud = pd.DataFrame({
            "amount": np.random.exponential(500, n_fraud),  # Higher amounts
            "amount_zscore": np.random.normal(3, 1.5, n_fraud),  # Unusual
            "amount_ratio": np.random.uniform(3, 10, n_fraud),  # Much higher
            "hour_of_day": np.random.choice([0, 1, 2, 3, 4, 5], n_fraud),  # Night
            "day_of_week": np.random.choice(range(7), n_fraud),
            "is_weekend": np.random.choice([0, 1], n_fraud, p=[0.5, 0.5]),
            "is_night": np.ones(n_fraud),
            "velocity_1h": np.random.poisson(5, n_fraud),  # Higher velocity
            "velocity_24h": np.random.poisson(15, n_fraud),
            "distance_from_home": np.random.exponential(500, n_fraud),  # Far
            "merchant_risk_score": np.random.uniform(0.08, 0.15, n_fraud),  # Risky
            "is_online": np.random.choice([0, 1], n_fraud, p=[0.3, 0.7]),
            "customer_transaction_count": np.random.poisson(10, n_fraud),  # New
            "customer_avg_amount": np.random.exponential(50, n_fraud),
            "is_fraud": np.ones(n_fraud),
        })
        
        data = pd.concat([normal, fraud], ignore_index=True)
        return data.sample(frac=1, random_state=42).reset_index(drop=True)
    
    def prepare_features(self, data: pd.DataFrame) -> tuple:
        """Prepare features and labels."""
        X = data[self.FEATURE_COLUMNS].values
        y = data["is_fraud"].values
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        # Save scaler
        self.data_path.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, self.data_path / "scaler.joblib")
        
        logger.info(f"Train: {len(X_train)}, Test: {len(X_test)}")
        logger.info(f"Fraud rate - Train: {y_train.mean():.2%}, Test: {y_test.mean():.2%}")
        
        return X_train, X_test, y_train, y_test
    
    def train_model(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
        **hyperparams
    ) -> dict:
        """Train XGBoost model with MLflow tracking."""
        
        # Default hyperparameters optimized for fraud detection
        params = {
            "n_estimators": hyperparams.get("n_estimators", 200),
            "max_depth": hyperparams.get("max_depth", 6),
            "learning_rate": hyperparams.get("learning_rate", 0.1),
            "min_child_weight": hyperparams.get("min_child_weight", 1),
            "subsample": hyperparams.get("subsample", 0.8),
            "colsample_bytree": hyperparams.get("colsample_bytree", 0.8),
            "scale_pos_weight": hyperparams.get("scale_pos_weight", 
                                                 len(y_train[y_train==0]) / len(y_train[y_train==1])),
            "random_state": 42,
            "use_label_encoder": False,
            "eval_metric": "auc",
        }
        
        logger.info(f"Training XGBoost with params: {params}")
        
        with mlflow.start_run(run_name=f"xgb_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            # Log parameters
            mlflow.log_params(params)
            mlflow.log_param("n_features", len(self.FEATURE_COLUMNS))
            mlflow.log_param("train_size", len(X_train))
            mlflow.log_param("test_size", len(X_test))
            
            # Train model
            model = XGBClassifier(**params)
            model.fit(
                X_train, y_train,
                eval_set=[(X_test, y_test)],
                verbose=False
            )
            
            # Predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Metrics
            metrics = {
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred),
                "recall": recall_score(y_test, y_pred),
                "f1": f1_score(y_test, y_pred),
                "roc_auc": roc_auc_score(y_test, y_pred_proba),
                "avg_precision": average_precision_score(y_test, y_pred_proba),
            }
            
            # Log metrics
            for name, value in metrics.items():
                mlflow.log_metric(name, value)
            
            # Cross-validation
            cv_scores = cross_val_score(
                XGBClassifier(**params), X_train, y_train,
                cv=5, scoring="roc_auc"
            )
            mlflow.log_metric("cv_auc_mean", cv_scores.mean())
            mlflow.log_metric("cv_auc_std", cv_scores.std())
            
            # Log confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            mlflow.log_dict({
                "confusion_matrix": cm.tolist(),
                "labels": ["legitimate", "fraud"]
            }, "confusion_matrix.json")
            
            # Feature importance
            importance = dict(zip(self.FEATURE_COLUMNS, model.feature_importances_))
            mlflow.log_dict(importance, "feature_importance.json")
            
            # Log model
            mlflow.xgboost.log_model(
                model,
                "model",
                registered_model_name="fraud_detector"
            )
            
            # Save locally too
            joblib.dump(model, self.data_path / "fraud_model.joblib")
            
            # Log tags
            mlflow.set_tag("author", "Ram Chandra Chintala")
            mlflow.set_tag("model_type", "xgboost")
            mlflow.set_tag("use_case", "fraud_detection")
            
            run_id = mlflow.active_run().info.run_id
            
            logger.info(f"Training complete. Run ID: {run_id}")
            logger.info(f"Metrics: {metrics}")
            
            return {
                "model": model,
                "metrics": metrics,
                "run_id": run_id,
                "feature_importance": importance,
            }
    
    def run(self):
        """Execute full training pipeline."""
        data = self.load_training_data()
        X_train, X_test, y_train, y_test = self.prepare_features(data)
        result = self.train_model(X_train, X_test, y_train, y_test)
        return result


if __name__ == "__main__":
    trainer = FraudModelTrainer()
    result = trainer.run()
