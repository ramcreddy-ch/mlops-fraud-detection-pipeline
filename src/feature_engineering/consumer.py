"""
Real-Time Feature Engineering

Computes features from streaming transactions for fraud detection.
Stores computed features in Redis for low-latency serving.
"""

import json
import logging
from datetime import datetime, timedelta
from typing import Optional
import math

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False

try:
    from kafka import KafkaConsumer
    KAFKA_AVAILABLE = True
except ImportError:
    KAFKA_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureStore:
    """
    Redis-backed feature store for real-time feature serving.
    
    Stores:
    - Customer aggregates (running averages, velocity)
    - Merchant risk scores
    - Transaction history for pattern detection
    """
    
    def __init__(self, redis_host: str = "localhost", redis_port: int = 6379):
        if REDIS_AVAILABLE:
            try:
                self.redis = redis.Redis(
                    host=redis_host,
                    port=redis_port,
                    decode_responses=True
                )
                self.redis.ping()
                logger.info(f"Connected to Redis at {redis_host}:{redis_port}")
            except Exception as e:
                logger.warning(f"Redis not available: {e}")
                self.redis = None
        else:
            self.redis = None
            logger.warning("Redis not installed, using in-memory store")
        
        # In-memory fallback
        self._memory_store = {}
    
    def get(self, key: str) -> Optional[dict]:
        """Get features from store."""
        if self.redis:
            data = self.redis.get(key)
            return json.loads(data) if data else None
        return self._memory_store.get(key)
    
    def set(self, key: str, value: dict, ttl_seconds: int = 86400):
        """Set features in store with TTL."""
        if self.redis:
            self.redis.setex(key, ttl_seconds, json.dumps(value))
        else:
            self._memory_store[key] = value
    
    def increment(self, key: str, field: str, amount: float = 1):
        """Increment a field in a hash."""
        if self.redis:
            self.redis.hincrbyfloat(key, field, amount)
        else:
            if key not in self._memory_store:
                self._memory_store[key] = {}
            current = self._memory_store[key].get(field, 0)
            self._memory_store[key][field] = current + amount


class FeatureEngineer:
    """
    Real-time feature computation for fraud detection.
    
    Features computed:
    - Transaction amount z-score vs customer history
    - Velocity features (transactions per hour/day)
    - Geographic distance from typical location
    - Time-based features (hour, weekend, etc.)
    - Merchant risk score
    """
    
    def __init__(self, feature_store: FeatureStore):
        self.store = feature_store
    
    def compute_features(self, transaction: dict) -> dict:
        """
        Compute all features for a transaction.
        
        Args:
            transaction: Raw transaction data
        
        Returns:
            Dictionary of computed features
        """
        customer_id = transaction["customer_id"]
        
        # Get customer history
        customer_stats = self.store.get(f"customer:{customer_id}:stats") or {
            "total_amount": 0,
            "transaction_count": 0,
            "avg_amount": 100,
            "std_amount": 50,
            "avg_latitude": 0,
            "avg_longitude": 0,
        }
        
        # Compute features
        features = {
            "transaction_id": transaction["transaction_id"],
            "customer_id": customer_id,
            "amount": transaction["amount"],
            
            # Amount features
            "amount_zscore": self._compute_zscore(
                transaction["amount"],
                float(customer_stats.get("avg_amount", 100)),
                float(customer_stats.get("std_amount", 50))
            ),
            "amount_ratio": transaction["amount"] / max(
                float(customer_stats.get("avg_amount", 100)), 1
            ),
            
            # Time features
            "hour_of_day": transaction.get("hour_of_day", datetime.now().hour),
            "day_of_week": transaction.get("day_of_week", datetime.now().weekday()),
            "is_weekend": transaction.get("day_of_week", datetime.now().weekday()) >= 5,
            "is_night": transaction.get("hour_of_day", datetime.now().hour) in [0, 1, 2, 3, 4, 5, 22, 23],
            
            # Velocity features
            "velocity_1h": self._get_velocity(customer_id, hours=1),
            "velocity_24h": self._get_velocity(customer_id, hours=24),
            
            # Location features
            "distance_from_home": self._compute_distance(
                transaction.get("latitude", 0),
                transaction.get("longitude", 0),
                float(customer_stats.get("avg_latitude", 0)),
                float(customer_stats.get("avg_longitude", 0))
            ),
            
            # Merchant features
            "merchant_risk_score": self._get_merchant_risk(
                transaction.get("merchant_category", "unknown")
            ),
            "is_online": transaction.get("is_online", False),
            
            # Customer history
            "customer_transaction_count": int(customer_stats.get("transaction_count", 0)),
            "customer_avg_amount": float(customer_stats.get("avg_amount", 100)),
        }
        
        # Update customer stats
        self._update_customer_stats(customer_id, transaction, customer_stats)
        
        return features
    
    def _compute_zscore(self, value: float, mean: float, std: float) -> float:
        """Compute z-score."""
        if std < 0.01:
            std = 0.01
        return (value - mean) / std
    
    def _compute_distance(
        self, lat1: float, lon1: float, lat2: float, lon2: float
    ) -> float:
        """Compute haversine distance in km."""
        if lat2 == 0 and lon2 == 0:
            return 0  # No history
        
        R = 6371  # Earth radius in km
        lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
        
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        
        a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
        c = 2 * math.asin(math.sqrt(a))
        
        return R * c
    
    def _get_velocity(self, customer_id: str, hours: int) -> int:
        """Get transaction count in last N hours."""
        velocity_key = f"velocity:{customer_id}:{hours}h"
        data = self.store.get(velocity_key)
        return int(data.get("count", 0)) if data else 0
    
    def _get_merchant_risk(self, category: str) -> float:
        """Get risk score for merchant category."""
        risk_scores = {
            "groceries": 0.01,
            "gas_station": 0.02,
            "restaurant": 0.02,
            "online_retail": 0.05,
            "electronics": 0.08,
            "luxury_goods": 0.10,
            "travel": 0.06,
            "entertainment": 0.03,
            "atm_withdrawal": 0.04,
            "wire_transfer": 0.15,
        }
        return risk_scores.get(category, 0.05)
    
    def _update_customer_stats(
        self, customer_id: str, transaction: dict, current_stats: dict
    ):
        """Update running statistics for customer."""
        n = int(current_stats.get("transaction_count", 0)) + 1
        old_avg = float(current_stats.get("avg_amount", 0))
        
        # Welford's algorithm for running mean and variance
        delta = transaction["amount"] - old_avg
        new_avg = old_avg + delta / n
        
        old_m2 = float(current_stats.get("m2", 0))
        new_m2 = old_m2 + delta * (transaction["amount"] - new_avg)
        new_std = math.sqrt(new_m2 / n) if n > 1 else 50
        
        # Running average of location
        old_lat = float(current_stats.get("avg_latitude", 0))
        old_lon = float(current_stats.get("avg_longitude", 0))
        new_lat = old_lat + (transaction.get("latitude", 0) - old_lat) / n
        new_lon = old_lon + (transaction.get("longitude", 0) - old_lon) / n
        
        updated_stats = {
            "total_amount": float(current_stats.get("total_amount", 0)) + transaction["amount"],
            "transaction_count": n,
            "avg_amount": new_avg,
            "std_amount": new_std,
            "m2": new_m2,
            "avg_latitude": new_lat,
            "avg_longitude": new_lon,
            "last_transaction": datetime.now().isoformat(),
        }
        
        self.store.set(f"customer:{customer_id}:stats", updated_stats)
        
        # Update velocity counters
        self.store.set(
            f"velocity:{customer_id}:1h",
            {"count": self._get_velocity(customer_id, 1) + 1},
            ttl_seconds=3600
        )
        self.store.set(
            f"velocity:{customer_id}:24h", 
            {"count": self._get_velocity(customer_id, 24) + 1},
            ttl_seconds=86400
        )


class FeatureConsumer:
    """
    Kafka consumer that computes features for incoming transactions.
    """
    
    def __init__(
        self,
        kafka_bootstrap_servers: str = "localhost:9092",
        input_topic: str = "transactions",
        output_topic: str = "features",
        redis_host: str = "localhost",
    ):
        self.input_topic = input_topic
        self.output_topic = output_topic
        
        # Initialize feature store
        self.feature_store = FeatureStore(redis_host=redis_host)
        self.feature_engineer = FeatureEngineer(self.feature_store)
        
        # Initialize Kafka consumer
        if KAFKA_AVAILABLE:
            try:
                self.consumer = KafkaConsumer(
                    input_topic,
                    bootstrap_servers=kafka_bootstrap_servers,
                    value_deserializer=lambda x: json.loads(x.decode('utf-8')),
                    group_id="feature-engineering",
                    auto_offset_reset="latest",
                )
                logger.info(f"Kafka consumer connected to {kafka_bootstrap_servers}")
            except Exception as e:
                logger.warning(f"Kafka not available: {e}")
                self.consumer = None
        else:
            self.consumer = None
    
    def process_transaction(self, transaction: dict) -> dict:
        """Process a single transaction and return features."""
        features = self.feature_engineer.compute_features(transaction)
        logger.debug(f"Computed features for {transaction['transaction_id']}")
        return features
    
    def run(self):
        """Start consuming and processing transactions."""
        if not self.consumer:
            logger.error("Kafka consumer not available")
            return
        
        logger.info("Starting feature engineering consumer...")
        
        for message in self.consumer:
            try:
                transaction = message.value
                features = self.process_transaction(transaction)
                
                # Store features for serving
                self.feature_store.set(
                    f"features:{features['transaction_id']}", 
                    features,
                    ttl_seconds=3600
                )
                
            except Exception as e:
                logger.error(f"Error processing transaction: {e}")


if __name__ == "__main__":
    consumer = FeatureConsumer()
    consumer.run()
