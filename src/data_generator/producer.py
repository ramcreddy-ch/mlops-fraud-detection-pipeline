"""
Transaction Data Generator

Generates synthetic transaction data for fraud detection testing.
Produces messages to Kafka for real-time processing.
"""

import json
import random
import time
from datetime import datetime
from typing import Optional
import logging

try:
    from kafka import KafkaProducer
    KAFKA_AVAILABLE = True
except ImportError:
    KAFKA_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TransactionGenerator:
    """
    Generates realistic synthetic transaction data for fraud detection.
    
    Features:
    - Normal transaction patterns with realistic distributions
    - Fraudulent patterns with different attack types
    - Configurable fraud rate
    - Kafka integration for streaming
    """
    
    def __init__(
        self,
        kafka_bootstrap_servers: str = "localhost:9092",
        topic: str = "transactions",
        fraud_rate: float = 0.02,  # 2% fraud rate
    ):
        self.topic = topic
        self.fraud_rate = fraud_rate
        
        # Customer profiles for realistic behavior
        self.customers = self._generate_customer_profiles()
        
        # Merchant categories with risk levels
        self.merchant_categories = {
            "groceries": {"risk": 0.01, "avg_amount": 75},
            "gas_station": {"risk": 0.02, "avg_amount": 45},
            "restaurant": {"risk": 0.02, "avg_amount": 35},
            "online_retail": {"risk": 0.05, "avg_amount": 120},
            "electronics": {"risk": 0.08, "avg_amount": 350},
            "luxury_goods": {"risk": 0.10, "avg_amount": 800},
            "travel": {"risk": 0.06, "avg_amount": 500},
            "entertainment": {"risk": 0.03, "avg_amount": 50},
            "atm_withdrawal": {"risk": 0.04, "avg_amount": 200},
            "wire_transfer": {"risk": 0.15, "avg_amount": 2000},
        }
        
        # Initialize Kafka producer if available
        if KAFKA_AVAILABLE:
            try:
                self.producer = KafkaProducer(
                    bootstrap_servers=kafka_bootstrap_servers,
                    value_serializer=lambda v: json.dumps(v).encode('utf-8'),
                    key_serializer=lambda k: k.encode('utf-8') if k else None,
                )
                logger.info(f"Kafka producer connected to {kafka_bootstrap_servers}")
            except Exception as e:
                logger.warning(f"Kafka not available: {e}")
                self.producer = None
        else:
            self.producer = None
            logger.warning("Kafka not installed, running in demo mode")
    
    def _generate_customer_profiles(self, n_customers: int = 1000) -> dict:
        """Generate customer profiles with spending patterns."""
        profiles = {}
        for i in range(n_customers):
            customer_id = f"C{i:06d}"
            profiles[customer_id] = {
                "avg_amount": random.uniform(30, 500),
                "std_amount": random.uniform(10, 200),
                "typical_hours": random.sample(range(24), k=random.randint(8, 18)),
                "home_location": (
                    random.uniform(-90, 90),  # latitude
                    random.uniform(-180, 180),  # longitude
                ),
                "preferred_categories": random.sample(
                    list(self.merchant_categories.keys()),
                    k=random.randint(3, 7)
                ),
            }
        return profiles
    
    def generate_transaction(self, is_fraud: Optional[bool] = None) -> dict:
        """
        Generate a single transaction.
        
        Args:
            is_fraud: Force fraud status, or None for random
        
        Returns:
            Transaction dictionary
        """
        # Determine if fraud
        if is_fraud is None:
            is_fraud = random.random() < self.fraud_rate
        
        # Select customer
        customer_id = random.choice(list(self.customers.keys()))
        customer = self.customers[customer_id]
        
        # Generate transaction
        if is_fraud:
            transaction = self._generate_fraud_transaction(customer_id, customer)
        else:
            transaction = self._generate_normal_transaction(customer_id, customer)
        
        return transaction
    
    def _generate_normal_transaction(self, customer_id: str, customer: dict) -> dict:
        """Generate a legitimate transaction."""
        category = random.choice(customer["preferred_categories"])
        category_info = self.merchant_categories[category]
        
        # Amount based on customer and category
        amount = max(1, random.gauss(
            customer["avg_amount"] * (category_info["avg_amount"] / 100),
            customer["std_amount"]
        ))
        
        # Time during typical hours
        hour = random.choice(customer["typical_hours"])
        
        # Location near home
        lat, lon = customer["home_location"]
        lat += random.uniform(-0.5, 0.5)
        lon += random.uniform(-0.5, 0.5)
        
        return {
            "transaction_id": f"T{int(time.time()*1000)}{random.randint(100, 999)}",
            "customer_id": customer_id,
            "amount": round(amount, 2),
            "merchant_category": category,
            "merchant_id": f"M{random.randint(1, 10000):05d}",
            "timestamp": datetime.now().isoformat(),
            "hour_of_day": hour,
            "day_of_week": datetime.now().weekday(),
            "latitude": round(lat, 4),
            "longitude": round(lon, 4),
            "is_online": category == "online_retail",
            "card_present": category != "online_retail",
            "is_fraud": False,
        }
    
    def _generate_fraud_transaction(self, customer_id: str, customer: dict) -> dict:
        """Generate a fraudulent transaction with various attack patterns."""
        
        # Fraud patterns
        fraud_type = random.choice([
            "high_amount",      # Unusually high amount
            "unusual_location", # Far from home
            "unusual_time",     # Unusual hours
            "rapid_fire",       # Multiple quick transactions
            "new_merchant",     # High-risk new merchant
        ])
        
        # Base transaction
        txn = self._generate_normal_transaction(customer_id, customer)
        txn["is_fraud"] = True
        txn["fraud_type"] = fraud_type
        
        # Apply fraud pattern
        if fraud_type == "high_amount":
            txn["amount"] = round(customer["avg_amount"] * random.uniform(5, 20), 2)
            txn["merchant_category"] = random.choice(["luxury_goods", "electronics", "wire_transfer"])
        
        elif fraud_type == "unusual_location":
            txn["latitude"] = customer["home_location"][0] + random.uniform(-50, 50)
            txn["longitude"] = customer["home_location"][1] + random.uniform(-50, 50)
        
        elif fraud_type == "unusual_time":
            txn["hour_of_day"] = random.choice([2, 3, 4, 5])  # Late night
        
        elif fraud_type == "new_merchant":
            txn["merchant_category"] = random.choice(["wire_transfer", "luxury_goods"])
            txn["merchant_id"] = f"M{random.randint(90000, 99999):05d}"  # New merchant
        
        return txn
    
    def produce_transaction(self, transaction: dict):
        """Send transaction to Kafka topic."""
        if self.producer:
            self.producer.send(
                self.topic,
                key=transaction["customer_id"],
                value=transaction,
            )
            logger.debug(f"Produced: {transaction['transaction_id']}")
        else:
            logger.info(f"[Demo] Transaction: {transaction['transaction_id']} "
                       f"Amount: ${transaction['amount']:.2f} "
                       f"Fraud: {transaction['is_fraud']}")
    
    def run(self, transactions_per_second: float = 10, duration_seconds: int = 60):
        """
        Generate and produce transactions at specified rate.
        
        Args:
            transactions_per_second: Rate of transaction generation
            duration_seconds: How long to run
        """
        logger.info(f"Starting transaction generation: {transactions_per_second} TPS "
                   f"for {duration_seconds} seconds")
        
        interval = 1.0 / transactions_per_second
        end_time = time.time() + duration_seconds
        count = 0
        fraud_count = 0
        
        try:
            while time.time() < end_time:
                txn = self.generate_transaction()
                self.produce_transaction(txn)
                
                count += 1
                if txn["is_fraud"]:
                    fraud_count += 1
                
                time.sleep(interval)
        
        except KeyboardInterrupt:
            logger.info("Stopping...")
        
        finally:
            if self.producer:
                self.producer.flush()
            
            logger.info(f"Generated {count} transactions, {fraud_count} fraudulent "
                       f"({fraud_count/count*100:.1f}% fraud rate)")


if __name__ == "__main__":
    generator = TransactionGenerator()
    generator.run(transactions_per_second=5, duration_seconds=120)
