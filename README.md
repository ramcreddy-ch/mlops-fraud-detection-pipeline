# Real-Time Fraud Detection MLOps Pipeline

A production-grade streaming ML pipeline for real-time fraud detection using Kafka, FastAPI, and MLflow.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Kafka](https://img.shields.io/badge/Kafka-3.5+-red.svg)
![MLflow](https://img.shields.io/badge/MLflow-2.9+-orange.svg)
![Docker](https://img.shields.io/badge/Docker-Compose-blue.svg)

## 🎯 Overview

This project implements a complete real-time fraud detection system with streaming data processing, online feature computation, and low-latency model inference.

### Key Features

- **Real-Time Processing**: Kafka-based streaming pipeline
- **Feature Engineering**: Redis-backed feature store for real-time features
- **ML Serving**: FastAPI model server with sub-100ms latency
- **Model Management**: MLflow for versioning and deployment
- **Monitoring**: Prometheus metrics and Grafana dashboards

## 🏗️ Architecture

```
┌──────────────┐     ┌─────────────┐     ┌─────────────────┐
│ Transaction  │────▶│   Kafka     │────▶│  Feature        │
│  Producer    │     │   Topic     │     │  Engineering    │
└──────────────┘     └─────────────┘     └────────┬────────┘
                                                  │
                     ┌────────────────────────────┼────────────┐
                     │                            ▼            │
            ┌────────────────┐           ┌──────────────┐      │
            │  Redis Cache   │◀──────────│ Feature Store │     │
            │  (Features)    │           └──────────────┘      │
            └───────┬────────┘                                 │
                    │                                          │
                    ▼                                          │
            ┌────────────────┐           ┌──────────────┐      │
            │  Model Server  │──────────▶│   MLflow     │      │
            │   (FastAPI)    │           │   Registry   │      │
            └───────┬────────┘           └──────────────┘      │
                    │                                          │
        ┌───────────┼───────────┐                              │
        ▼           ▼           ▼                              │
┌──────────┐ ┌──────────┐ ┌──────────┐                         │
│ Approve  │ │  Alert   │ │ Metrics  │─────────────────────────┘
│  Topic   │ │  Topic   │ │(Prometheus)│
└──────────┘ └──────────┘ └──────────┘
```

## 📁 Project Structure

```
mlops-fraud-detection-pipeline/
├── docker-compose.yml          # Full infrastructure
├── Makefile                    # Automation commands
├── requirements.txt            # Python dependencies
├── src/
│   ├── data_generator/         # Synthetic transaction generator
│   ├── feature_engineering/    # Real-time feature computation
│   ├── training/               # Model training pipeline
│   ├── serving/                # FastAPI model server
│   └── monitoring/             # Prometheus metrics
├── configs/
│   ├── kafka/                  # Kafka configuration
│   └── grafana/                # Dashboard definitions
├── data/
│   └── sample/                 # Sample transaction data
├── notebooks/
│   └── model_analysis.ipynb    # Model exploration
└── tests/
```

## 🚀 Quick Start

### Prerequisites

- Docker & Docker Compose
- Python 3.9+
- 8GB+ RAM (for Kafka)

### 1. Start Infrastructure

```bash
# Clone repository
git clone https://github.com/ramcreddy-ch/mlops-fraud-detection-pipeline.git
cd mlops-fraud-detection-pipeline

# Start all services
docker-compose up -d

# Wait for services to be ready (about 30 seconds)
make wait-for-services
```

### 2. Train the Model

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Train fraud detection model
python -m src.training.train_model

# View results in MLflow
open http://localhost:5000
```

### 3. Start Real-Time Pipeline

```bash
# Start the feature engineering consumer
python -m src.feature_engineering.consumer &

# Start the model server
python -m src.serving.server &

# Start generating transactions
python -m src.data_generator.producer
```

### 4. Test Fraud Detection

```bash
# Send a test transaction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "T123",
    "amount": 5000.00,
    "merchant_category": "luxury_goods",
    "customer_id": "C001"
  }'
```

## 📊 Sample Dataset

Included synthetic data for testing:

| Dataset | Records | Description |
|---------|---------|-------------|
| `transactions.csv` | 100,000 | Historical transactions |
| `fraud_labels.csv` | 100,000 | Fraud/legitimate labels |
| `merchants.csv` | 1,000 | Merchant information |

## 🔬 Model Details

### Features Used

| Feature | Type | Description |
|---------|------|-------------|
| `amount` | Float | Transaction amount |
| `amount_zscore` | Float | Z-score vs customer history |
| `hour_of_day` | Int | Transaction hour |
| `is_weekend` | Bool | Weekend flag |
| `merchant_risk_score` | Float | Historical fraud rate |
| `customer_avg_amount` | Float | Customer's average transaction |
| `velocity_1h` | Int | Transactions in last hour |
| `velocity_24h` | Int | Transactions in last day |
| `is_new_merchant` | Bool | First time at merchant |
| `distance_from_home` | Float | Geographic distance |

### Model Performance

| Metric | Score |
|--------|-------|
| AUC-ROC | 0.97 |
| Precision | 0.92 |
| Recall | 0.89 |
| F1-Score | 0.90 |
| Latency (p99) | 45ms |

## 📈 Monitoring

### Prometheus Metrics

- `fraud_predictions_total` - Total predictions made
- `fraud_detections_total` - Fraud cases detected
- `prediction_latency_seconds` - Inference latency
- `feature_computation_seconds` - Feature engineering time

### Grafana Dashboards

Access at `http://localhost:3000` (admin/admin):

1. **Real-Time Metrics** - Live prediction stats
2. **Model Performance** - Drift and accuracy monitoring
3. **System Health** - Infrastructure metrics

## 🛠️ Development

### Running Tests

```bash
make test
# or
pytest tests/ -v --cov=src
```

### Adding New Features

1. Add feature definition in `src/feature_engineering/features.py`
2. Update the feature schema in `configs/features.yaml`
3. Retrain the model with `python -m src.training.train_model`
4. Deploy new model via MLflow

## 📚 Key Concepts Demonstrated

1. **Stream Processing**: Kafka consumers with exactly-once semantics
2. **Feature Stores**: Redis for real-time feature serving
3. **Model Serving**: FastAPI with async inference
4. **Observability**: Prometheus + Grafana stack
5. **ML Lifecycle**: MLflow experiment tracking and model registry

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests
5. Submit a pull request

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

---

**Built with ❤️ by Ram Chandra Chintala**
