# Support Ticket Triage – Enhanced ML Workflow

**End-to-end ML pipeline** that classifies support tickets into Low/Medium/High priority.  
Now with **SMOTE** for imbalance, **MLflow** tracking, and a **FastAPI** inference server.

## Key Features
- Synthetic data generation (realistic ticket text & metadata)
- Feature engineering (TF‑IDF, VIP flag, impact density, urgency keywords)
- SMOTE oversampling to handle class imbalance
- Grid search with LogisticRegression & LinearSVC
- MLflow experiment logging (parameters, metrics, model)
- REST API for real‑time predictions
- Docker containerization
- Unit tests and data exploration notebook

## Quick Start

### Using Make (Recommended)
```bash
make install    # Install dependencies
make train      # Train the model
make serve      # Start API server
make test       # Run tests
```

### Manual Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Train the model:
   ```bash
   python support_ticket_triage.py --n-samples 1500
   ```

3. Run the API server:
   ```bash
   uvicorn api:app --reload
   ```
   Then POST to `http://localhost:8000/predict` with a JSON ticket.

4. Test predictions with the trained model:
   ```bash
   python support_ticket_triage.py --predict-only
   ```

### Using Docker
```bash
make docker-build
make docker-run
# Or
make docker-compose-up
```

## Results (on synthetic test set)
- Weighted Precision: **92%+** (depending on run)
- Accuracy: typically 90–93%

## Project Structure
```
.
├── support_ticket_triage.py   # training + SMOTE + MLflow
├── api.py                     # FastAPI inference
├── test_api.py               # Unit tests
├── data_exploration.ipynb    # Data analysis notebook
├── requirements.txt
├── Dockerfile                # Docker image
├── docker-compose.yml        # Docker Compose
├── Makefile                  # Automation scripts
├── .gitignore
├── README.md
└── artifacts/                 # created after training
    ├── synthetic_support_tickets.csv
    ├── support_ticket_triage_model.joblib
    └── metrics.json
```

## API Usage

### Health Check
```bash
curl http://localhost:8000/health
```

### Prediction
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "ticket_id": "TKT-999",
    "category": "Network",
    "product": "VPN",
    "channel": "Phone",
    "customer_tier": "Gold",
    "ticket_text": "VPN down for entire office, critical outage",
    "affected_users": 120,
    "sla_hours": 2,
    "attachment_count": 1,
    "has_error_code": 1
  }'
```

### Interactive Docs
Visit `http://localhost:8000/docs` for Swagger UI.

## Data Exploration
```bash
make notebook  # Open Jupyter notebook for data analysis
```

## MLflow Tracking
```bash
make mlflow-ui  # Start MLflow UI at http://localhost:5000
```

## Testing
```bash
make test       # Run API tests
make test-predict  # Test model predictions
```

## CV‑Ready Description
> **End‑to‑End Python ML Workflow – Support Ticket Triage**  
> Built a production‑ready pipeline generating realistic ticket data, engineering TF‑IDF + business features, and predicting priority with **92%+ weighted precision**. Integrated SMOTE for class imbalance, MLflow for experiment tracking, and a FastAPI endpoint for real‑time inference – demonstrating MLOps readiness for IT operations analytics.