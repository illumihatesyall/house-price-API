# House Price Prediction API

A production-ready FastAPI service that predicts median house values using the California Housing dataset. Trains a RandomForest regressor and serves predictions via a REST API with authentication, rate limiting, input validation, and health monitoring.

## Project Structure

```
house_price_api/
├── src/
│   ├── __init__.py
│   └── app.py              # FastAPI application
├── models/
│   ├── model.pkl            # Trained RandomForest model
│   ├── scaler.pkl           # Fitted StandardScaler
│   └── feature_names.pkl    # Feature name list
├── tests/
│   ├── __init__.py
│   ├── conftest.py          # pytest fixtures (test client, API key)
│   ├── test_app.py          # API endpoint tests
│   └── test_train.py        # Training script tests
├── train.py                 # Model training script
├── requirements.txt         # Python dependencies
├── Dockerfile               # Container build
├── docker-compose.yml       # Container orchestration
├── Makefile                 # Common commands
├── pyproject.toml           # Project metadata & tool config
├── .env.example             # Environment variables template
├── .gitignore
└── run.bat                  # Windows launcher
```

## Dataset

Uses the [California Housing dataset](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset) from scikit-learn (20,640 samples, 8 features). The target is median house value in units of $100,000.

<details>
<summary>Feature details</summary>

| Feature | Description | Valid Range |
|---------|-------------|-------------|
| `MedInc` | Median income in block group ($10,000) | 0.5 – 15.0 |
| `HouseAge` | Median house age (years) | 1 – 52 |
| `AveRooms` | Avg rooms per household | 0.5 – 35 |
| `AveBedrms` | Avg bedrooms per household | 0.1 – 10 |
| `Population` | Block group population | 3 – 36,000 |
| `AveOccup` | Avg household members | 0.5 – 1,250 |
| `Latitude` | Block group latitude | 32.5 – 42.0 |
| `Longitude` | Block group longitude | -124.5 – -114.0 |

**Target:** Median house value in USD
</details>

## Model

- **Algorithm:** RandomForestRegressor (200 trees, max depth 15, min samples leaf 3)
- **Preprocessing:** StandardScaler (z-score normalization)
- **Performance:** MAE ~$33,000, R² ~0.80
- **Output:** Predicted median house value in USD + feature importances

## API Reference

All endpoints return JSON. The `/predict` endpoint requires authentication.

### `GET /`

Server info and available endpoints.

### `GET /health`

Health check for load balancers and orchestrators.

**Response:**
```json
{ "status": "healthy", "model_loaded": true }
```

### `GET /features`

List of expected input features with descriptions and valid ranges.

### `POST /predict`

Predict median house value from features.

**Headers:**
| Header | Required | Description |
|--------|----------|-------------|
| `X-API-Key` | Yes | Authentication key |

**Rate limit:** 100 requests per minute per client IP.

**Request body:**
```json
{
  "MedInc": 5.0,
  "HouseAge": 20.0,
  "AveRooms": 5.5,
  "AveBedrms": 1.2,
  "Population": 1500.0,
  "AveOccup": 3.0,
  "Latitude": 34.5,
  "Longitude": -118.5
}
```

**Response (200):**
```json
{
  "predicted_price": 232290.41,
  "feature_importances": {
    "MedInc": 0.5123,
    "AveOccup": 0.1521,
    "Latitude": 0.0987,
    ...
  },
  "model_version": "1.0.0"
}
```

**Errors:**
| Code | Meaning |
|------|---------|
| 401 | Invalid or missing API key |
| 422 | Input validation failed (out of range or missing fields) |
| 429 | Rate limit exceeded |
| 500 | Prediction failed |
| 503 | Model not loaded |

## Quick Start

### Local (Python)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model
python train.py

# 3. Set your API key
export HOUSE_API_KEY=my-secret-key    # Linux/Mac
set HOUSE_API_KEY=my-secret-key       # Windows CMD
$env:HOUSE_API_KEY="my-secret-key"    # Windows PowerShell

# 4. Start the server
uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload

# 5. Make a prediction
curl -X POST http://localhost:8000/predict \
  -H "X-API-Key: my-secret-key" \
  -H "Content-Type: application/json" \
  -d '{
    "MedInc": 5.0, "HouseAge": 20.0, "AveRooms": 5.5,
    "AveBedrms": 1.2, "Population": 1500.0, "AveOccup": 3.0,
    "Latitude": 34.5, "Longitude": -118.5
  }'
```

### Using Make

```bash
make train    # Train the model
make run      # Start dev server with reload
make test     # Run tests
make docker-build  # Build Docker image
make docker-run    # Run with Docker Compose
```

### Docker

```bash
docker compose up --build
```

The API will be available at `http://localhost:8000`.

### Windows

Double-click `run.bat` or run:

```batch
run.bat
```

## Configuration

All configuration via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `HOUSE_API_KEY` | `dev-key-change-in-production` | API authentication key |
| `CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins |
| `HOST` | `0.0.0.0` | Server bind address |
| `PORT` | `8000` | Server port |
| `RELOAD` | `false` | Enable auto-reload on code changes |

Copy `.env.example` to `.env` and edit:

```bash
cp .env.example .env
```

## Running Tests

```bash
# Install test dependencies
pip install pytest pytest-asyncio httpx

# Run all tests
make test
# or
python -m pytest tests/ -v
```

## Training Configuration

The training script supports command-line arguments:

```bash
python train.py \
  --test-size 0.2 \
  --n-estimators 200 \
  --max-depth 15 \
  --min-samples-leaf 3 \
  --random-state 42 \
  --output-dir ./models \
  --data-home ./data
```

## Integrating into Another Project

### As a microservice (via HTTP)

Run the API as a separate service and call it from your application:

**Python (requests):**
```python
import requests

API_URL = "http://localhost:8000/predict"
API_KEY = "your-api-key"

features = {
    "MedInc": 5.0,
    "HouseAge": 20.0,
    "AveRooms": 5.5,
    "AveBedrms": 1.2,
    "Population": 1500.0,
    "AveOccup": 3.0,
    "Latitude": 34.5,
    "Longitude": -118.5,
}

resp = requests.post(
    API_URL,
    json=features,
    headers={"X-API-Key": API_KEY},
)

if resp.status_code == 200:
    data = resp.json()
    print(f"Predicted price: ${data['predicted_price']:,.2f}")
else:
    print(f"Error: {resp.status_code} - {resp.text}")
```

**JavaScript (fetch):**
```javascript
const API_URL = "http://localhost:8000/predict";
const API_KEY = "your-api-key";

const features = {
  MedInc: 5.0,
  HouseAge: 20.0,
  AveRooms: 5.5,
  AveBedrms: 1.2,
  Population: 1500.0,
  AveOccup: 3.0,
  Latitude: 34.5,
  Longitude: -118.5,
};

const resp = await fetch(API_URL, {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
    "X-API-Key": API_KEY,
  },
  body: JSON.stringify(features),
});

const data = await resp.json();
console.log(`Predicted price: $${data.predicted_price.toLocaleString()}`);
```

**cURL:**
```bash
curl -s -X POST http://localhost:8000/predict \
  -H "X-API-Key: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{...}' | jq .predicted_price
```

### As a Python library (embedding the model)

If you want to bypass the API and use the model directly:

```python
import joblib
import pandas as pd
from pathlib import Path

models_dir = Path("path/to/house_price_api/models")
model = joblib.load(models_dir / "model.pkl")
scaler = joblib.load(models_dir / "scaler.pkl")
feature_names = joblib.load(models_dir / "feature_names.pkl")

features = {
    "MedInc": 5.0,
    "HouseAge": 20.0,
    "AveRooms": 5.5,
    "AveBedrms": 1.2,
    "Population": 1500.0,
    "AveOccup": 3.0,
    "Latitude": 34.5,
    "Longitude": -118.5,
}

input_df = pd.DataFrame([features])[feature_names]
input_scaled = scaler.transform(input_df)
pred = float(model.predict(input_scaled)[0])
price_usd = round(pred * 100000, 2)

print(f"Predicted price: ${price_usd:,.2f}")
```

### Reusing the API structure for a different model

Replace the dataset and model in three places:

1. **`train.py`** — Swap `fetch_california_housing()` with your dataset, adjust features and model
2. **`src/app.py`** — Update `HouseFeatures` Pydantic model fields and ranges, update `/features` endpoint
3. **Re-train** — Run `python train.py` to generate new model artifacts

## Deployment

### Docker (recommended)

```bash
docker compose up --build -d
```

### Kubernetes

Build the Docker image and deploy:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: house-price-api
spec:
  replicas: 2
  selector:
    matchLabels:
      app: house-price-api
  template:
    metadata:
      labels:
        app: house-price-api
    spec:
      containers:
      - name: api
        image: house-price-api:latest
        ports:
        - containerPort: 8000
        env:
        - name: HOUSE_API_KEY
          valueFrom:
            secretKeyRef:
              name: api-secret
              key: api-key
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
        readinessProbe:
          httpGet:
            path: /health
            port: 8000
```

## Security

- **Authentication:** API key via `X-API-Key` header (set via `HOUSE_API_KEY` env var)
- **Rate limiting:** 100 requests/minute per IP (configurable in `src/app.py`)
- **Input validation:** Pydantic field bounds reject out-of-range values before inference
- **CORS:** Configurable via `CORS_ORIGINS` environment variable
- **No secrets in code:** All credentials via environment variables
