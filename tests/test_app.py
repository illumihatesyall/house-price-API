import os

from src.app import app

API_KEY = os.getenv("HOUSE_API_KEY", "test-key")
VALID_FEATURES = {
    "MedInc": 5.0,
    "HouseAge": 20.0,
    "AveRooms": 5.5,
    "AveBedrms": 1.2,
    "Population": 1500.0,
    "AveOccup": 3.0,
    "Latitude": 34.5,
    "Longitude": -118.5,
}


class TestRoot:
    def test_root_returns_message_and_endpoints(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        data = resp.json()
        assert "message" in data
        assert "docs" in data
        assert "endpoints" in data


class TestHealth:
    def test_health_returns_healthy(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True


class TestFeatures:
    def test_features_returns_feature_list(self, client):
        resp = client.get("/features")
        assert resp.status_code == 200
        data = resp.json()
        assert "features" in data
        assert "target" in data
        assert len(data["features"]) == 8
        feature_names_returned = [f["name"] for f in data["features"]]
        assert "MedInc" in feature_names_returned
        assert "Latitude" in feature_names_returned


class TestPredict:
    def test_predict_success(self, client):
        resp = client.post("/predict", json=VALID_FEATURES, headers={"X-API-Key": API_KEY})
        assert resp.status_code == 200
        data = resp.json()
        assert "predicted_price" in data
        assert isinstance(data["predicted_price"], float)
        assert data["predicted_price"] > 0
        assert "feature_importances" in data
        assert "model_version" in data
        assert data["model_version"] == "1.0.0"

    def test_predict_missing_api_key(self, client):
        resp = client.post("/predict", json=VALID_FEATURES)
        assert resp.status_code == 401
        data = resp.json()
        assert "detail" in data

    def test_predict_invalid_api_key(self, client):
        resp = client.post("/predict", json=VALID_FEATURES, headers={"X-API-Key": "wrong-key"})
        assert resp.status_code == 401
        data = resp.json()
        assert "detail" in data

    def test_predict_out_of_range_latitude(self, client):
        bad_features = VALID_FEATURES.copy()
        bad_features["Latitude"] = 999.0
        resp = client.post("/predict", json=bad_features, headers={"X-API-Key": API_KEY})
        assert resp.status_code == 422

    def test_predict_out_of_range_longitude(self, client):
        bad_features = VALID_FEATURES.copy()
        bad_features["Longitude"] = -200.0
        resp = client.post("/predict", json=bad_features, headers={"X-API-Key": API_KEY})
        assert resp.status_code == 422

    def test_predict_negative_income(self, client):
        bad_features = VALID_FEATURES.copy()
        bad_features["MedInc"] = -1.0
        resp = client.post("/predict", json=bad_features, headers={"X-API-Key": API_KEY})
        assert resp.status_code == 422

    def test_predict_missing_fields(self, client):
        resp = client.post("/predict", json={"MedInc": 5.0}, headers={"X-API-Key": API_KEY})
        assert resp.status_code == 422



