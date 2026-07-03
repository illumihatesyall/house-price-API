import os

import pytest
from fastapi.testclient import TestClient

os.environ["HOUSE_API_KEY"] = "test-key"
os.environ["CORS_ORIGINS"] = "*"

from src.app import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def api_key():
    return "test-key"
