import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from train import parse_args, validate_metrics


class TestParseArgs:
    def test_default_args(self):
        with patch("sys.argv", ["train.py"]):
            args = parse_args()
            assert args.test_size == 0.2
        assert args.n_estimators == 200
        assert args.max_depth == 15
        assert args.min_samples_leaf == 3
        assert args.random_state == 42

    def test_custom_args(self):
        test_args = [
            "--test-size", "0.3",
            "--n-estimators", "100",
            "--max-depth", "10",
            "--min-samples-leaf", "5",
            "--random-state", "123",
        ]
        with patch("sys.argv", ["train.py"] + test_args):
            args = parse_args()
            assert args.test_size == 0.3
            assert args.n_estimators == 100
            assert args.max_depth == 10
            assert args.min_samples_leaf == 5
            assert args.random_state == 123


class TestValidateMetrics:
    def test_good_metrics(self, caplog):
        validate_metrics(0.3, 0.8)
        assert len(caplog.records) == 1
        assert "Validation passed" in caplog.text

    def test_low_r2_warns(self, caplog):
        validate_metrics(0.3, 0.4)
        warnings = [r for r in caplog.records if "below threshold" in r.message]
        assert len(warnings) == 1
        assert "R²" in warnings[0].message

    def test_high_mae_warns(self, caplog):
        validate_metrics(1.5, 0.8)
        warnings = [r for r in caplog.records if "above threshold" in r.message]
        assert len(warnings) == 1
        assert "MAE" in warnings[0].message
