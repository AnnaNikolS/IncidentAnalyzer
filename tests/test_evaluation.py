
import pandas as pd
import pytest

from src.evaluation import evaluate_clustering


def test_evaluate_clustering_returns_perfect_metrics():
    data = {
        "expected_group": ["G1", "G1", "G2", "G2"],
        "incident_id": [0, 0, 1, 1],
    }

    df = pd.DataFrame(data)

    result = evaluate_clustering(df)

    assert result["ARI"] == pytest.approx(1.0)
    assert result["Precision"] == pytest.approx(1.0)
    assert result["Recall"] == pytest.approx(1.0)
    assert result["F1-score"] == pytest.approx(1.0)


def test_evaluate_clustering_ignores_cluster_numbers():
    data = {
        "expected_group": ["G1", "G1", "G2", "G2"],
        "incident_id": [5, 5, 10, 10],
    }

    df = pd.DataFrame(data)

    result = evaluate_clustering(df)

    assert result["ARI"] == pytest.approx(1.0)
    assert result["F1-score"] == pytest.approx(1.0)


def test_evaluate_clustering_handles_noise():
    data = {
        "expected_group": ["G1", "G1", "G2"],
        "incident_id": [0, -1, 1],
    }

    df = pd.DataFrame(data)

    result = evaluate_clustering(df)

    assert result["ARI"] < 1.0
    assert result["Recall"] == pytest.approx(0.0)


def test_evaluate_clustering_raises_error_without_labels():
    data = {
        "incident_id": [0, 0, 1, 1],
    }

    df = pd.DataFrame(data)

    with pytest.raises(ValueError):
        evaluate_clustering(df)
