
import pandas as pd

from src.clustering import cluster_events_dbscan


def test_clustering_adds_incident_id():
    data = {
        "event_id": [1, 2, 3],
        "timestamp": [
            "2026-12-04 10:00:00",
            "2026-12-04 10:01:00",
            "2026-12-04 10:02:00",
        ],
        "event_type": ["Login", "Login", "Login"],
        "user": ["admin", "admin", "admin"],
        "source_ip": [
            "192.168.1.10",
            "192.168.1.10",
            "192.168.1.10",
        ],
        "host": ["PC-01", "PC-01", "PC-01"],
        "description": [
            "Successful login",
            "Successful login",
            "Successful login",
        ],
    }

    df = pd.DataFrame(data)

    result = cluster_events_dbscan(df)

    assert "incident_id" in result.columns
    assert len(result) == 3
    assert result["incident_id"].nunique() == 1


def test_clustering_marks_single_event_as_noise():
    data = {
        "event_id": [1],
        "timestamp": ["2026-12-04 10:00:00"],
        "event_type": ["Login"],
        "user": ["admin"],
        "source_ip": ["192.168.1.10"],
        "host": ["PC-01"],
        "description": ["Successful login"],
    }

    df = pd.DataFrame(data)

    result = cluster_events_dbscan(df)

    assert result.iloc[0]["incident_id"] == -1


def test_clustering_does_not_merge_different_users():
    data = {
        "event_id": [1, 2],
        "timestamp": [
            "2026-12-04 10:00:00",
            "2026-12-04 10:01:00",
        ],
        "event_type": ["Login", "Login"],
        "user": ["admin", "guest"],
        "source_ip": [
            "192.168.1.10",
            "192.168.1.10",
        ],
        "host": ["PC-01", "PC-01"],
        "description": [
            "Successful login",
            "Successful login",
        ],
    }

    df = pd.DataFrame(data)

    result = cluster_events_dbscan(df)

    assert (result["incident_id"] == -1).all()


def test_clustering_does_not_merge_events_over_30_minutes_apart():
    data = {
        "event_id": [1, 2],
        "timestamp": [
            "2026-12-04 10:00:00",
            "2026-12-04 10:50:00",
        ],
        "event_type": ["Login", "Login"],
        "user": ["admin", "admin"],
        "source_ip": [
            "192.168.1.10",
            "192.168.1.10",
        ],
        "host": ["PC-01", "PC-01"],
        "description": [
            "Successful login",
            "Successful login",
        ],
    }

    df = pd.DataFrame(data)

    result = cluster_events_dbscan(df)

    assert (result["incident_id"] == -1).all()


def test_clustering_allows_chain_of_events():
    data = {
        "event_id": [1, 2, 3],
        "timestamp": [
            "2026-12-04 10:00:00",
            "2026-12-04 10:25:00",
            "2026-12-04 10:50:00",
        ],
        "event_type": ["Login", "Login", "Login"],
        "user": ["admin", "admin", "admin"],
        "source_ip": [
            "192.168.1.10",
            "192.168.1.10",
            "192.168.1.10",
        ],
        "host": ["PC-01", "PC-01", "PC-01"],
        "description": [
            "Successful login",
            "Successful login",
            "Successful login",
        ],
    }

    df = pd.DataFrame(data)

    result = cluster_events_dbscan(df)

    assert result["incident_id"].nunique() == 1


def test_clustering_does_not_merge_unknown_users():
    data = {
        "event_id": [1, 2],
        "timestamp": [
            "2026-12-04 10:00:00",
            "2026-12-04 10:01:00",
        ],
        "event_type": ["Login", "Login"],
        "user": ["unknown", "unknown"],
        "source_ip": [
            "192.168.1.10",
            "192.168.1.10",
        ],
        "host": ["PC-01", "PC-01"],
        "description": [
            "Successful login",
            "Successful login",
        ],
    }

    df = pd.DataFrame(data)

    result = cluster_events_dbscan(df)

    assert (result["incident_id"] == -1).all()


def test_clustering_keeps_isolated_event_as_noise():
    data = {
        "event_id": [1, 2, 3],
        "timestamp": [
            "2026-12-04 10:00:00",
            "2026-12-04 10:01:00",
            "2026-12-04 10:02:00",
        ],
        "event_type": ["Login", "Login", "File Access"],
        "user": ["admin", "admin", "guest"],
        "source_ip": [
            "192.168.1.10",
            "192.168.1.10",
            "10.0.0.5",
        ],
        "host": ["PC-01", "PC-01", "PC-02"],
        "description": [
            "Successful login",
            "Successful login",
            "File accessed",
        ],
    }

    df = pd.DataFrame(data)

    result = cluster_events_dbscan(df)

    assert result.loc[0, "incident_id"] == (
        result.loc[1, "incident_id"]
    )
    assert result.loc[0, "incident_id"] != -1
    assert result.loc[2, "incident_id"] == -1
