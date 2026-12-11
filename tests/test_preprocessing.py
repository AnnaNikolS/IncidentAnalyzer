
import pandas as pd

from src.preprocessing import preprocess_events


def test_preprocess_events_removes_duplicates():
    data = {
        "event_id": [1, 1, 2],
        "timestamp": [
            "2026-12-04 10:00:00",
            "2026-12-04 10:00:00",
            "2026-12-04 10:05:00",
        ],
        "event_type": [
            "Login",
            "Login",
            "Failed Login",
        ],
        "user": ["admin", "admin", "user1"],
        "source_ip": [
            "192.168.1.10",
            "192.168.1.10",
            "192.168.1.20",
        ],
        "host": ["PC-01", "PC-01", "PC-02"],
        "description": [
            "Successful login",
            "Successful login",
            "Failed login",
        ],
    }

    df = pd.DataFrame(data)
    result = preprocess_events(df)

    assert len(result) == 2
    assert result["event_id"].is_unique


def test_preprocess_events_removes_invalid_timestamps():
    data = {
        "event_id": [1, 2],
        "timestamp": [
            "2026-12-04 10:00:00",
            "invalid-date",
        ],
        "event_type": [
            "Login",
            "Failed Login",
        ],
        "user": ["admin", "user1"],
        "source_ip": [
            "192.168.1.10",
            "192.168.1.20",
        ],
        "host": ["PC-01", "PC-02"],
        "description": [
            "Successful login",
            "Failed login",
        ],
    }

    df = pd.DataFrame(data)
    result = preprocess_events(df)

    assert len(result) == 1
    assert result.iloc[0]["event_id"] == 1
