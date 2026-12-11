
import pandas as pd

from src.incident_builder import build_incident_cards


def test_build_incident_cards():
    data = {
        "event_id": [1, 2, 3],
        "incident_id": [0, 0, 1],
        "timestamp": [
            "2026-12-04 10:00:00",
            "2026-12-04 10:05:00",
            "2026-12-04 11:00:00",
        ],
        "event_type": [
            "Login",
            "Failed Login",
            "PowerShell",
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
            "Failed login",
            "PowerShell execution",
        ],
    }

    df = pd.DataFrame(data)

    result = build_incident_cards(df)

    assert len(result) == 2
    assert result.loc[
        result["incident_id"] == 0,
        "event_count",
    ].iloc[0] == 2


def test_build_incident_cards_excludes_noise():
    data = {
        "event_id": [1],
        "incident_id": [-1],
        "timestamp": ["2026-12-04 10:00:00"],
        "event_type": ["Login"],
        "user": ["admin"],
        "source_ip": ["192.168.1.10"],
        "host": ["PC-01"],
        "description": ["Successful login"],
    }

    df = pd.DataFrame(data)

    result = build_incident_cards(df)

    assert result.empty
