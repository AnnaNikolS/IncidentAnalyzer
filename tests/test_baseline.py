
import pandas as pd

from src.baseline import group_events_baseline


def test_baseline_groups_events_by_ip_and_time():
    data = {
        "event_id": [1, 2, 3, 4],
        "timestamp": [
            "2026-12-04 10:00:00",
            "2026-12-04 10:05:00",
            "2026-12-04 10:20:00",
            "2026-12-04 11:00:00",
        ],
        "source_ip": [
            "192.168.1.10",
            "192.168.1.10",
            "192.168.1.10",
            "192.168.1.10",
        ],
    }

    df = pd.DataFrame(data)

    result = group_events_baseline(df, time_window_minutes=30)

    assert result["incident_id"].nunique() == 2

    first_group = result.loc[
        result["event_id"].isin([1, 2, 3]),
        "incident_id",
    ]

    assert first_group.nunique() == 1


def test_baseline_separates_different_ips():
    data = {
        "event_id": [1, 2],
        "timestamp": [
            "2026-12-04 10:00:00",
            "2026-12-04 10:05:00",
        ],
        "source_ip": [
            "192.168.1.10",
            "192.168.1.20",
        ],
    }

    df = pd.DataFrame(data)

    result = group_events_baseline(df)

    assert result["incident_id"].nunique() == 2
