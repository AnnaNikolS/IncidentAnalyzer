
import pandas as pd


def group_events_baseline(
    df: pd.DataFrame,
    time_window_minutes: int = 30,
) -> pd.DataFrame:
    """
    Группирует события по IP-адресу и временному интервалу.

    События с одинаковым IP объединяются, если между
    соседними событиями прошло не более заданного времени.
    """

    if df.empty:
        result = df.copy()
        result["incident_id"] = pd.Series(dtype="int64")
        return result

    if time_window_minutes <= 0:
        raise ValueError("Временное окно должно быть больше нуля.")

    required_columns = ["timestamp", "source_ip"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Отсутствует обязательный столбец: {column}"
            )

    result = df.copy()

    result["timestamp"] = pd.to_datetime(
        result["timestamp"],
        errors="coerce",
        utc=True,
    )

    result = result.dropna(subset=["timestamp"])

    result = result.sort_values(
        by=["source_ip", "timestamp"]
    ).copy()

    time_difference = (
        result.groupby("source_ip")["timestamp"]
        .diff()
    )

    new_incident = (
        time_difference.isna()
        | (time_difference > pd.Timedelta(
            minutes=time_window_minutes
        ))
    )

    result["incident_id"] = new_incident.cumsum().astype(int)

    result = result.sort_index()

    return result
