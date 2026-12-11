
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

    if result.empty:
        result["incident_id"] = pd.Series(dtype="int64")
        return result

    normalized_ips = (
        result["source_ip"]
        .fillna("unknown")
        .astype(str)
        .str.strip()
        .str.lower()
    )
    unknown_ips = normalized_ips.isin({"", "unknown", "nan", "none"})

    # Отсутствующий адрес не подтверждает связь между событиями.
    grouping_keys = normalized_ips.tolist()
    unknown_positions = [
        index
        for index, is_unknown in enumerate(unknown_ips.tolist())
        if is_unknown
    ]
    for row_number, position in enumerate(unknown_positions):
        grouping_keys[position] = f"__missing_ip_{row_number}"
    result["_grouping_key"] = grouping_keys
    result["_original_order"] = range(len(result))

    result = result.sort_values(
        by=["_grouping_key", "timestamp", "_original_order"],
        kind="stable",
    ).copy()

    time_difference = (
        result.groupby("_grouping_key", sort=False)["timestamp"]
        .diff()
    )

    new_incident = (
        time_difference.isna()
        | (time_difference > pd.Timedelta(
            minutes=time_window_minutes
        ))
    )

    result["incident_id"] = new_incident.cumsum().astype(int)

    result = (
        result.sort_values("_original_order", kind="stable")
        .drop(columns=["_grouping_key", "_original_order"])
    )

    return result
