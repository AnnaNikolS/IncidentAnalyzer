
import numpy as np
import pandas as pd

from sklearn.cluster import DBSCAN


def cluster_events_dbscan(
    df: pd.DataFrame,
    eps: float = 0.60,
    min_samples: int = 2,
    time_window_minutes: int = 30,
) -> pd.DataFrame:
    """
    Группирует связанные события информационной безопасности.

    Учитывает совпадение пользователя, временную близость,
    тип события, IP-адрес и компьютер.
    """

    if df.empty:
        result = df.copy()
        result["incident_id"] = pd.Series(dtype="int64")
        return result

    if eps <= 0 or min_samples < 1 or time_window_minutes <= 0:
        raise ValueError("Некорректные параметры DBSCAN.")

    required_columns = [
        "timestamp",
        "event_type",
        "user",
        "source_ip",
        "host",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Отсутствуют обязательные столбцы: {missing_columns}"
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

    categorical_columns = [
        "event_type",
        "user",
        "source_ip",
        "host",
    ]

    for column in categorical_columns:
        result[column] = (
            result[column]
            .fillna("unknown")
            .astype(str)
            .str.strip()
            .str.lower()
        )

    result = result.reset_index(drop=True)

    users = result["user"].to_numpy()
    event_types = result["event_type"].to_numpy()
    source_ips = result["source_ip"].to_numpy()
    hosts = result["host"].to_numpy()

    # Переводим время в минуты относительно первого события.
    time_origin = result["timestamp"].min()

    timestamps = (
        (result["timestamp"] - time_origin)
        .dt.total_seconds()
        .to_numpy()
        / 60
    )

    event_count = len(result)

    # Создаём матрицу расстояний между событиями.
    distances = np.zeros(
        (event_count, event_count),
        dtype=float,
    )

    unknown_values = {"", "unknown", "nan", "none"}

    for i in range(event_count):
        for j in range(i + 1, event_count):

            # Не объединяем разных пользователей.
            if (
                users[i] in unknown_values
                or users[j] in unknown_values
                or users[i] != users[j]
            ):
                distance = 1.0

            else:
                time_difference = abs(
                    timestamps[i] - timestamps[j]
                )

                # Не связываем события, разделённые слишком большим окном.
                if time_difference > time_window_minutes:
                    distance = 1.0

                else:
                    time_score = (
                        time_difference / time_window_minutes
                    ) * 0.30

                    event_score = (
                        0.0 if event_types[i] == event_types[j]
                        else 0.15
                    )

                    ip_score = (
                        0.0 if source_ips[i] == source_ips[j]
                        else 0.10
                    )

                    host_score = (
                        0.0 if hosts[i] == hosts[j]
                        else 0.10
                    )

                    distance = (
                        time_score
                        + event_score
                        + ip_score
                        + host_score
                    )

            distances[i, j] = distance
            distances[j, i] = distance

    model = DBSCAN(
        eps=eps,
        min_samples=min_samples,
        metric="precomputed",
    )

    labels = model.fit_predict(distances)

    result["incident_id"] = labels

    return result
