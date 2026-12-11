
import pandas as pd


def build_incident_cards(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Формирует карточки инцидентов и объясняет,
    какие признаки связывают события в каждой группе.
    """

    columns = [
        "incident_id",
        "first_seen",
        "last_seen",
        "event_count",
        "users",
        "source_ips",
        "hosts",
        "event_types",
        "descriptions",
        "grouping_explanation",
    ]

    if df.empty:
        return pd.DataFrame(columns=columns)

    required_columns = [
        "incident_id",
        "timestamp",
        "event_type",
        "user",
        "source_ip",
        "host",
        "description",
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

    result = result.dropna(
        subset=["timestamp", "incident_id"]
    )

    # Исключаем события, которые DBSCAN определил как шум.
    result = result[result["incident_id"] != -1]

    if result.empty:
        return pd.DataFrame(columns=columns)

    def get_unique_values(series: pd.Series) -> list[str]:
        values = (
            series.fillna("unknown")
            .astype(str)
            .str.strip()
            .unique()
            .tolist()
        )

        return sorted(
            value for value in values
            if value.lower() not in {"", "unknown", "nan", "none"}
        )

    def make_explanation(group: pd.DataFrame) -> str:
        explanations = []

        users = get_unique_values(group["user"])
        ips = get_unique_values(group["source_ip"])
        hosts = get_unique_values(group["host"])
        event_types = get_unique_values(group["event_type"])

        if len(users) == 1:
            explanations.append(
                f"Общий пользователь: {users[0]}"
            )
        elif len(users) > 1:
            explanations.append(
                f"Пользователи: {', '.join(users)}"
            )

        if len(ips) == 1:
            explanations.append(
                f"Общий IP-адрес: {ips[0]}"
            )
        elif len(ips) > 1:
            explanations.append(
                f"Использовались разные IP-адреса: "
                f"{', '.join(ips)}"
            )

        if len(hosts) == 1:
            explanations.append(
                f"Общий компьютер: {hosts[0]}"
            )
        elif len(hosts) > 1:
            explanations.append(
                f"Использовались разные компьютеры: "
                f"{', '.join(hosts)}"
            )

        if len(event_types) == 1:
            explanations.append(
                f"Общий тип события: {event_types[0]}"
            )
        elif len(event_types) > 1:
            explanations.append(
                f"Типы событий: {', '.join(event_types)}"
            )

        first_seen = group["timestamp"].min()
        last_seen = group["timestamp"].max()

        duration = (
            last_seen - first_seen
        ).total_seconds() / 60

        explanations.append(
            f"Временной интервал: {duration:.0f} мин."
        )

        return "; ".join(explanations)

    cards = (
        result.groupby("incident_id")
        .agg(
            first_seen=("timestamp", "min"),
            last_seen=("timestamp", "max"),
            event_count=("timestamp", "count"),
            users=(
                "user",
                lambda x: ", ".join(get_unique_values(x)),
            ),
            source_ips=(
                "source_ip",
                lambda x: ", ".join(get_unique_values(x)),
            ),
            hosts=(
                "host",
                lambda x: ", ".join(get_unique_values(x)),
            ),
            event_types=(
                "event_type",
                lambda x: ", ".join(get_unique_values(x)),
            ),
            descriptions=(
                "description",
                lambda x: " | ".join(get_unique_values(x)),
            ),
        )
        .reset_index()
    )

    # Добавляем объяснение для каждой группы.
    explanations = (
        result.groupby("incident_id")
        .apply(make_explanation)
        .rename("grouping_explanation")
        .reset_index()
    )

    cards = cards.merge(
        explanations,
        on="incident_id",
        how="left",
    )

    return cards[columns]
