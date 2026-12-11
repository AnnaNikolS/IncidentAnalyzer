
import pandas as pd


# Обязательные поля события
REQUIRED_COLUMNS = [
    "event_id",
    "timestamp",
    "event_type",
    "user",
    "source_ip",
    "host",
    "description",
]


def preprocess_events(df: pd.DataFrame) -> pd.DataFrame:
    """
    Подготавливает события информационной безопасности:
    проверяет поля, очищает данные и нормализует время.
    """

    if df.empty:
        raise ValueError("Файл не содержит событий.")

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Отсутствуют обязательные столбцы: {missing_columns}"
        )

    df = df.copy()

    valid_event_ids = (
        df["event_id"].notna()
        & df["event_id"].astype(str).str.strip().ne("")
    )
    df = df.loc[valid_event_ids].copy()

    if df.empty:
        raise ValueError("Нет событий с заполненным event_id.")

    # Удаляем дубликаты событий
    df = df.drop_duplicates(subset=["event_id"])

    # Приводим время к единому формату
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
        utc=True
    )

    # Удаляем события с некорректным временем
    df = df.dropna(subset=["timestamp"])

    # Очищаем текстовые поля
    text_columns = [
        "event_type",
        "user",
        "source_ip",
        "host",
        "description",
    ]

    for column in text_columns:
        df[column] = (
            df[column]
            .fillna("unknown")
            .astype(str)
            .str.strip()
        )

    # Сбрасываем индексы после удаления строк
    df = df.reset_index(drop=True)

    return df
