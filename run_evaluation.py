
import pandas as pd

from src.preprocessing import preprocess_events
from src.baseline import group_events_baseline
from src.clustering import cluster_events_dbscan
from src.evaluation import evaluate_clustering


# Загружаем проверочный набор
input_path = "data/test/evaluation_events.csv"

df = pd.read_csv(input_path)

print("Исходные данные:")
print(f"Количество событий: {len(df)}")

# Предварительная обработка
processed_df = preprocess_events(df)

print("\nПосле предварительной обработки:")
print(f"Количество событий: {len(processed_df)}")

# Проверяем наличие контрольной разметки
if "expected_group" not in processed_df.columns:
    raise ValueError("Отсутствует столбец expected_group.")

# Запускаем DBSCAN
dbscan_result = cluster_events_dbscan(
    processed_df
)

# Запускаем базовую группировку
baseline_result = group_events_baseline(
    processed_df
)

# Оцениваем результаты
dbscan_metrics = evaluate_clustering(
    dbscan_result
)

baseline_metrics = evaluate_clustering(
    baseline_result
)

# Формируем сравнительную таблицу
comparison = pd.DataFrame(
    {
        "DBSCAN": dbscan_metrics,
        "Базовая группировка": baseline_metrics,
    }
)

print("\nРезультаты сравнения алгоритмов:")
print(comparison.round(3))

# Показываем распределение событий по группам
print("\nГруппировка DBSCAN:")
print(
    dbscan_result[
        ["event_id", "expected_group", "incident_id"]
    ].to_string(index=False)
)

print("\nБазовая группировка:")
print(
    baseline_result[
        ["event_id", "expected_group", "incident_id"]
    ].to_string(index=False)
)

# Сохраняем результаты
comparison.to_csv(
    "results/evaluation_comparison.csv",
    encoding="utf-8-sig",
)

print("\nРезультаты сохранены в results/evaluation_comparison.csv")
