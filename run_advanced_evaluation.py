
import pandas as pd

from src.preprocessing import preprocess_events
from src.baseline import group_events_baseline
from src.clustering import cluster_events_dbscan
from src.evaluation import evaluate_clustering


# Путь к расширенному тестовому набору
input_path = "data/test/advanced_demo_events.csv"

# Загружаем данные
df = pd.read_csv(input_path)

print("Расширенный эксперимент")
print("=" * 50)
print(f"Исходное количество событий: {len(df)}")

# Предварительная обработка
processed_df = preprocess_events(df)

print(
    f"После обработки: {len(processed_df)} событий"
)

# Проверяем наличие контрольной разметки
if "expected_group" not in processed_df.columns:
    raise ValueError(
        "Отсутствует столбец expected_group."
    )

# Запускаем DBSCAN
dbscan_result = cluster_events_dbscan(
    processed_df
)

# Запускаем базовую группировку
baseline_result = group_events_baseline(
    processed_df
)

# Оцениваем качество DBSCAN
dbscan_metrics = evaluate_clustering(
    dbscan_result
)

# Оцениваем качество базовой группировки
baseline_metrics = evaluate_clustering(
    baseline_result
)

# Создаём таблицу сравнения
comparison = pd.DataFrame(
    {
        "DBSCAN": dbscan_metrics,
        "Базовая группировка": baseline_metrics,
    }
)

print("\nСравнение алгоритмов:")
print(comparison.round(3))

# Выводим распределение событий DBSCAN
print("\nРезультаты DBSCAN:")

print(
    dbscan_result[
        [
            "event_id",
            "expected_group",
            "incident_id",
        ]
    ].to_string(index=False)
)

# Выводим распределение событий базового алгоритма
print("\nРезультаты базовой группировки:")

print(
    baseline_result[
        [
            "event_id",
            "expected_group",
            "incident_id",
        ]
    ].to_string(index=False)
)

# Сохраняем результаты отдельно от первого эксперимента
output_path = (
    "results/advanced_evaluation_comparison.csv"
)

comparison.to_csv(
    output_path,
    encoding="utf-8-sig",
)

print("\nРезультаты сохранены:")
print(output_path)
