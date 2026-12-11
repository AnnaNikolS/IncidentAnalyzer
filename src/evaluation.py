
import pandas as pd

from sklearn.metrics import adjusted_rand_score


def evaluate_clustering(
    df: pd.DataFrame,
    true_labels_column: str = "expected_group",
    predicted_labels_column: str = "incident_id",
) -> dict[str, float]:
    """
    Оценивает качество группировки событий.

    ARI сравнивает разбиения на группы независимо
    от номеров кластеров.

    Precision, Recall и F1 рассчитываются по парам
    событий: должны ли два события быть в одной группе.
    """

    required_columns = [
        true_labels_column,
        predicted_labels_column,
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Отсутствуют обязательные столбцы: {missing_columns}"
        )

    result = df.dropna(subset=required_columns).copy()

    if result.empty:
        raise ValueError("Нет данных для оценки.")

    true_labels = result[true_labels_column].astype(str).tolist()
    predicted_labels = result[predicted_labels_column].astype(str).tolist()

    # DBSCAN использует -1 для шума.
    # Каждое шумовое событие считаем отдельной группой.
    predicted_labels = [
        f"noise_{i}" if label == "-1" else label
        for i, label in enumerate(predicted_labels)
    ]

    ari = adjusted_rand_score(
        true_labels,
        predicted_labels,
    )

    tp = 0
    fp = 0
    fn = 0

    for i in range(len(result)):
        for j in range(i + 1, len(result)):
            actually_together = true_labels[i] == true_labels[j]
            predicted_together = (
                predicted_labels[i] == predicted_labels[j]
            )

            if actually_together and predicted_together:
                tp += 1
            elif not actually_together and predicted_together:
                fp += 1
            elif actually_together and not predicted_together:
                fn += 1

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "ARI": float(ari),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1-score": float(f1),
    }
