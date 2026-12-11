"""Run the frozen final comparison on the reserved synthetic set."""

import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from src.baseline import group_events_baseline
from src.clustering import cluster_events_dbscan
from src.evaluation import evaluate_clustering
from src.preprocessing import preprocess_events


ROOT = Path(__file__).resolve().parent
INPUT_PATH = ROOT / "data" / "holdout" / "holdout_events.csv"
OUTPUT_PATH = ROOT / "results" / "holdout_evaluation_comparison.csv"
METADATA_PATH = ROOT / "results" / "holdout_evaluation_metadata.json"

DBSCAN_EPS = 0.60
DBSCAN_MIN_SAMPLES = 2
TIME_WINDOW_MINUTES = 30


def main() -> None:
    raw_events = pd.read_csv(INPUT_PATH)
    events = preprocess_events(raw_events)

    if "expected_group" not in events.columns:
        raise ValueError("В holdout-наборе отсутствует expected_group.")
    if events.empty:
        raise ValueError("В holdout-наборе нет пригодных событий.")

    dbscan_events = cluster_events_dbscan(
        events,
        eps=DBSCAN_EPS,
        min_samples=DBSCAN_MIN_SAMPLES,
        time_window_minutes=TIME_WINDOW_MINUTES,
    )
    baseline_events = group_events_baseline(
        events,
        time_window_minutes=TIME_WINDOW_MINUTES,
    )

    comparison = pd.DataFrame(
        {
            "DBSCAN": evaluate_clustering(dbscan_events),
            "Базовая группировка": evaluate_clustering(baseline_events),
        }
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUT_PATH, encoding="utf-8-sig")

    metadata = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "data/holdout/holdout_events.csv",
        "dataset_sha256": hashlib.sha256(INPUT_PATH.read_bytes()).hexdigest(),
        "event_count": int(len(events)),
        "expected_group_count": int(events["expected_group"].nunique()),
        "parameters": {
            "dbscan_eps": DBSCAN_EPS,
            "dbscan_min_samples": DBSCAN_MIN_SAMPLES,
            "time_window_minutes": TIME_WINDOW_MINUTES,
        },
        "python": platform.python_version(),
        "dependencies": {
            package: version(package)
            for package in ("pandas", "numpy", "scikit-learn")
        },
        "metrics": comparison.to_dict(),
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Событий в наборе: {len(events)}")
    print(f"Контрольных групп: {events['expected_group'].nunique()}")
    print(comparison.round(3))
    print(f"Результат сохранён: {OUTPUT_PATH.relative_to(ROOT)}")
    print(f"Параметры и контрольная сумма: {METADATA_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
