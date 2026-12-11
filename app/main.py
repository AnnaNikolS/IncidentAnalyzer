
import hashlib
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from src.preprocessing import REQUIRED_COLUMNS, preprocess_events
from src.baseline import group_events_baseline
from src.clustering import cluster_events_dbscan
from src.incident_builder import build_incident_cards


MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_DBSCAN_EVENTS = 1_000
MAX_BASELINE_EVENTS = 10_000


st.set_page_config(
    page_title="IncidentAnalyzer",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def read_event_csv(file_bytes: bytes) -> pd.DataFrame:
    """Reads a CSV in common UTF-8 or Windows-1251 encodings."""

    for encoding in ("utf-8-sig", "cp1251"):
        try:
            return pd.read_csv(BytesIO(file_bytes), encoding=encoding)
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError as error:
            raise ValueError("CSV-файл пустой.") from error
        except pd.errors.ParserError as error:
            raise ValueError(
                "Не удалось разобрать CSV. Проверьте разделители и строки."
            ) from error

    raise ValueError(
        "Не удалось прочитать кодировку файла. Сохраните CSV в UTF-8."
    )


def make_safe_csv_export(events: pd.DataFrame) -> bytes:
    """Prevents spreadsheet formulas in untrusted event text on export."""

    result = events.copy()
    text_columns = result.select_dtypes(
        include=["object", "string"]
    ).columns

    for column in text_columns:
        result[column] = result[column].map(
            lambda value: (
                "'" + value
                if isinstance(value, str)
                and value.lstrip().startswith(("=", "+", "-", "@"))
                else value
            )
        )

    return result.to_csv(index=False).encode("utf-8-sig")


# ---------- СТИЛИ ----------

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0B1120;
        color: #E5E7EB;
        font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont,
            'Segoe UI', sans-serif;
    }

    header[data-testid="stHeader"] {
        background-color: #0B1120;
    }

    .block-container {
        padding-top: 3.5rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #263449;
    }

    [data-testid="stSidebar"] * {
        color: #D1D9E6;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label {
        font-size: 14px;
    }

    .brand {
        font-size: 25px;
        font-weight: 800;
        color: #F8FAFC;
        letter-spacing: -0.8px;
        margin-bottom: 4px;
    }

    .brand span {
        color: #60A5FA;
    }

    .subtitle {
        color: #94A3B8;
        font-size: 15px;
        margin-top: 5px;
        margin-bottom: 24px;
    }

    .section-title {
        color: #F1F5F9;
        font-size: 22px;
        font-weight: 700;
        margin-top: 28px;
        margin-bottom: 14px;
    }

    .metric-card {
        background: linear-gradient(145deg, #172338, #111C2E);
        border: 1px solid #263449;
        border-radius: 14px;
        padding: 20px;
        min-height: 120px;
    }

    .metric-label {
        color: #94A3B8;
        font-size: 14px;
        margin-bottom: 10px;
    }

    .metric-value {
        color: #F8FAFC;
        font-size: 32px;
        font-weight: 800;
    }

    .metric-note {
        color: #60A5FA;
        font-size: 12px;
        margin-top: 5px;
    }

    .panel {
        background-color: #111C2E;
        border: 1px solid #263449;
        border-radius: 14px;
        padding: 22px;
        margin-bottom: 15px;
    }

    .incident-header {
        color: #F8FAFC;
        font-size: 24px;
        font-weight: 700;
    }

    .muted {
        color: #94A3B8;
        font-size: 14px;
    }

    div.stButton > button {
        background-color: #2563EB;
        color: white;
        border: none;
        border-radius: 9px;
        padding: 11px 20px;
        font-size: 16px;
        font-weight: 600;
    }

    div.stButton > button:hover {
        background-color: #1D4ED8;
        color: white;
        border: none;
    }

    div[data-testid="stFileUploader"] {
        background-color: #111C2E;
        border: 1px dashed #3B82F6;
        border-radius: 12px;
        padding: 15px;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #263449;
        border-radius: 10px;
        overflow: hidden;
    }

    div[data-baseweb="select"] > div {
        background-color: #172338;
        border-color: #334155;
    }

    .stAlert {
        border-radius: 10px;
    }

    .stApp p,
    .stApp label {
        font-size: 15px;
    }

    hr {
        border-color: #263449;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- СОСТОЯНИЕ ПРИЛОЖЕНИЯ ----------

if "grouped_events" not in st.session_state:
    st.session_state.grouped_events = None

if "incident_cards" not in st.session_state:
    st.session_state.incident_cards = None

if "analyzed_filename" not in st.session_state:
    st.session_state.analyzed_filename = None

if "analyzed_algorithm" not in st.session_state:
    st.session_state.analyzed_algorithm = None

if "analyzed_file_hash" not in st.session_state:
    st.session_state.analyzed_file_hash = None

if "analyzed_settings" not in st.session_state:
    st.session_state.analyzed_settings = None

if "input_event_count" not in st.session_state:
    st.session_state.input_event_count = None

if "discarded_event_count" not in st.session_state:
    st.session_state.discarded_event_count = None


# ---------- ОЧИСТКА РЕЗУЛЬТАТОВ ----------

def clear_analysis():
    """Очищает результаты предыдущего анализа."""

    st.session_state.grouped_events = None
    st.session_state.incident_cards = None
    st.session_state.analyzed_filename = None
    st.session_state.analyzed_algorithm = None
    st.session_state.analyzed_file_hash = None
    st.session_state.analyzed_settings = None
    st.session_state.input_event_count = None
    st.session_state.discarded_event_count = None

    st.session_state.pop("selected_incident", None)


# ---------- БОКОВАЯ ПАНЕЛЬ ----------

with st.sidebar:

    st.markdown(
        """
        <div class="brand">
            🛡️ Incident<span>Analyzer</span>
        </div>
        <div class="muted">
            SECURITY OPERATIONS CENTER
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown(
        "**НАСТРОЙКИ АНАЛИЗА**"
    )

    algorithm = st.selectbox(
        "Алгоритм группировки",
        [
            "DBSCAN",
            "Базовая группировка",
        ],
        key="algorithm",
        on_change=clear_analysis,
    )

    if algorithm == "DBSCAN":
        eps = st.slider(
            "Порог DBSCAN (eps)",
            min_value=0.10,
            max_value=1.00,
            value=0.60,
            step=0.05,
            help="Максимальное расстояние для связи событий.",
            on_change=clear_analysis,
        )
        min_samples = st.number_input(
            "Минимум событий в группе",
            min_value=2,
            max_value=10,
            value=2,
            step=1,
            help="Число близких событий для формирования группы.",
            on_change=clear_analysis,
        )
        time_window_minutes = st.slider(
            "Максимальное временное окно, мин",
            min_value=5,
            max_value=120,
            value=30,
            step=5,
            help="Пара событий дальше этого окна не связывается.",
            on_change=clear_analysis,
        )
    else:
        eps = 0.60
        min_samples = 2
        time_window_minutes = st.slider(
            "Временное окно базовой группировки, мин",
            min_value=5,
            max_value=120,
            value=30,
            step=5,
            on_change=clear_analysis,
        )

    analysis_settings = (
        algorithm,
        float(eps),
        int(min_samples),
        int(time_window_minutes),
    )

    st.divider()

    st.markdown(
        """
        <div class="muted">
            <span style="color:#34D399;">●</span>
            Система готова к работе
            <br><br>
            IncidentAnalyzer v1.0
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------- ЗАГОЛОВОК ----------

st.markdown(
    """
    <div class="brand">
        Incident<span>Analyzer</span>
    </div>
    <div class="subtitle">
        Интеллектуальная система группировки событий
        информационной безопасности
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------- ЗАГРУЗКА ФАЙЛА ----------

uploaded_file = st.file_uploader(
    "Загрузите журнал событий информационной безопасности",
    type=["csv"],
    help="CSV в UTF-8 или Windows-1251, не более 10 МБ.",
    key="uploaded_csv",
    on_change=clear_analysis,
)

with st.expander("Формат входного CSV"):
    st.write("Обязательные столбцы:")
    st.code(", ".join(REQUIRED_COLUMNS), language="text")
    template = pd.DataFrame(columns=REQUIRED_COLUMNS)
    st.download_button(
        "Скачать пустой шаблон CSV",
        data=template.to_csv(index=False).encode("utf-8-sig"),
        file_name="incident_events_template.csv",
        mime="text/csv",
    )


# ---------- ОСНОВНАЯ ЛОГИКА ----------

if uploaded_file is not None:

    try:
        file_bytes = uploaded_file.getvalue()

        current_file_hash = hashlib.sha256(
            file_bytes
        ).hexdigest()

        if len(file_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError("Размер файла превышает ограничение 10 МБ.")

        raw_data = read_event_csv(file_bytes)

        if (
            st.session_state.analyzed_file_hash
            != current_file_hash
            or st.session_state.analyzed_algorithm
            != algorithm
            or st.session_state.analyzed_settings
            != analysis_settings
        ):
            clear_analysis()

        st.markdown(
            """
            <div class="section-title">
                Исходные данные
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.success(
            f"Файл загружен: {uploaded_file.name} "
            f"({len(raw_data)} строк)"
        )

        with st.expander("Посмотреть исходные события"):
            st.dataframe(
                raw_data,
                use_container_width=True,
                hide_index=True,
            )

        st.markdown(
            """
            <div class="section-title">
                Анализ событий
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="muted">
                Выбранный алгоритм:
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write(f"**{algorithm}**")
        st.caption(
            f"Параметры: временное окно {time_window_minutes} мин"
            + (
                f", eps={eps:.2f}, min_samples={min_samples}"
                if algorithm == "DBSCAN"
                else ""
            )
        )

        if st.button(
            "▶ Запустить анализ",
            type="primary",
            use_container_width=True,
        ):

            clear_analysis()

            with st.spinner("Выполняется анализ событий..."):

                events = preprocess_events(raw_data)

                if events.empty:
                    raise ValueError(
                        "После очистки не осталось событий "
                        "с корректными датами и идентификаторами."
                    )

                event_limit = (
                    MAX_DBSCAN_EVENTS
                    if algorithm == "DBSCAN"
                    else MAX_BASELINE_EVENTS
                )
                if len(events) > event_limit:
                    raise ValueError(
                        f"Для алгоритма «{algorithm}» допускается "
                        f"не более {event_limit:,} событий после очистки."
                    )

                if algorithm == "DBSCAN":
                    grouped_events = cluster_events_dbscan(
                        events,
                        eps=float(eps),
                        min_samples=int(min_samples),
                        time_window_minutes=int(time_window_minutes),
                    )
                else:
                    grouped_events = group_events_baseline(
                        events,
                        time_window_minutes=int(time_window_minutes),
                    )

                incident_cards = build_incident_cards(
                    grouped_events
                )

                st.session_state.grouped_events = grouped_events
                st.session_state.incident_cards = incident_cards
                st.session_state.analyzed_filename = uploaded_file.name
                st.session_state.analyzed_algorithm = algorithm
                st.session_state.analyzed_file_hash = current_file_hash
                st.session_state.analyzed_settings = analysis_settings
                st.session_state.input_event_count = len(raw_data)
                st.session_state.discarded_event_count = (
                    len(raw_data) - len(events)
                )

                st.session_state.pop("selected_incident", None)

            st.success("Анализ успешно завершён!")

        # Проверяем соответствие результатов текущему файлу.

        analysis_is_current = (
            st.session_state.grouped_events is not None
            and st.session_state.incident_cards is not None
            and st.session_state.analyzed_file_hash
            == current_file_hash
            and st.session_state.analyzed_algorithm == algorithm
            and st.session_state.analyzed_settings == analysis_settings
        )

        # ---------- РЕЗУЛЬТАТЫ АНАЛИЗА ----------

        if analysis_is_current:

            events = st.session_state.grouped_events
            cards = st.session_state.incident_cards

            st.divider()

            st.markdown(
                """
                <div class="section-title">
                    Результаты анализа
                </div>
                """,
                unsafe_allow_html=True,
            )

            col1, col2, col3 = st.columns(3)

            metrics = [
                (
                    col1,
                    "Событий после очистки",
                    len(events),
                    f"Из {st.session_state.input_event_count} строк файла",
                ),
                (
                    col2,
                    "Найдено инцидентов",
                    len(cards),
                    "Сформировано групп",
                ),
                (
                    col3,
                    "Событий DBSCAN без группы",
                    int((events["incident_id"] == -1).sum()),
                    "Шум; для базового метода — 0",
                ),
            ]

            for column, label, value, note in metrics:

                with column:
                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <div class="metric-label">
                                {label}
                            </div>
                            <div class="metric-value">
                                {value}
                            </div>
                            <div class="metric-note">
                                {note}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            if st.session_state.discarded_event_count:
                st.warning(
                    "При очистке удалено строк: "
                    f"{st.session_state.discarded_event_count}. "
                    "Причины: дубликаты, пустые ID или некорректные даты."
                )

            # ---------- КАРТОЧКИ ИНЦИДЕНТОВ ----------

            st.markdown(
                """
                <div class="section-title">
                    🛡️ Карточки инцидентов
                </div>
                """,
                unsafe_allow_html=True,
            )

            if cards.empty:

                st.info("Инциденты не обнаружены.")

            else:

                selected_incident = st.selectbox(
                    "Выберите инцидент",
                    cards["incident_id"].tolist(),
                    format_func=lambda value: (
                        f"Инцидент №{value}"
                    ),
                    key="selected_incident",
                )

                card = cards[
                    cards["incident_id"] == selected_incident
                ].iloc[0]

                selected_events = events[
                    events["incident_id"] == selected_incident
                ].copy()

                selected_events = selected_events.sort_values(
                    "timestamp"
                )

                st.markdown(
                    f"""
                    <div class="panel">
                        <div class="incident-header">
                            🛡️ Инцидент №{selected_incident}
                        </div>
                        <div class="muted">
                            Автоматически сформированная группа событий.
                            Требует проверки аналитиком.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Количество событий",
                    int(card["event_count"]),
                )

                col2.metric(
                    "Время начала",
                    card["first_seen"].strftime("%H:%M:%S"),
                )

                col3.metric(
                    "Время окончания",
                    card["last_seen"].strftime("%H:%M:%S"),
                )

                st.markdown(
                    """
                    <div class="section-title">
                        Основная информация
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                left, right = st.columns(2)

                with left:

                    st.markdown("**Пользователи**")
                    st.write(card["users"] or "Не указаны")

                    st.markdown("**IP-адреса**")
                    st.write(card["source_ips"] or "Не указаны")

                with right:

                    st.markdown("**Компьютеры**")
                    st.write(card["hosts"] or "Не указаны")

                    st.markdown("**Типы событий**")
                    st.write(card["event_types"] or "Не указаны")

                st.markdown(
                    """
                    <div class="section-title">
                        🔎 Почему события объединены?
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.info(card["grouping_explanation"])

                # ---------- ХРОНОЛОГИЯ ----------

                st.markdown(
                    """
                    <div class="section-title">
                        📋 Хронология событий
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                events_view = selected_events[
                    [
                        "timestamp",
                        "user",
                        "source_ip",
                        "host",
                        "event_type",
                        "description",
                    ]
                ].copy()

                events_view = events_view.rename(
                    columns={
                        "timestamp": "Время",
                        "user": "Пользователь",
                        "source_ip": "IP-адрес",
                        "host": "Компьютер",
                        "event_type": "Тип события",
                        "description": "Описание",
                    }
                )

                st.dataframe(
                    events_view,
                    use_container_width=True,
                    hide_index=True,
                )

            # ---------- ОБЩАЯ ТАБЛИЦА ----------

            st.markdown(
                """
                <div class="section-title">
                    Полные результаты группировки
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.dataframe(
                events,
                use_container_width=True,
                hide_index=True,
            )

            csv_data = make_safe_csv_export(events)

            st.download_button(
                label="⬇ Скачать результаты анализа",
                data=csv_data,
                file_name="incident_analysis.csv",
                mime="text/csv",
                use_container_width=True,
            )
            st.caption(
                "Текстовые значения, похожие на формулы таблиц, "
                "безопасно экранируются в скачиваемом CSV."
            )

        else:

            st.info(
                "Нажмите «Запустить анализ», чтобы получить "
                "результаты и карточки инцидентов."
            )

    except ValueError as error:
        st.error(str(error))
    except Exception:
        st.error(
            "Не удалось обработать файл. Проверьте CSV и "
            "обязательные столбцы, затем попробуйте снова."
        )

else:

    clear_analysis()

    st.markdown(
        """
        <div class="section-title">
            Добро пожаловать в IncidentAnalyzer
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        "Загрузите CSV-файл с событиями информационной безопасности, "
        "чтобы начать анализ."
    )

    sample_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "test"
        / "demo_events.csv"
    )
    st.download_button(
        "Скачать короткий синтетический пример",
        data=sample_path.read_bytes(),
        file_name="demo_events.csv",
        mime="text/csv",
    )
