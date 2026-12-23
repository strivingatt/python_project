"""Подготовка датасета о квартирах к машинному обучению."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET = "price"
MAX_UNIT_PRICE = 1_500_000

REQUIRED_COLUMNS = [
    "price",
    "area",
    "living_area",
    "kitchen_area",
    "rooms",
    "floor",
    "floors",
    "metro_station",
    "minutes_to_metro",
    "house_type",
    "renovation",
]
NUMERIC_COLUMNS = [
    "price",
    "area",
    "living_area",
    "kitchen_area",
    "rooms",
    "floor",
    "floors",
    "minutes_to_metro",
]
CATEGORICAL_COLUMNS = ["metro_station", "house_type", "renovation"]

NUMERIC_FEATURES = [
    "area",
    "living_area",
    "kitchen_area",
    "floor",
    "floors",
    "minutes_to_metro",
    "minutes_to_metro_missing",
    "floor_ratio",
    "living_share",
    "kitchen_share",
]
CATEGORICAL_FEATURES = ["metro_station", "house_type", "renovation", "rooms"]
ENGINEERED_FEATURES = {
    "minutes_to_metro_missing": (
        "handle_missing",
        "Флаг пропуска: 1, если минуты до метро не указаны, иначе 0.",
    ),
    "floor_ratio": ("add_features", "Относительный этаж: floor / floors."),
    "living_share": ("add_features", "Доля жилой площади: living_area / area."),
    "kitchen_share": ("add_features", "Доля кухни: kitchen_area / area."),
}


def validate(df):
    """Проверяет схему и значения, приводит числовые столбцы через to_numeric.

    Допускает числа с десятичной запятой и пробелы по краям текста. Возвращает
    новую таблицу только с обязательными столбцами и числовыми типами.
    """
    if df.empty:
        raise ValueError("Таблица пуста: для обработки нужна хотя бы одна строка.")

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError("В таблице отсутствуют обязательные столбцы: " + ", ".join(missing))

    result = df.loc[:, REQUIRED_COLUMNS].copy()
    for column in NUMERIC_COLUMNS:
        values = result[column].astype("string").str.strip().str.replace(",", ".", regex=False)
        try:
            result[column] = pd.to_numeric(values, errors="raise").astype("float64")
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Столбец '{column}' должен содержать только числа; проверьте разделитель и единицы."
            ) from error

    required_non_null = [
        "price",
        "area",
        "living_area",
        "kitchen_area",
        "rooms",
        "floor",
        "floors",
    ]
    columns_with_gaps = [column for column in required_non_null if result[column].isna().any()]
    if columns_with_gaps:
        raise ValueError("Недопустимые пропуски в столбцах: " + ", ".join(columns_with_gaps))

    positive_or_zero = [
        "price",
        "area",
        "living_area",
        "kitchen_area",
        "floor",
        "floors",
    ]
    if (result[positive_or_zero] <= 0).any().any():
        raise ValueError("Цена, площади, этаж и этажность должны быть больше нуля.")
    if (result["rooms"] < 0).any():
        raise ValueError("Число комнат не может быть отрицательным.")
    if (result["minutes_to_metro"] < 0).any():
        raise ValueError("Время до метро не может быть отрицательным.")

    # Целочисленные признаки не должны содержать дробные значения.
    for column in ["rooms", "floor", "floors"]:
        if not (result[column] % 1 == 0).all():
            raise ValueError(f"Столбец '{column}' должен содержать целые числа.")

    return result


def fix_types(df):
    """Приводит счётчики к Int64, а категориальные строки — к нижнему регистру."""
    result = df.copy()
    for column in CATEGORICAL_COLUMNS:
        result[column] = (
            result[column]
            .astype("string")
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .str.casefold()
        )
    for column in ["rooms", "floor", "floors"]:
        result[column] = result[column].astype("Int64")
    return result


def remove_duplicates(df):
    """Удаляет полные дубликаты, оставляя первое вхождение."""
    return df.drop_duplicates().reset_index(drop=True)


def handle_missing(df):
    """Заполняет пропуски и добавляет индикатор отсутствия минут до метро."""
    result = df.copy()
    result["minutes_to_metro_missing"] = result["minutes_to_metro"].isna().astype("int8")

    # Медиана берётся по станции метро, а для малых/пустых групп — общая медиана.
    group_median = result.groupby("metro_station")["minutes_to_metro"].transform("median")
    overall_median = result["minutes_to_metro"].median()
    result["minutes_to_metro"] = (
        result["minutes_to_metro"].fillna(group_median).fillna(overall_median)
    )

    for column in CATEGORICAL_COLUMNS:
        result[column] = result[column].fillna("unknown").astype("string")
    return result


def handle_outliers(df):
    """Удаляет логически невозможные строки и выбросы по удельной цене."""
    valid_floor = df["floor"] <= df["floors"]
    valid_areas = df["living_area"] + df["kitchen_area"] <= df["area"] + 1e-9
    acceptable_unit_price = df["price"] / df["area"] <= MAX_UNIT_PRICE
    return df.loc[valid_floor & valid_areas & acceptable_unit_price].reset_index(drop=True)


def add_features(df):
    """Добавляет относительный этаж и доли жилой площади и кухни."""
    result = df.copy()
    result["floor_ratio"] = result["floor"].astype("float64") / result["floors"].astype("float64")
    result["living_share"] = result["living_area"] / result["area"]
    result["kitchen_share"] = result["kitchen_area"] / result["area"]
    return result


def clean(df):
    """Выполняет цепочку очистки: проверка, типы, дубли, выбросы, пропуски, признаки."""
    return (
        df.pipe(validate)
        .pipe(fix_types)
        .pipe(remove_duplicates)
        .pipe(handle_outliers)
        .pipe(handle_missing)
        .pipe(add_features)
        .reset_index(drop=True)
    )


def build_preprocessor(scaler=None):
    """Возвращает неза обученный ColumnTransformer для числовых и категориальных признаков."""
    numeric_scaler = RobustScaler() if scaler is None else scaler
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", numeric_scaler),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=10,
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
