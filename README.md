# Подготовка датасета квартир к машинному обучению

Мини-проект по дисциплине «Обработка данных на Python». Цель — пройти табличный датасет через загрузку, разведочный анализ, очистку, обработку выбросов, конструирование признаков, кодирование, масштабирование и разбиение на train/test, а затем автоматизировать подготовку отчёта.

Финальная модель **не обучается**. Результат проекта — воспроизводимый модуль `src/prep.py`, скрипт `src/report.py`, исследовательский ноутбук и готовые к обучению `X_train`, `X_test`, `y_train`, `y_test` с сохранённым `ColumnTransformer`.

## Данные и задача

- **Источник:** `housing.csv` из курсового проекта [realty-agent](https://github.com/strivingatt/realty-agent) (таблица предложений о продаже квартир; локальная копия — `C:\realty-agent\housing.csv`). Полный файл содержит 22 676 строк и 12 столбцов.
- **Лицензия:** в исходных материалах отдельная лицензия не указана. Перед публикацией на GitHub её стоит уточнить; в репозиторий включена только производная учебная выборка из этого файла.
- **Рабочий файл:** `data/raw/housing_dirty.csv` — **весь исходный датасет, 22 676 строк × 11 столбцов**. Использованы все строки; только переименованы столбцы в `snake_case` и исключён незаказанный `Region`. Данные не перемешивались, не урезались и искусственно не изменялись.
- **ML-задача:** регрессия, целевая переменная `price` — цена квартиры в рублях.
- **Метрики:** основная — MAE; дополнительно можно использовать RMSE и MAPE. MAPE полезна, потому что цены различаются на порядки.
- **Признаки:** `area` (общая площадь), `living_area` (жилая), `kitchen_area`, `rooms`, `floor`, `floors`, `metro_station`, `minutes_to_metro`, `house_type` (в исходнике `Apartment type`: `secondary` / `new building`), `renovation`. `Region` и другие лишние столбцы не используются. `living_area` нужна для проверки согласованности площадей.

### Реальные проблемы исходного файла

В полном исходнике действительно есть заявленные проблемы; ничего добавлять не потребовалось:

- **1835** полных дубликатов;
- **1657** строк, где `floor > floors`;
- **1077** строк, где `living_area + kitchen_area > area`;
- **334** строки, где `price / area > 1 500 000` ₽/м²;
- **смешанные текстовые форматы:** у 547 вариантов названий станций метро есть лишние пробелы и разный регистр; после `strip()` остаётся 317 вариантов, после `casefold()` — 310. Числовые столбцы уже имеют числовые типы, но код `validate`/`fix_types` готов и к десятичной запятой в строках;
- **пропусков в исходнике нет** (0 ячеек). Искусственно они не добавлялись. Функция `handle_missing` и импутация в `ColumnTransformer` реализованы по заданию и готовы к новым выгрузкам, но на этом файле заполнять нечего; созданный флаг `minutes_to_metro_missing` поэтому везде равен 0.

Таким образом, `housing_dirty.csv` — не синтетическая подвыборка, а полный исходный набор наблюдений с естественными дефектами.

## Структура проекта

```text
Python_project/
├── data/
│   └── raw/
│       └── housing_dirty.csv
├── notebooks/
│   └── project.ipynb
├── src/
│   ├── __init__.py
│   ├── prep.py
│   └── report.py
├── reports/
│   ├── report.xlsx
│   ├── summary.csv
│   ├── cleaned_data.csv
│   ├── X_train.csv
│   ├── X_test.csv
│   ├── y_train.csv
│   ├── y_test.csv
│   ├── preprocessor.joblib
│   └── figures/
│       ├── 01_quality_before_after.png
│       ├── 02_price_distribution.png
│       ├── 03_price_by_house_type.png
│       ├── 04_price_by_renovation.png
│       ├── 05_correlation_heatmap.png
│       └── 06_area_vs_price.png
├── requirements.txt
├── .gitignore
└── README.md
```

Локальное окружение `.venv/` уже создано в `C:\Python_project`, но исключено из Git и не должно попадать в архив/репозиторий.

## Роли файлов

- **`src/prep.py`** — единственный источник логики обработки. Не содержит графиков, отладочных `print` и кода, выполняемого при импорте.
  - `validate(df)` — обязательные столбцы (при пропуске `ValueError` со списком), проверка непустоты и допустимости значений, нормализация десятичной запятой и `pd.to_numeric(errors="raise")`.
  - `fix_types(df)` — `Int64` для счётчиков, нижний регистр и схлопывание пробелов в категориях.
  - `remove_duplicates(df)` — удаление полных дубликатов после нормализации текста.
  - `handle_missing(df)` — групповая медиана минут до метро по станции с резервом на общую медиану, флаг `minutes_to_metro_missing`, категория `unknown` для пропусков в категориях. На полном исходнике пропусков нет, поэтому эта функция только добавляет нулевой флаг.
  - `handle_outliers(df)` — удаление логически невозможных строк (`floor > floors`, `living_area + kitchen_area > area`) и выбросов по удельной цене выше 1,5 млн ₽/м².
  - `add_features(df)` — `floor_ratio = floor / floors`, `living_share = living_area / area`, `kitchen_share = kitchen_area / area`.
  - `clean(df)` — цепочка `.pipe(...)`: `validate` → `fix_types` → `remove_duplicates` → `handle_outliers` → `handle_missing` → `add_features`.
  - `build_preprocessor(scaler=None)` — `ColumnTransformer`: числовые признаки → `SimpleImputer(median)` + `RobustScaler`; категориальные → `SimpleImputer(most_frequent)` + `OneHotEncoder(min_frequency=10, handle_unknown="infrequent_if_exist")`. Обучение (`fit`) выполняется только на `X_train`.
- **`src/report.py`** — `make_report(source, target)` и CLI. Читает сырой файл, вызывает `prep.py`, формирует `report.xlsx`, `summary.csv`, очищенные данные, train/test, сохраняет обученный препроцессор и шесть графиков PNG (`dpi=150`, `bbox_inches="tight"`).
- **`notebooks/project.ipynb`** — исследование: постановка задачи, аудит качества, обоснование очистки, IQR/Z-score/MAD, выбор scaler, EDA с 8 графиками и выводами. Все итоговые преобразования импортируются из `src.prep`.

## Что происходит с данными

| Показатель | До очистки | После очистки |
|---|---:|---:|
| Строк | 22 676 | 18 081 |
| Пропущенных ячеек | 0 | 0 |
| Полных дубликатов | 1835 | 0 |
| `floor > floors` | 1657 | 0 |
| `living_area + kitchen_area > area` | 1077 | 0 |
| `price / area > 1,5 млн ₽/м²` | 334 | 0 |

Как получается 18 081 строка:

- `validate` проверяет схему и значения; `fix_types` приводит счётчики к `Int64`, очищает пробелы и регистр. Нормализация названий метро превращает 547 сырых вариантов в 310 и дополнительно выявляет 17 дублей, скрытых пробелами/регистром.
- `remove_duplicates` удаляет 1852 строки (1835 точных копий + 17 после нормализации): 22 676 → 20 824.
- `handle_outliers` удаляет 2743 строки: 1502 с `floor > floors`, 956 с несогласованными площадями и 294 с удельной ценой выше 1,5 млн ₽/м² (с учётом пересечений). Остаётся 18 081 строка.
- `handle_missing` не находит пропусков; `add_features` добавляет три содержательных признака и постоянный нулевой флаг отсутствия минут.

Важные решения:

- **Пропуски.** В исходнике их нет. Удаление строк и групповая медиана в `handle_missing` предусмотрены для новых выгрузок той же структуры; на этом датасете они не срабатывают. Флаг `minutes_to_metro_missing` — константа 0, он сохранён для совместимости и не влияет на модель.
- **Выбросы.** IQR, Z-score и MAD считаются для диагностики. На сырых данных они дают 1740, 520 и 1589 срабатываний, на очищенных — 1157, 452 и 958. Оставшиеся «статистические выбросы» — это дорогие, но допустимые квартиры с удельной ценой до 1,5 млн ₽/м²; их не удаляем. Для модели с такими хвостами выбран `RobustScaler`. Цена сильно скошена (асимметрия 4,85; у `log1p(price)` — 1,03), поэтому для линейных моделей можно обучаться на логарифме цены.
- **Логические ошибки.** Строки с невозможными этажами и переполненной суммой площадей удаляются: восстановить, какое именно поле неверно, нельзя.
- **Утечки цели.** `unit_price = price / area` используется только для диагностики и в модель не входит. Новые признаки считаются без цены. `X_train`/`X_test` не содержат `price`; scaler, one-hot-кодировщик и `SimpleImputer` обучаются только на train, тест преобразуется через `transform`. Групповые медианы для пропусков минут в `handle_missing` используют только признаки (без `price`) и считаются как unsupervised-очистка до разбиения.

## Запуск

### Вариант для этой машины (окружение уже установлено)

Открыть PowerShell и выполнить:

```powershell
cd C:\Python_project
.\.venv\Scripts\python.exe src\report.py data\raw\housing_dirty.csv reports
```

Активировать окружение необязательно: команда запуска использует Python из `.venv` напрямую. Эквивалент после активации:

```powershell
.\.venv\Scripts\Activate.ps1
python src\report.py data\raw\housing_dirty.csv reports
```

Скрипт проверит число аргументов; при ошибке выведет подсказку:

```text
Использование: python src/report.py <source> <target>
Пример: python src/report.py data/raw/housing_dirty.csv reports
```

### Чистая установка на другом компьютере

Нужен Python 3.12. Из корня проекта:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\report.py data\raw\housing_dirty.csv reports
```

Основные зависимости: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `openpyxl`, `joblib`; для ноутбука — `ipykernel` (входит в `requirements.txt`). Точные протестированные версии зафиксированы в `requirements.txt`.

### Ноутбук

Открыть `notebooks/project.ipynb` в VS Code или Jupyter и выбрать интерпретатор/ядро из `.venv` (Python 3.12). В этом окружении уже зарегистрировано ядро `housing-project`. При переносе проекта в новое окружение при необходимости:

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name housing-project --display-name "Python 3 (housing-project)"
```

Ноутбук выполняется сверху вниз без ошибок; все сохранённые выводы и 8 графиков уже находятся в файле. Он использует те же функции из `src/prep.py`, поэтому менять логику в двух местах не нужно.

## Что создаёт `report.py`

- **`reports/report.xlsx`** (`openpyxl`, на всех листах `freeze_panes="A2"`):
  - `quality_before`, `quality_after` — профиль качества до/после;
  - `summary` — `groupby().agg()` по цели: общий итог, `house_type`, `renovation`, `rooms`;
  - `features` — созданные признаки с шагом и описанием;
  - дополнительно `price_pivot` — медианная цена по `house_type` × `renovation` (`pivot_table`).
- **`reports/summary.csv`** — та же сводка, `index=False`, `encoding="utf-8-sig"`.
- **`reports/cleaned_data.csv`** — 18 081 очищенная строка, 15 столбцов: цель, 10 исходных признаков и 4 созданных.
- **`reports/X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`** — разбиение 14 464 / 3617 (`test_size=0.2`, `random_state=42`). Это очищенные признаки до one-hot/масштабирования; `y` — цена в рублях.
- **`reports/preprocessor.joblib`** — обученный только на train `ColumnTransformer`; `preprocessor.transform(X_train)` даёт матрицу 14 464 × 272, `transform(X_test)` — 3617 × 272. `get_feature_names_out()` возвращает имена признаков: 10 числовых столбцов и 262 столбца one-hot (247 для метро, 2 для типа дома, 4 для ремонта, 9 для числа комнат).
- **`reports/figures/*.png`** — шесть графиков: качество до/после, распределение цены, цена по типу дома и ремонту, корреляционная матрица Спирмена, площадь vs цена.

Пример использования сохранённых артефактов:

```python
import joblib
import pandas as pd

X_train = pd.read_csv("reports/X_train.csv", encoding="utf-8-sig")
X_test = pd.read_csv("reports/X_test.csv", encoding="utf-8-sig")
y_train = pd.read_csv("reports/y_train.csv", encoding="utf-8-sig")["price"]
y_test = pd.read_csv("reports/y_test.csv", encoding="utf-8-sig")["price"]
preprocessor = joblib.load("reports/preprocessor.joblib")

X_train_ready = preprocessor.transform(X_train)
X_test_ready = preprocessor.transform(X_test)
```

## Порядок защиты (5–7 минут)

1. Показать `data/raw/housing_dirty.csv` и сказать: это весь исходный датасет, 22 676 строк и 11 нужных столбцов; ничего искусственно не добавлено.
2. Запустить из `C:\Python_project`:

   ```powershell
   .\.venv\Scripts\python.exe src\report.py data\raw\housing_dirty.csv reports
   ```

3. Показать в `reports\report.xlsx` листы `quality_before` и `quality_after`: 1835 дублей, 1657 нарушений этажности, 1077 нарушений площадей и 334 выброса по цене превращаются в 18 081 чистую строку без перечисленных проблем. Открыть `summary`, `features`, `price_pivot`.
4. Показать `notebooks\project.ipynb`: постановку задачи, сравнение IQR/Z-score/MAD, обработку и отсутствие пропусков в исходнике, выбор `RobustScaler`, 8 графиков с выводами.
5. Показать `src\prep.py`: `validate`, `fix_types`, `remove_duplicates`, `handle_missing`, `handle_outliers`, `add_features`, `clean`, `build_preprocessor`. Подчеркнуть, что код один и тот же для ноутбука и скрипта, а `fit` идёт только на `X_train`.
6. При вопросе «что дальше»: обучить регрессию (например, CatBoost/случайный лес для деревьев, линейную модель на `log1p(price)` с `RobustScaler`) и сравнить MAE/MAPE на 3617 тестовых строках; сейчас по заданию обучение не требуется.

## Ограничения

- Это полный исходный набор наблюдений из одной выгрузки, а не генеральная совокупность рынка; выводы EDA — correlation, а не причинность.
- В исходнике нет пропусков; соответствующий код готов к новым файлам, но на этом датасете не применяется по существу. Искусственно пропуски не добавлялись по условию задачи.
- В исходных признаках нет даты/времени, поэтому используется случайный train/test split, а не временное разбиение.
- Лицензия исходной выгрузки не указана; перед публикацией стоит её уточнить.
