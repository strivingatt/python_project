"""CLI-скрипт для автоматической подготовки данных и формирования отчёта."""

import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from openpyxl.utils import get_column_letter
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.prep import (
    ENGINEERED_FEATURES,
    MAX_UNIT_PRICE,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
    build_preprocessor,
    clean,
    fix_types,
    validate,
)


def _quality_profile(df):
    """Возвращает основные метрики качества таблицы в виде одной строки."""
    missing_cells = int(df.isna().sum().sum())
    return pd.DataFrame(
        [
            {
                "rows": len(df),
                "columns": df.shape[1],
                "missing_cells": missing_cells,
                "missing_share_pct": round(100 * missing_cells / (len(df) * df.shape[1]), 2),
                "duplicate_rows": int(df.duplicated().sum()),
                "floor_gt_floors": int((df["floor"] > df["floors"]).sum()),
                "area_sum_gt_area": int(
                    (df["living_area"] + df["kitchen_area"] > df["area"] + 1e-9).sum()
                ),
                "outliers_unit_price_gt_1_5m": int(
                    (df["price"] / df["area"] > MAX_UNIT_PRICE).sum()
                ),
            }
        ]
    )


def make_report(source, target):
    """Читает сырые данные, очищает их, обучает препроцессор и сохраняет отчёт."""
    target_dir = Path(target)
    target_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = target_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(source, encoding="utf-8-sig")
    raw_checked = validate(raw)
    quality_before = _quality_profile(raw_checked)

    cleaned = clean(raw)
    quality_after = _quality_profile(cleaned)
    cleaned.to_csv(target_dir / "cleaned_data.csv", index=False, encoding="utf-8-sig")

    # Сводка по цели и ключевым категориям: groupby().agg() и отдельный pivot_table.
    with_unit_price = cleaned.assign(unit_price=cleaned[TARGET] / cleaned["area"])
    aggregations = {
        "rows": ("price", "size"),
        "price_mean": ("price", "mean"),
        "price_median": ("price", "median"),
        "price_min": ("price", "min"),
        "price_max": ("price", "max"),
        "unit_price_median": ("unit_price", "median"),
    }
    overall = (
        with_unit_price.assign(group_type="all", group="all")
        .groupby(["group_type", "group"], observed=True)
        .agg(**aggregations)
        .reset_index()
    )
    summary_parts = [overall]
    for column in ["house_type", "renovation", "rooms"]:
        part = with_unit_price.groupby(column, observed=True).agg(**aggregations).reset_index()
        part = part.rename(columns={column: "group"})
        part.insert(0, "group_type", column)
        summary_parts.append(part)
    summary = pd.concat(summary_parts, ignore_index=True)
    summary["group"] = summary["group"].astype(str)
    summary["rows"] = summary["rows"].astype(int)
    value_columns = ["price_mean", "price_median", "price_min", "price_max", "unit_price_median"]
    summary[value_columns] = summary[value_columns].round(2)
    summary.to_csv(target_dir / "summary.csv", index=False, encoding="utf-8-sig")

    pivot = (
        cleaned.pivot_table(values=TARGET, index="house_type", columns="renovation", aggfunc="median")
        .round(2)
        .reset_index()
    )
    pivot.columns.name = None
    features = pd.DataFrame(
        [
            {"feature": name, "step": step, "description": description}
            for name, (step, description) in ENGINEERED_FEATURES.items()
        ]
    )
    tables = {
        "quality_before": quality_before,
        "quality_after": quality_after,
        "summary": summary,
        "features": features,
        "price_pivot": pivot,
    }
    with pd.ExcelWriter(target_dir / "report.xlsx", engine="openpyxl") as writer:
        for sheet_name, frame in tables.items():
            frame.to_excel(writer, sheet_name=sheet_name, index=False)
            worksheet = writer.sheets[sheet_name]
            worksheet.freeze_panes = "A2"
            for column_cells in worksheet.iter_cols():
                values = [len(str(cell.value)) if cell.value is not None else 0 for cell in column_cells]
                letter = get_column_letter(column_cells[0].column)
                worksheet.column_dimensions[letter].width = min(max(max(values) + 2, 12), 46)

    # Split делается до обучения преобразователей: fit только на X_train.
    X = cleaned.drop(columns=TARGET)
    y = cleaned[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)
    X_train.to_csv(target_dir / "X_train.csv", index=False, encoding="utf-8-sig")
    X_test.to_csv(target_dir / "X_test.csv", index=False, encoding="utf-8-sig")
    y_train.to_frame(name=TARGET).to_csv(
        target_dir / "y_train.csv", index=False, encoding="utf-8-sig"
    )
    y_test.to_frame(name=TARGET).to_csv(
        target_dir / "y_test.csv", index=False, encoding="utf-8-sig"
    )
    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)
    joblib.dump(preprocessor, target_dir / "preprocessor.joblib")

    # Графики автоматического отчёта.
    sns.set_theme(style="whitegrid", palette="deep")
    plt.rcParams.update({"axes.unicode_minus": False})

    issue_columns = [
        "duplicate_rows",
        "floor_gt_floors",
        "area_sum_gt_area",
        "outliers_unit_price_gt_1_5m",
        "missing_cells",
    ]
    issue_labels = [
        "Полные дубликаты",
        "Этаж > этажность",
        "Сумма площадей > общей",
        "Цена > 1,5 млн ₽/м²",
        "Пропуски (ячейки)",
    ]
    before_values = [quality_before[column].iloc[0] for column in issue_columns]
    after_values = [quality_after[column].iloc[0] for column in issue_columns]
    positions = np.arange(len(issue_labels))
    fig, ax = plt.subplots(figsize=(11, 5.5))
    before_bars = ax.bar(
        positions - 0.2, before_values, width=0.4, label="До очистки", color="#e76f51"
    )
    after_bars = ax.bar(
        positions + 0.2, after_values, width=0.4, label="После очистки", color="#2a9d8f"
    )
    ax.bar_label(before_bars, padding=3, fontsize=9)
    ax.bar_label(after_bars, padding=3, fontsize=9)
    ax.set_xticks(positions)
    ax.set_xticklabels(issue_labels, rotation=15, ha="right")
    ax.set_ylabel("Количество")
    ax.set_title("Дефекты качества до и после очистки")
    ax.legend(frameon=False)
    ax.margins(y=0.12)
    fig.savefig(figures_dir / "01_quality_before_after.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    price_millions = cleaned[TARGET] / 1_000_000
    log_prices = np.log10(cleaned[TARGET])
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(log_prices, bins=30, kde=True, color="#264653", ax=ax)
    median_price = price_millions.median()
    mean_price = price_millions.mean()
    ax.axvline(
        np.log10(cleaned[TARGET].median()),
        color="#e76f51",
        linestyle="--",
        linewidth=1.8,
        label=f"Медиана: {median_price:.2f} млн ₽",
    )
    ax.axvline(
        np.log10(cleaned[TARGET].mean()),
        color="#2a9d8f",
        linestyle=":",
        linewidth=1.8,
        label=f"Среднее: {mean_price:.2f} млн ₽",
    )
    log_ticks = np.log10(
        [
            3_000_000,
            10_000_000,
            30_000_000,
            100_000_000,
            300_000_000,
            700_000_000,
            1_000_000_000,
        ]
    )
    ax.set_xticks(log_ticks)
    ax.set_xticklabels(["3", "10", "30", "100", "300", "700", "1000"])
    ax.set_xlabel("Цена, млн ₽ (логарифмическая шкала)")
    ax.set_ylabel("Число квартир")
    ax.set_title("Распределение цены в очищенных данных (лог. шкала)")
    ax.legend(frameon=False)
    fig.savefig(figures_dir / "02_price_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    house_order = (
        cleaned.groupby("house_type")[TARGET].median().sort_values(ascending=False).index
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(
        data=cleaned,
        x="house_type",
        y=TARGET,
        order=house_order,
        hue="house_type",
        palette="Set2",
        legend=False,
        ax=ax,
    )
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _: f"{value / 1e6:.0f}"))
    ax.set_xlabel("Тип дома (house_type)")
    ax.set_ylabel("Цена, млн ₽ (лог. шкала)")
    ax.set_title("Цена в зависимости от типа дома")
    fig.savefig(figures_dir / "03_price_by_house_type.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    renovation_medians = cleaned.groupby("renovation")[TARGET].median().sort_values(ascending=False)
    renovation_counts = cleaned["renovation"].value_counts()
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(
        x=renovation_medians.values / 1_000_000,
        y=renovation_medians.index,
        hue=renovation_medians.index,
        palette="viridis",
        legend=False,
        ax=ax,
    )
    for i, (group, value) in enumerate(renovation_medians.items()):
        ax.text(
            value / 1_000_000 + 0.12,
            i,
            f"{value / 1_000_000:.2f} млн ₽ (n={renovation_counts[group]})",
            va="center",
            fontsize=9,
        )
    ax.set_xlim(0, renovation_medians.max() / 1_000_000 * 1.38)
    ax.set_xlabel("Медианная цена, млн ₽")
    ax.set_ylabel("Тип ремонта")
    ax.set_title("Медианная цена по типу ремонта")
    fig.savefig(figures_dir / "04_price_by_renovation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    correlation_columns = [
        "area",
        "living_area",
        "kitchen_area",
        "rooms",
        "floor",
        "floors",
        "minutes_to_metro",
        "floor_ratio",
        TARGET,
    ]
    correlations = cleaned[correlation_columns].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        correlations,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Корреляции Спирмена: признаки и цена")
    fig.savefig(figures_dir / "05_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.scatterplot(
        data=cleaned,
        x="area",
        y=TARGET,
        hue="house_type",
        alpha=0.65,
        s=32,
        ax=ax,
    )
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _: f"{value / 1e6:.0f}"))
    ax.set_xlabel("Общая площадь, м²")
    ax.set_ylabel("Цена, млн ₽ (лог. шкала)")
    ax.set_title("Связь общей площади и цены")
    sns.move_legend(ax, "upper left", frameon=False, title="Тип дома")
    fig.savefig(figures_dir / "06_area_vs_price.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return target_dir


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Использование: python src/report.py <source> <target>")
        print("Пример: python src/report.py data/raw/housing_dirty.csv reports")
        sys.exit(1)
    make_report(sys.argv[1], sys.argv[2])
    print(f"Отчёт сформирован: {Path(sys.argv[2]).resolve()}")
