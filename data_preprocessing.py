import pandas as pd
import numpy as np
from utils import ensure_dirs, save_json


def load_fao_csv(path="data/fao_food_price_index.csv"):
    ensure_dirs()

    try:
        # читаем файл целиком как текст
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            raw_lines = [ln.rstrip("\n") for ln in f.readlines()]
    except FileNotFoundError:
        raise FileNotFoundError(f"Файл не найден: {path}")
    except Exception as e:
        raise Exception(f"Ошибка при чтении файла: {e}")

    # ищем строку, где находится заголовок
    header_idx = None
    for i, ln in enumerate(raw_lines):
        if "Date" in ln and "Food" in ln:
            header_idx = i
            break

    # fallback: заголовок может быть просто "Date,Food Price Index,..."
    if header_idx is None:
        for i, ln in enumerate(raw_lines):
            if ln.strip().startswith("Date"):
                header_idx = i
                break

    if header_idx is None:
        raise ValueError(
            "Не удалось обнаружить строку заголовка. "
            "Проверьте CSV."
        )

    # строим DataFrame из строк начиная с заголовка
    splitted = [ln.split(",") for ln in raw_lines[header_idx:]]
    df = pd.DataFrame(splitted)

    # первая строка — заголовки
    df.columns = df.iloc[0]
    df = df.drop(df.index[0]).reset_index(drop=True)

    # оставляем только первые 7 колонок (стандарт FAO)
    df = df.iloc[:, :7]

    # корректные названия колонок
    expected = ['Date', 'Food Price Index', 'Meat', 'Dairy', 'Cereals', 'Oils', 'Sugar']
    df.columns = expected[:df.shape[1]]

    # убираем пустые строки
    df = df.dropna(how="all")

    # чистим пробелы
    df = df.map(lambda x: x.strip() if isinstance(x, str) else x)

    # --- обработка дат ---
    try:

        df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m", errors="coerce")
        if df["Date"].isna().any():
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    except Exception:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # выбрасываем строки, где дата не прочиталась
    df = df.dropna(subset=["Date"])

    # --- числовые колонки ---
    numeric_cols = expected[1:df.shape[1]]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[numeric_cols] = df[numeric_cols].ffill()

    # сортировка по дате и индекс
    df = df.sort_values("Date").reset_index(drop=True)
    df = df.set_index("Date")

    return df


def add_year_month(df):
    """Добавляет Year и Month."""
    df = df.copy()
    df["Year"] = df.index.year
    df["Month"] = df.index.month
    return df


def filter_year(df, start=None, end=None):
    """Фильтрация по диапазону лет."""
    df = add_year_month(df)
    if start is not None:
        df = df[df["Year"] >= start]
    if end is not None:
        df = df[df["Year"] <= end]
    return df


def save_cleaned(df, path="data/cleaned_fao.json"):
    """Сохраняет очищенный датасет в JSON."""
    save_json(df.reset_index().to_dict(orient="records"), path)
    print(f"Файл сохранён: {path}")
