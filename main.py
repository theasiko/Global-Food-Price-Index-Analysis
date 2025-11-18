# main.py
"""
Запуск: python main.py
"""

import os
import pandas as pd
from utils import ensure_dirs, save_json
from data_preprocessing import load_fao_csv, filter_year, save_cleaned
from eda import full_eda_report, correlation_matrix, t_test_between_components
from viz import (
    _to_long,
    line_trend,
    boxplot_by_component,
    heatmap_corr,
    pairplot_components,
    seasonality_plot
)
from forecasting import forecast_sarima

def print_menu():
    print("\n==============================================")
    print("  PROJECT: Global Food Price Index — Главное меню")
    print("==============================================")
    print("1 — Загрузить и показать информацию о датасете")
    print("2 — Выполнить EDA (описательная статистика, пропуски, выбросы)")
    print("3 — Построить визуализации")
    print("4 — Анализ корреляций")
    print("5 — Модель (ARIMA)")
    print("6 — Фильтрация по годам и компонентам")
    print("7 — Запустить Streamlit дашборд")
    print("8 — Провести t-test между компонентами")
    print("0 — Выход")
    print("==============================================")

def safe_input(prompt: str) -> str:
    try:
        return input(prompt)
    except (EOFError, KeyboardInterrupt):
        print("\nВвод прерван пользователем. Возврат в меню.")
        return ""

def load_and_prepare(path="data/fao_food_price_index.csv"):
    ensure_dirs()
    try:
        df_raw = load_fao_csv(path)
    except Exception as e:
        print("Ошибка при загрузке:", e)
        return None, None
    df_raw = df_raw.reset_index()  # Получаем колонку "Date"
    df_long = _to_long(df_raw)     # wide → long для визуалок
    return df_raw, df_long

def show_dataset_info(df_raw):
    print("\n--- Информация о датасете ---")
    print(f"Строк: {len(df_raw)}")
    print("Столбцы:", list(df_raw.columns))
    print(df_raw.head())
    print("\nТипы колонок:")
    print(df_raw.dtypes)

def ask_components(all_components):
    print("Доступные компоненты:", ", ".join(all_components))
    s = safe_input("Введите компоненты через запятую (или пусто для всех): ").strip()
    if s == "":
        return all_components
    chosen = [x.strip() for x in s.split(",") if x.strip()]
    valid = [c for c in chosen if c in all_components]
    if not valid:
        print("Не распознано — используем все компоненты.")
        return all_components
    return valid

def generate_visualizations(df_long, out_dir="output"):
    if df_long is None:
        print("Данные отсутствуют.")
        return

    all_components = sorted(df_long["component"].unique())
    components = ask_components(all_components)
    filtered_long = df_long[df_long["component"].isin(components)]

    print("\nПостроение линейного тренда...")
    path_line = os.path.join(out_dir, "line_trend_components.html")
    line_trend(filtered_long, out_html=path_line)
    print("Линейный тренд сохранён:", path_line)

    print("\nПостроение boxplot...")
    path_box = os.path.join(out_dir, "boxplot_components.html")
    boxplot_by_component(filtered_long, out_html=path_box)
    print("Boxplot сохранён:", path_box)

    print("\nПостроение heatmap корреляций...")
    corr = correlation_matrix(filtered_long)
    corr_sel = corr.loc[components, components]
    path_heat = os.path.join(out_dir, "heatmap_components.html")
    heatmap_corr(corr_sel, out_html=path_heat)
    print("Heatmap сохранён:", path_heat)

    print("\nПостроение scatter matrix (pairplot)...")
    pivot_df = filtered_long.pivot_table(index="Date", columns="component", values="value")
    path_pair = os.path.join(out_dir, "pairplot_components.html")
    pairplot_components(pivot_df, out_html=path_pair)
    print("Pairplot сохранён:", path_pair)

    print("\nПостроение сезонности...")
    orig_wide = filtered_long.pivot_table(index="Date", columns="component", values="value")
    seasonality_plot(orig_wide, out_html=os.path.join(out_dir, "seasonality.html"))
    print("Сезонность сохранёна:", os.path.join(out_dir, "seasonality.html"))

def filter_fao_data(df_raw):
    """
    Фильтрация по году + компонентам для FAO Food Price Index Data.
    """
    df = df_raw.copy()
    if "Date" in df.columns:
        df["Year"] = pd.to_datetime(df["Date"]).dt.year
        years = sorted(df["Year"].unique())
        print("\nДоступные годы:", ", ".join(map(str, years)))
        s_year = safe_input("Введите год (или Enter для всех): ").strip()
        if s_year:
            try:
                year = int(s_year)
                df = df[df["Year"] == year]
            except ValueError:
                print("Некорректный ввод года — фильтр не применён.")
    value_cols = [c for c in df.columns if c not in ["Date", "Year"]]
    print("\nДоступные компоненты:", ", ".join(value_cols))
    s_comp = safe_input("Введите компоненты через запятую (или Enter для всех): ").strip()
    if s_comp:
        chosen = [x.strip() for x in s_comp.split(",") if x.strip() in value_cols]
        if chosen:
            df = df[["Date", "Year"] + chosen]
        else:
            print("Компоненты не распознаны — выбраны все.")
    df_long = _to_long(df)
    print(f"\nРезультат фильтрации: {len(df)} строк, {len(df_long)} лонг-строк.")
    return df, df_long

def choose_dataset(raw, long, raw_filtered, long_filtered):
    if raw_filtered is not None and long_filtered is not None:
        choice = safe_input("Работать с (1) исходным или (2) фильтрованным датасетом? (Enter = 1): ").strip()
        if choice == "2":
            return raw_filtered, long_filtered
    return raw, long

def main():
    ensure_dirs()
    df_raw, df_long = None, None         # исходные данные
    df_filtered, df_long_filtered = None, None # фильтрация

    while True:
        print_menu()
        choice = safe_input("Введите номер операции: ").strip()

        if choice == "":
            continue

        if choice == "1":
            df_raw, df_long = load_and_prepare()
            df_filtered, df_long_filtered = None, None  # сбрасываем фильтрацию
            if df_raw is not None:
                show_dataset_info(df_raw)

        elif choice == "2":
            if df_raw is None:
                print("Сначала загрузите данные (пункт 1).")
                continue
            raw, long = choose_dataset(df_raw, df_long, df_filtered, df_long_filtered)
            full_eda_report(raw)

        elif choice == "3":
            if df_long is None:
                print("Сначала загрузите данные (пункт 1).")
                continue
            _, long = choose_dataset(df_raw, df_long, df_filtered, df_long_filtered)
            generate_visualizations(long)

        elif choice == "4":
            if df_long is None:
                print("Сначала загрузите данные (пункт 1).")
                continue
            _, long = choose_dataset(df_raw, df_long, df_filtered, df_long_filtered)
            print("\nКорреляционная матрица:")
            corr = correlation_matrix(long)
            print(corr)

        elif choice == "5":
            if df_raw is None:
                print("Сначала загрузите данные (пункт 1).")
                continue
            raw, long = choose_dataset(df_raw, df_long, df_filtered, df_long_filtered)
            all_components = [c for c in raw.columns if c not in ["Date", "Year"]]
            print("Доступные компоненты для прогноза:", ", ".join(all_components))
            comp = safe_input("Выберите компоненту для прогноза (по умолчанию — Food Price Index): ").strip()
            if comp == "":
                comp = "Food Price Index"
            if comp not in all_components:
                print("Не распознано. Выбран Food Price Index.")
                comp = "Food Price Index"
            print("\n— SARIMA прогноз —")
            forecast_sarima(raw, component=comp, periods=24)

        elif choice == "6":
            if df_raw is None:
                print("Сначала загрузите данные (пункт 1).")
                continue
            df_filtered, df_long_filtered = filter_fao_data(df_raw)
            show_dataset_info(df_filtered)

        elif choice == "7":
            print("Запуск Streamlit дашборда. Открой http://localhost:8501 в браузере.")
            import subprocess
            subprocess.Popen(["streamlit", "run", "dashboard_streamlit.py"])

        elif choice == "8":
            if df_long is None:
                print("Сначала загрузите данные (пункт 1).")
                continue
            comps = sorted(df_long['component'].unique())
            print("Доступные компоненты для t-test:", ", ".join(comps))
            c1 = safe_input("Введите первую компоненту для t-test: ").strip()
            c2 = safe_input("Введите вторую компоненту для t-test: ").strip()
            if c1 not in comps or c2 not in comps:
                print("Одна или обе компоненты введены неверно. Операция прервана.")
                continue
            res = t_test_between_components(df_long, c1, c2)
            if "error" in res:
                print("Ошибка:", res["error"])
            else:
                print(f"\nt-test между {c1} и {c2}:")
                print("Статистика:", res["statistic"])
                print("p-value:", res["pvalue"])
                if res["pvalue"] < 0.05:
                    print("Различия статистически значимы (p<0.05).")
                else:
                    print("Статистических различий не обнаружено (p≥0.05).")


        elif choice == "0":
            print("Завершение работы.")
            break

        else:
            print("Неверный выбор.")

if __name__ == "__main__":
    main()
