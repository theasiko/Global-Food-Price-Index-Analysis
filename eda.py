import pandas as pd
import numpy as np
from scipy import stats
from utils import ensure_dirs, save_json


def correlation_matrix(df):
    """
    Формирует корреляционную матрицу между компонентами индекса.
    Pivot: строки — даты, столбцы — компоненты.
    """
    pivot = df.pivot_table(
        index='Date',
        columns='component',
        values='value'
    )

    corr = pivot.corr()

    save_json(corr.fillna(0).round(4).to_dict(),
              'correlation_matrix.json')

    return corr


def t_test_between_components(df_long, comp1, comp2):
    """
    t-test между двумя компонентами индекса (например, Meat vs Dairy).
    """
    a = df_long[df_long['component'] == comp1]['value'].dropna()
    b = df_long[df_long['component'] == comp2]['value'].dropna()
    if len(a) < 2 or len(b) < 2:
        return {"error": f"Недостаточно данных для сравнения {comp1} vs {comp2}"}
    stat, p = stats.ttest_ind(a, b, equal_var=False, nan_policy='omit')
    res = {
        "component_1": comp1,
        "component_2": comp2,
        "statistic": float(stat),
        "pvalue": float(p)
    }
    return res

def full_eda_report(df, out_path="eda_report.json"):
    ensure_dirs()
    report = {}

    print("=== FULL EDA REPORT STARTED ===\n")

    print("=== Basic Statistics ===")
    num_cols = [c for c in df.columns if c != "Date"]
    desc = df[num_cols].describe().T
    desc = desc.reset_index()
    desc = desc.apply(lambda s: s.map(lambda x: x.item() if hasattr(x, "item") else (str(x) if isinstance(x, (pd.Timestamp, pd.Timedelta)) else x)))
    desc_dict = desc.to_dict(orient="records")
    report["descriptive_stats"] = desc_dict
    print(desc)

    print("\n=== Missing Values ===")
    missing = df[num_cols].isna().sum().to_dict()  # Только по числовым компонентам, без даты
    report["missing_values"] = {str(k): (v.item() if hasattr(v, "item") else v) for k, v in missing.items()}
    print(missing)

    print("\n=== Outliers (IQR) ===")
    outliers = {}
    for col in num_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        mask = (df[col] < lower) | (df[col] > upper)
        outliers[str(col)] = int(mask.sum())
    print(outliers)
    report["outliers_IQR"] = outliers

    save_json(report, out_path)
    print(f"EDA-отчёт сохранён: output/{out_path}")

    print("\n=== END OF EDA REPORT ===")

