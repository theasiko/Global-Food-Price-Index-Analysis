import streamlit as st
import pandas as pd
from data_preprocessing import load_fao_csv
from viz import (
    _to_long,
    line_trend,
    boxplot_by_component,
    heatmap_corr,
    pairplot_components,
    seasonality_plot
)
from forecasting import forecast_sarima
import os

st.set_page_config(page_title="Global Food Price Index Dashboard", layout="wide")

st.title("FAO Food Price Index Dashboard")

@st.cache_data
def load_data(path="data/fao_food_price_index.csv"):
    df = load_fao_csv(path)
    df = df.reset_index()  # Date as column
    return df

st.sidebar.header("Фильтрация")

df_raw = load_data()
df_long = _to_long(df_raw)

# Фильтр по году
years = sorted(pd.to_datetime(df_raw["Date"]).dt.year.unique())
year = st.sidebar.selectbox("Выбрать год (или весь датасет)", options=[None]+years)
if year is not None:
    df_raw = df_raw[pd.to_datetime(df_raw["Date"]).dt.year == year]
    df_long = df_long[df_long["Date"].dt.year == year]

# Фильтр по компонентам
components = [c for c in df_raw.columns if c not in ["Date", "Year"]]
chosen_components = st.sidebar.multiselect(
    "Выбрать компоненты", components, default=components
)

if chosen_components:
    df_raw = df_raw[["Date"] + chosen_components]
    df_long = df_long[df_long["component"].isin(chosen_components)]

st.subheader("Данные")
st.dataframe(df_raw.head(30))

st.header("Визуализация динамики")
if st.button("Показать линейный тренд"):
    file = line_trend(df_long, out_html="st_line_trend.html")
    st.components.v1.html(open(file, 'r').read(), height=500, scrolling=True)

if st.button("Показать boxplot"):
    file = boxplot_by_component(df_long, out_html="st_boxplot.html")
    st.components.v1.html(open(file, 'r').read(), height=500, scrolling=True)

if st.button("Показать heatmap корреляций"):
    # pivot wide
    pivot_df = df_long.pivot_table(index="Date", columns="component", values="value")
    corr = pivot_df.corr()
    file = heatmap_corr(corr, out_html="st_heatmap.html")
    st.components.v1.html(open(file, 'r').read(), height=500, scrolling=True)

if st.button("Показать scatter matrix (pairplot)"):
    pivot_df = df_long.pivot_table(index="Date", columns="component", values="value")
    file = pairplot_components(pivot_df, out_html="st_pairplot.html")
    st.components.v1.html(open(file, 'r').read(), height=500, scrolling=True)

if st.button("Показать сезонность"):
    pivot_df = df_long.pivot_table(index="Date", columns="component", values="value")
    file = seasonality_plot(pivot_df, out_html="st_seasonality.html")
    st.components.v1.html(open(file, 'r').read(), height=500, scrolling=True)

# -- FORECAST --
st.header("SARIMA Forecast")
comp_for_forecast = st.selectbox(
    "Выберите компоненту для прогноза", options=components, index=0)
periods = st.slider("Прогноз на X месяцев:", min_value=3, max_value=36, value=18, step=3)
if st.button("Построить прогноз SARIMA"):
    st.info(f"Запуск прогноза SARIMA для {comp_for_forecast} на {periods} месяцев.")
    forecast = forecast_sarima(df_raw, component=comp_for_forecast, periods=periods)
    if forecast is not None:
        st.write("Прогноз SARIMA (первые значения):")
        st.write(forecast.head(10))

st.markdown("---")
st.markdown("Global Food Price Index Analysis")
