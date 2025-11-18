import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX

def forecast_sarima(df, component="Food Price Index", periods=24):
    print("=== FORECASTING BLOCK STARTED ===")
    print(f"Target variable: {component}")
    print(f"Forecast horizon: {periods} months\n")

    # Проверим наличие столбца
    if component not in df.columns:
        print(f"Компонента {component} не найдена в данных!")
        return None

    # SERIE
    series = df.set_index("Date")[component].copy()
    series = series.sort_index()
    series = series.asfreq("MS")   # ensures Month Start freq

    print("=== Last 5 historical observations ===")
    print(series.tail())

    # FIT SARIMA
    print("\n=== Fitting SARIMA model (1,1,1)(1,1,1,12) ===")
    model = SARIMAX(
        series,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    results = model.fit(disp=False)
    print("Model fitted successfully.\n")

    # FORECAST
    print("=== Generating forecast ===")
    forecast = results.get_forecast(steps=periods)
    pred = forecast.predicted_mean
    conf_int = forecast.conf_int()

    print("\n=== Forecasted values (first 10) ===")
    print(pred.head(10))

    # PLOT
    print("\n=== Plotting Forecast ===")
    plt.figure(figsize=(12, 5))
    plt.plot(series, label="Historical", linewidth=2)
    plt.plot(pred, label="Forecast", linewidth=2)
    plt.fill_between(
        conf_int.index,
        conf_int.iloc[:, 0],
        conf_int.iloc[:, 1],
        alpha=0.3,
        label="Confidence Interval"
    )
    plt.title(f"{component} – SARIMA Forecast")
    plt.xlabel("Year")
    plt.ylabel(component)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    print("\n=== FORECASTING COMPLETE ===")
    return pred
