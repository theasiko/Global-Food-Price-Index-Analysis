import plotly.express as px
import plotly.graph_objects as go
from utils import ensure_dirs
import pandas as pd

def _to_long(df):
    """Преобразует wide DataFrame (Date + компоненты) в long-формат."""
    df_long = df.copy()
    if "value" in df_long.columns:
        raise RuntimeError('DataFrame уже находится в long-формате ("value" есть в columns)')
    df_long = df_long.melt(id_vars="Date", var_name="component", value_name="value")
    return df_long

# Линейный тренд
def line_trend(df_long, out_html="output/line_trend.html"):
    ensure_dirs()
    fig = px.line(
        df_long,
        x="Date",
        y="value",
        color="component",
        markers=True,
        title="Food Price Index — Trend by Component"
    )
    fig.update_layout(hovermode="x unified")
    fig.write_html(out_html, include_plotlyjs="cdn")
    return out_html

# Boxplot распределений
def boxplot_by_component(df_long, out_html="output/boxplot.html"):
    ensure_dirs()
    fig = px.box(
        df_long,
        x="component",
        y="value",
        title="Distribution of Food Price Index by Component"
    )
    fig.write_html(out_html, include_plotlyjs="cdn")
    return out_html

# Корреляционная матрица
def heatmap_corr(corr_df, out_html="output/heatmap_corr.html"):
    ensure_dirs()
    fig = go.Figure(
        data=go.Heatmap(
            z=corr_df.values,
            x=corr_df.columns,
            y=corr_df.index,
            colorbar=dict(title="Correlation")
        )
    )
    fig.update_layout(title="Correlation Matrix")
    fig.write_html(out_html, include_plotlyjs="cdn")
    return out_html

# Scatter matrix (pairplot)
def pairplot_components(df_wide, out_html="output/pairplot.html"):
    ensure_dirs()
    fig = px.scatter_matrix(
        df_wide,
        dimensions=df_wide.columns,
        title="Scatter Matrix of Components"
    )
    fig.update_traces(diagonal_visible=True)
    fig.write_html(out_html, include_plotlyjs="cdn")
    return out_html

# Сезонность 
def seasonality_plot(df_wide, out_html="output/seasonality.html"):
    ensure_dirs()
    temp = df_wide.copy()
    if not "year" in temp.columns or not "month" in temp.columns:
        temp["year"] = pd.to_datetime(temp.index).year
        temp["month"] = pd.to_datetime(temp.index).month
    monthly = temp.groupby("month").mean().reset_index()
    fig = px.line(
        monthly,
        x="month",
        y=monthly.columns[1:],  # все компоненты (кроме 'month')
        markers=True,
        title="Seasonality (Mean by Month)"
    )
    fig.write_html(out_html, include_plotlyjs="cdn")
    return out_html
