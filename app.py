
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

st.set_page_config(page_title="Climate Analytics", page_icon="🌦️", layout="wide")

st.markdown("""
<style>
.stApp {
    background-color: #f3f7fa;
}
[data-testid="stMainBlockContainer"] {
    max-width: 100%;
    width: 100%;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    padding-left: 3rem;
    padding-right: 3rem;
    max-width: 100%;
    width: 100%;
}
.hero {
    background: linear-gradient(120deg, #102a43, #176b70);
    padding: 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}
.hero h1 {
    color: white;
    font-size: 34px;
    margin-bottom: 5px;
}
.hero p {
    color: #d5e9ed;
    font-size: 16px;
}
.metric-card {
    background: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #e1eaf0;
    box-shadow: 0 3px 12px rgba(20,50,70,0.05);
}
.metric-label {
    color: #64748b;
    font-size: 14px;
}
.metric-value {
    color: #12344d;
    font-size: 27px;
    font-weight: 700;
}
.metric-icon {
    font-size: 23px;
}
.section-title {
    color: #12344d;
    font-size: 22px;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 12px;
}
.alert-card {
    background: #fff4e5;
    border-left: 5px solid #f59e0b;
    padding: 15px;
    border-radius: 9px;
    margin-bottom: 10px;
    color: #754c12;
}
.normal-card {
    background: #e8f5ed;
    border-left: 5px solid #22a06b;
    padding: 15px;
    border-radius: 9px;
    color: #17623e;
}
div[data-testid="stDataFrame"] {
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_and_cluster(k):
    file_path = Path(__file__).parent / "india_2000_2024_daily_weather.csv.xlsx"

    df = pd.read_excel(file_path)
    df["date"] = pd.to_datetime(df["date"])

    df["avg_temperature"] = (
        df["temperature_2m_max"] + df["temperature_2m_min"]
    ) / 2

    df["temperature_range"] = (
        df["temperature_2m_max"] - df["temperature_2m_min"]
    )

    features = df[[
        "avg_temperature",
        "temperature_range",
        "precipitation_sum",
        "wind_speed_10m_max"
    ]]

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    df["Cluster"] = kmeans.fit_predict(scaled_features)

    return df


try:
    st.sidebar.title("⚙️ Dashboard Controls")
    st.sidebar.markdown("Customize your clustering analysis.")

    k = st.sidebar.slider("Select Number of Clusters", 2, 5, 3)

    df = load_and_cluster(k)

except FileNotFoundError:
    st.error("Dataset file not found. Please keep the Excel file in the same folder as app.py.")
    st.stop()

except Exception as e:
    st.error(f"Unable to load or process the dataset: {e}")
    st.stop()


st.markdown("""
<div class="hero">
    <h1>🌦️ Climate Pattern Clustering</h1>
    <p>Climate intelligence dashboard | Discover weather patterns and identify unusual climate conditions.</p>
</div>
""", unsafe_allow_html=True)


st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Dataset Information")
st.sidebar.write(f"Total observations: {len(df):,}")
st.sidebar.write(f"Cities: {df['city'].nunique()}")
st.sidebar.write("Climate features: 4")
st.sidebar.write("Algorithm: K-Means")

selected_city = st.sidebar.selectbox(
    "Select City",
    ["All Cities"] + sorted(df["city"].unique().tolist())
)

if selected_city == "All Cities":
    display_df = df.copy()
else:
    display_df = df[df["city"] == selected_city].copy()


cluster_colors = [
    "#0D9488", "#F59E0B", "#6366F1",
    "#EC4899", "#16A34A"
]

color_map = {
    str(i): cluster_colors[i] for i in range(k)
}


st.markdown('<div class="section-title">📌 Climate Overview</div>', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)

metrics = [
    (c1, "🌡️", "Average Temperature", f"{display_df['avg_temperature'].mean():.1f} °C"),
    (c2, "🌧️", "Average Precipitation", f"{display_df['precipitation_sum'].mean():.1f} mm"),
    (c3, "💨", "Average Wind Speed", f"{display_df['wind_speed_10m_max'].mean():.1f} km/h"),
    (c4, "🧩", "Total Clusters", str(k))
]

for col, icon, label, value in metrics:
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">{icon}</div>
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """, unsafe_allow_html=True)


st.markdown('<div class="section-title">📈 Climate Data Analysis</div>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "🌍 Cluster Visualization",
    "📊 Cluster Distribution",
    "📋 Dataset Explorer"
])


with tab1:
    st.markdown("#### Average Temperature vs Precipitation")

    plot_df = display_df.sample(
        min(6000, len(display_df)),
        random_state=42
    )

    fig = px.scatter(
        plot_df,
        x="avg_temperature",
        y="precipitation_sum",
        color=plot_df["Cluster"].astype(str),
        size="wind_speed_10m_max",
        hover_data=["city", "date", "temperature_range"],
        color_discrete_map=color_map,
        labels={
            "color": "Climate Cluster",
            "avg_temperature": "Average Temperature (°C)",
            "precipitation_sum": "Precipitation (mm)",
            "wind_speed_10m_max": "Maximum Wind Speed (km/h)"
        },
        title="Climate Patterns Across Clusters"
    )

    fig.update_traces(
        marker=dict(opacity=0.7, line=dict(width=0.5, color="white"))
    )

    fig.update_layout(
        template="plotly_white",
        height=500,
        title_font_size=20,
        legend_title="Cluster",
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=20, r=20, t=60, b=20)
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Temperature Range vs Wind Speed")

    fig2 = px.scatter(
        plot_df,
        x="temperature_range",
        y="wind_speed_10m_max",
        color=plot_df["Cluster"].astype(str),
        hover_data=["city", "date"],
        color_discrete_map=color_map,
        labels={
            "color": "Climate Cluster",
            "temperature_range": "Temperature Range (°C)",
            "wind_speed_10m_max": "Maximum Wind Speed (km/h)"
        },
        title="Temperature Variation vs Wind Speed"
    )

    fig2.update_layout(
        template="plotly_white",
        height=400
    )

    st.plotly_chart(fig2, use_container_width=True)


with tab2:
    counts = display_df["Cluster"].value_counts().sort_index().reset_index()
    counts.columns = ["Cluster", "Observations"]
    counts["Cluster"] = counts["Cluster"].astype(str)

    fig3 = px.bar(
        counts,
        x="Cluster",
        y="Observations",
        color="Cluster",
        text="Observations",
        color_discrete_map=color_map,
        title="Number of Observations in Each Cluster"
    )

    fig3.update_traces(textposition="outside")

    fig3.update_layout(
        template="plotly_white",
        height=400,
        showlegend=False,
        xaxis_title="Climate Cluster",
        yaxis_title="Number of Observations"
    )

    st.plotly_chart(fig3, use_container_width=True)

    profiles = display_df.groupby("Cluster")[[
        "avg_temperature",
        "temperature_range",
        "precipitation_sum",
        "wind_speed_10m_max"
    ]].mean().round(2)

    profiles.columns = [
        "Average Temperature (°C)",
        "Temperature Range (°C)",
        "Precipitation (mm)",
        "Maximum Wind Speed (km/h)"
    ]

    st.markdown("#### Average Climate Conditions by Cluster")
    st.dataframe(profiles, use_container_width=True)

    city_cluster = pd.crosstab(
        display_df["city"],
        display_df["Cluster"],
        normalize="index"
    ) * 100

    city_cluster = city_cluster.reset_index().melt(
        id_vars="city",
        var_name="Cluster",
        value_name="Percentage"
    )

    city_cluster["Cluster"] = city_cluster["Cluster"].astype(str)

    fig4 = px.bar(
        city_cluster,
        x="city",
        y="Percentage",
        color="Cluster",
        barmode="stack",
        color_discrete_map=color_map,
        title="Cluster Distribution Across Cities",
        labels={
            "city": "City",
            "Percentage": "Percentage (%)",
            "Cluster": "Climate Cluster"
        }
    )

    fig4.update_layout(
        template="plotly_white",
        height=450,
        yaxis_range=[0, 100]
    )

    st.plotly_chart(fig4, use_container_width=True)


with tab3:
    st.markdown("#### Explore Climate Records")

    selected_cluster = st.selectbox(
        "Filter by Cluster",
        ["All"] + list(range(k))
    )

    if selected_cluster == "All":
        filtered_df = display_df
    else:
        filtered_df = display_df[
            display_df["Cluster"] == selected_cluster
        ]

    st.write(f"Showing {len(filtered_df):,} records")

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ Download Climate Data",
        filtered_df.to_csv(index=False).encode("utf-8"),
        "climate_clusters.csv",
        "text/csv"
    )


st.markdown(
    '<div class="section-title">⚠️ Climate Pattern Highlights</div>',
    unsafe_allow_html=True
)

profiles = display_df.groupby("Cluster")[[
    "avg_temperature",
    "precipitation_sum",
    "wind_speed_10m_max"
]].mean()

if len(profiles) > 0:
    highest_rain = profiles["precipitation_sum"].idxmax()
    highest_temp = profiles["avg_temperature"].idxmax()
    highest_wind = profiles["wind_speed_10m_max"].idxmax()

    st.markdown(f"""
    <div class="alert-card">
        <b>🌧️ Highest Average Precipitation</b><br>
        Cluster {highest_rain} has the highest average daily precipitation:
        {profiles.loc[highest_rain, 'precipitation_sum']:.2f} mm.
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="alert-card">
        <b>🌡️ Highest Average Temperature</b><br>
        Cluster {highest_temp} has the highest average temperature:
        {profiles.loc[highest_temp, 'avg_temperature']:.2f} °C.
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="alert-card">
        <b>💨 Highest Average Wind Speed</b><br>
        Cluster {highest_wind} has the highest average maximum wind speed:
        {profiles.loc[highest_wind, 'wind_speed_10m_max']:.2f} km/h.
    </div>
    """, unsafe_allow_html=True)

st.caption(
    "These highlights describe average cluster characteristics; "
    "they are not official weather warnings."
)

st.markdown("---")

st.caption(
    "Climate Pattern Clustering Dashboard | Developed using Python, "
    "Streamlit, Pandas, Scikit-learn and Plotly."
)

st.caption(
    "Dataset: Daily weather observations from 10 Indian cities, 2000–2024."
)
