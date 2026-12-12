import pandas as pd
import metpy.calc as mc
import metpy.constants as constants
from metpy.units import units
import xarray as xr
import csv
import numpy as np
import math
import plotly.express as px
import plotly.graph_objects as go

df = pd.read_csv("Soundings/Amarillo_00z_12062026.csv")

# in the 3D space, we use spherical coordinates: radius is wind speed, angle is the direction, z is the pressure height
# r, theta, z
# x = rcos(theta), y = rsin(theta), z = z
# instead, lets just use u = -s*sin(theta) and v = -s*cos(theta)
fundamental_pressure_heights = [1000, 975, 950, 925, 875, 850, 825, 800, 775, 750, 725, 700, 600, 500, 400, 300, 250, 200, 150, 100]
df_unique = df.drop_duplicates(subset=["pressure_hPa"], keep="first").copy()

p_top = df["pressure_hPa"].min()
p_surf = df["pressure_hPa"].max()

active_levels = [p for p in fundamental_pressure_heights if p_top <= p <= p_surf]

# remove duplicates, since not every sounding has 1000mb or 900mb as the surface, sometimes...
df_unique = df_unique.sort_values("pressure_hPa", ascending=False)
df_indexed = df_unique.set_index("pressure_hPa")
df_pressure_heights = df_indexed.reindex(active_levels).dropna(
    subset=["wind speed_m/s", "wind direction_degree"]
)

levels = df_pressure_heights.index.to_numpy()
wind_direction = np.deg2rad(df_pressure_heights["wind direction_degree"])
wind_speeds = df_pressure_heights["wind speed_m/s"]

env_vals = pd.Series({
    "Temperature (C)": df["temperature_C"], 
    "Dewpoint (C)": df["dew point temperature_C"], 
    "Pressure (hPa)": df["pressure_hPa"],
    },
    index = ["Temperature (C)", "Dewpoint (C)", "Pressure (hPa)"]
    )

p_0 = df["pressure_hPa"].iloc[0] * units.hPa
t_0 = df["temperature_C"].iloc[0] * units.degC
td_0 = df["dew point temperature_C"].iloc[0] * units.degC

lcl_p, lcl_t = mc.lcl(p_0, t_0, td_0)

p_ver = df["pressure_hPa"].to_numpy() * units.hPa
t_ver = df["temperature_C"].to_numpy() * units.degC
td_ver = df["dew point temperature_C"].to_numpy() * units.degC

lfc_p, lfc_t = mc.lfc(p_ver, t_ver, td_ver)

df_data = pd.DataFrame({
    "u": -(wind_speeds * np.sin(wind_direction)),
    "v": -(wind_speeds * np.cos(wind_direction)),
}, index=df_pressure_heights.index)

layer_colors = {
    "0-1km": "#f0324c",
    "1-2km": "#5797ff",
    "2-3km": "#e3c100",
    "3-6km": "#4ec940",
    "6-8km": "#000361",
    "8-13km": "#8f00b3",
    "13-20km": "#29031e"
}

def geopotential_height(p):
    return -8 * np.log(p/1000)

u = -(wind_speeds * np.sin(wind_direction))
v = -(wind_speeds * np.cos(wind_direction))

z_km = -8.0 * np.log(levels / 1000.0)
# Or using MetPy standard atmosphere height in km:
# z_km = mc.pressure_to_height_std(levels * units.hPa).to("km").magnitude

bins = [0, 1, 2, 3, 6, 8, 13, 20]
labels = ["0-1km", "1-2km", "2-3km", "3-6km", "6-8km", "8-13km", "13-20km"]

# Classify each segment by its midpoint height in km
z_mid = 0.5 * (z_km[:-1] + z_km[1:])
seg_layers = pd.cut(z_mid, bins=bins, labels=labels, include_lowest=True).astype(str)

fig = go.Figure()
shown_layers = set()

for i in range(len(levels) - 1):
    layer = seg_layers[i]
    color = layer_colors.get(layer, "grey")
    show_legend = layer not in shown_layers
    shown_layers.add(layer)

    seg_text = [f"{levels[i]} mb", f"{levels[i + 1]} mb"] if i == 0 else ["", f"{levels[i + 1]} mb"]

    fig.add_trace(
        go.Scatter3d(
            x=[u[i], u[i + 1]],
            y=[v[i], v[i + 1]],
            z=[levels[i], levels[i + 1]],
            mode="lines+markers+text",
            name=layer,
            legendgroup=layer,
            showlegend=show_legend,
            text=seg_text,
            textposition="top center",
            customdata=[
                f"{levels[i]} mb ({z_km[i]:.1f} km)",
                f"{levels[i + 1]} mb ({z_km[i + 1]:.1f} km)",
            ],
            hovertemplate=(
                "%{customdata}<br>"
                "u: %{x:.1f} m/s<br>"
                "v: %{y:.1f} m/s<extra></extra>"
            ),
            line=dict(color=color, width=5),
            marker=dict(size=6, color=color),
        )
    )

fig.update_layout(
    title="Amarillo 00z Hodograph Sounding - 12/06/2026",
    scene=dict(
        xaxis_title="U Wind Component",
        yaxis_title="V Wind Component",
        zaxis_title="Pressure",
        zaxis=dict(autorange="reversed"),
    ),
)

fig.show()
