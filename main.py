import pandas as pd
import metpy as mp
import xarray as xr
import csv
import numpy as np
import math
import plotly.express as px
import plotly.graph_objects as go

df = pd.read_csv("Soundings/Oakland_20261211.csv")

# in the 3D space, we use spherical coordinates: radius is wind speed, angle is the direction, z is the pressure height
# r, theta, z
# x = rcos(theta), y = rsin(theta), z = z
# instead, lets just use u = -s*sin(theta) and v = -s*cos(theta)
fundamental_pressure_heights = [1000, 950, 925, 850, 800, 750, 700, 500, 400, 300, 250, 200]
df_pressure_heights = df.reindex(fundamental_pressure_heights)

wind_direction = np.deg2rad(df_pressure_heights["wind direction_degree"])
wind_speeds = df_pressure_heights["wind speed_m/s"]

df_data = pd.DataFrame({
    "u": -wind_speeds * np.sin(wind_direction),
    "v": -wind_speeds * np.cos(wind_direction),
}, index=df_pressure_heights.index)

layer_colors = {
    ""
}

def CAPE():
    return

def geopotential_height(p):
    return -8 * np.log(p/1000)

fig = go.Figure(data=[go.Scatter3d(
            x=df_data["u"], 
            y=df_data["v"], 
            z=fundamental_pressure_heights, 
            mode="lines+markers+text", 
            text=[f"{p} mb" for p in df_pressure_heights],
            textposition="top center",
            line=dict(width=5),
            marker=dict(size=6),)])

fig.update_layout(
    scene=dict(
        xaxis_title="U Wind Component",
        yaxis_title="V Wind Component",
        zaxis_title="Pressure",
        zaxis=dict(autorange="reversed"),
    )
)

fig.show()
