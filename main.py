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

df = pd.read_csv("Soundings/Birmingham_00z_20110428.csv")

# in the 3D space, we use spherical coordinates: radius is wind speed, angle is the direction, z is the pressure height
# r, theta, z
# x = rcos(theta), y = rsin(theta), z = z
# instead, lets just use u = -s*sin(theta) and v = -s*cos(theta)
fundamental_pressure_heights = [
    1000, 975, 950, 925, 900, 875, 850, 825, 800, 775, 750, 725, 700,
    650, 600, 550, 500, 450, 400, 350, 300, 250, 200, 150, 100
]
df_unique = df.drop_duplicates(subset=["pressure_hPa"], keep="first").copy()
for col in ["pressure_hPa", "wind speed_m/s", "wind direction_degree", "geopotential height_m"]:
    if df_unique[col].dtype == object or pd.api.types.is_string_dtype(df_unique[col]):
        df_unique[col] = df_unique[col].astype(str).str.strip().replace("", np.nan) # type: ignore
    df_unique[col] = pd.to_numeric(df_unique[col], errors="coerce")

p_top = df["pressure_hPa"].min()
p_surf = df["pressure_hPa"].max()
active_levels = [p for p in fundamental_pressure_heights if p_top <= p <= p_surf]

src = df_unique.dropna(subset=["pressure_hPa", "wind speed_m/s", "wind direction_degree", "geopotential height_m"]).sort_values("pressure_hPa")

# remove duplicates, since not every sounding has 1000mb or 900mb as the surface, sometimes...
spd = src["wind speed_m/s"].to_numpy(dtype=float)
wind_dir = src["wind direction_degree"].to_numpy(dtype=float)
ang = np.deg2rad(wind_dir)
height_m = src["geopotential height_m"].to_numpy()
u_src, v_src = -spd * np.sin(ang), -spd * np.cos(ang)

u = np.interp(active_levels, src["pressure_hPa"], u_src)
v = np.interp(active_levels, src["pressure_hPa"], v_src)

levels = np.array(active_levels)
wind_speeds = np.hypot(u, v)
wind_direction = np.arctan2(-u, -v) % (2 * np.pi)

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

wind_prof = (
    df_unique.dropna(subset=["pressure_hPa", "wind speed_m/s", "wind direction_degree", "geopotential height_m"])
    .sort_values("pressure_hPa", ascending=False)
    .drop_duplicates(subset=["geopotential height_m"], keep="first")
)

p_w = wind_prof["pressure_hPa"].to_numpy() * units.hPa
h_ms = wind_prof["geopotential height_m"].to_numpy() * units.meters
h_w = h_ms - h_ms[0]
u_w, v_w = mc.wind_components(
    wind_prof["wind speed_m/s"].to_numpy(dtype=float) * units("m/s"),
    wind_prof["wind direction_degree"].to_numpy(dtype=float) * units.degree,
)

right_mover = None
left_mover = None
wind_mean = None

max_h_agl = h_w.max()
if max_h_agl < 6000 * units.meters:
    zero_vec = np.array([0.0, 0.0]) * units("m/s")
    right_mover = zero_vec
    left_mover = zero_vec
    wind_mean = zero_vec
else:
    right_mover, left_mover, wind_mean = mc.bunkers_storm_motion(p_w, u_w, v_w, h_w)

layer_colors = {
    "0-1km": "#ff0022",
    "1-2km": "#1a72ff",
    "2-3km": "#ffe23c",
    "3-6km": "#44cb4d",
    "6-8km": "#2A1CC4",
    "8-13km": "#b51adc",
    "13-20km": "#FF8800"
}

def geopotential_height(p):
    return -8 * np.log(p/1000)

z_km = -8.5 * np.log(levels / 1000.0)
# Or using MetPy standard atmosphere height in km:
# z_km = mc.pressure_to_height_std(levels * units.hPa).to("km").magnitude

bins = [0, 1, 2, 3, 6, 8, 13, 20]
labels = ["0-1km", "1-2km", "2-3km", "3-6km", "6-8km", "8-13km", "13-20km"]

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

u_rm = right_mover[0].to("m/s").magnitude
v_rm = right_mover[1].to("m/s").magnitude

fig.add_trace(
    go.Scatter3d(
        x=[u_rm],
        y=[v_rm],
        z=[p_w[0]],
        mode="lines+markers",
        marker=dict(
            color="#D68EDA",
            symbol='diamond',
            size=10,
        ),
        text="RM",
        hovertemplate=(
            # "%{customdata}<br>"
            "Height: %{z:.1f} mb<br>"
            "u: %{x:.1f} m/s<br>"
            "v: %{y:.1f} m/s<extra></extra>"
        ),
        name='RM',
        opacity=0.75,
    )
)

fig.add_trace(
    go.Scatter3d(
        x=[u_rm, u_rm],
        y=[v_rm, v_rm],
        z=[p_w[0], p_w[-1]],
        mode="lines",
        line=dict(
            color="#D68EDA",
            width=5,
            dash="dash",
        )
    )
)

fig.update_layout(
    title="Sounding",
    scene=dict(
        xaxis_title="U Wind Component",
        yaxis_title="V Wind Component",
        zaxis_title="Pressure",
        zaxis=dict(autorange="reversed"),
    ),
)

fig.show()
