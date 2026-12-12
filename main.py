import pandas as pd
import metpy as mp
import xarray as xr
import csv
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from math import *

sounding_pd = pd.read_csv("Soundings/Oakland_20261211")
print(sounding_pd.head())
