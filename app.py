import streamlit as st
import xarray as xr
import plotly.express as px
import pandas as pd
import numpy as np
import pydeck as pdk
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="ClimaVision AI",layout="wide")

st.markdown("""<style>
body{background-color:#0e1117;color:white;}
</style>""",unsafe_allow_html=True)

st.title("🌍 ClimaVision AI Climate Intelligence Platform")

@st.cache_data
def load_data():
    return xr.open_dataset("data/sst.mnmean.nc")

ds=load_data()

st.sidebar.header("Controls")
time_values=ds.time.values
selected_time=st.sidebar.selectbox("Select Time",time_values)
lat=st.sidebar.slider("Latitude",-90.0,90.0,0.0)
lon=st.sidebar.slider("Longitude",0.0,360.0,0.0)

data_slice=ds['sst'].sel(time=selected_time)
df=data_slice.to_dataframe().reset_index().dropna()

st.subheader("🌎 Global Sea Surface Temperature")

fig_map=px.scatter_geo(
df,
lat="lat",
lon="lon",
color="sst",
color_continuous_scale="Turbo"
)

fig_map.update_geos(
showcountries=True,
showcoastlines=True,
showland=True,
landcolor="rgb(217,217,217)",
coastlinecolor="black",
countrycolor="black"
)

fig_map.update_layout(
geo=dict(projection_type="natural earth"),
margin={"r":0,"t":0,"l":0,"b":0}
)

st.plotly_chart(fig_map,use_container_width=True)

st.subheader("🤖 AI Climate Explain")

avg_temp=df['sst'].mean()

if avg_temp>27:
 st.warning("Ocean temperatures unusually high indicating warming trend.")
elif avg_temp<5:
 st.info("Cold ocean region detected.")
else:
 st.success("Temperature within normal climate variability.")

st.write("Average Ocean Temperature:",round(avg_temp,2),"°C")

st.subheader("🎬 Global Climate Animation")

sample=ds['sst'].isel(time=slice(0,None,12))

fig_anim=px.imshow(
sample,
animation_frame="time",
color_continuous_scale="Turbo"
)

st.plotly_chart(fig_anim,use_container_width=True)

st.subheader("📍 Location Climate Analysis")

point=ds['sst'].sel(lat=lat,lon=lon,method="nearest")
time_df=point.to_dataframe().reset_index().dropna()

fig_trend=px.line(
time_df,
x="time",
y="sst",
title="Location Temperature Trend"
)

st.plotly_chart(fig_trend,use_container_width=True)

st.subheader("📈 Global Warming Trend")

global_mean=ds['sst'].mean(dim=["lat","lon"],skipna=True)
trend_df=global_mean.to_dataframe().reset_index().dropna()

fig_global=px.line(
trend_df,
x="time",
y="sst"
)

st.plotly_chart(fig_global,use_container_width=True)

st.subheader("📊 Climate Statistics")

col1,col2,col3,col4=st.columns(4)

col1.metric("Average Temp",round(df['sst'].mean(),2))
col2.metric("Max Temp",round(df['sst'].max(),2))
col3.metric("Min Temp",round(df['sst'].min(),2))
col4.metric("Std Dev",round(df['sst'].std(),2))

st.subheader("🌍 3D Climate Globe")

earth=df[['lat','lon','sst']]

layer=pdk.Layer(
"ScatterplotLayer",
data=earth,
get_position='[lon,lat]',
get_color='[200,30,0,160]',
get_radius=20000
)

view=pdk.ViewState(latitude=0,longitude=0,zoom=1,pitch=45)

deck=pdk.Deck(layers=[layer],initial_view_state=view)

st.pydeck_chart(deck)

st.subheader("⚠ Extreme Temperature Detection")

threshold=df['sst'].quantile(0.98)

extreme=df[df['sst']>threshold]

fig_extreme=px.scatter_geo(
extreme,
lat="lat",
lon="lon",
color="sst",
color_continuous_scale="Reds"
)

st.plotly_chart(fig_extreme,use_container_width=True)

st.subheader("📊 Climate Change Comparison")

data_1990=ds['sst'].sel(time="1990-01-01",method="nearest")
data_2023=ds['sst'].sel(time="2023-01-01",method="nearest")

df1=data_1990.to_dataframe().reset_index().dropna()
df2=data_2023.to_dataframe().reset_index().dropna()

c1,c2=st.columns(2)

with c1:
 st.write("1990")
 st.plotly_chart(px.scatter_geo(df1,lat="lat",lon="lon",color="sst"),use_container_width=True)

with c2:
 st.write("2023")
 st.plotly_chart(px.scatter_geo(df2,lat="lat",lon="lon",color="sst"),use_container_width=True)

st.subheader("📖 Climate Story Mode")

stories={
"Global Warming":"Ocean temperatures have increased significantly since 1980.",
"El Niño":"Warm Pacific currents disrupt global climate patterns.",
"Marine Heatwaves":"Recent years show increased marine heatwave events."
}

story=st.selectbox("Select Story",list(stories.keys()))

st.info(stories[story])

st.subheader("🌍 Regional Climate Pattern")

df['region']=pd.cut(df['lat'],5).astype(str)

region_avg=df.groupby('region')['sst'].mean().reset_index()

fig_region=px.bar(
region_avg,
x='region',
y='sst',
title="Regional Climate Pattern"
)

st.plotly_chart(fig_region,use_container_width=True)

st.subheader("📊 Climate Variability Index")

variability=df['sst'].std()

st.metric("Ocean Variability Index",round(variability,2))

st.subheader("🤖 AI Temperature Prediction")

trend_df["year"]=trend_df["time"].dt.year

X=trend_df[["year"]]
y=trend_df["sst"]

model=LinearRegression()

model.fit(X,y)

future_years=np.arange(2025,2035)

future_pred=model.predict(future_years.reshape(-1,1))

future_df=pd.DataFrame({
"year":future_years,
"predicted_temp":future_pred
})

fig_pred=px.line(
future_df,
x="year",
y="predicted_temp"
)

st.plotly_chart(fig_pred,use_container_width=True)
