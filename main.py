import numpy as np
import pandas as pd
import folium
import streamlit as st
from streamlit_folium import st_folium

ACC_URL = "https://raw.githubusercontent.com/alves1111/Fysiikan-projekti/main/Accelerometer.csv"
LOC_URL = "https://raw.githubusercontent.com/alves1111/Fysiikan-projekti/main/Location.csv"

df_acc = pd.read_csv(ACC_URL)
df_loc = pd.read_csv(LOC_URL)

t_acc = df_acc["Time (s)"].values
acc = df_acc["Y (m/s^2)"].values

T = t_acc[-1] - t_acc[0]
n = len(t_acc)
window = 30
acc_filt = np.convolve(acc - np.mean(acc), np.ones(window) / window, mode="same")

crossings = np.sum((acc_filt[:-1] < 0) & (acc_filt[1:] >= 0))
steps_filt = crossings

dt = np.mean(np.diff(t_acc))
fourier = np.fft.fft(acc - np.mean(acc), n)
psd = np.real(fourier * np.conj(fourier)) / n
freq = np.fft.fftfreq(n, dt)
L = np.arange(1, int(n / 2))
mask = (freq[L] > 0.5) & (freq[L] < 4)
f_max = freq[L][mask][np.argmax(psd[L][mask])]
steps_fourier = f_max * T

df_loc = df_loc[df_loc["Horizontal Accuracy (m)"] < 10].reset_index(drop=True)
lat = np.radians(df_loc["Latitude (°)"].values)
lon = np.radians(df_loc["Longitude (°)"].values)
R = 6371000
dlat = np.diff(lat)
dlon = np.diff(lon)
h = np.sin(dlat / 2) ** 2 + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(dlon / 2) ** 2
dist = 2 * R * np.arcsin(np.sqrt(h))
total_dist = np.sum(dist)
t_loc = df_loc["Time (s)"].values
avg_speed = total_dist / (t_loc[-1] - t_loc[0])
step_length = total_dist / steps_filt

st.title("Päivän liikunta")

st.write("Askelmäärä laskettuna suodatuksen avulla:", steps_filt, "askelta")
st.write("Askelmäärä laskettuna Fourier-analyysin avulla:", round(steps_fourier), "askelta")
st.write("Keskinopeus:", round(avg_speed, 2), "m/s")
st.write("Kokonaismatka:", round(total_dist / 1000, 2), "km")
st.write("Askelpituus on", round(step_length * 100), "cm")

st.title("Suodatetun kiihtyvyysdatan y-komponentti")
df_filt = pd.DataFrame({"Aika (s)": t_acc, "Suodatettu a_y (m/s^2)": acc_filt})
st.line_chart(df_filt, x="Aika (s)", y="Suodatettu a_y (m/s^2)")

st.title("Tehospektri")
df_psd = pd.DataFrame({"Taajuus (Hz)": freq[L], "Teho": psd[L]})
df_psd = df_psd[df_psd["Taajuus (Hz)"] < 14]
st.line_chart(df_psd, x="Taajuus (Hz)", y="Teho")

st.title("Karttakuva")
points = list(zip(df_loc["Latitude (°)"], df_loc["Longitude (°)"]))
m = folium.Map(location=[df_loc["Latitude (°)"].mean(), df_loc["Longitude (°)"].mean()], zoom_start=15)
folium.PolyLine(points, color="blue", weight=4).add_to(m)
m.fit_bounds(points)
st_folium(m, width=900, height=500)
