import numpy as np
import pandas as pd
import folium
import streamlit as st
from streamlit_folium import st_folium

ACC_URL = "https://raw.githubusercontent.com/alves1111/Fysiikan-projekti/main/Accelerometer.csv"
LOC_URL = "https://raw.githubusercontent.com/alves1111/Fysiikan-projekti/main/Location.csv"


def filter_signal(df, acc_col, window=30):
    signal = df[acc_col] - df[acc_col].mean()
    return np.convolve(signal, np.ones(window) / window, mode="same")


def step_count_filtered(filtered):
    return np.sum((filtered[:-1] < 0) & (filtered[1:] >= 0))


def step_count_fourier(df, acc_col, time_col):
    signal = df[acc_col] - df[acc_col].mean()
    t = df[time_col]
    N = len(signal)
    dt = np.max(t) / N
    fourier = np.fft.fft(signal, N)
    psd = np.real(fourier * np.conj(fourier)) / N
    freq = np.fft.fftfreq(N, dt)
    L = np.arange(1, int(N / 2))
    mask = (freq[L] > 0.5) & (freq[L] < 4)
    f_max = freq[L][mask][np.argmax(psd[L][mask])]
    steps = f_max * np.max(t)
    return steps, freq[L], psd[L]


def add_distance_velocity(df, lat_col, lon_col, time_col):
    df = df.copy()
    df = df.sort_values(time_col)
    R = 6371000
    lat = np.radians(df[lat_col])
    lon = np.radians(df[lon_col])
    lat_prev = lat.shift(1)
    lon_prev = lon.shift(1)
    dlat = lat - lat_prev
    dlon = lon - lon_prev
    a = np.sin(dlat / 2) ** 2 + np.cos(lat_prev) * np.cos(lat) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    df["distance_m"] = (R * c).fillna(0)
    df["total_distance"] = np.cumsum(df["distance_m"])
    return df


df_acc = pd.read_csv(ACC_URL)
df_loc = pd.read_csv(LOC_URL)
df_loc = df_loc[df_loc["Horizontal Accuracy (m)"] < 10]

acc_filt = filter_signal(df_acc, "Y (m/s^2)")
steps_filt = step_count_filtered(acc_filt)
steps_fourier, freq, psd = step_count_fourier(df_acc, "Y (m/s^2)", "Time (s)")

df_loc = add_distance_velocity(df_loc, "Latitude (°)", "Longitude (°)", "Time (s)")
total_dist = df_loc["total_distance"].iloc[-1]
total_time = df_loc["Time (s)"].iloc[-1] - df_loc["Time (s)"].iloc[0]
avg_speed = total_dist / total_time
step_length = total_dist / steps_filt

st.title("Päivän liikunta")

st.write("Askelmäärä laskettuna suodatuksen avulla:", steps_filt, "askelta")
st.write("Askelmäärä laskettuna Fourier-analyysin avulla:", round(steps_fourier), "askelta")
st.write("Keskinopeus:", round(avg_speed, 2), "m/s")
st.write("Kokonaismatka:", round(total_dist / 1000, 2), "km")
st.write("Askelpituus on", round(step_length * 100), "cm")

st.title("Suodatetun kiihtyvyysdatan y-komponentti")
df_filt = pd.DataFrame({"Aika (s)": df_acc["Time (s)"], "Suodatettu a_y (m/s^2)": acc_filt})
st.line_chart(df_filt, x="Aika (s)", y="Suodatettu a_y (m/s^2)")

st.title("Tehospektri")
df_psd = pd.DataFrame({"Taajuus (Hz)": freq, "Teho": psd})
df_psd = df_psd[df_psd["Taajuus (Hz)"] < 14]
st.line_chart(df_psd, x="Taajuus (Hz)", y="Teho")

st.title("Karttakuva")
points = list(zip(df_loc["Latitude (°)"], df_loc["Longitude (°)"]))
m = folium.Map(location=[df_loc["Latitude (°)"].mean(), df_loc["Longitude (°)"].mean()], zoom_start=15)
folium.PolyLine(points, color="blue", weight=4).add_to(m)
m.fit_bounds(points)
st_folium(m, width=900, height=500)
