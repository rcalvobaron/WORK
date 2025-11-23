import numpy as np
import pandas as pd
from openpyxl.chart import BarChart, Reference
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# === CONFIGURACIÓN ===
filename_in = "DBA_data_in.xlsx"          # <-- tu archivo: [Tiempo(µs), R, S, T]
filename_out = "espectro_armonicos_3f_TOTAL_VECTORIAL.xlsx"
f1 = 50                                   # frecuencia fundamental (Hz)
N_harm = 100                              # número máximo de armónicos

# === LECTURA DE DATOS ===
df = pd.read_excel(filename_in)
if df.shape[1] < 4:
    raise ValueError("Se esperaban 4 columnas: Tiempo(µs), R, S, T")

t  = df.iloc[:, 0].to_numpy() * 1e-6      # µs → s
vR = df.iloc[:, 1].to_numpy()
vS = df.iloc[:, 2].to_numpy()
vT = df.iloc[:, 3].to_numpy()

# === PARÁMETROS DE MUESTREO ===
fs = 1.0 / np.mean(np.diff(t))
T = t[-1] - t[0]
N = len(t)
print(f"fs = {fs:.2f} Hz | T = {T:.6f} s | N = {N} muestras")

# === FUNCIONES ===
def fft_pura(v, fs):
    """
    FFT sin ventana (pura). Devuelve magnitud de pico correctamente escalada.
    - Se elimina el DC previo (media).
    - Escalado 2/N para bins positivos. DC y Nyquist (si N par) con 1/N.
    """
    v = v - np.mean(v)
    N = len(v)
    Vf = np.fft.rfft(v)
    freqs = np.fft.rfftfreq(N, d=1/fs)
    Vmag = (2.0 / N) * np.abs(Vf)
    Vmag[0] = np.abs(Vf[0]) / N
    if N % 2 == 0:
        Vmag[-1] = np.abs(Vf[-1]) / N
    return freqs, Vmag

def espectro_armonicos(freqs, Vmag, f1, fs, N_harm):
    """
    Calcula armónicos sobre la rejilla k*f1 interpolando en el espectro.
    - Calcula A1 y THD usando SIEMPRE la fundamental (n=1).
    - Devuelve DataFrame *sin* la fundamental para mostrar/exportar (n>=2).
    - Devuelve además arrays 'full' (con n=1) para cálculos posteriores.
    """
    # límite por Nyquist
    max_harm_nyq = int(fs / (2.0 * f1))
    max_harm = min(N_harm, max_harm_nyq)

    harm_orders_full = np.arange(1, max_harm + 1, dtype=int)
    harm_freqs_full  = harm_orders_full * f1
    harm_amps_full   = np.interp(harm_freqs_full, freqs, Vmag)

    A1 = harm_amps_full[0] if harm_amps_full.size else np.nan
    if np.isfinite(A1) and A1 > 0:
        THD = np.sqrt(np.sum(harm_amps_full[1:]**2)) / A1 * 100.0
        pct_full = harm_amps_full / A1 * 100.0
    else:
        THD = np.nan
        pct_full = np.full_like(harm_amps_full, np.nan)

    # Para mostrar/exportar se quita la fundamental (n=1)
    harm_orders = harm_orders_full[1:]
    harm_freqs  = harm_freqs_full[1:]
    harm_amps   = harm_amps_full[1:]
    pct         = pct_full[1:]

    df_h = pd.DataFrame({
        "Orden (n)": harm_orders,
        "Frecuencia (Hz)": harm_freqs,
        "Amplitud pico (V)": harm_amps,
        "% de A1": pct
    })
    return df_h, A1, THD, harm_orders_full, harm_amps_full

# === FFT y ARMÓNICOS por fase ===
fR, mR = fft_pura(vR, fs)
df_R, A1_R, THD_R, nR_full, AR_full = espectro_armonicos(fR, mR, f1, fs, N_harm)

fS, mS = fft_pura(vS, fs)
df_S, A1_S, THD_S, nS_full, AS_full = espectro_armonicos(fS, mS, f1, fs, N_harm)

fT, mT = fft_pura(vT, fs)
df_T, A1_T, THD_T, nT_full, AT_full = espectro_armonicos(fT, mT, f1, fs, N_harm)

print(f"THD R={THD_R:.2f}% | THD S={THD_S:.2f}% | THD T={THD_T:.2f}%")

# === TOTAL VECTORIAL por armónico (RMS entre fases) ===
# Aseguramos mismos órdenes
if not (np.array_equal(nR_full, nS_full) and np.array_equal(nR_full, nT_full)):
    raise ValueError("Los órdenes armónicos no están alineados entre fases.")

# Magnitud RMS vectorial por armónico (incluye n=1)
A_VEC_full = np.sqrt((AR_full**2 + AS_full**2 + AT_full**2) / 3.0)

A1_VEC = A_VEC_full[0] if A_VEC_full.size else np.nan
if np.isfinite(A1_VEC) and A1_VEC > 0:
    THD_VEC = np.sqrt(np.sum(A_VEC_full[1:]**2)) / A1_VEC * 100.0
    pct_VEC_full = A_VEC_full / A1_VEC * 100.0
else:
    THD_VEC = np.nan
    pct_VEC_full = np.full_like(A_VEC_full, np.nan)

# DataFrame a exportar: SIN fundamental (n>=2)
df_VEC = pd.DataFrame({
    "Orden (n)": nR_full[1:],
    "Frecuencia (Hz)": (nR_full[1:] * f1),
    "Amplitud pico (V)": A_VEC_full[1:],
    "% de A1": pct_VEC_full[1:]
})
print(f"THD TOTAL VECTORIAL = {THD_VEC:.2f}%")

# === COMPARATIVA lado a lado (todas SIN la fundamental en tablas) ===
comp = df_R[["Orden (n)", "Frecuencia (Hz)", "Amplitud pico (V)", "% de A1"]].rename(
    columns={"Amplitud pico (V)": "Amp_R (V)", "% de A1": "%A1_R"}
).merge(
    df_S[["Orden (n)", "Amplitud pico (V)", "% de A1"]].rename(
        columns={"Amplitud pico (V)": "Amp_S (V)", "% de A1": "%A1_S"}
    ),
    on="Orden (n)"
).merge(
    df_T[["Orden (n)", "Amplitud pico (V)", "% de A1"]].rename(
        columns={"Amplitud pico (V)": "Amp_T (V)", "% de A1": "%A1_T"}
    ),
    on="Orden (n)"
).merge(
    df_VEC[["Orden (n)", "Amplitud pico (V)", "% de A1"]].rename(
        columns={"Amplitud pico (V)": "Amp_VEC (V)", "% de A1": "%A1_VEC"}
    ),
    on="Orden (n)"
)

# === EXPORTAR A EXCEL ===
with pd.ExcelWriter(filename_out, engine="openpyxl") as writer:
    # Espectros individuales (SIN n=1)
    df_R.to_excel(writer, index=False, sheet_name="R")
    df_S.to_excel(writer, index=False, sheet_name="S")
    df_T.to_excel(writer, index=False, sheet_name="T")
    df_VEC.to_excel(writer, index=False, sheet_name="Total_Vectorial")
    comp.to_excel(writer, index=False, sheet_name="Comparativa")

    # Hoja resumen (con A1 y THD correctos)
    resumen = pd.DataFrame({
        "Canal": ["R", "S", "T", "Total_Vectorial"],
        "A1 (V pico)": [A1_R, A1_S, A1_T, A1_VEC],
        "THD (%)": [THD_R, THD_S, THD_T, THD_VEC]
    })
    resumen.to_excel(writer, index=False, sheet_name="Resumen")

    wb = writer.book

    def add_chart(ws, titulo):
        """
        Inserta un gráfico de barras con la columna '% de A1' (col=4).
        Asume que la primera fila es cabecera y que la columna 1 es 'Orden (n)'.
        """
        max_row = ws.max_row
        if max_row <= 1:
            return
        data = Reference(ws, min_col=4, min_row=1, max_col=4, max_row=max_row)  # % de A1
        cats = Reference(ws, min_col=1, min_row=2, max_row=max_row)             # Orden (n)
        chart = BarChart()
        chart.type = "col"
        chart.title = titulo
        chart.y_axis.title = "% respecto a A1"
        chart.x_axis.title = "Orden armónico (n)"
        chart.add_data(data, titles_from_data=True)
        chart.set_categories(cats)
        chart.legend = None
        ws.add_chart(chart, "G2")

    for hoja, thd in [
        ("R", THD_R),
        ("S", THD_S),
        ("T", THD_T),
        ("Total_Vectorial", THD_VEC),
    ]:
        ws = writer.sheets[hoja]
        add_chart(ws, f"{hoja}: Espectro (% de A1) — THD = {0.0 if np.isnan(thd) else thd:.2f}%")

print(f"✅ Excel generado: {filename_out}")
