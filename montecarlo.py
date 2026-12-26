import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# ============================================================
# 1. CONFIGURACIÓN GENERAL
# ============================================================

# Composición de la cartera (pesos expresados entre 0 y 1)
portfolio = {
    "Fidelity MSCI World Index Fund": 0.544,
    "Cobas LUX SICAV": 0.128,
    "BTC": 0.10,
    "Global Ship Lease": 0.076,
    "iShares Physical Gold ETC": 0.071,
    "iShares Emerging Markets Index Fund": 0.024,
    "AXA Tresor Court Terme C": 0.018,
    "Efectivo": 0.039,
}

# Parámetros de la simulación Monte Carlo
CAPITAL_INICIAL = 1000
NUM_SIMULACIONES = 1000
NUM_MESES = 120

# Generador de números aleatorios reproducibles
rng = np.random.default_rng(42)


# ============================================================
# 2. ANÁLISIS Y REPRESENTACIÓN DE LA CARTERA
# ============================================================

# Comprobamos que la suma de los pesos sea igual al 100 %
peso_total = sum(portfolio.values())

if not np.isclose(peso_total, 1.0):
    raise ValueError(f"Los pesos de la cartera suman {peso_total:.2%}, no 100 %.")

print("PORCENTAJES DE LA CARTERA CORRECTOS")

# Ordenamos los activos de menor a mayor peso
portfolio_ordenado = dict(sorted(portfolio.items(), key=lambda item: item[1]))

activos = list(portfolio_ordenado.keys())
pesos = np.array(list(portfolio_ordenado.values())) * 100

# Gráfico de distribución de la cartera
fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")

ax.barh(activos, pesos, color="steelblue")

ax.set_title("Distribución de la cartera", fontweight="bold")
ax.set_xlabel("Peso (%)")
ax.set_ylabel("Activos")

# Etiquetas con el porcentaje de cada activo
for i, peso in enumerate(pesos):
    ax.text(
        peso + 0.8,
        i,
        f"{peso:.1f}%",
        va="center",
        fontsize=9,
    )

ax.set_xlim(0, max(pesos) * 1.15)


# ============================================================
# 3. CARGA Y PREPARACIÓN DE DATOS DE BITCOIN
# ============================================================

# Cargamos los datos históricos guardados previamente
df = pd.read_json("btc.json")

# Simplificamos los nombres de las columnas
df = df.rename(
    columns={
        "('Close', 'BTC-EUR')": "Cierre",
        "('High', 'BTC-EUR')": "Máximo",
        "('Low', 'BTC-EUR')": "Mínimo",
        "('Open', 'BTC-EUR')": "Apertura",
        "('Volume', 'BTC-EUR')": "Volumen",
    }
)

# Nos aseguramos de que el índice contiene fechas
df.index = pd.to_datetime(df.index)

# Ordenamos cronológicamente los registros
df = df.sort_index()

# Calculamos las rentabilidades mensuales
# pct_change() devuelve variaciones decimales:
# 0.05 equivale a una rentabilidad del 5 %
df["Rentabilidad mensual"] = df["Cierre"].pct_change()

# Serie sin valores NaN, utilizada en el análisis
rentabilidades = df["Rentabilidad mensual"].dropna()

# Versión porcentual para los gráficos
rentabilidades_pct = rentabilidades * 100

print("\nPRIMEROS REGISTROS DE BITCOIN")
print(df.head())


# ============================================================
# 4. ANÁLISIS HISTÓRICO DE BITCOIN
# ============================================================

# Calculamos las estadísticas una sola vez
media_mensual = rentabilidades.mean()
volatilidad_mensual = rentabilidades.std()

mejor_mes = rentabilidades.max()
peor_mes = rentabilidades.min()

print("\nESTADÍSTICAS HISTÓRICAS DE BITCOIN")
print("----------------------------------")
print(f"Rentabilidad media: {media_mensual:.2%}")
print(f"Volatilidad mensual: {volatilidad_mensual:.2%}")
print(f"Mejor mes: {mejor_mes:.2%}")
print(f"Peor mes: {peor_mes:.2%}")


# ------------------------------------------------------------
# 4.1. Evolución histórica del precio
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")

ax.plot(df.index, df["Cierre"], linewidth=1.5)

ax.set_title("Evolución histórica del precio de Bitcoin")
ax.set_xlabel("Año")
ax.set_ylabel("Precio (€)")
ax.grid(True, alpha=0.3)


# ------------------------------------------------------------
# 4.2. Rentabilidad mensual y volumen
# ------------------------------------------------------------

fig, axs = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")

# Colores según el signo de la rentabilidad
colores = np.where(rentabilidades_pct >= 0, "green", "red")

# GRÁFICO IZQUIERDO: rentabilidades
axs[0].bar(
    rentabilidades_pct.index,
    rentabilidades_pct.values,
    color=colores,
    width=25,
)

# Líneas de referencia
media_pct = media_mensual * 100
limite_inferior = (media_mensual - volatilidad_mensual) * 100

axs[0].axhline(0, color="black", linewidth=0.8)
axs[0].axhline(media_pct, color="purple", linewidth=1.5)
axs[0].axhline(
    limite_inferior,
    color="orange",
    linewidth=1.5,
)

axs[0].set_title("Rentabilidad mensual de Bitcoin")
axs[0].set_xlabel("Año")
axs[0].set_ylabel("Rentabilidad (%)")
axs[0].grid(True, alpha=0.3)

# Leyenda personalizada
leyenda = [
    Patch(facecolor="green", label="Rentabilidad positiva"),
    Patch(facecolor="red", label="Rentabilidad negativa"),
    Line2D(
        [0],
        [0],
        color="purple",
        label=f"Media ({media_pct:.2f}%)",
    ),
    Line2D(
        [0],
        [0],
        color="orange",
        label=f"Media - 1σ ({limite_inferior:.2f}%)",
    ),
]

axs[0].legend(handles=leyenda, fontsize=8)


# GRÁFICO DERECHO: volumen
axs[1].plot(
    df.index,
    df["Volumen"],
    color="steelblue",
    label="Volumen BTC",
)

axs[1].set_title("Volumen histórico de Bitcoin")
axs[1].set_xlabel("Año")
axs[1].set_ylabel("Volumen")
axs[1].legend()
axs[1].grid(True, alpha=0.3)


# ============================================================
# 5. SIMULACIÓN MONTE CARLO DE BITCOIN
# ============================================================

# Generamos una matriz de rentabilidades aleatorias:
#
# Filas    -> simulaciones independientes
# Columnas -> meses futuros
#
# Dimensiones: (1000, 120)
#
# Suponemos una distribución normal con la media y
# volatilidad histórica mensual de Bitcoin.

monte_carlo = rng.normal(
    loc=media_mensual,
    scale=volatilidad_mensual,
    size=(NUM_SIMULACIONES, NUM_MESES),
)

print("\nSIMULACIÓN MONTE CARLO")
print("----------------------")
print(f"Dimensiones: {monte_carlo.shape}")

# Contamos los meses simulados con rentabilidad positiva y negativa
positivas = np.sum(monte_carlo > 0)
negativas = np.sum(monte_carlo < 0)

print(f"Rentabilidades positivas: {positivas}")
print(f"Rentabilidades negativas: {negativas}")


# ------------------------------------------------------------
# 5.1. Evolución del patrimonio
# ------------------------------------------------------------

# Fórmula:
# Capital_t = Capital_inicial * producto(1 + rentabilidad_t)
#
# cumprod(axis=1) acumula las rentabilidades por meses
# para cada una de las 1000 simulaciones.

trayectorias = CAPITAL_INICIAL * np.cumprod(
    1 + monte_carlo,
    axis=1,
)
df_sin_log = pd.DataFrame(trayectorias[:, -1])

# Añadimos el capital inicial como mes 0
capital_mes_cero = np.full((NUM_SIMULACIONES, 1), CAPITAL_INICIAL)

trayectorias = np.concatenate(
    [capital_mes_cero, trayectorias],
    axis=1,
)


# ------------------------------------------------------------
# 5.2. Representación de las trayectorias
# ------------------------------------------------------------
patrimonio_final = trayectorias[:, -1]

# 1. Calcular la trayectoria media (promedio de todas las simulaciones por cada mes)
trayectoria_media = np.mean(trayectorias, axis=0)

fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")

# Simulaciones individuales de fondo
traspuesta = trayectorias.T
ax.plot(traspuesta, alpha=0.05, color="steelblue")

# 2. Dibujar la trayectoria media destacada por encima
ax.plot(trayectoria_media, color="red", linewidth=2.5, label="Trayectoria Media")

ax.set_title("Simulación Monte Carlo de Bitcoin")
ax.set_xlabel("Mes")
ax.set_ylabel("Patrimonio (€)")
ax.legend()  # Muestra la etiqueta de la línea roja
ax.grid(True, alpha=0.3)

# plt.show()

# ============================================================
# 6. ANÁLISIS DE LOS RESULTADOS MONTE CARLO
# ============================================================

# Extraemos el último mes de cada simulación
# Resultado: array de 1000 patrimonios finales
patrimonio_final = trayectorias[:, -1]

# Estadísticas de los resultados
media_final = np.mean(patrimonio_final)
mediana_final = np.median(patrimonio_final)

desviacion_final = np.std(patrimonio_final)

maximo_final = np.max(patrimonio_final)
minimo_final = np.min(patrimonio_final)

percentil_95 = np.percentile(patrimonio_final, 95)
percentil_5 = np.percentile(patrimonio_final, 5)

# Una simulación termina con pérdidas si su patrimonio
# final es inferior al capital inicialmente invertido.
num_perdidas = np.sum(patrimonio_final < CAPITAL_INICIAL)

probabilidad_perdida = (num_perdidas / NUM_SIMULACIONES) * 100


print("\nRESULTADOS DE LA SIMULACIÓN")
print("---------------------------")

print(f"Capital inicial: {CAPITAL_INICIAL:,.2f} €")
print(f"Patrimonio medio: {media_final:,.2f} €")
print(f"Patrimonio mediano: {mediana_final:,.2f} €")
print(f"Desviación estándar: {desviacion_final:,.2f} €")

print(f"Máximo: {maximo_final:,.2f} €")
print(f"Mínimo: {minimo_final:,.2f} €")

print(f"Percentil 95: {percentil_95:,.2f} €")
print(f"Percentil 5: {percentil_5:,.2f} €")

print(f"Simulaciones con pérdidas: {num_perdidas}")
print(f"Probabilidad estimada de pérdida: {probabilidad_perdida:.2f}%")


# ============================================================
# 7. DISTRIBUCIÓN DE LOS PATRIMONIOS FINALES
# ============================================================

fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")

# Histograma de los 1000 resultados finales
ax.hist(
    patrimonio_final,
    bins=50,
    alpha=0.6,
    color="steelblue",
    label="Patrimonios finales simulados",
)

# Media
ax.axvline(
    media_final,
    color="red",
    linestyle="--",
    linewidth=1.5,
    label=f"Media: {media_final:,.0f} €",
)

# Mediana
ax.axvline(
    mediana_final,
    color="green",
    linestyle="-",
    linewidth=1.5,
    label=f"Mediana: {mediana_final:,.0f} €",
)

# Capital inicial como referencia
ax.axvline(
    CAPITAL_INICIAL,
    color="black",
    linestyle=":",
    linewidth=1.5,
    label=f"Capital inicial: {CAPITAL_INICIAL:,.0f} €",
)

ax.set_title("Distribución de los patrimonios finales de Bitcoin")
ax.set_xlabel("Patrimonio final (€)")
ax.set_ylabel("Número de simulaciones")

ax.grid(True, alpha=0.1)
ax.legend()

# Mostramos todos los gráficos al finalizar el programa
# plt.show()
# ============================================================
# 8. RENTABILIDADES LOGARÍTMICAS
# ============================================================
df["Rentabilidades logaritmicas"] = np.log1p(df["Rentabilidad mensual"])
print(df.head(20))


print("\nDATOS DE LAS RENTABILIDADES LOGARITMICAS")
print("---------------------------")
media_log = df["Rentabilidades logaritmicas"].mean()
print(f"Media -> {media_log}")
desviacion_log = df["Rentabilidades logaritmicas"].std()
print(f"Desviacion tipica -> {desviacion_log}")

N_SIMULACIONES = 1000
N_MESES = 120

monte_carlo_LOG = rng.normal(
    loc=media_log,
    scale=desviacion_log,
    size=(NUM_SIMULACIONES, NUM_MESES),
)

trayectorias_log = CAPITAL_INICIAL * np.exp(
    np.cumsum(
        monte_carlo_LOG,
        axis=1,
    )
)
df_log = pd.DataFrame(trayectorias_log[:, -1])

trayectorias_log = np.concatenate(
    [capital_mes_cero, trayectorias_log],
    axis=1,
)

print(np.any(trayectorias_log < 0, 1).sum())

patrimonio_final_log = trayectorias_log[:, -1]

# 1. Calcular la trayectoria media (promedio de todas las simulaciones por cada mes)
trayectoria_media_log = np.mean(trayectorias_log, axis=0)
trayectoria_mediana_log = np.median(trayectorias_log, axis=0)

fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")

# Simulaciones individuales de fondo
traspuesta_log = trayectorias_log.T
ax.plot(traspuesta_log, alpha=0.15, color="steelblue")

# 2. Dibujar la trayectoria media destacada por encima
ax.plot(trayectoria_media_log, color="red", linewidth=2.5, label="Trayectoria Media")
ax.plot(
    trayectoria_mediana_log, color="purple", linewidth=2.5, label="Trayectoria Mediana"
)

ax.set_title("Simulación Monte Carlo de Bitcoin")
ax.set_xlabel("Mes")
ax.set_ylabel("Patrimonio (€)")
ax.legend()  # Muestra la etiqueta de la línea roja
ax.grid(True, alpha=0.3)

# plt.show()

comparacion = pd.DataFrame(
    {"Normal simple": patrimonio_final, "Lognormal": patrimonio_final_log}
)

print(comparacion.describe())

resultados_combinados = np.concatenate([patrimonio_final, patrimonio_final_log])
bins_comunes = np.histogram_bin_edges(resultados_combinados, bins=50)

fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")

# Histograma de los 1000 resultados finales
ax.hist(
    patrimonio_final,
    bins=bins_comunes,
    alpha=0.6,
    color="orange",
    label="Patrimonios finales simulados NO logaritmicos",
)
ax.hist(
    patrimonio_final_log,
    bins=bins_comunes,
    alpha=0.6,
    color="steelblue",
    label="Patrimonios finales simulados LOGARITMICOS",
)


# Capital inicial como referencia
ax.axvline(
    CAPITAL_INICIAL,
    color="black",
    linestyle=":",
    linewidth=1.5,
    label=f"Capital inicial: {CAPITAL_INICIAL:,.0f} €",
)

ax.set_title("Distribución de los patrimonios finales de Bitcoin")
ax.set_xlabel("Patrimonio final (€)")
ax.set_ylabel("Número de simulaciones")
ax.set_xscale("log")
ax.grid(True, alpha=0.1)
ax.legend()
# plt.show()


import yfinance as yf

datos = yf.download(["BTC-EUR", "GSL"], period="5y", interval="1mo", auto_adjust=True)
new_df = datos.to_csv("accion_btc.csv", index=False)
