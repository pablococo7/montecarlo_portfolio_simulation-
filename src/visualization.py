import numpy as np
import matplotlib.pyplot as plt

from matplotlib.patches import Patch
from matplotlib.lines import Line2D


def graficar_cartera(portfolio):
    portfolio_ordenado = dict(sorted(portfolio.items(), key=lambda item: item[1]))

    activos = list(portfolio_ordenado.keys())
    pesos = np.array(list(portfolio_ordenado.values())) * 100

    fig, ax = plt.subplots(
        figsize=(10, 5),
        layout="constrained",
    )

    ax.barh(activos, pesos, color="steelblue")

    for i, peso in enumerate(pesos):
        ax.text(
            peso + 0.8,
            i,
            f"{peso:.1f}%",
            va="center",
            fontsize=9,
        )

    ax.set_xlim(0, max(pesos) * 1.15)
    ax.set_title("Distribución de la cartera", fontweight="bold")
    ax.set_xlabel("Peso (%)")
    ax.set_ylabel("Activos")

    return fig, ax


def graficar_precio(df):
    fig, ax = plt.subplots(
        figsize=(10, 4),
        layout="constrained",
    )

    ax.plot(df.index, df["Cierre"], linewidth=1.5)

    ax.set_title("Evolución histórica del precio de Bitcoin")
    ax.set_xlabel("Año")
    ax.set_ylabel("Precio (€)")
    ax.grid(True, alpha=0.3)

    return fig, ax


def graficar_rentabilidades(df, rentabilidades, media, volatilidad):
    rentabilidades_pct = rentabilidades * 100

    fig, axs = plt.subplots(
        1,
        2,
        figsize=(12, 4),
        layout="constrained",
    )

    colores = np.where(rentabilidades_pct >= 0, "green", "red")

    axs[0].bar(
        rentabilidades_pct.index,
        rentabilidades_pct.values,
        color=colores,
        width=25,
    )

    media_pct = media * 100
    limite_inferior = (media - volatilidad) * 100

    axs[0].axhline(0, color="black", linewidth=0.8)
    axs[0].axhline(media_pct, color="purple", linewidth=1.5)
    axs[0].axhline(limite_inferior, color="orange", linewidth=1.5)

    axs[0].set_title("Rentabilidad mensual de Bitcoin")
    axs[0].set_xlabel("Año")
    axs[0].set_ylabel("Rentabilidad (%)")
    axs[0].grid(True, alpha=0.3)

    leyenda = [
        Patch(facecolor="green", label="Rentabilidad positiva"),
        Patch(facecolor="red", label="Rentabilidad negativa"),
        Line2D([0], [0], color="purple", label=f"Media ({media_pct:.2f}%)"),
        Line2D([0], [0], color="orange", label=f"Media - 1σ ({limite_inferior:.2f}%)"),
    ]

    axs[0].legend(handles=leyenda, fontsize=8)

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

    return fig, axs


def graficar_trayectorias(trayectorias, titulo):
    fig, ax = plt.subplots(
        figsize=(10, 5),
        layout="constrained",
    )

    ax.plot(trayectorias.T, alpha=0.03, color="steelblue")

    trayectoria_media = np.mean(trayectorias, axis=0)
    trayectoria_mediana = np.median(trayectorias, axis=0)

    ax.plot(
        trayectoria_media,
        color="red",
        linewidth=2.5,
        label="Media",
    )

    ax.plot(
        trayectoria_mediana,
        color="purple",
        linewidth=2.5,
        label="Mediana",
    )

    ax.set_title(titulo)
    ax.set_xlabel("Mes")
    ax.set_ylabel("Patrimonio (€)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    return fig, ax


def graficar_histograma(trayectorias, capital_inicial):
    patrimonio_final = trayectorias[:, -1]

    media = np.mean(patrimonio_final)
    mediana = np.median(patrimonio_final)

    fig, ax = plt.subplots(
        figsize=(10, 5),
        layout="constrained",
    )

    ax.hist(
        patrimonio_final,
        bins=50,
        alpha=0.6,
        color="steelblue",
        label="Patrimonios finales",
    )

    ax.axvline(
        media,
        color="red",
        linestyle="--",
        label=f"Media: {media:,.0f} €",
    )

    ax.axvline(
        mediana,
        color="green",
        label=f"Mediana: {mediana:,.0f} €",
    )

    ax.axvline(
        capital_inicial,
        color="black",
        linestyle=":",
        label=f"Capital inicial: {capital_inicial:,.0f} €",
    )

    ax.set_title("Distribución de patrimonios finales")
    ax.set_xlabel("Patrimonio (€)")
    ax.set_ylabel("Número de simulaciones")
    ax.legend()
    ax.grid(True, alpha=0.1)

    return fig, ax


def comparar_distribuciones(trayectorias_normal, trayectorias_log, capital_inicial):
    patrimonio_normal = trayectorias_normal[:, -1]
    patrimonio_log = trayectorias_log[:, -1]

    resultados = np.concatenate(
        [
            patrimonio_normal,
            patrimonio_log,
        ]
    )

    bins = np.histogram_bin_edges(resultados, bins=50)

    fig, ax = plt.subplots(
        figsize=(10, 5),
        layout="constrained",
    )

    ax.hist(
        patrimonio_normal,
        bins=bins,
        alpha=0.6,
        color="orange",
        label="Normal simple",
    )

    ax.hist(
        patrimonio_log,
        bins=bins,
        alpha=0.6,
        color="steelblue",
        label="Lognormal",
    )

    ax.axvline(
        capital_inicial,
        color="black",
        linestyle=":",
        label="Capital inicial",
    )

    ax.set_title("Comparación de modelos Monte Carlo")
    ax.set_xlabel("Patrimonio final (€)")
    ax.set_ylabel("Número de simulaciones")
    ax.legend()
    ax.grid(True, alpha=0.1)

    return fig, ax
