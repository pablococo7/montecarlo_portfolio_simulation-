import numpy as np
import pandas as pd


def validar_pesos(portfolio):
    peso_total = sum(portfolio.values())

    if not np.isclose(peso_total, 1.0):
        raise ValueError(f"Los pesos suman {peso_total:.2%}, no 100 %.")

    return True


def calcular_rentabilidades(precios):
    """
    Calcula rentabilidades simples entre observaciones.
    """
    return precios.pct_change().dropna()


def calcular_rentabilidades_log(rentabilidades):
    """
    Transforma rentabilidades simples en logarítmicas.
    """
    return np.log1p(rentabilidades)


def calcular_estadisticas(rentabilidades):
    """
    Devuelve estadísticas descriptivas de una serie.
    """
    return {
        "media": rentabilidades.mean(),
        "volatilidad": rentabilidades.std(),
        "maximo": rentabilidades.max(),
        "minimo": rentabilidades.min(),
    }


def analizar_simulacion(trayectorias, capital_inicial):
    """
    Calcula estadísticas del patrimonio final simulado.
    """

    patrimonio_final = trayectorias[:, -1]

    return {
        "media": np.mean(patrimonio_final),
        "mediana": np.median(patrimonio_final),
        "desviacion": np.std(patrimonio_final),
        "maximo": np.max(patrimonio_final),
        "minimo": np.min(patrimonio_final),
        "percentil_5": np.percentile(patrimonio_final, 5),
        "percentil_95": np.percentile(patrimonio_final, 95),
        "probabilidad_perdida": (np.mean(patrimonio_final < capital_inicial) * 100),
    }


def comparar_modelos(trayectorias_normal, trayectorias_log):
    """
    Compara los patrimonios finales de ambos modelos.
    """

    return pd.DataFrame(
        {
            "Normal simple": trayectorias_normal[:, -1],
            "Lognormal": trayectorias_log[:, -1],
        }
    )
