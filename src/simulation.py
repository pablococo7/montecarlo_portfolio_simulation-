import numpy as np


def simular_normal(
    media,
    volatilidad,
    capital_inicial,
    num_simulaciones,
    num_meses,
    rng,
):
    """
    Simula trayectorias usando rentabilidades simples normales.
    """

    rentabilidades = rng.normal(
        loc=media,
        scale=volatilidad,
        size=(num_simulaciones, num_meses),
    )

    trayectorias = capital_inicial * np.cumprod(
        1 + rentabilidades,
        axis=1,
    )

    capital_mes_cero = np.full(
        (num_simulaciones, 1),
        capital_inicial,
    )

    trayectorias = np.concatenate(
        [capital_mes_cero, trayectorias],
        axis=1,
    )

    return trayectorias, rentabilidades


def simular_lognormal(
    media_log,
    volatilidad_log,
    capital_inicial,
    num_simulaciones,
    num_meses,
    rng,
):
    """
    Simula trayectorias mediante rentabilidades logarítmicas.
    """

    rentabilidades_log = rng.normal(
        loc=media_log,
        scale=volatilidad_log,
        size=(num_simulaciones, num_meses),
    )

    trayectorias = capital_inicial * np.exp(np.cumsum(rentabilidades_log, axis=1))

    capital_mes_cero = np.full(
        (num_simulaciones, 1),
        capital_inicial,
    )

    trayectorias = np.concatenate(
        [capital_mes_cero, trayectorias],
        axis=1,
    )

    return trayectorias, rentabilidades_log
