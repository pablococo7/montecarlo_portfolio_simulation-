import numpy as np
import matplotlib.pyplot as plt

from config import (
    portfolio,
    CAPITAL_INICIAL,
    NUM_SIMULACIONES,
    NUM_MESES,
    SEMILLA,
    ARCHIVO_BTC,
)

from src.data_loader import cargar_bitcoin

from src.statistics import (
    validar_pesos,
    calcular_rentabilidades,
    calcular_rentabilidades_log,
    calcular_estadisticas,
    analizar_simulacion,
    comparar_modelos,
)

from src.simulation import (
    simular_normal,
    simular_lognormal,
)

from src.visualization import (
    graficar_cartera,
    graficar_precio,
    graficar_rentabilidades,
    graficar_trayectorias,
    graficar_histograma,
    comparar_distribuciones,
)


def main():

    # 1. Configuración
    rng = np.random.default_rng(SEMILLA)

    validar_pesos(portfolio)
    print("PORCENTAJES DE LA CARTERA CORRECTOS")

    graficar_cartera(portfolio)

    # 2. Datos históricos
    df = cargar_bitcoin(ARCHIVO_BTC)

    rentabilidades = calcular_rentabilidades(df["Cierre"])
    rentabilidades_log = calcular_rentabilidades_log(rentabilidades)

    print("\nPRIMEROS REGISTROS DE BITCOIN")
    print(df.head())

    # 3. Estadísticas
    estadisticas = calcular_estadisticas(rentabilidades)
    estadisticas_log = calcular_estadisticas(rentabilidades_log)

    print("\nESTADÍSTICAS HISTÓRICAS DE BITCOIN")
    print(f"Media: {estadisticas['media']:.2%}")
    print(f"Volatilidad: {estadisticas['volatilidad']:.2%}")
    print(f"Mejor mes: {estadisticas['maximo']:.2%}")
    print(f"Peor mes: {estadisticas['minimo']:.2%}")

    graficar_precio(df)

    graficar_rentabilidades(
        df,
        rentabilidades,
        estadisticas["media"],
        estadisticas["volatilidad"],
    )

    # 4. Simulación normal
    trayectorias_normal, retornos_normal = simular_normal(
        estadisticas["media"],
        estadisticas["volatilidad"],
        CAPITAL_INICIAL,
        NUM_SIMULACIONES,
        NUM_MESES,
        rng,
    )

    # 5. Simulación lognormal
    trayectorias_log, retornos_log = simular_lognormal(
        estadisticas_log["media"],
        estadisticas_log["volatilidad"],
        CAPITAL_INICIAL,
        NUM_SIMULACIONES,
        NUM_MESES,
        rng,
    )

    # 6. Resultados
    resultados_normal = analizar_simulacion(
        trayectorias_normal,
        CAPITAL_INICIAL,
    )

    resultados_log = analizar_simulacion(
        trayectorias_log,
        CAPITAL_INICIAL,
    )

    print("\nRESULTADOS MODELO NORMAL")
    print(resultados_normal)

    print("\nRESULTADOS MODELO LOGNORMAL")
    print(resultados_log)

    comparacion = comparar_modelos(
        trayectorias_normal,
        trayectorias_log,
    )

    print("\nCOMPARACIÓN DE MODELOS")
    print(comparacion.describe())

    # 7. Visualizaciones
    graficar_trayectorias(
        trayectorias_normal,
        "Monte Carlo con rentabilidades simples",
    )

    graficar_trayectorias(
        trayectorias_log,
        "Monte Carlo lognormal",
    )

    graficar_histograma(
        trayectorias_normal,
        CAPITAL_INICIAL,
    )

    comparar_distribuciones(
        trayectorias_normal,
        trayectorias_log,
        CAPITAL_INICIAL,
    )

    plt.show()


if __name__ == "__main__":
    main()
