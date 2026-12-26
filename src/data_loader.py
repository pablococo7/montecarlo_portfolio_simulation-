import pandas as pd
import yfinance as yf


def cargar_bitcoin(ruta):
    """
    Carga los datos históricos de Bitcoin desde un JSON.
    Devuelve un DataFrame preparado y ordenado.
    """

    df = pd.read_json(ruta)

    df = df.rename(
        columns={
            "('Close', 'BTC-EUR')": "Cierre",
            "('High', 'BTC-EUR')": "Máximo",
            "('Low', 'BTC-EUR')": "Mínimo",
            "('Open', 'BTC-EUR')": "Apertura",
            "('Volume', 'BTC-EUR')": "Volumen",
        }
    )

    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    if "Cierre" not in df.columns:
        raise ValueError("No se ha encontrado la columna Cierre.")

    return df


def descargar_activos(tickers, periodo="5y"):
    """
    Descarga precios históricos mensuales desde Yahoo Finance.
    """

    datos = yf.download(
        tickers=tickers,
        period=periodo,
        interval="1mo",
        auto_adjust=True,
        progress=False,
    )

    return datos
