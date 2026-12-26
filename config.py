# ============================================================
# CONFIGURACIÓN GENERAL DEL PROYECTO
# ============================================================

# Aqui basicamente metemos todo lo general, nuestra cartera
# las simulaciones, el capital inicial etc.
# la cartera tiene valores aleatorios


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

CAPITAL_INICIAL = 1000
NUM_SIMULACIONES = 1000
NUM_MESES = 120
SEMILLA = 42

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

ARCHIVO_BTC = BASE_DIR / "data" / "btc.json"
