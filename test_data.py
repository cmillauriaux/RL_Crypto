import yfinance as yf
import pandas as pd

# Test de différents symboles
symbols = ['BTC-USD', 'ETH-USD', 'AAPL', 'TSLA', 'MSFT']

print("Test de récupération de données:")
for symbol in symbols:
    try:
        ticker = yf.Ticker(symbol)
        data = ticker.history(period='5d')
        if not data.empty:
            print(f"✅ {symbol}: {data.shape[0]} lignes de données")
        else:
            print(f"❌ {symbol}: Aucune donnée")
    except Exception as e:
        print(f"❌ {symbol}: Erreur - {e}")

# Test avec une période plus longue pour un symbole qui fonctionne
print("\nTest avec AAPL sur 1 an:")
try:
    aapl = yf.Ticker('AAPL')
    data = aapl.history(period='1y')
    print(f"AAPL données: {data.shape}")
    print(f"Premières lignes:")
    print(data.head())
except Exception as e:
    print(f"Erreur AAPL: {e}")