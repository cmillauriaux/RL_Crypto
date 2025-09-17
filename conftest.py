"""
Configuration pytest et fixtures partagées pour les tests
"""
import os
import tempfile
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock
import pytest
import pandas as pd
import numpy as np
from freezegun import freeze_time

# Configuration pour les tests
os.environ['TESTING'] = '1'

@pytest.fixture
def temp_dir():
    """Fixture pour créer un répertoire temporaire"""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)

@pytest.fixture
def sample_config():
    """Configuration de test pour le trainer"""
    return {
        'model_type': 'PPO',
        'total_timesteps': 1000,
        'eval_freq': 500,
        'save_freq': 500,
        'n_eval_episodes': 1,
        'env_params': {
            'initial_balance': 10000.0,
            'transaction_fee': 0.001,
            'window_size': 20
        },
        'model_params': {
            'learning_rate': 0.0003,
            'n_steps': 2048,
            'batch_size': 64,
            'n_epochs': 10,
            'verbose': 0
        }
    }

@pytest.fixture
def mock_yfinance_download(monkeypatch, sample_crypto_data):
    """Mock yfinance download pour éviter les appels réseau dans les tests"""
    def mock_download(symbol, start, end, **kwargs):
        # Ajuster les données à la période demandée
        start_date = pd.to_datetime(start)
        end_date = pd.to_datetime(end)
        
        # Filtrer ou étendre les données selon la période
        if start_date < sample_crypto_data.index.min():
            # Étendre vers le passé si nécessaire
            additional_days = (sample_crypto_data.index.min() - start_date).days
            extended_dates = pd.date_range(start=start_date, periods=additional_days, freq='D')
            extended_data = sample_crypto_data.iloc[:1].copy()
            extended_data.index = [extended_dates[0]]
            for date in extended_dates[1:]:
                row = extended_data.iloc[-1:].copy()
                row.index = [date]
                # Variation aléatoire légère
                for col in ['Open', 'High', 'Low', 'Close']:
                    row[col] *= (1 + np.random.normal(0, 0.01))
                extended_data = pd.concat([extended_data, row])
            sample_data = pd.concat([extended_data, sample_crypto_data])
        else:
            sample_data = sample_crypto_data.copy()
        
        # Filtrer selon les dates demandées
        mask = (sample_data.index >= start_date) & (sample_data.index <= end_date)
        return sample_data.loc[mask]
    
    import yfinance as yf
    monkeypatch.setattr(yf, 'download', mock_download)
    return mock_download

@pytest.fixture
def sample_crypto_data():
    """Fixture pour des données crypto de test réelles (déplacée ici)"""
    dates = pd.date_range(start='2024-01-01', end='2024-01-31', freq='D')
    np.random.seed(42)  # Pour la reproductibilité
    
    # Simuler des données réalistes de crypto
    base_price = 45000  # Prix Bitcoin de base
    prices = []
    current_price = base_price
    
    for i in range(len(dates)):
        # Variation journalière réaliste (-5% à +5%)
        daily_change = np.random.normal(0, 0.02)  # 2% volatilité standard
        current_price *= (1 + daily_change)
        prices.append(current_price)
    
    # Générer OHLCV cohérent
    data = []
    for i, (date, close) in enumerate(zip(dates, prices)):
        # Open basé sur le close précédent
        open_price = prices[i-1] if i > 0 else close
        
        # High et Low autour du range open-close
        high = max(open_price, close) * (1 + abs(np.random.normal(0, 0.01)))
        low = min(open_price, close) * (1 - abs(np.random.normal(0, 0.01)))
        
        volume = np.random.randint(100000, 1000000)
        
        data.append({
            'Date': date,
            'Open': open_price,
            'High': high,
            'Low': low,
            'Close': close,
            'Volume': volume
        })
    
    df = pd.DataFrame(data)
    df.set_index('Date', inplace=True)
    return df

@pytest.fixture
def sample_crypto_data_with_indicators(sample_crypto_data):
    """Fixture pour des données crypto avec indicateurs techniques"""
    from src.data.data_manager import DataPreprocessor
    return DataPreprocessor.add_technical_indicators(sample_crypto_data)

@pytest.fixture
def mock_model():
    """Mock du modèle PPO pour les tests"""
    model = Mock()
    model.learn = Mock()
    model.save = Mock()
    model.predict = Mock(return_value=(np.array([0]), None))  # Action Hold par défaut
    return model

@pytest.fixture
def frozen_time():
    """Fixture pour figer le temps pendant les tests"""
    with freeze_time("2024-09-17 10:00:00"):
        yield

@pytest.fixture(autouse=True)
def setup_test_environment(temp_dir, monkeypatch):
    """Configuration automatique de l'environnement de test"""
    # Créer des dossiers temporaires pour les tests
    cache_dir = temp_dir / "cache"
    models_dir = temp_dir / "models" 
    logs_dir = temp_dir / "logs"
    
    cache_dir.mkdir()
    models_dir.mkdir()
    logs_dir.mkdir()
    
    # Configurer les chemins pour les tests
    monkeypatch.setenv('CRYPTO_RL_CACHE_DIR', str(cache_dir))
    monkeypatch.setenv('CRYPTO_RL_MODELS_DIR', str(models_dir))
    monkeypatch.setenv('CRYPTO_RL_LOGS_DIR', str(logs_dir))
    
    return {
        'cache_dir': cache_dir,
        'models_dir': models_dir,
        'logs_dir': logs_dir,
        'temp_dir': temp_dir
    }

@pytest.fixture
def disable_logging(monkeypatch):
    """Désactive les logs pendant les tests pour plus de clarté"""
    import logging
    monkeypatch.setattr(logging, 'disable', lambda level: None)
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)