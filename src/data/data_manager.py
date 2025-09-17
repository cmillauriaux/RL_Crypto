"""
Gestionnaire de données crypto avec cache fichier (sans Redis)
Utilise yfinance comme source de données alternative
"""

import os
import pickle
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from typing import Dict, Optional, List
import hashlib
import logging
from pathlib import Path

class SimpleCryptoDataManager:
    """
    Gestionnaire de données crypto avec système de cache fichier
    pour éviter les téléchargements répétés
    """
    
    def __init__(self, cache_dir: str = "cache", cache_ttl_hours: int = 24):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.cache_ttl = timedelta(hours=cache_ttl_hours)
        self.logger = logging.getLogger(__name__)
        
        # Configuration du logging
        logging.basicConfig(level=logging.INFO)
    
    def _generate_cache_key(self, symbol: str, start_date: str, end_date: str, interval: str) -> str:
        """Génère une clé de cache unique basée sur les paramètres"""
        key_string = f"{symbol}_{start_date}_{end_date}_{interval}"
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def _get_cache_path(self, cache_key: str) -> Path:
        """Retourne le chemin du fichier de cache"""
        return self.cache_dir / f"{cache_key}.pkl"
    
    def _is_cache_valid(self, cache_path: Path) -> bool:
        """Vérifie si le cache est encore valide"""
        if not cache_path.exists():
            return False
        
        file_time = datetime.fromtimestamp(cache_path.stat().st_mtime)
        return datetime.now() - file_time < self.cache_ttl
    
    def get_historical_data(self, symbol: str, start_date: str, end_date: str, 
                          interval: str = "1d") -> pd.DataFrame:
        """
        Récupère les données historiques avec cache
        
        Args:
            symbol: Symbole crypto (ex: 'BTC-USD', 'ETH-USD')
            start_date: Date début format 'YYYY-MM-DD'
            end_date: Date fin format 'YYYY-MM-DD' 
            interval: Intervalle de temps ('1d', '1h', '1m')
        
        Returns:
            DataFrame avec colonnes OHLCV
        """
        cache_key = self._generate_cache_key(symbol, start_date, end_date, interval)
        cache_path = self._get_cache_path(cache_key)
        
        # Vérifier le cache
        if self._is_cache_valid(cache_path):
            try:
                with open(cache_path, 'rb') as f:
                    data = pickle.load(f)
                self.logger.info(f"Données récupérées du cache pour {symbol}")
                return data
            except Exception as e:
                self.logger.warning(f"Erreur lecture cache: {e}")
        
        # Télécharger depuis yfinance
        self.logger.info(f"Téléchargement des données {symbol} depuis {start_date} à {end_date}")
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(start=start_date, end=end_date, interval=interval)
            
            if data.empty:
                raise ValueError(f"Aucune donnée trouvée pour {symbol}")
            
            # Nettoyer et formater les données
            data = self._clean_data(data)
            
            # Sauvegarder en cache
            try:
                with open(cache_path, 'wb') as f:
                    pickle.dump(data, f)
                self.logger.info(f"Données mises en cache pour {symbol}")
            except Exception as e:
                self.logger.warning(f"Erreur sauvegarde cache: {e}")
            
            return data
            
        except Exception as e:
            self.logger.error(f"Erreur téléchargement données pour {symbol}: {e}")
            raise
    
    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Nettoie et prépare les données"""
        # Supprimer les lignes avec des valeurs manquantes
        df = df.dropna()
        
        # S'assurer que l'index est datetime
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        
        # Trier par date
        df = df.sort_index()
        
        # Standardiser les noms de colonnes (yfinance utilise déjà Open, High, Low, Close, Volume)
        expected_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        
        # Vérifier que toutes les colonnes nécessaires sont présentes
        missing_columns = [col for col in expected_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Colonnes manquantes: {missing_columns}")
        
        # Garder seulement les colonnes nécessaires
        df = df[expected_columns]
        
        return df
    
    def get_multiple_symbols(self, symbols: List[str], start_date: str, end_date: str,
                           interval: str = "1d") -> Dict[str, pd.DataFrame]:
        """Récupère les données pour plusieurs symboles"""
        data_dict = {}
        for symbol in symbols:
            try:
                data_dict[symbol] = self.get_historical_data(
                    symbol, start_date, end_date, interval
                )
                self.logger.info(f"Données récupérées pour {symbol}: {len(data_dict[symbol])} lignes")
            except Exception as e:
                self.logger.error(f"Erreur pour {symbol}: {e}")
                
        return data_dict
    
    def clear_cache(self, pattern: str = "*") -> int:
        """Vide le cache selon un pattern"""
        cache_files = list(self.cache_dir.glob(f"{pattern}.pkl"))
        count = 0
        for file_path in cache_files:
            try:
                file_path.unlink()
                count += 1
            except Exception as e:
                self.logger.error(f"Erreur suppression {file_path}: {e}")
        
        self.logger.info(f"{count} fichiers de cache supprimés")
        return count
    
    def get_cache_info(self) -> Dict[str, int]:
        """Retourne des informations sur le cache"""
        cache_files = list(self.cache_dir.glob("*.pkl"))
        total_size = sum(f.stat().st_size for f in cache_files)
        
        return {
            "file_count": len(cache_files),
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "cache_dir": str(self.cache_dir)
        }
    
    def get_available_symbols(self) -> List[str]:
        """Retourne une liste des symboles crypto populaires"""
        return [
            'BTC-USD', 'ETH-USD', 'BNB-USD', 'XRP-USD', 'ADA-USD',
            'SOL-USD', 'DOGE-USD', 'DOT-USD', 'AVAX-USD', 'SHIB-USD',
            'MATIC-USD', 'LTC-USD', 'UNI-USD', 'LINK-USD', 'ATOM-USD'
        ]


class DataPreprocessor:
    """
    Classe pour le préprocessing des données avant l'entraînement
    """
    
    @staticmethod
    def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """Ajoute des indicateurs techniques de base"""
        df = df.copy()
        
        # Simple Moving Averages
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        
        # Exponential Moving Averages
        df['EMA_12'] = df['Close'].ewm(span=12).mean()
        df['EMA_26'] = df['Close'].ewm(span=26).mean()
        
        # MACD
        df['MACD'] = df['EMA_12'] - df['EMA_26']
        df['MACD_signal'] = df['MACD'].ewm(span=9).mean()
        df['MACD_histogram'] = df['MACD'] - df['MACD_signal']
        
        # RSI
        df['RSI'] = DataPreprocessor._calculate_rsi(df['Close'])
        
        # Bollinger Bands
        df['BB_middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['BB_upper'] = df['BB_middle'] + (bb_std * 2)
        df['BB_lower'] = df['BB_middle'] - (bb_std * 2)
        df['BB_width'] = df['BB_upper'] - df['BB_lower']
        df['BB_position'] = (df['Close'] - df['BB_lower']) / (df['BB_upper'] - df['BB_lower'])
        
        # Volume indicators
        df['Volume_SMA'] = df['Volume'].rolling(window=20).mean()
        df['Volume_ratio'] = df['Volume'] / df['Volume_SMA']
        
        # Price changes
        df['Price_change'] = df['Close'].pct_change()
        df['Price_change_1h'] = df['Close'].pct_change(periods=1)
        df['Price_change_24h'] = df['Close'].pct_change(periods=24) if len(df) > 24 else 0
        
        # Volatility
        df['Volatility'] = df['Price_change'].rolling(window=20).std()
        
        # Supprimer les valeurs NaN
        df = df.bfill().ffill()
        
        return df
    
    @staticmethod
    def _calculate_rsi(prices: pd.Series, window: int = 14) -> pd.Series:
        """Calcule le RSI (Relative Strength Index)"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    @staticmethod
    def normalize_data(df: pd.DataFrame, columns: List[str] = None) -> pd.DataFrame:
        """Normalise les données pour l'entraînement"""
        df = df.copy()
        
        if columns is None:
            # Colonnes à normaliser par défaut
            columns = ['Open', 'High', 'Low', 'Close', 'Volume', 
                      'SMA_20', 'SMA_50', 'EMA_12', 'EMA_26', 'MACD', 'MACD_signal']
        
        for col in columns:
            if col in df.columns:
                # Normalisation min-max
                min_val = df[col].min()
                max_val = df[col].max()
                if max_val != min_val:
                    df[f'{col}_normalized'] = (df[col] - min_val) / (max_val - min_val)
                else:
                    df[f'{col}_normalized'] = 0.5
        
        return df
    
    @staticmethod
    def create_features_for_ml(df: pd.DataFrame) -> pd.DataFrame:
        """Crée les features finales pour l'apprentissage automatique"""
        df = DataPreprocessor.add_technical_indicators(df)
        
        # Sélectionner les features importantes
        feature_columns = [
            'RSI', 'MACD', 'MACD_signal', 'MACD_histogram',
            'BB_position', 'BB_width', 'Volume_ratio', 
            'Price_change', 'Volatility'
        ]
        
        # Ajouter les features de prix relatives
        df['High_Low_ratio'] = df['High'] / df['Low']
        df['Close_Open_ratio'] = df['Close'] / df['Open']
        
        feature_columns.extend(['High_Low_ratio', 'Close_Open_ratio'])
        
        # S'assurer que toutes les features sont présentes
        available_features = [col for col in feature_columns if col in df.columns]
        
        if not available_features:
            raise ValueError("Aucune feature disponible après preprocessing")
        
        return df[['Open', 'High', 'Low', 'Close', 'Volume'] + available_features]