
# ÉTAPE 3: Feature engineering avancé
import ta
import numpy as np
import pandas as pd

class AdvancedFeatureEngineer:
    def __init__(self):
        self.scalers = {}

    def create_technical_features(self, df):
        """Ajoute des indicateurs techniques avancés"""
        
        # Nettoyer les colonnes multi-index si nécessaire
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
        
        # S'assurer que nous avons les colonnes de base
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Colonne manquante: {col}")
        
        # Version simplifiée avec les indicateurs les plus importants
        try:
            # Indicateurs de momentum (les plus fiables)
            df['rsi_14'] = ta.momentum.RSIIndicator(df['Close'], window=14).rsi()
            df['rsi_7'] = ta.momentum.RSIIndicator(df['Close'], window=7).rsi()

            # Indicateurs de tendance essentiels
            df['ema_12'] = ta.trend.EMAIndicator(df['Close'], window=12).ema_indicator()
            df['ema_26'] = ta.trend.EMAIndicator(df['Close'], window=26).ema_indicator()
            df['macd'] = ta.trend.MACD(df['Close']).macd()
            df['macd_signal'] = ta.trend.MACD(df['Close']).macd_signal()

            # Indicateurs de volatilité (Bollinger Bands)
            bb = ta.volatility.BollingerBands(df['Close'])
            df['bb_high'] = bb.bollinger_hband()
            df['bb_low'] = bb.bollinger_lband()
            df['bb_width'] = (df['bb_high'] - df['bb_low']) / df['Close']

            # Features de prix essentielles
            df['returns'] = df['Close'].pct_change()
            df['volatility_20'] = df['returns'].rolling(window=20).std()

            # Features de volume simplifiées
            df['volume_sma'] = df['Volume'].rolling(window=20).mean()
            df['volume_ratio'] = df['Volume'] / df['volume_sma']

            # Features temporelles (simplifiées)
            df['day_of_week'] = df.index.dayofweek if hasattr(df.index, 'dayofweek') else 0
            
        except Exception as e:
            print(f"Erreur lors de la création des features: {e}")
            # En cas d'erreur, ajouter seulement des features de base
            df['returns'] = df['Close'].pct_change()
            df['volatility_5'] = df['returns'].rolling(window=5).std()
            df['sma_20'] = df['Close'].rolling(window=20).mean()

        return df

    def normalize_features_robust(self, df, fit=True):
        """Normalisation robuste des features"""
        from sklearn.preprocessing import RobustScaler

        feature_cols = [col for col in df.columns if col not in ['Open', 'High', 'Low', 'Close', 'Volume']]

        for col in feature_cols:
            if col in df.columns:
                # Remplacer les valeurs infinies et les NaN
                df[col] = df[col].replace([np.inf, -np.inf], np.nan)
                
                # Remplir les NaN avec des valeurs raisonnables
                if df[col].isna().all():
                    df[f'{col}_norm'] = 0.0
                else:
                    if fit:
                        scaler = RobustScaler()
                        # Utiliser seulement les valeurs non-NaN pour fit
                        valid_data = df[[col]].dropna()
                        if len(valid_data) > 0:
                            scaler.fit(valid_data)
                            # Appliquer le scaler à toutes les données
                            df_filled = df[[col]].fillna(df[col].median())
                            df[f'{col}_norm'] = scaler.transform(df_filled).flatten()
                            self.scalers[col] = scaler
                        else:
                            df[f'{col}_norm'] = 0.0
                    else:
                        if col in self.scalers:
                            df_filled = df[[col]].fillna(df[col].median())
                            df[f'{col}_norm'] = self.scalers[col].transform(df_filled).flatten()
                        else:
                            df[f'{col}_norm'] = 0.0
                
                # Limiter les valeurs extrêmes (clipper entre -5 et 5)
                df[f'{col}_norm'] = np.clip(df[f'{col}_norm'], -5, 5)

        return df
