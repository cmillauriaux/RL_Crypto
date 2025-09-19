
# ÉTAPE 3: Feature engineering avancé
import ta
import numpy as np

class AdvancedFeatureEngineer:
    def __init__(self):
        self.scalers = {}

    def create_technical_features(self, df):
        """Ajoute des indicateurs techniques avancés"""

        # Indicateurs de momentum
        df['rsi_14'] = ta.momentum.RSIIndicator(df['Close'], window=14).rsi()
        df['rsi_7'] = ta.momentum.RSIIndicator(df['Close'], window=7).rsi()
        df['stoch_k'] = ta.momentum.StochasticOscillator(df['High'], df['Low'], df['Close']).stoch()

        # Indicateurs de tendance
        df['ema_12'] = ta.trend.EMAIndicator(df['Close'], window=12).ema_indicator()
        df['ema_26'] = ta.trend.EMAIndicator(df['Close'], window=26).ema_indicator()
        df['macd'] = ta.trend.MACD(df['Close']).macd()
        df['macd_signal'] = ta.trend.MACD(df['Close']).macd_signal()
        df['adx'] = ta.trend.ADXIndicator(df['High'], df['Low'], df['Close']).adx()

        # Indicateurs de volatilité
        df['bb_high'] = ta.volatility.BollingerBands(df['Close']).bollinger_hband()
        df['bb_low'] = ta.volatility.BollingerBands(df['Close']).bollinger_lband()
        df['bb_width'] = (df['bb_high'] - df['bb_low']) / df['Close']
        df['atr'] = ta.volatility.AverageTrueRange(df['High'], df['Low'], df['Close']).average_true_range()

        # Indicateurs de volume
        df['volume_sma'] = df['Volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['Volume'] / df['volume_sma']
        df['mfi'] = ta.volume.MFIIndicator(df['High'], df['Low'], df['Close'], df['Volume']).money_flow_index()

        # Features de prix
        df['returns'] = df['Close'].pct_change()
        df['log_returns'] = np.log(df['Close'] / df['Close'].shift(1))
        df['volatility_20'] = df['returns'].rolling(window=20).std()
        df['skewness'] = df['returns'].rolling(window=20).skew()
        df['kurtosis'] = df['returns'].rolling(window=20).kurt()

        # Features temporelles
        df['hour'] = df.index.hour if hasattr(df.index, 'hour') else 0
        df['day_of_week'] = df.index.dayofweek if hasattr(df.index, 'dayofweek') else 0
        df['month'] = df.index.month if hasattr(df.index, 'month') else 0

        return df

    def normalize_features_robust(self, df, fit=True):
        """Normalisation robuste des features"""
        from sklearn.preprocessing import RobustScaler

        feature_cols = [col for col in df.columns if col not in ['Open', 'High', 'Low', 'Close', 'Volume']]

        for col in feature_cols:
            if fit:
                scaler = RobustScaler()
                df[f'{col}_norm'] = scaler.fit_transform(df[[col]])
                self.scalers[col] = scaler
            else:
                if col in self.scalers:
                    df[f'{col}_norm'] = self.scalers[col].transform(df[[col]])

        return df
