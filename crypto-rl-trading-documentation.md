# Documentation Technique - Système de Trading Crypto avec Apprentissage par Renforcement

## Vue d'ensemble du projet

### Objectif
Développer un système d'apprentissage par renforcement pour le trading automatisé de cryptomonnaies capable de :
1. **Entraîner** un agent RL sur des données historiques (ex: 2024)
2. **Valider** les performances sur une période différente (ex: 2025)  
3. **Surveiller** le marché en temps réel et générer des alertes d'achat/vente
4. **Gérer** un portefeuille virtuel avec suivi des performances

### Architecture Générale

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Data Layer    │    │   Training Layer │    │  Production     │
│                 │    │                  │    │  Layer          │
│ • Historic-Crypto│───▶│ • FinRL Framework│───▶│ • Live Trading  │
│ • Cache System  │    │ • RL Algorithms  │    │ • Notifications │
│ • Technical     │    │ • Backtesting    │    │ • Monitoring    │
│   Indicators    │    │ • Validation     │    │ • Risk Mgmt     │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

## Choix Techniques et Justifications

### 1. Framework Principal : FinRL
**Justification** : Framework mature et spécialisé dans l'apprentissage par renforcement financier
- Intégration native avec Stable-Baselines3 (PPO, DQN, A2C)
- Environnements pré-construits pour le trading
- Documentation extensive et communauté active
- Support des métriques financières standards

### 2. Source de Données : Historic-Crypto
**Justification** : API gratuite et fiable pour les données historiques
- Accès aux données OHLC de Coinbase Pro
- Données de qualité institutionnelle
- Pas de limitation de rate
- Compatible avec pandas pour l'analyse

### 3. Algorithme RL : PPO (Proximal Policy Optimization)
**Justification** : Meilleur compromis stabilité/performance pour le trading
- Robuste aux variations d'hyperparamètres
- Excellent pour les stratégies long terme
- Mécanisme de clipping prévenant les mises à jour destructives
- Performances stables documentées dans la littérature

### 4. Analyse Technique : TA-Lib
**Justification** : Standard industriel avec 200+ indicateurs
- Implémentations optimisées et éprouvées
- Support complet des indicateurs classiques (RSI, MACD, Bollinger Bands)
- Compatible avec pandas et numpy

### 5. Cache System : Redis + Pickle
**Justification** : Performance et persistence des données
- Redis pour le cache en mémoire ultra-rapide
- Pickle pour la sérialisation des DataFrames pandas
- Système de TTL pour la gestion automatique du cache

## Structure du Projet

```
crypto_rl_trading/
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── data_manager.py          # Gestion Historic-Crypto + Cache
│   │   ├── indicators.py            # Calculs indicateurs techniques
│   │   └── preprocessing.py         # Nettoyage et préparation données
│   ├── training/
│   │   ├── __init__.py
│   │   ├── environment.py           # Environnement FinRL personnalisé
│   │   ├── reward_functions.py      # Fonctions de récompense
│   │   ├── trainer.py               # Logique d'entraînement RL
│   │   └── backtester.py           # Système de backtesting
│   ├── production/
│   │   ├── __init__.py
│   │   ├── live_monitor.py          # Surveillance temps réel
│   │   ├── portfolio_manager.py     # Gestion du portefeuille
│   │   ├── notification_system.py   # Alertes email/SMS
│   │   └── risk_manager.py          # Gestion des risques
│   ├── models/
│   │   ├── __init__.py
│   │   └── model_manager.py         # Sauvegarde/chargement modèles
│   └── utils/
│       ├── __init__.py
│       ├── config.py                # Configuration globale
│       ├── logger.py                # Système de logging
│       └── metrics.py               # Métriques financières
├── config/
│   ├── trading_config.yaml          # Paramètres de trading
│   ├── model_config.yaml            # Hyperparamètres RL
│   └── data_config.yaml             # Configuration données
├── tests/
│   ├── test_data_manager.py
│   ├── test_environment.py
│   └── test_portfolio_manager.py
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_backtesting_analysis.ipynb
├── scripts/
│   ├── train_model.py               # Script d'entraînement
│   ├── validate_model.py            # Script de validation
│   └── run_live_trading.py          # Script de trading live
├── requirements.txt
├── setup.py
└── README.md
```

## Implémentation Détaillée

### 1. Data Manager avec Cache (data/data_manager.py)

```python
import redis
import pickle
import pandas as pd
from datetime import datetime, timedelta
from HistoricalCrypto import HistoricalData
from typing import Dict, Optional, Tuple
import hashlib
import logging

class CachedCryptoDataManager:
    """
    Gestionnaire de données crypto avec système de cache Redis
    pour éviter les téléchargements répétés
    """
    
    def __init__(self, redis_host='localhost', redis_port=6379, cache_ttl=3600):
        self.redis_client = redis.Redis(host=redis_host, port=redis_port, decode_responses=False)
        self.cache_ttl = cache_ttl  # TTL en secondes (1h par défaut)
        self.logger = logging.getLogger(__name__)
    
    def _generate_cache_key(self, symbol: str, start_date: str, end_date: str, granularity: int) -> str:
        """Génère une clé de cache unique basée sur les paramètres"""
        key_string = f"{symbol}_{start_date}_{end_date}_{granularity}"
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def get_historical_data(self, symbol: str, start_date: str, end_date: str, 
                          granularity: int = 86400) -> pd.DataFrame:
        """
        Récupère les données historiques avec cache
        
        Args:
            symbol: Pair de trading (ex: 'BTC-USD')
            start_date: Date début format 'YYYY-MM-DD'
            end_date: Date fin format 'YYYY-MM-DD' 
            granularity: Intervalle en secondes (86400 = 1 jour)
        
        Returns:
            DataFrame avec colonnes OHLCV
        """
        cache_key = self._generate_cache_key(symbol, start_date, end_date, granularity)
        
        # Vérifier le cache
        try:
            cached_data = self.redis_client.get(cache_key)
            if cached_data:
                self.logger.info(f"Données récupérées du cache pour {symbol}")
                return pickle.loads(cached_data)
        except Exception as e:
            self.logger.warning(f"Erreur lecture cache: {e}")
        
        # Télécharger depuis Historic-Crypto
        self.logger.info(f"Téléchargement des données {symbol} depuis {start_date} à {end_date}")
        try:
            historical_data = HistoricalData(
                symbol, 
                granularity, 
                start_date, 
                end_date
            ).retrieve_data()
            
            # Nettoyer et formater les données
            historical_data = self._clean_data(historical_data)
            
            # Sauvegarder en cache
            try:
                self.redis_client.setex(
                    cache_key, 
                    self.cache_ttl, 
                    pickle.dumps(historical_data)
                )
                self.logger.info(f"Données mises en cache pour {symbol}")
            except Exception as e:
                self.logger.warning(f"Erreur sauvegarde cache: {e}")
            
            return historical_data
            
        except Exception as e:
            self.logger.error(f"Erreur téléchargement données: {e}")
            raise
    
    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Nettoie et prépare les données"""
        df = df.dropna()
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        
        # Renommer colonnes pour cohérence
        column_mapping = {
            'open': 'Open',
            'high': 'High', 
            'low': 'Low',
            'close': 'Close',
            'volume': 'Volume'
        }
        df = df.rename(columns=column_mapping)
        
        return df
    
    def get_multiple_symbols(self, symbols: list, start_date: str, end_date: str,
                           granularity: int = 86400) -> Dict[str, pd.DataFrame]:
        """Récupère les données pour plusieurs symboles"""
        data_dict = {}
        for symbol in symbols:
            try:
                data_dict[symbol] = self.get_historical_data(
                    symbol, start_date, end_date, granularity
                )
            except Exception as e:
                self.logger.error(f"Erreur pour {symbol}: {e}")
                
        return data_dict
    
    def clear_cache(self, pattern: str = "*") -> int:
        """Vide le cache selon un pattern"""
        keys = self.redis_client.keys(pattern)
        if keys:
            return self.redis_client.delete(*keys)
        return 0
```

### 2. Environnement RL Personnalisé (training/environment.py)

```python
import gym
from gym import spaces
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
from finrl.env.env_stocktrading import StockTradingEnv
import talib as ta

class CryptoTradingEnvironment(StockTradingEnv):
    """
    Environnement de trading crypto personnalisé basé sur FinRL
    """
    
    def __init__(self, 
                 df: pd.DataFrame,
                 initial_amount: float = 10000,
                 transaction_cost_pct: float = 0.001,
                 reward_scaling: float = 1e-4,
                 tech_indicator_list: List[str] = None,
                 lookback: int = 252,
                 **kwargs):
        
        self.tech_indicator_list = tech_indicator_list or [
            'macd', 'rsi_30', 'cci_30', 'dx_30', 'bb_upper', 'bb_lower'
        ]
        
        # Ajouter les indicateurs techniques
        df = self._add_technical_indicators(df)
        
        super().__init__(
            df=df,
            stock_dim=1,  # Une seule crypto à la fois
            hmax=100,     # Position maximale
            initial_amount=initial_amount,
            transaction_cost_pct=transaction_cost_pct,
            reward_scaling=reward_scaling,
            tech_indicator_list=self.tech_indicator_list,
            **kwargs
        )
    
    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ajoute les indicateurs techniques au DataFrame"""
        df = df.copy()
        
        # MACD
        exp1 = df['Close'].ewm(span=12).mean()
        exp2 = df['Close'].ewm(span=26).mean()
        df['macd'] = exp1 - exp2
        
        # RSI
        df['rsi_30'] = ta.RSI(df['Close'].values, timeperiod=30)
        
        # CCI (Commodity Channel Index)
        df['cci_30'] = ta.CCI(df['High'].values, df['Low'].values, 
                              df['Close'].values, timeperiod=30)
        
        # DX (Directional Movement Index)
        df['dx_30'] = ta.DX(df['High'].values, df['Low'].values, 
                            df['Close'].values, timeperiod=30)
        
        # Bollinger Bands
        bb_upper, bb_middle, bb_lower = ta.BBANDS(df['Close'].values)
        df['bb_upper'] = bb_upper
        df['bb_lower'] = bb_lower
        
        # Remplir les valeurs NaN
        df = df.fillna(method='bfill').fillna(method='ffill')
        
        return df
    
    def _calculate_reward(self, actions: np.ndarray) -> float:
        """
        Fonction de récompense personnalisée multi-objectifs
        """
        # Portfolio value change
        portfolio_return = (self.asset_memory[-1] - self.asset_memory[-2]) / self.asset_memory[-2]
        
        # Risk penalty (volatility)
        if len(self.asset_memory) > 30:
            returns = np.diff(self.asset_memory[-30:]) / self.asset_memory[-31:-1]
            volatility_penalty = np.std(returns) * 0.1
        else:
            volatility_penalty = 0
        
        # Transaction cost penalty
        transaction_penalty = np.sum(np.abs(actions)) * self.transaction_cost_pct
        
        # Drawdown penalty
        peak = np.maximum.accumulate(self.asset_memory)
        drawdown = (peak[-1] - self.asset_memory[-1]) / peak[-1]
        drawdown_penalty = drawdown * 0.05
        
        reward = (portfolio_return * self.reward_scaling 
                 - volatility_penalty 
                 - transaction_penalty
                 - drawdown_penalty)
        
        return reward
```

### 3. Système d'Entraînement (training/trainer.py)

```python
import os
import yaml
import numpy as np
from datetime import datetime
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
import optuna
from typing import Dict, Any, Tuple

class CryptoRLTrainer:
    """
    Gestionnaire d'entraînement des modèles RL pour le trading crypto
    """
    
    def __init__(self, config_path: str = "config/model_config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model = None
        self.env = None
        self.eval_env = None
    
    def setup_environment(self, train_df, val_df, env_params: Dict[str, Any]):
        """Configure les environnements d'entraînement et de validation"""
        from src.training.environment import CryptoTradingEnvironment
        
        self.env = DummyVecEnv([lambda: CryptoTradingEnvironment(train_df, **env_params)])
        self.eval_env = DummyVecEnv([lambda: CryptoTradingEnvironment(val_df, **env_params)])
    
    def train_model(self, total_timesteps: int = 100000, 
                   model_name: str = None) -> PPO:
        """
        Entraîne le modèle PPO
        """
        if not model_name:
            model_name = f"crypto_ppo_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Configuration PPO depuis le fichier config
        ppo_params = self.config.get('ppo_params', {})
        
        self.model = PPO(
            "MlpPolicy",
            self.env,
            verbose=1,
            **ppo_params
        )
        
        # Callbacks pour l'évaluation
        eval_callback = EvalCallback(
            self.eval_env,
            best_model_save_path=f"./models/{model_name}/",
            log_path=f"./logs/{model_name}/",
            eval_freq=10000,
            deterministic=True,
            render=False,
            n_eval_episodes=5
        )
        
        # Entraînement
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=eval_callback,
            tb_log_name=model_name
        )
        
        # Sauvegarde finale
        self.model.save(f"./models/{model_name}/final_model")
        
        return self.model
    
    def optimize_hyperparameters(self, n_trials: int = 50) -> Dict[str, Any]:
        """
        Optimisation des hyperparamètres avec Optuna
        """
        def objective(trial):
            # Hyperparamètres à optimiser
            learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True)
            n_steps = trial.suggest_categorical('n_steps', [1024, 2048, 4096])
            batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])
            gamma = trial.suggest_float('gamma', 0.9, 0.9999)
            ent_coef = trial.suggest_float('ent_coef', 1e-8, 1e-1, log=True)
            
            # Créer le modèle avec les hyperparamètres suggérés
            model = PPO(
                "MlpPolicy",
                self.env,
                learning_rate=learning_rate,
                n_steps=n_steps,
                batch_size=batch_size,
                gamma=gamma,
                ent_coef=ent_coef,
                verbose=0
            )
            
            # Entraînement court pour évaluation
            model.learn(total_timesteps=20000)
            
            # Évaluation
            mean_reward = self._evaluate_model(model, n_eval_episodes=5)
            
            return mean_reward
        
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials)
        
        return study.best_params
    
    def _evaluate_model(self, model, n_eval_episodes: int = 10) -> float:
        """Évalue la performance du modèle"""
        total_rewards = []
        
        for _ in range(n_eval_episodes):
            obs = self.eval_env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, _ = self.eval_env.step(action)
                episode_reward += reward[0]
            
            total_rewards.append(episode_reward)
        
        return np.mean(total_rewards)
    
    def backtest_strategy(self, model, test_df, initial_amount: float = 10000) -> Dict[str, float]:
        """
        Effectue un backtest complet de la stratégie
        """
        from src.training.environment import CryptoTradingEnvironment
        
        test_env = CryptoTradingEnvironment(
            test_df,
            initial_amount=initial_amount,
            transaction_cost_pct=0.001
        )
        
        obs = test_env.reset()
        done = False
        actions_memory = []
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = test_env.step(action)
            actions_memory.append(action[0])
        
        # Calculer les métriques de performance
        portfolio_values = test_env.asset_memory
        daily_returns = np.diff(portfolio_values) / portfolio_values[:-1]
        
        metrics = {
            'total_return': (portfolio_values[-1] - initial_amount) / initial_amount,
            'annualized_return': np.mean(daily_returns) * 252,
            'volatility': np.std(daily_returns) * np.sqrt(252),
            'sharpe_ratio': (np.mean(daily_returns) * 252) / (np.std(daily_returns) * np.sqrt(252)),
            'max_drawdown': self._calculate_max_drawdown(portfolio_values),
            'final_portfolio_value': portfolio_values[-1]
        }
        
        return metrics, portfolio_values, actions_memory
    
    def _calculate_max_drawdown(self, portfolio_values):
        """Calcule le drawdown maximal"""
        peak = np.maximum.accumulate(portfolio_values)
        drawdown = (peak - portfolio_values) / peak
        return np.max(drawdown)
```

### 4. Surveillance Temps Réel (production/live_monitor.py)

```python
import asyncio
import websockets
import json
import logging
from datetime import datetime
import pandas as pd
import numpy as np
from stable_baselines3 import PPO
from src.data.data_manager import CachedCryptoDataManager
from src.production.portfolio_manager import PortfolioManager
from src.production.notification_system import NotificationSystem

class LiveTradingMonitor:
    """
    Système de surveillance temps réel pour le trading automatisé
    """
    
    def __init__(self, model_path: str, config: dict):
        self.model = PPO.load(model_path)
        self.config = config
        self.data_manager = CachedCryptoDataManager()
        self.portfolio_manager = PortfolioManager(config['initial_amount'])
        self.notification_system = NotificationSystem(config['notifications'])
        
        self.current_data = pd.DataFrame()
        self.is_monitoring = False
        self.logger = logging.getLogger(__name__)
    
    async def start_monitoring(self, symbols: list):
        """Démarre la surveillance temps réel"""
        self.is_monitoring = True
        self.logger.info(f"Démarrage surveillance pour {symbols}")
        
        # Initialiser avec données historiques récentes
        for symbol in symbols:
            recent_data = self.data_manager.get_historical_data(
                symbol, 
                (datetime.now() - pd.Timedelta(days=30)).strftime('%Y-%m-%d'),
                datetime.now().strftime('%Y-%m-%d'),
                granularity=3600  # 1 heure
            )
            self.current_data[symbol] = recent_data['Close']
        
        # Démarrer la surveillance WebSocket
        tasks = [self._monitor_symbol(symbol) for symbol in symbols]
        await asyncio.gather(*tasks)
    
    async def _monitor_symbol(self, symbol: str):
        """Surveille un symbole spécifique via WebSocket"""
        uri = f"wss://ws-feed.exchange.coinbase.com"
        
        subscribe_message = {
            "type": "subscribe",
            "channels": [{"name": "ticker", "product_ids": [symbol]}]
        }
        
        async with websockets.connect(uri) as websocket:
            await websocket.send(json.dumps(subscribe_message))
            
            while self.is_monitoring:
                try:
                    message = await websocket.recv()
                    data = json.loads(message)
                    
                    if data.get('type') == 'ticker':
                        await self._process_price_update(symbol, data)
                        
                except Exception as e:
                    self.logger.error(f"Erreur WebSocket pour {symbol}: {e}")
                    await asyncio.sleep(5)  # Attendre avant reconnexion
    
    async def _process_price_update(self, symbol: str, price_data: dict):
        """Traite une mise à jour de prix"""
        current_price = float(price_data['price'])
        timestamp = datetime.now()
        
        # Mettre à jour les données courantes
        self.current_data.loc[timestamp, f"{symbol}_price"] = current_price
        
        # Garder seulement les N dernières observations
        if len(self.current_data) > 1000:
            self.current_data = self.current_data.tail(1000)
        
        # Préparer les données pour le modèle
        if len(self.current_data) >= 30:  # Minimum de données nécessaires
            model_input = self._prepare_model_input(symbol)
            
            # Prédiction du modèle
            action, confidence = self.model.predict(model_input, deterministic=True)
            
            # Traiter l'action
            await self._process_trading_signal(symbol, action[0], confidence, current_price)
    
    def _prepare_model_input(self, symbol: str) -> np.ndarray:
        """Prépare les données d'entrée pour le modèle"""
        from src.data.indicators import TechnicalIndicators
        
        # Obtenir les données récentes
        recent_data = self.current_data.tail(100).copy()
        
        # Calculer les indicateurs techniques
        indicators = TechnicalIndicators()
        recent_data = indicators.add_all_indicators(recent_data, symbol)
        
        # Extraire les features utilisées lors de l'entraînement
        feature_columns = ['macd', 'rsi_30', 'cci_30', 'dx_30', 'bb_upper', 'bb_lower']
        
        return recent_data[feature_columns].iloc[-1].values.reshape(1, -1)
    
    async def _process_trading_signal(self, symbol: str, action: float, 
                                    confidence: float, current_price: float):
        """Traite un signal de trading"""
        # Définir les seuils d'action
        buy_threshold = 0.6
        sell_threshold = -0.6
        confidence_threshold = 0.7
        
        if confidence > confidence_threshold:
            if action > buy_threshold:
                await self._execute_buy_signal(symbol, current_price, confidence)
            elif action < sell_threshold:
                await self._execute_sell_signal(symbol, current_price, confidence)
    
    async def _execute_buy_signal(self, symbol: str, price: float, confidence: float):
        """Exécute un signal d'achat"""
        position = self.portfolio_manager.get_position(symbol)
        available_cash = self.portfolio_manager.get_available_cash()
        
        # Calculer la taille de position basée sur la confidence
        position_size = min(available_cash * 0.1 * confidence, available_cash * 0.2)
        
        if position_size > 100:  # Minimum de trade
            self.logger.info(f"Signal ACHAT pour {symbol} à {price}, confidence: {confidence:.2f}")
            
            # Enregistrer l'intention de trade
            trade_info = {
                'symbol': symbol,
                'action': 'BUY',
                'price': price,
                'size': position_size,
                'confidence': confidence,
                'timestamp': datetime.now()
            }
            
            # Envoyer notification
            await self.notification_system.send_trading_alert(trade_info)
            
            # Mettre à jour le portefeuille virtuel
            self.portfolio_manager.execute_trade('BUY', symbol, position_size / price, price)
    
    async def _execute_sell_signal(self, symbol: str, price: float, confidence: float):
        """Exécute un signal de vente"""
        position = self.portfolio_manager.get_position(symbol)
        
        if position > 0:
            # Vendre une partie de la position basée sur la confidence
            sell_size = min(position * 0.5 * confidence, position)
            
            self.logger.info(f"Signal VENTE pour {symbol} à {price}, confidence: {confidence:.2f}")
            
            trade_info = {
                'symbol': symbol,
                'action': 'SELL',
                'price': price,
                'size': sell_size,
                'confidence': confidence,
                'timestamp': datetime.now()
            }
            
            await self.notification_system.send_trading_alert(trade_info)
            self.portfolio_manager.execute_trade('SELL', symbol, sell_size, price)
    
    def stop_monitoring(self):
        """Arrête la surveillance"""
        self.is_monitoring = False
        self.logger.info("Arrêt de la surveillance")
    
    def get_performance_summary(self) -> dict:
        """Retourne un résumé des performances"""
        return self.portfolio_manager.get_performance_summary()
```

### 5. Système de Notifications (production/notification_system.py)

```python
import smtplib
import asyncio
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
import json
import aiohttp
from typing import Dict, Any

class NotificationSystem:
    """
    Système de notifications multi-canaux pour les alertes de trading
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.email_config = config.get('email', {})
        self.telegram_config = config.get('telegram', {})
        self.webhook_config = config.get('webhook', {})
    
    async def send_trading_alert(self, trade_info: Dict[str, Any]):
        """Envoie une alerte de trading via tous les canaux configurés"""
        message = self._format_trading_message(trade_info)
        
        tasks = []
        
        if self.email_config.get('enabled', False):
            tasks.append(self._send_email(message, trade_info))
        
        if self.telegram_config.get('enabled', False):
            tasks.append(self._send_telegram(message))
        
        if self.webhook_config.get('enabled', False):
            tasks.append(self._send_webhook(trade_info))
        
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
    
    def _format_trading_message(self, trade_info: Dict[str, Any]) -> str:
        """Formate le message d'alerte de trading"""
        action_emoji = "🟢" if trade_info['action'] == 'BUY' else "🔴"
        
        message = f"""
{action_emoji} SIGNAL DE TRADING CRYPTO RL

📊 Symbole: {trade_info['symbol']}
⚡ Action: {trade_info['action']}
💰 Prix: ${trade_info['price']:.2f}
📈 Taille: ${trade_info['size']:.2f}
🎯 Confidence: {trade_info['confidence']:.1%}
🕐 Timestamp: {trade_info['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}

🤖 Généré par votre AI Trading Bot
        """.strip()
        
        return message
    
    async def _send_email(self, message: str, trade_info: Dict[str, Any]):
        """Envoie une notification par email"""
        try:
            smtp_server = self.email_config['smtp_server']
            smtp_port = self.email_config['smtp_port']
            email = self.email_config['email']
            password = self.email_config['password']
            to_email = self.email_config['to_email']
            
            msg = MIMEMultipart()
            msg['From'] = email
            msg['To'] = to_email
            msg['Subject'] = f"🚨 Trading Alert: {trade_info['action']} {trade_info['symbol']}"
            
            msg.attach(MIMEText(message, 'plain'))
            
            server = smtplib.SMTP(smtp_server, smtp_port)
            server.starttls()
            server.login(email, password)
            
            text = msg.as_string()
            server.sendmail(email, to_email, text)
            server.quit()
            
            print(f"Email envoyé avec succès pour {trade_info['symbol']}")
            
        except Exception as e:
            print(f"Erreur envoi email: {e}")
    
    async def _send_telegram(self, message: str):
        """Envoie une notification via Telegram"""
        try:
            bot_token = self.telegram_config['bot_token']
            chat_id = self.telegram_config['chat_id']
            
            url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
            
            async with aiohttp.ClientSession() as session:
                async with session.post(url, data={
                    'chat_id': chat_id,
                    'text': message,
                    'parse_mode': 'HTML'
                }) as response:
                    if response.status == 200:
                        print("Message Telegram envoyé avec succès")
                    else:
                        print(f"Erreur envoi Telegram: {response.status}")
        
        except Exception as e:
            print(f"Erreur envoi Telegram: {e}")
    
    async def _send_webhook(self, trade_info: Dict[str, Any]):
        """Envoie les données via webhook"""
        try:
            webhook_url = self.webhook_config['url']
            headers = self.webhook_config.get('headers', {'Content-Type': 'application/json'})
            
            payload = {
                'timestamp': trade_info['timestamp'].isoformat(),
                'symbol': trade_info['symbol'],
                'action': trade_info['action'],
                'price': trade_info['price'],
                'size': trade_info['size'],
                'confidence': trade_info['confidence'],
                'source': 'crypto_rl_trading_bot'
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.post(webhook_url, json=payload, headers=headers) as response:
                    if response.status == 200:
                        print("Webhook envoyé avec succès")
                    else:
                        print(f"Erreur envoi webhook: {response.status}")
        
        except Exception as e:
            print(f"Erreur envoi webhook: {e}")
    
    async def send_daily_summary(self, portfolio_summary: Dict[str, Any]):
        """Envoie un résumé quotidien des performances"""
        message = f"""
📊 RÉSUMÉ QUOTIDIEN - TRADING BOT CRYPTO

💰 Valeur Portefeuille: ${portfolio_summary['total_value']:.2f}
📈 Performance Jour: {portfolio_summary['daily_return']:.2%}
📊 Performance Totale: {portfolio_summary['total_return']:.2%}
💹 Nombre de Trades: {portfolio_summary['total_trades']}
🎯 Taux de Réussite: {portfolio_summary['win_rate']:.1%}

🤖 Votre AI Trading Bot
        """.strip()
        
        await self._send_email(message, {'symbol': 'SUMMARY', 'action': 'DAILY_REPORT'})
        
        if self.telegram_config.get('enabled', False):
            await self._send_telegram(message)
```

## Configuration des Fichiers

### config/model_config.yaml

```yaml
# Configuration des hyperparamètres RL
ppo_params:
  learning_rate: 0.0003
  n_steps: 2048
  batch_size: 64
  n_epochs: 10
  gamma: 0.99
  gae_lambda: 0.95
  clip_range: 0.2
  ent_coef: 0.01
  vf_coef: 0.5
  max_grad_norm: 0.5
  target_kl: 0.01

# Configuration de l'environnement
environment:
  initial_amount: 10000
  transaction_cost_pct: 0.001
  reward_scaling: 1e-4
  tech_indicators:
    - macd
    - rsi_30
    - cci_30  
    - dx_30
    - bb_upper
    - bb_lower

# Configuration de l'entraînement
training:
  total_timesteps: 100000
  eval_freq: 10000
  n_eval_episodes: 5
  early_stopping_threshold: 0.95
```

### config/trading_config.yaml

```yaml
# Configuration générale du trading
trading:
  symbols:
    - BTC-USD
    - ETH-USD
  
  risk_management:
    max_position_size: 0.2  # 20% du portefeuille max par position
    stop_loss: -0.05        # Stop loss à -5%
    take_profit: 0.1        # Take profit à +10%
    max_drawdown: -0.15     # Arrêt si drawdown > 15%
  
  execution:
    min_trade_amount: 100
    confidence_threshold: 0.7
    rebalancing_frequency: 3600  # seconds

# Configuration des notifications
notifications:
  email:
    enabled: true
    smtp_server: smtp.gmail.com
    smtp_port: 587
    email: your_email@gmail.com
    password: your_app_password
    to_email: alerts@yourdomain.com
  
  telegram:
    enabled: true
    bot_token: YOUR_TELEGRAM_BOT_TOKEN
    chat_id: YOUR_CHAT_ID
  
  webhook:
    enabled: false
    url: https://your-webhook-url.com/trading-alerts
    headers:
      Content-Type: application/json
      Authorization: Bearer YOUR_TOKEN

# Configuration Redis pour le cache
cache:
  redis_host: localhost
  redis_port: 6379
  cache_ttl: 3600  # 1 heure
```

## Scripts d'Utilisation

### scripts/train_model.py

```python
#!/usr/bin/env python3
"""
Script d'entraînement du modèle RL
Usage: python scripts/train_model.py --symbol BTC-USD --train-start 2024-01-01 --train-end 2024-12-31
"""

import argparse
import yaml
from datetime import datetime
from src.data.data_manager import CachedCryptoDataManager
from src.training.trainer import CryptoRLTrainer

def main():
    parser = argparse.ArgumentParser(description='Entraîner un modèle RL pour le trading crypto')
    parser.add_argument('--symbol', required=True, help='Symbole crypto (ex: BTC-USD)')
    parser.add_argument('--train-start', required=True, help='Date début entraînement (YYYY-MM-DD)')
    parser.add_argument('--train-end', required=True, help='Date fin entraînement (YYYY-MM-DD)')
    parser.add_argument('--val-start', required=True, help='Date début validation (YYYY-MM-DD)')
    parser.add_argument('--val-end', required=True, help='Date fin validation (YYYY-MM-DD)')
    parser.add_argument('--timesteps', type=int, default=100000, help='Nombre de timesteps')
    parser.add_argument('--optimize', action='store_true', help='Optimiser les hyperparamètres')
    
    args = parser.parse_args()
    
    print(f"🚀 Démarrage de l'entraînement pour {args.symbol}")
    
    # Charger les données
    data_manager = CachedCryptoDataManager()
    
    print(f"📊 Chargement des données d'entraînement ({args.train_start} à {args.train_end})")
    train_data = data_manager.get_historical_data(args.symbol, args.train_start, args.train_end)
    
    print(f"📊 Chargement des données de validation ({args.val_start} à {args.val_end})")
    val_data = data_manager.get_historical_data(args.symbol, args.val_start, args.val_end)
    
    # Configuration de l'entraînement
    trainer = CryptoRLTrainer()
    
    # Configuration de l'environnement
    with open('config/model_config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    env_params = config['environment']
    trainer.setup_environment(train_data, val_data, env_params)
    
    if args.optimize:
        print("🔍 Optimisation des hyperparamètres...")
        best_params = trainer.optimize_hyperparameters(n_trials=20)
        print(f"✅ Meilleurs paramètres: {best_params}")
        
        # Mettre à jour la configuration
        config['ppo_params'].update(best_params)
        trainer.config = config
    
    # Entraînement
    model_name = f"{args.symbol.replace('-', '_')}_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    print(f"🤖 Entraînement du modèle {model_name} sur {args.timesteps} timesteps")
    model = trainer.train_model(total_timesteps=args.timesteps, model_name=model_name)
    
    # Backtest sur les données de validation
    print("📈 Backtesting sur les données de validation...")
    metrics, portfolio_values, actions = trainer.backtest_strategy(model, val_data)
    
    print("\n📊 RÉSULTATS DE VALIDATION:")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    
    print(f"\n✅ Modèle sauvegardé: ./models/{model_name}/final_model")

if __name__ == "__main__":
    main()
```

### scripts/run_live_trading.py

```python
#!/usr/bin/env python3
"""
Script de trading en temps réel
Usage: python scripts/run_live_trading.py --model ./models/BTC_USD_model_20250915/final_model
"""

import argparse
import asyncio
import yaml
from src.production.live_monitor import LiveTradingMonitor

async def main():
    parser = argparse.ArgumentParser(description='Lancer le trading en temps réel')
    parser.add_argument('--model', required=True, help='Chemin vers le modèle entraîné')
    parser.add_argument('--config', default='config/trading_config.yaml', help='Fichier de configuration')
    parser.add_argument('--symbols', nargs='+', default=['BTC-USD'], help='Symboles à surveiller')
    
    args = parser.parse_args()
    
    # Charger la configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    print(f"🚀 Démarrage du trading live avec le modèle: {args.model}")
    print(f"📊 Surveillance des symboles: {args.symbols}")
    
    # Créer le moniteur de trading
    monitor = LiveTradingMonitor(args.model, config)
    
    try:
        # Démarrer la surveillance
        await monitor.start_monitoring(args.symbols)
    except KeyboardInterrupt:
        print("\n⏹️  Arrêt demandé par l'utilisateur")
        monitor.stop_monitoring()
        
        # Afficher le résumé final
        summary = monitor.get_performance_summary()
        print("\n📊 RÉSUMÉ FINAL:")
        for key, value in summary.items():
            print(f"  {key}: {value}")
    
    except Exception as e:
        print(f"❌ Erreur: {e}")
        monitor.stop_monitoring()

if __name__ == "__main__":
    asyncio.run(main())
```

## Installation et Configuration

### requirements.txt

```text
# Core libraries
finrl==3.0.0
stable-baselines3==2.0.0
pandas==2.1.0
numpy==1.24.0
matplotlib==3.7.0
seaborn==0.12.0

# Data sources
HistoricalCrypto==0.1.8
ccxt==4.1.0
yfinance==0.2.0

# Technical analysis
TA-Lib==0.4.28
ta==0.10.2

# Machine learning
scikit-learn==1.3.0
optuna==3.3.0
tensorboard==2.13.0

# Production and monitoring
redis==4.6.0
websockets==11.0.2
aiohttp==3.8.0
asyncio-mqtt==0.16.1

# Configuration and utilities
PyYAML==6.0.1
python-dotenv==1.0.0
schedule==1.2.0

# Notifications
smtplib-ssl==1.0.0

# Development and testing
pytest==7.4.0
jupyter==1.0.0
ipykernel==6.25.0
black==23.7.0
flake8==6.0.0
```

## Guide de Développement Étape par Étape

### Étape 1: Installation et Configuration de Base

```bash
# Créer l'environnement virtuel
python -m venv crypto_rl_env
source crypto_rl_env/bin/activate  # Linux/Mac
# crypto_rl_env\Scripts\activate  # Windows

# Installer les dépendances
pip install -r requirements.txt

# Installer TA-Lib (peut nécessiter des dépendances système)
# Sur Ubuntu: sudo apt-get install ta-lib
# Sur macOS: brew install ta-lib
# Sur Windows: télécharger depuis https://www.lfd.uci.edu/~gohlke/pythonlibs/#ta-lib

# Démarrer Redis
redis-server

# Configurer les fichiers de config
cp config/model_config.yaml.template config/model_config.yaml
cp config/trading_config.yaml.template config/trading_config.yaml
```

### Étape 2: Test du Système de Cache

```python
# Test simple dans un notebook ou script
from src.data.data_manager import CachedCryptoDataManager

dm = CachedCryptoDataManager()
data = dm.get_historical_data('BTC-USD', '2024-01-01', '2024-02-01')
print(f"Données récupérées: {len(data)} lignes")
print(data.head())

# Deuxième appel doit être instantané (depuis le cache)
data2 = dm.get_historical_data('BTC-USD', '2024-01-01', '2024-02-01')
```

### Étape 3: Entraînement du Premier Modèle

```bash
# Entraîner un modèle simple
python scripts/train_model.py \
    --symbol BTC-USD \
    --train-start 2024-01-01 \
    --train-end 2024-10-31 \
    --val-start 2024-11-01 \
    --val-end 2024-12-31 \
    --timesteps 50000

# Avec optimisation d'hyperparamètres (plus long)
python scripts/train_model.py \
    --symbol BTC-USD \
    --train-start 2024-01-01 \
    --train-end 2024-10-31 \
    --val-start 2024-11-01 \
    --val-end 2024-12-31 \
    --timesteps 100000 \
    --optimize
```

### Étape 4: Test du Système de Notifications

```python
# Tester les notifications
from src.production.notification_system import NotificationSystem
import asyncio

config = {
    'email': {
        'enabled': True,
        'smtp_server': 'smtp.gmail.com',
        'smtp_port': 587,
        'email': 'your_email@gmail.com',
        'password': 'your_app_password',
        'to_email': 'alerts@yourdomain.com'
    }
}

ns = NotificationSystem(config)

trade_info = {
    'symbol': 'BTC-USD',
    'action': 'BUY',
    'price': 45000.0,
    'size': 1000.0,
    'confidence': 0.85,
    'timestamp': datetime.now()
}

# Test notification
asyncio.run(ns.send_trading_alert(trade_info))
```

### Étape 5: Déploiement en Mode Paper Trading

```bash
# Lancer le trading en mode simulation
python scripts/run_live_trading.py \
    --model ./models/BTC_USD_model_20250915/final_model \
    --symbols BTC-USD ETH-USD
```

## Points d'Attention pour Claude 4

### Architecture Modulaire
- Chaque composant est indépendant et testable
- Interfaces claires entre les modules
- Configuration externalisée dans des fichiers YAML

### Gestion d'Erreurs
- Toutes les fonctions critiques incluent des try/catch
- Logging détaillé pour le debugging
- Mécanismes de recovery automatique

### Performance et Cache
- Redis pour éviter les re-téléchargements
- Cache TTL configurable
- Données optimisées pour les calculs vectorisés

### Extensibilité
- Nouveau symboles facilement ajoutables
- Nouveaux algorithmes RL intégrables via l'interface commune
- Nouveaux canaux de notification simples à ajouter

### Sécurité et Production
- Séparation des environnements dev/prod
- Gestion sécurisée des clés API
- Monitoring et alerting complets

Cette architecture vous permet de développer progressivement chaque composant, de les tester individuellement, puis de les intégrer dans un système complet de trading automatisé par RL.