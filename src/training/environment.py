"""
Environnement de trading RL simplifié
Version de base pour commencer l'entraînement
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Any
import logging

class SimpleCryptoTradingEnv(gym.Env):
    """
    Environnement de trading crypto simplifié pour l'apprentissage par renforcement
    """
    
    def __init__(self, 
                 df: pd.DataFrame,
                 initial_balance: float = 10000.0,
                 transaction_cost: float = 0.001,  # 0.1%
                 lookback_window: int = 20):
        
        super(SimpleCryptoTradingEnv, self).__init__()
        
        self.df = df.copy()
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.lookback_window = lookback_window
        
        # État de l'environnement
        self.current_step = 0
        self.balance = initial_balance
        self.crypto_held = 0.0
        self.total_asset_value = initial_balance
        
        # Historique pour le calcul des récompenses
        self.asset_history = [initial_balance]
        self.action_history = []
        
        # Features utilisées (indicateurs techniques)
        self.feature_columns = [
            'RSI', 'MACD', 'MACD_signal', 'BB_position', 
            'Volume_ratio', 'Price_change', 'Volatility'
        ]
        
        # Vérifier que les features sont présentes
        missing_features = [col for col in self.feature_columns if col not in df.columns]
        if missing_features:
            raise ValueError(f"Features manquantes: {missing_features}")
        
        # Normaliser les features
        self._normalize_features()
        
        # Spaces
        # Observation: features techniques + état du portefeuille
        n_features = len(self.feature_columns) + 3  # +3 pour balance, crypto_held, total_value
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=(n_features,), dtype=np.float32
        )
        
        # Action: 3 actions possibles (Hold=0, Buy=1, Sell=2)
        self.action_space = spaces.Discrete(3)
        
        self.logger = logging.getLogger(__name__)
        
    def _normalize_features(self):
        """Normalise les features techniques"""
        for col in self.feature_columns:
            if col in self.df.columns:
                mean_val = self.df[col].mean()
                std_val = self.df[col].std()
                if std_val != 0:
                    self.df[f'{col}_norm'] = (self.df[col] - mean_val) / std_val
                else:
                    self.df[f'{col}_norm'] = 0
        
        # Mettre à jour les noms des colonnes
        self.feature_columns = [f'{col}_norm' for col in self.feature_columns]
    
    def reset(self, seed=None, options=None) -> np.ndarray:
        """Remet l'environnement à zéro"""
        if seed is not None:
            np.random.seed(seed)
        
        self.current_step = self.lookback_window
        self.balance = self.initial_balance
        self.crypto_held = 0.0
        self.total_asset_value = self.initial_balance
        self.asset_history = [self.initial_balance] * (self.lookback_window + 1)
        self.action_history = []
        
        return self._get_observation(), {}
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Exécute une action dans l'environnement"""
        if self.current_step >= len(self.df) - 1:
            return self._get_observation(), 0, True, False, {}
        
        # Prix actuel
        current_price = self.df.iloc[self.current_step]['Close']
        
        # Exécuter l'action
        self._execute_action(action, current_price)
        
        # Calculer la valeur totale du portefeuille
        self.total_asset_value = self.balance + (self.crypto_held * current_price)
        self.asset_history.append(self.total_asset_value)
        self.action_history.append(action)
        
        # Calculer la récompense
        reward = self._calculate_reward()
        
        # Passer au pas suivant
        self.current_step += 1
        
        # Vérifier si l'épisode est terminé
        terminated = self.current_step >= len(self.df) - 1
        truncated = False  # Pas de troncature pour ce cas d'usage
        
        # Informations supplémentaires
        info = {
            'balance': self.balance,
            'crypto_held': self.crypto_held,
            'total_value': self.total_asset_value,
            'current_price': current_price,
            'action': action,
            'reward': reward
        }
        
        return self._get_observation(), reward, terminated, truncated, info
    
    def _execute_action(self, action: int, current_price: float):
        """Exécute l'action de trading"""
        if action == 1:  # Buy
            # Acheter avec tout le solde disponible
            if self.balance > 0:
                # Calculer le montant après frais de transaction
                amount_to_invest = self.balance * (1 - self.transaction_cost)
                crypto_to_buy = amount_to_invest / current_price
                
                self.crypto_held += crypto_to_buy
                self.balance = 0
        
        elif action == 2:  # Sell
            # Vendre toute la crypto détenue
            if self.crypto_held > 0:
                # Calculer le montant après frais de transaction
                amount_received = (self.crypto_held * current_price) * (1 - self.transaction_cost)
                
                self.balance += amount_received
                self.crypto_held = 0
        
        # action == 0 : Hold - ne rien faire
    
    def _calculate_reward(self) -> float:
        """Calcule la récompense basée sur la performance du portefeuille"""
        if len(self.asset_history) < 2:
            return 0
        
        # Rendement de base (changement de valeur du portefeuille)
        portfolio_return = (self.asset_history[-1] - self.asset_history[-2]) / self.asset_history[-2]
        
        # Pénalité pour la volatilité excessive
        if len(self.asset_history) >= 10:
            recent_returns = []
            for i in range(len(self.asset_history) - 10, len(self.asset_history)):
                if i > 0:
                    ret = (self.asset_history[i] - self.asset_history[i-1]) / self.asset_history[i-1]
                    recent_returns.append(ret)
            
            if recent_returns:
                volatility_penalty = np.std(recent_returns) * 0.1
            else:
                volatility_penalty = 0
        else:
            volatility_penalty = 0
        
        # Pénalité pour les actions excessives (éviter le overtrading)
        if len(self.action_history) >= 5:
            recent_actions = self.action_history[-5:]
            action_penalty = (len([a for a in recent_actions if a != 0]) / len(recent_actions)) * 0.05
        else:
            action_penalty = 0
        
        # Récompense finale
        reward = portfolio_return - volatility_penalty - action_penalty
        
        # Scaling pour stabiliser l'entraînement
        reward *= 100
        
        return reward
    
    def _get_observation(self) -> np.ndarray:
        """Obtient l'observation actuelle"""
        if self.current_step >= len(self.df):
            # Retourner la dernière observation valide
            self.current_step = len(self.df) - 1
        
        # Features techniques
        technical_features = []
        for col in self.feature_columns:
            if col in self.df.columns:
                technical_features.append(self.df.iloc[self.current_step][col])
            else:
                technical_features.append(0.0)
        
        # État du portefeuille (normalisé)
        current_price = self.df.iloc[self.current_step]['Close']
        portfolio_features = [
            self.balance / self.initial_balance,  # Balance relative
            (self.crypto_held * current_price) / self.initial_balance,  # Valeur crypto relative
            self.total_asset_value / self.initial_balance  # Valeur totale relative
        ]
        
        observation = np.array(technical_features + portfolio_features, dtype=np.float32)
        
        # Vérifier les valeurs invalides
        observation = np.nan_to_num(observation, nan=0.0, posinf=1.0, neginf=-1.0)
        
        return observation
    
    def render(self, mode='human'):
        """Affiche l'état actuel de l'environnement"""
        if mode == 'human':
            current_price = self.df.iloc[self.current_step]['Close']
            print(f"Step: {self.current_step}")
            print(f"Balance: ${self.balance:.2f}")
            print(f"Crypto held: {self.crypto_held:.6f}")
            print(f"Current price: ${current_price:.2f}")
            print(f"Total value: ${self.total_asset_value:.2f}")
            print(f"Return: {((self.total_asset_value / self.initial_balance) - 1) * 100:.2f}%")
            print("=" * 50)
    
    def get_performance_metrics(self) -> Dict[str, float]:
        """Calcule les métriques de performance"""
        if len(self.asset_history) < 2:
            return {}
        
        # Retour total
        total_return = (self.asset_history[-1] / self.asset_history[0]) - 1
        
        # Retours quotidiens
        daily_returns = []
        for i in range(1, len(self.asset_history)):
            ret = (self.asset_history[i] / self.asset_history[i-1]) - 1
            daily_returns.append(ret)
        
        if daily_returns:
            # Ratio de Sharpe (approximatif)
            mean_return = np.mean(daily_returns)
            std_return = np.std(daily_returns)
            sharpe_ratio = mean_return / std_return if std_return != 0 else 0
            
            # Drawdown maximum
            peak = np.maximum.accumulate(self.asset_history)
            drawdown = (peak - self.asset_history) / peak
            max_drawdown = np.max(drawdown)
        else:
            sharpe_ratio = 0
            max_drawdown = 0
        
        # Statistiques des actions
        action_counts = {0: 0, 1: 0, 2: 0}  # Hold, Buy, Sell
        for action in self.action_history:
            # Extraire la valeur si c'est un tableau numpy
            action_val = action.item() if isinstance(action, np.ndarray) else action
            # S'assurer que c'est un entier valide
            try:
                action_val = int(action_val)
                if action_val in action_counts:
                    action_counts[action_val] += 1
            except (ValueError, TypeError):
                # Si l'action n'est pas convertible en entier, ignorer
                continue
        
        total_actions = len(self.action_history)
        action_distribution = {
            'hold_pct': action_counts[0] / total_actions if total_actions > 0 else 0,
            'buy_pct': action_counts[1] / total_actions if total_actions > 0 else 0,
            'sell_pct': action_counts[2] / total_actions if total_actions > 0 else 0
        }
        
        return {
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'final_value': self.asset_history[-1],
            'total_trades': action_counts[1] + action_counts[2],
            **action_distribution
        }


class MultiCryptoTradingEnv(SimpleCryptoTradingEnv):
    """
    Environnement de trading pour plusieurs cryptomonnaies
    Version simplifiée pour le multi-asset trading
    """
    
    def __init__(self, 
                 data_dict: Dict[str, pd.DataFrame],
                 initial_balance: float = 10000.0,
                 transaction_cost: float = 0.001,
                 lookback_window: int = 20):
        
        self.symbols = list(data_dict.keys())
        self.data_dict = data_dict
        
        # Vérifier que tous les DataFrames ont la même longueur
        lengths = [len(df) for df in data_dict.values()]
        if len(set(lengths)) > 1:
            min_length = min(lengths)
            self.data_dict = {symbol: df.iloc[:min_length] for symbol, df in data_dict.items()}
        
        # Utiliser le premier DataFrame pour l'initialisation de base
        first_df = list(data_dict.values())[0]
        
        super().__init__(first_df, initial_balance, transaction_cost, lookback_window)
        
        # Redéfinir les espaces pour le multi-crypto
        n_symbols = len(self.symbols)
        n_features_per_symbol = len(self.feature_columns)
        
        # Observation: features pour chaque crypto + état du portefeuille
        total_features = (n_features_per_symbol * n_symbols) + (n_symbols + 1)  # +1 pour balance
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=(total_features,), dtype=np.float32
        )
        
        # Action: pour chaque crypto (Hold=0, Buy=1, Sell=2)
        self.action_space = spaces.MultiDiscrete([3] * n_symbols)
        
        # État du portefeuille multi-crypto
        self.crypto_holdings = {symbol: 0.0 for symbol in self.symbols}
    
    def reset(self) -> np.ndarray:
        """Remet l'environnement multi-crypto à zéro"""
        self.current_step = self.lookback_window
        self.balance = self.initial_balance
        self.crypto_holdings = {symbol: 0.0 for symbol in self.symbols}
        self.total_asset_value = self.initial_balance
        self.asset_history = [self.initial_balance] * (self.lookback_window + 1)
        self.action_history = []
        
        return self._get_multi_observation()
    
    def _get_multi_observation(self) -> np.ndarray:
        """Obtient l'observation pour le trading multi-crypto"""
        observation = []
        
        # Features techniques pour chaque crypto
        for symbol in self.symbols:
            df = self.data_dict[symbol]
            for col in self.feature_columns:
                if col in df.columns and self.current_step < len(df):
                    observation.append(df.iloc[self.current_step][col])
                else:
                    observation.append(0.0)
        
        # État du portefeuille
        observation.append(self.balance / self.initial_balance)
        
        # Holdings pour chaque crypto
        for symbol in self.symbols:
            df = self.data_dict[symbol]
            if self.current_step < len(df):
                current_price = df.iloc[self.current_step]['Close']
                crypto_value = self.crypto_holdings[symbol] * current_price
                observation.append(crypto_value / self.initial_balance)
            else:
                observation.append(0.0)
        
        observation = np.array(observation, dtype=np.float32)
        observation = np.nan_to_num(observation, nan=0.0, posinf=1.0, neginf=-1.0)
        
        return observation