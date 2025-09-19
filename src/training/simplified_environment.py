"""
Version modifiée de l'environnement avec une fonction de récompense simplifiée
pour encourager l'apprentissage et le trading
"""

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Tuple, List
import logging
import sys
import os

# Ajouter le répertoire parent au path pour l'import
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from amelioration.feature_engineering import AdvancedFeatureEngineer
from amelioration.adaptive_window import AdaptiveWindowManager

class SimplifiedCryptoTradingEnv(gym.Env):
    """
    Environnement de trading crypto simplifié avec récompenses encourageant le trading
    """
    
    def __init__(self, df: pd.DataFrame, initial_balance: float = 10000, 
                 transaction_cost: float = 0.001, lookback_window: int = 20,
                 use_risk_aware_reward: bool = False, use_advanced_features: bool = True,
                 use_adaptive_window: bool = False):
        """
        Initialise l'environnement
        
        Args:
            df: DataFrame avec les données de marché et indicateurs techniques
            initial_balance: Balance initiale
            transaction_cost: Coût des transactions (en pourcentage)
            lookback_window: Fenêtre d'observation (utilisée comme base si adaptive)
            use_risk_aware_reward: Utiliser la fonction de récompense Risk-Aware améliorée
            use_advanced_features: Utiliser l'ingénierie des features avancées
            use_adaptive_window: Utiliser le window sliding adaptatif
        """
        super(SimplifiedCryptoTradingEnv, self).__init__()
        
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.lookback_window = lookback_window
        self.use_risk_aware_reward = use_risk_aware_reward
        self.use_advanced_features = use_advanced_features
        self.use_adaptive_window = use_adaptive_window
        
        # Initialiser le gestionnaire de fenêtre adaptative
        if self.use_adaptive_window:
            self.window_manager = AdaptiveWindowManager(
                min_window=5,
                max_window=50,
                base_window=lookback_window,
                volatility_lookback=20,
                adaptation_sensitivity=1.2  # Légèrement plus sensible
            )
            self.logger = logging.getLogger(__name__)
            self.logger.info("Window sliding adaptatif activé")
        
        # Appliquer l'ingénierie des features avancées si demandé
        if self.use_advanced_features:
            self.logger = logging.getLogger(__name__)
            self.logger.info("Application de l'ingénierie des features avancées...")
            
            self.feature_engineer = AdvancedFeatureEngineer()
            self.df = self.feature_engineer.create_technical_features(df.copy())
            self.df = self.feature_engineer.normalize_features_robust(self.df, fit=True)
            
            # Nettoyer les NaN créés par les indicateurs techniques
            self.df = self.df.ffill().bfill()
            
            self.logger.info(f"Features créées: {len(self.df.columns)} colonnes au total")
        else:
            self.df = df.copy()
        
        # Initialisation pour la fonction de récompense Risk-Aware
        if self.use_risk_aware_reward:
            self.portfolio_history = []
            self.returns_history = []
            self.risk_penalty = 0.1
            self.sharpe_weight = 0.3
            self.return_weight = 0.4
            self.drawdown_weight = 0.3
            
            # Variables pour tracking de l'activité (anti-passivité)
            self.recent_actions = []  # Historique des actions récentes
            self.hold_streak = 0  # Nombre consécutif d'actions HOLD
            self.total_trades = 0  # Nombre total de trades
            self.inactivity_penalty_weight = 1.0  # DRASTIQUEMENT augmenté pour forcer l'activité
        
        # Colonnes de features (exclure OHLCV)
        exclude_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'Adj Close']
        
        if self.use_advanced_features:
            # Utiliser les features normalisées créées par AdvancedFeatureEngineer
            self.feature_columns = [col for col in self.df.columns 
                                  if col.endswith('_norm') or 
                                  (col not in exclude_cols and 'norm' not in col)]
        else:
            # Mode classique sans features avancées
            self.feature_columns = [col for col in self.df.columns if col not in exclude_cols]
            # Normaliser les features basiques
            self._normalize_features()
        
        # Espace d'observation: dépend si on utilise le window sliding adaptatif
        if self.use_adaptive_window:
            # Espace d'observation: features moyennes + état portefeuille + info fenêtre
            n_features = len(self.feature_columns) + 3 + 2  # +3 pour portefeuille, +2 pour fenêtre adaptative
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf, 
                shape=(n_features,), dtype=np.float32
            )
        else:
            # Mode classique avec fenêtre fixe
            n_features = len(self.feature_columns) + 3  # +3 pour balance, crypto_held, total_value
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf, 
                shape=(n_features,), dtype=np.float32
            )
        
        # Action: 3 actions possibles (Hold=0, Buy=1, Sell=2)
        self.action_space = spaces.Discrete(3)
        
        self.logger = logging.getLogger(__name__)
        
    def _normalize_features(self):
        """Normalise les features techniques (mode classique seulement)"""
        if not self.use_advanced_features:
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
        self.price_history = []
        
        # Réinitialiser l'historique pour la fonction de récompense Risk-Aware
        if self.use_risk_aware_reward:
            self.portfolio_history = [self.initial_balance]
            self.returns_history = []
            self.recent_actions = []
            self.hold_streak = 0
            self.total_trades = 0
        
        # Réinitialiser le gestionnaire de fenêtre adaptative
        if self.use_adaptive_window:
            self.window_manager.reset()
        
        return self._get_observation(), {}
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Exécute une action dans l'environnement"""
        if self.current_step >= len(self.df) - 1:
            return self._get_observation(), 0, True, False, {}
        
        # Prix actuel et précédent
        current_price = self.df.iloc[self.current_step]['Close']
        prev_price = self.df.iloc[self.current_step - 1]['Close'] if self.current_step > 0 else current_price
        
        # Stocker l'état avant action
        prev_total_value = self.total_asset_value
        
        # Exécuter l'action
        self._execute_action(action, current_price)
        
        # Calculer la valeur totale du portefeuille
        self.total_asset_value = self.balance + (self.crypto_held * current_price)
        self.asset_history.append(self.total_asset_value)
        self.action_history.append(action)
        self.price_history.append(current_price)
        
        # Calculer la récompense simplifiée
        # Calculer la récompense
        if self.use_risk_aware_reward:
            reward = self._calculate_risk_aware_reward(action, current_price, prev_price, prev_total_value)
        else:
            reward = self._calculate_simplified_reward(action, current_price, prev_price, prev_total_value)
        
        # Passer au pas suivant
        self.current_step += 1
        
        # Vérifier si l'épisode est terminé
        terminated = self.current_step >= len(self.df) - 1
        truncated = False
        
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
                amount_to_invest = self.balance * (1 - self.transaction_cost)
                crypto_to_buy = amount_to_invest / current_price
                
                self.crypto_held += crypto_to_buy
                self.balance = 0
        
        elif action == 2:  # Sell
            # Vendre toute la crypto détenue
            if self.crypto_held > 0:
                amount_received = (self.crypto_held * current_price) * (1 - self.transaction_cost)
                
                self.balance += amount_received
                self.crypto_held = 0
        
        # action == 0 : Hold - ne rien faire
    
    def _calculate_simplified_reward(self, action: int, current_price: float, 
                                   prev_price: float, prev_total_value: float) -> float:
        """
        Fonction de récompense simplifiée qui encourage le trading intelligent
        """
        # Rendement du portefeuille
        portfolio_return = (self.total_asset_value - prev_total_value) / prev_total_value
        
        # Rendement du marché (hold simple)
        market_return = (current_price - prev_price) / prev_price
        
        # Récompense de base: surperformance du marché
        base_reward = portfolio_return - market_return
        
        # Bonus pour les bonnes actions de trading
        trading_bonus = 0
        if len(self.price_history) >= 2:
            price_change = (current_price - self.price_history[-2]) / self.price_history[-2]
            
            if action == 1 and price_change > 0.005:  # Buy avant hausse
                trading_bonus = 0.01
            elif action == 2 and price_change < -0.005:  # Sell avant baisse
                trading_bonus = 0.01
            elif action == 0:  # Hold ne reçoit pas de bonus mais pas de malus
                trading_bonus = 0
        
        # Récompense finale (sans pénalités excessives)
        reward = base_reward + trading_bonus
        
        # Scaling modéré
        reward *= 50
        
        return reward
    
    def _calculate_risk_aware_reward(self, action: int, current_price: float, 
                                   prev_price: float, prev_total_value: float) -> float:
        """
        Fonction de récompense Risk-Aware améliorée qui considère:
        - Retour vs marché
        - Ratio de Sharpe approximé
        - Pénalité pour drawdown excessif
        - Bonus pour trading intelligent (momentum)
        - NOUVEAU: Pénalité anti-passivité pour encourager le trading actif
        """
        # Tracking de l'activité
        self.recent_actions.append(action)
        if len(self.recent_actions) > 50:  # Garder seulement les 50 dernières actions
            self.recent_actions.pop(0)
        
        # Mettre à jour les compteurs d'activité
        if action == 0:  # HOLD
            self.hold_streak += 1
        else:  # BUY ou SELL
            self.hold_streak = 0
            self.total_trades += 1
        
        # 1. Rendements de base
        portfolio_return = (self.total_asset_value - prev_total_value) / prev_total_value
        market_return = (current_price - prev_price) / prev_price
        
        # Mettre à jour l'historique
        self.portfolio_history.append(self.total_asset_value)
        self.returns_history.append(portfolio_return)
        
        # 2. Récompense de base: surperformance du marché
        base_reward = portfolio_return - market_return
        
        # 3. Ajustement pour le risque (Sharpe-like)
        risk_adjusted_component = 0
        if len(self.returns_history) > 10:  # Besoin d'un historique minimum
            recent_returns = self.returns_history[-20:]  # 20 derniers retours
            mean_return = np.mean(recent_returns)
            std_return = np.std(recent_returns)
            if std_return > 0:
                risk_adjusted_component = mean_return / std_return
            else:
                risk_adjusted_component = 0
        
        # 4. Pénalité pour drawdown excessif
        drawdown_penalty = 0
        if len(self.portfolio_history) > 1:
            peak_values = np.maximum.accumulate(self.portfolio_history)
            current_dd = (peak_values[-1] - self.portfolio_history[-1]) / peak_values[-1]
            if current_dd > 0.05:  # Pénalise si drawdown > 5%
                drawdown_penalty = -max(0, current_dd - 0.05) * 10
        
        # 5. Bonus pour trading intelligent (momentum)
        momentum_bonus = 0
        if len(self.portfolio_history) >= 3:
            # Tendance sur les 3 derniers pas
            trend = sum([self.portfolio_history[i] - self.portfolio_history[i-1] 
                        for i in range(-2, 0)])
            if (action == 1 and trend > 0) or (action == 2 and trend < 0):
                momentum_bonus = 0.01
        
        # 6. NOUVEAU: Pénalité anti-passivité ULTRA-AGRESSIVE
        inactivity_penalty = 0
        
        # Pénalité exponentielle pour inactivité prolongée
        if self.hold_streak > 3:  # Seuil encore plus bas : 3 HOLD
            # Pénalité exponentielle qui devient insupportable
            inactivity_penalty -= (self.hold_streak - 3) ** 2 * 0.1  # Croissance quadratique
        
        # Pénalité massive pour ratio d'inactivité globale
        if len(self.recent_actions) >= 10:  # Réduction du seuil à 10
            hold_ratio = self.recent_actions.count(0) / len(self.recent_actions)
            if hold_ratio > 0.5:  # Plus de 50% de HOLD (vs 70% avant)
                # Pénalité exponentielle basée sur le ratio
                inactivity_penalty -= ((hold_ratio - 0.5) * 10) ** 2  # Très agressive
        
        # Pénalité catastrophique pour 100% HOLD
        if len(self.recent_actions) >= 20 and self.total_trades == 0:
            inactivity_penalty -= 100  # Pénalité massive pour aucun trade
        
        # Bonus substantiel pour activité de trading
        total_steps = len(self.recent_actions)
        if total_steps > 0:
            trade_ratio = self.total_trades / max(total_steps, 1)
            if 0.02 <= trade_ratio <= 0.5:  # Très large plage acceptable
                momentum_bonus += 0.1  # Bonus très généreux
            
        # Bonus majeur pour sortir d'une période d'inactivité
        if self.hold_streak > 0 and action != 0:  # Action de trading après HOLD
            momentum_bonus += 0.05 + (self.hold_streak * 0.01)  # Plus on sort tard, plus c'est récompensé
        
        # Bonus pour premier trade (encourage à commencer)
        if self.total_trades == 1 and action != 0:
            momentum_bonus += 0.2  # Gros bonus pour le premier trade
        
        # 7. Récompense composite finale
        composite_reward = (
            self.return_weight * base_reward +
            self.sharpe_weight * risk_adjusted_component +
            self.drawdown_weight * drawdown_penalty +
            momentum_bonus +
            self.inactivity_penalty_weight * inactivity_penalty  # Nouvelle composante
        )
        
        # Scaling pour apprentissage (plus modéré que la version simple)
        composite_reward *= 100
        
        return composite_reward
    
    def _get_observation(self) -> np.ndarray:
        """Obtient l'observation actuelle"""
        if self.current_step >= len(self.df):
            self.current_step = len(self.df) - 1
        
        # Déterminer la taille de fenêtre à utiliser
        if self.use_adaptive_window and self.window_manager is not None:
            # Obtenir la fenêtre optimale basée sur les conditions du marché
            actual_window = self.window_manager.get_adaptive_window(
                self.df, self.current_step, self.lookback_window
            )
        else:
            actual_window = self.lookback_window
        
        # S'assurer que nous avons assez de données historiques
        start_idx = max(0, self.current_step - actual_window + 1)
        end_idx = self.current_step + 1
        
        # Features techniques moyennes sur la fenêtre adaptative
        technical_features = []
        for col in self.feature_columns:
            if col in self.df.columns:
                # Calculer la moyenne des features sur la fenêtre adaptative
                window_data = self.df.iloc[start_idx:end_idx][col]
                avg_value = window_data.mean() if len(window_data) > 0 else 0.0
                technical_features.append(avg_value)
            else:
                technical_features.append(0.0)
        
        # État du portefeuille (normalisé)
        current_price = self.df.iloc[self.current_step]['Close']
        portfolio_features = [
            self.balance / self.initial_balance,  # Balance relative
            (self.crypto_held * current_price) / self.initial_balance,  # Valeur crypto relative
            self.total_asset_value / self.initial_balance  # Valeur totale relative
        ]
        
        # Ajouter des informations sur la fenêtre adaptative si activée
        if self.use_adaptive_window and self.window_manager is not None:
            window_info = [
                actual_window / 50.0,  # Taille de fenêtre normalisée (max 50)
                self.window_manager.current_regime  # Régime de marché (0-2 normalisé)
            ]
            observation = np.array(technical_features + portfolio_features + window_info, dtype=np.float32)
        else:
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
            print("-" * 40)
    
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
            
            # Win rate (pourcentage de retours positifs)
            positive_returns = [r for r in daily_returns if r > 0]
            win_rate = len(positive_returns) / len(daily_returns) if daily_returns else 0
            
            # Volatilité
            volatility = std_return
        else:
            sharpe_ratio = 0
            max_drawdown = 0
            win_rate = 0
            volatility = 0
        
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
            'win_rate': win_rate,
            'volatility': volatility,
            **action_distribution
        }
    
    def close(self):
        """Ferme l'environnement"""
        pass