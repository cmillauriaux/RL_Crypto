
# ÉTAPE 4: Actions continues avec position sizing
from gymnasium import spaces
import numpy as np

class ContinuousActionTradingEnv(gym.Env):
    """Environnement avec actions continues pour position sizing intelligent"""

    def __init__(self, df, initial_balance=10000, max_position=0.95):
        super().__init__()

        self.df = df
        self.initial_balance = initial_balance
        self.max_position = max_position

        # Action space: [position_target, confidence]
        # position_target: -1 (100% short) à +1 (100% long)
        # confidence: 0 à 1 (ajuste la taille de position)
        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0]), 
            high=np.array([1.0, 1.0]), 
            dtype=np.float32
        )

        # État enrichi
        n_features = len(self.feature_columns) + 4  # + position, cash, confidence, unrealized_pnl
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(n_features,), dtype=np.float32
        )

    def _execute_action(self, action):
        """Exécute l'action continue avec position sizing intelligent"""
        position_target, confidence = action

        # Calculer la taille de position désirée
        target_position = position_target * confidence * self.max_position
        current_price = self.df.iloc[self.current_step]['Close']

        # Calculer la différence avec la position actuelle
        current_position = self.crypto_held * current_price / self.total_asset_value
        position_change = target_position - current_position

        if abs(position_change) > 0.01:  # Seuil minimum pour trader
            # Calculer le montant à trader
            if position_change > 0:  # Acheter
                cash_to_invest = min(self.balance, 
                                   abs(position_change) * self.total_asset_value)
                if cash_to_invest > 0:
                    crypto_bought = cash_to_invest / current_price * (1 - self.transaction_cost)
                    self.crypto_held += crypto_bought
                    self.balance -= cash_to_invest

            else:  # Vendre
                crypto_to_sell = min(self.crypto_held, 
                                   abs(position_change) * self.total_asset_value / current_price)
                if crypto_to_sell > 0:
                    cash_received = crypto_to_sell * current_price * (1 - self.transaction_cost)
                    self.crypto_held -= crypto_to_sell
                    self.balance += cash_received

    def _calculate_advanced_reward(self):
        """Récompense pour actions continues"""
        # Utiliser la fonction de récompense améliorée définie plus haut
        current_return = (self.total_asset_value - self.prev_total_value) / self.prev_total_value
        market_return = (self.current_price - self.prev_price) / self.prev_price

        # Calculer volatilité récente
        if len(self.asset_history) >= 20:
            recent_returns = np.diff(self.asset_history[-20:]) / self.asset_history[-20:-1]
            volatility = np.std(recent_returns)
        else:
            volatility = 0.02  # Valeur par défaut

        # Calculer drawdown
        peak = np.maximum.accumulate(self.asset_history)
        drawdown = (peak[-1] - self.total_asset_value) / peak[-1]

        reward = self.reward_function.calculate_reward(
            current_return, market_return, volatility, drawdown, None
        )

        return reward
