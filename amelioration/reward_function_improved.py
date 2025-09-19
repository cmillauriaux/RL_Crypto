
# ÉTAPE 1: Fonction de récompense améliorée (Risk-Aware Composite Reward)
class ImprovedRewardFunction:
    def __init__(self, risk_penalty=0.1, sharpe_weight=0.3, return_weight=0.4, drawdown_weight=0.3):
        self.risk_penalty = risk_penalty
        self.sharpe_weight = sharpe_weight
        self.return_weight = return_weight
        self.drawdown_weight = drawdown_weight
        self.portfolio_history = []

    def calculate_reward(self, portfolio_return, market_return, volatility, max_drawdown, action):
        """Récompense composite considérant retour, risque et drawdown"""

        # 1. Récompense de base: surperformance du marché
        base_reward = portfolio_return - market_return

        # 2. Ajustement pour le risque (Sharpe-like)
        if volatility > 0:
            risk_adjusted_return = portfolio_return / volatility
        else:
            risk_adjusted_return = 0

        # 3. Pénalité pour drawdown excessif
        drawdown_penalty = -max(0, max_drawdown - 0.05) * 10  # Pénalise si DD > 5%

        # 4. Bonus pour trading intelligent (momentum)
        momentum_bonus = 0
        if len(self.portfolio_history) >= 2:
            trend = self.portfolio_history[-1] - self.portfolio_history[-2]
            if (action == 1 and trend > 0) or (action == 2 and trend < 0):
                momentum_bonus = 0.01

        # Récompense composite
        composite_reward = (
            self.return_weight * base_reward +
            self.sharpe_weight * risk_adjusted_return +
            self.drawdown_weight * drawdown_penalty +
            momentum_bonus
        )

        return composite_reward * 100  # Scaling pour apprentissage
