"""
Générateur d'actions optimales utilisant la connaissance du futur
pour l'apprentissage par imitation (Imitation Learning)
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Any
import logging
from dataclasses import dataclass


@dataclass
class OptimalAction:
    """Représente une action optimale avec son contexte"""
    step: int
    action: int  # 0=Hold, 1=Buy, 2=Sell
    confidence: float  # Confiance dans l'action [0,1]
    future_return: float  # Retour attendu
    reasoning: str  # Explication de la décision


class OptimalActionGenerator:
    """
    Génère les actions optimales en utilisant la connaissance du futur
    """
    
    def __init__(self, 
                 transaction_cost: float = 0.001,
                 min_holding_period: int = 1,
                 profit_threshold: float = 0.01,  # Réduit à 1% pour plus d'opportunités
                 lookback_window: int = 20):
        
        self.transaction_cost = transaction_cost
        self.min_holding_period = min_holding_period
        self.profit_threshold = profit_threshold
        self.lookback_window = lookback_window
        self.logger = logging.getLogger(__name__)
    
    def generate_optimal_actions(self, 
                               df: pd.DataFrame,
                               method: str = 'dynamic_programming') -> List[OptimalAction]:
        """
        Génère la séquence d'actions optimales pour les données données
        
        Args:
            df: DataFrame avec les données de prix
            method: Méthode d'optimisation ('dynamic_programming', 'greedy', 'momentum')
        
        Returns:
            Liste des actions optimales
        """
        
        if method == 'dynamic_programming':
            return self._generate_optimal_dp(df)
        elif method == 'greedy':
            return self._generate_optimal_greedy(df)
        elif method == 'momentum':
            return self._generate_optimal_momentum(df)
        else:
            raise ValueError(f"Méthode inconnue: {method}")
    
    def _generate_optimal_dp(self, df: pd.DataFrame) -> List[OptimalAction]:
        """
        Utilise la programmation dynamique pour trouver la stratégie optimale
        Amélioration: algorithme plus robuste avec tracking d'état
        """
        prices = df['Close'].values
        n = len(prices)
        
        if n < 2:
            return []
        
        # États : 0 = pas de crypto, 1 = détient crypto
        # dp[i][state] = profit maximum au jour i dans l'état donné
        dp = np.full((n, 2), -np.inf)
        
        # Actions pour reconstruction du chemin optimal
        actions = np.zeros(n, dtype=int)  # 0=Hold, 1=Buy, 2=Sell
        
        # Initialisation : jour 0
        dp[0][0] = 0  # Pas de crypto, pas de profit/perte
        dp[0][1] = -prices[0] * (1 + self.transaction_cost)  # Acheter immédiatement
        actions[0] = 1  # Buy le premier jour si rentable
        
        for i in range(1, n):
            price = prices[i]
            
            # État 0: Ne pas détenir de crypto
            # Option 1: Continuer à ne pas détenir (Hold)
            dp[i][0] = dp[i-1][0]
            actions[i] = 0  # Hold par défaut
            
            # Option 2: Vendre (si on détenait avant)
            if dp[i-1][1] != -np.inf:
                sell_profit = dp[i-1][1] + price * (1 - self.transaction_cost)
                if sell_profit > dp[i][0]:
                    dp[i][0] = sell_profit
                    actions[i] = 2  # Sell
            
            # État 1: Détenir de la crypto
            # Option 1: Continuer à détenir (Hold)
            if dp[i-1][1] != -np.inf:
                dp[i][1] = dp[i-1][1]
                # Garder l'action précédente si on continue à détenir
                if actions[i] == 0:  # Si pas encore défini
                    actions[i] = 0  # Hold
            
            # Option 2: Acheter (si on ne détenait pas avant)
            if dp[i-1][0] != -np.inf:
                buy_cost = dp[i-1][0] - price * (1 + self.transaction_cost)
                if buy_cost > dp[i][1]:
                    dp[i][1] = buy_cost
                    actions[i] = 1  # Buy
        
        # Reconstruction des actions avec logique améliorée
        # Utiliser le meilleur état final comme point de départ
        final_state = 0 if dp[n-1][0] > dp[n-1][1] else 1
        
        # Re-calculer les actions avec une approche plus simple et efficace
        optimized_actions = self._optimize_action_sequence(prices, actions)
        
        # Convertir en OptimalAction
        optimal_actions = []
        for i in range(self.lookback_window, n):
            if i < len(optimized_actions):
                action = optimized_actions[i]
                future_return = self._calculate_future_return(prices, i, action)
                confidence = self._calculate_confidence(df, i, action, future_return)
                reasoning = self._generate_reasoning(df, i, action, future_return)
                
                optimal_actions.append(OptimalAction(
                    step=i,
                    action=action,
                    confidence=confidence,
                    future_return=future_return,
                    reasoning=reasoning
                ))
        
        return optimal_actions
    
    def _optimize_action_sequence(self, prices: np.ndarray, base_actions: np.ndarray) -> np.ndarray:
        """
        Optimise la séquence d'actions avec une approche de buy-low-sell-high
        """
        n = len(prices)
        actions = np.zeros(n, dtype=int)
        
        # Stratégie simple mais efficace : buy-low, sell-high avec seuils adaptatifs
        for i in range(1, n-1):
            current_price = prices[i]
            
            # Regarder quelques jours dans le futur pour prendre une décision éclairée
            look_ahead = min(5, n - i - 1)
            if look_ahead > 0:
                future_prices = prices[i+1:i+1+look_ahead]
                max_future_price = np.max(future_prices)
                min_future_price = np.min(future_prices)
                
                # Calculer les retours potentiels
                potential_buy_return = (max_future_price - current_price) / current_price
                potential_sell_return = (current_price - min_future_price) / current_price
                
                # Décision d'achat si retour potentiel > seuil (ajusté)
                if potential_buy_return > self.profit_threshold:
                    actions[i] = 1  # Buy
                
                # Décision de vente si on peut éviter une perte significative
                elif potential_sell_return > self.profit_threshold / 2:
                    actions[i] = 2  # Sell
                
                # Sinon Hold
                else:
                    actions[i] = 0  # Hold
        
        return actions
    
    def _generate_optimal_greedy(self, df: pd.DataFrame) -> List[OptimalAction]:
        """
        Approche gloutonne : acheter avant les hausses, vendre avant les baisses
        """
        prices = df['Close'].values
        n = len(prices)
        optimal_actions = []
        
        # Paramètres pour l'approche gloutonne
        prediction_window = 5  # Regarder 5 jours dans le futur
        
        for i in range(self.lookback_window, n - prediction_window):
            current_price = prices[i]
            future_prices = prices[i+1:i+1+prediction_window]
            
            if len(future_prices) == 0:
                continue
            
            # Calculer le retour potentiel moyen
            future_returns = [(p - current_price) / current_price for p in future_prices]
            avg_future_return = np.mean(future_returns)
            max_future_return = np.max(future_returns)
            min_future_return = np.min(future_returns)
            
            # Décision basée sur les retours futurs
            action = 0  # Hold par défaut
            confidence = 0.5
            
            # Conditions d'achat
            if avg_future_return > self.profit_threshold:
                action = 1  # Buy
                confidence = min(0.9, 0.5 + abs(avg_future_return) * 2)
            
            # Conditions de vente (si on anticipe une baisse)
            elif avg_future_return < -self.profit_threshold / 2:
                action = 2  # Sell
                confidence = min(0.9, 0.5 + abs(avg_future_return) * 2)
            
            # Calcul plus précis de la confiance basé sur la volatilité
            volatility = np.std(future_returns)
            if volatility > 0:
                confidence *= max(0.3, 1 - volatility * 2)  # Réduire confiance si volatilité élevée
            
            reasoning = self._generate_reasoning(df, i, action, avg_future_return)
            
            optimal_actions.append(OptimalAction(
                step=i,
                action=action,
                confidence=confidence,
                future_return=avg_future_return,
                reasoning=reasoning
            ))
        
        return optimal_actions
    
    def _generate_optimal_momentum(self, df: pd.DataFrame) -> List[OptimalAction]:
        """
        Stratégie basée sur le momentum et les indicateurs techniques
        """
        prices = df['Close'].values
        n = len(prices)
        optimal_actions = []
        
        for i in range(self.lookback_window, n - 5):
            # Utiliser les indicateurs techniques disponibles
            rsi = df.iloc[i].get('RSI', 50)
            macd = df.iloc[i].get('MACD', 0)
            bb_position = df.iloc[i].get('BB_position', 0)
            
            # Regarder quelques jours dans le futur pour validation
            future_window = 3
            future_prices = prices[i+1:i+1+future_window]
            if len(future_prices) == 0:
                continue
            
            avg_future_return = np.mean([(p - prices[i]) / prices[i] for p in future_prices])
            
            # Logique de décision combinant technique et futur
            action = 0
            confidence = 0.5
            
            # Signaux d'achat
            buy_signals = 0
            if rsi < 30:  # RSI oversold
                buy_signals += 1
            if macd > 0:  # MACD positif
                buy_signals += 1
            if bb_position < 0.2:  # Prix près de la bande inférieure
                buy_signals += 1
            if avg_future_return > 0.01:  # Validation future
                buy_signals += 2
            
            # Signaux de vente
            sell_signals = 0
            if rsi > 70:  # RSI overbought
                sell_signals += 1
            if macd < 0:  # MACD négatif
                sell_signals += 1
            if bb_position > 0.8:  # Prix près de la bande supérieure
                sell_signals += 1
            if avg_future_return < -0.01:  # Validation future
                sell_signals += 2
            
            # Décision finale
            if buy_signals >= 3:
                action = 1
                confidence = min(0.9, 0.4 + buy_signals * 0.1)
            elif sell_signals >= 3:
                action = 2
                confidence = min(0.9, 0.4 + sell_signals * 0.1)
            
            reasoning = self._generate_reasoning(df, i, action, avg_future_return)
            
            optimal_actions.append(OptimalAction(
                step=i,
                action=action,
                confidence=confidence,
                future_return=avg_future_return,
                reasoning=reasoning
            ))
        
        return optimal_actions
    
    def _calculate_future_return(self, prices: np.ndarray, current_step: int, action: int) -> float:
        """Calcule le retour futur pour une action donnée"""
        if current_step >= len(prices) - 1:
            return 0.0
        
        current_price = prices[current_step]
        
        # Regarder jusqu'à 10 jours dans le futur
        future_window = min(10, len(prices) - current_step - 1)
        if future_window <= 0:
            return 0.0
        
        future_prices = prices[current_step + 1:current_step + 1 + future_window]
        
        if action == 1:  # Buy
            # Retour si on achète maintenant et vend au meilleur moment futur
            max_future_price = np.max(future_prices)
            return (max_future_price - current_price) / current_price
        elif action == 2:  # Sell
            # Éviter la perte si le prix va monter
            min_future_price = np.min(future_prices)
            return (current_price - min_future_price) / current_price
        else:  # Hold
            # Retour moyen sur la période
            avg_future_price = np.mean(future_prices)
            return (avg_future_price - current_price) / current_price
    
    def _calculate_confidence(self, df: pd.DataFrame, step: int, action: int, future_return: float) -> float:
        """Calcule la confiance dans une action"""
        base_confidence = 0.5
        
        # Ajuster basé sur le retour futur
        if abs(future_return) > 0.05:  # 5%
            base_confidence += 0.3
        elif abs(future_return) > 0.02:  # 2%
            base_confidence += 0.2
        
        # Ajuster basé sur la volatilité récente
        if step >= 10:
            recent_prices = df['Close'].iloc[step-10:step].values
            recent_returns = np.diff(recent_prices) / recent_prices[:-1]
            volatility = np.std(recent_returns)
            
            # Réduire confiance si volatilité élevée
            if volatility > 0.05:
                base_confidence *= 0.7
            elif volatility > 0.03:
                base_confidence *= 0.85
        
        return min(0.95, max(0.1, base_confidence))
    
    def _generate_reasoning(self, df: pd.DataFrame, step: int, action: int, future_return: float) -> str:
        """Génère une explication pour l'action"""
        action_names = {0: "Hold", 1: "Buy", 2: "Sell"}
        
        reasoning = f"{action_names[action]} - "
        
        if action == 1:
            reasoning += f"Hausse attendue de {future_return:.2%}"
        elif action == 2:
            reasoning += f"Baisse attendue de {future_return:.2%}"
        else:
            reasoning += f"Momentum neutre ({future_return:.2%})"
        
        # Ajouter contexte technique si disponible
        if 'RSI' in df.columns:
            rsi = df.iloc[step]['RSI']
            if rsi < 30:
                reasoning += ", RSI oversold"
            elif rsi > 70:
                reasoning += ", RSI overbought"
        
        return reasoning
    
    def analyze_strategy_performance(self, 
                                   optimal_actions: List[OptimalAction], 
                                   df: pd.DataFrame,
                                   initial_balance: float = 10000) -> Dict[str, Any]:
        """
        Analyse les performances de la stratégie optimale
        """
        # Simuler l'exécution de la stratégie
        balance = initial_balance
        crypto_held = 0.0
        portfolio_values = []
        
        for action_obj in optimal_actions:
            step = action_obj.step
            action = action_obj.action
            current_price = df.iloc[step]['Close']
            
            if action == 1 and balance > 0:  # Buy
                amount_to_invest = balance * (1 - self.transaction_cost)
                crypto_to_buy = amount_to_invest / current_price
                crypto_held += crypto_to_buy
                balance = 0
            elif action == 2 and crypto_held > 0:  # Sell
                amount_received = (crypto_held * current_price) * (1 - self.transaction_cost)
                balance += amount_received
                crypto_held = 0
            
            # Valeur totale du portefeuille
            total_value = balance + (crypto_held * current_price)
            portfolio_values.append(total_value)
        
        if not portfolio_values:
            return {}
        
        # Calculer les métriques
        final_value = portfolio_values[-1]
        total_return = (final_value - initial_balance) / initial_balance
        
        daily_returns = np.diff(portfolio_values) / portfolio_values[:-1]
        sharpe_ratio = np.mean(daily_returns) / np.std(daily_returns) if len(daily_returns) > 0 and np.std(daily_returns) != 0 else 0
        
        # Compter les actions
        action_counts = {0: 0, 1: 0, 2: 0}
        for action_obj in optimal_actions:
            action_counts[action_obj.action] += 1
        
        return {
            'total_return': total_return,
            'final_value': final_value,
            'sharpe_ratio': sharpe_ratio,
            'total_actions': len(optimal_actions),
            'buy_actions': action_counts[1],
            'sell_actions': action_counts[2],
            'hold_actions': action_counts[0],
            'avg_confidence': np.mean([a.confidence for a in optimal_actions]),
            'portfolio_values': portfolio_values
        }
    
    def create_supervised_dataset(self, 
                                df: pd.DataFrame, 
                                optimal_actions: List[OptimalAction]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Crée un dataset d'apprentissage supervisé
        
        Returns:
            observations, actions, sample_weights
        """
        # Créer un environnement temporaire pour générer les observations
        from .environment import SimpleCryptoTradingEnv
        
        env = SimpleCryptoTradingEnv(df)
        
        observations = []
        actions = []
        weights = []
        
        for action_obj in optimal_actions:
            # Positionner l'environnement au bon step
            env.current_step = action_obj.step
            env.total_asset_value = 10000  # Valeur par défaut
            
            # Générer l'observation
            obs = env._get_observation()
            
            observations.append(obs)
            actions.append(action_obj.action)
            weights.append(action_obj.confidence)
        
        return (
            np.array(observations),
            np.array(actions),
            np.array(weights)
        )


def create_optimal_action_generator(config: Dict[str, Any]) -> OptimalActionGenerator:
    """Factory function pour créer un générateur d'actions optimales"""
    return OptimalActionGenerator(
        transaction_cost=config.get('transaction_cost', 0.001),
        min_holding_period=config.get('min_holding_period', 1),
        profit_threshold=config.get('profit_threshold', 0.02),
        lookback_window=config.get('lookback_window', 20)
    )