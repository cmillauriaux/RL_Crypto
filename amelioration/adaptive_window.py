# ÉTAPE 4: Window Sliding Adaptatif pour optimiser la fenêtre d'observation
import numpy as np
import pandas as pd
from typing import Tuple, List

class AdaptiveWindowManager:
    """
    Gestionnaire de fenêtre d'observation adaptive basée sur la volatilité du marché
    et d'autres indicateurs de régime de marché.
    """
    
    def __init__(self, 
                 min_window: int = 5,
                 max_window: int = 50,
                 base_window: int = 20,
                 volatility_lookback: int = 20,
                 adaptation_sensitivity: float = 1.0):
        """
        Args:
            min_window: Taille minimale de fenêtre (marchés très volatils)
            max_window: Taille maximale de fenêtre (marchés calmes)
            base_window: Taille de fenêtre par défaut
            volatility_lookback: Période pour calculer la volatilité de référence
            adaptation_sensitivity: Sensibilité de l'adaptation (0.5=conservateur, 2.0=agressif)
        """
        self.min_window = min_window
        self.max_window = max_window
        self.base_window = base_window
        self.volatility_lookback = volatility_lookback
        self.adaptation_sensitivity = adaptation_sensitivity
        
        # Historique des tailles de fenêtres pour analyse
        self.window_history = []
        self.volatility_history = []
        
    def calculate_market_regime_indicators(self, prices: pd.Series) -> dict:
        """
        Calcule les indicateurs de régime de marché pour déterminer la taille optimale de fenêtre
        """
        if len(prices) < self.volatility_lookback:
            return {
                'volatility': 0.0,
                'trend_strength': 0.0,
                'market_regime': 'neutral'
            }
        
        # Volatilité récente (écart-type des rendements)
        returns = prices.pct_change().dropna()
        recent_volatility = returns.tail(self.volatility_lookback).std()
        
        # Force de la tendance (coefficient de corrélation avec le temps)
        time_index = np.arange(len(prices.tail(self.volatility_lookback)))
        trend_correlation = np.corrcoef(time_index, prices.tail(self.volatility_lookback))[0, 1]
        trend_strength = abs(trend_correlation) if not np.isnan(trend_correlation) else 0.0
        
        # Détection du régime de marché
        volatility_percentile = self._calculate_volatility_percentile(returns, recent_volatility)
        
        if volatility_percentile > 0.8:
            market_regime = 'high_volatility'
        elif volatility_percentile < 0.2:
            market_regime = 'low_volatility'
        elif trend_strength > 0.7:
            market_regime = 'trending'
        else:
            market_regime = 'neutral'
        
        return {
            'volatility': recent_volatility,
            'volatility_percentile': volatility_percentile,
            'trend_strength': trend_strength,
            'market_regime': market_regime
        }
    
    def _calculate_volatility_percentile(self, returns: pd.Series, current_volatility: float) -> float:
        """
        Calcule le percentile de la volatilité actuelle par rapport à l'historique
        """
        if len(returns) < 100:  # Pas assez d'historique
            return 0.5
        
        # Calcul de la volatilité sur des fenêtres glissantes
        volatility_history = returns.rolling(window=self.volatility_lookback).std().dropna()
        
        if len(volatility_history) == 0:
            return 0.5
        
        # Percentile de la volatilité actuelle
        percentile = (volatility_history < current_volatility).mean()
        return percentile
    
    def get_optimal_window_size(self, prices: pd.Series, current_step: int) -> int:
        """
        Détermine la taille optimale de fenêtre basée sur les conditions de marché actuelles
        """
        # Obtenir les indicateurs de marché
        market_indicators = self.calculate_market_regime_indicators(prices[:current_step+1])
        
        # Logique d'adaptation de la fenêtre
        volatility_percentile = market_indicators['volatility_percentile']
        trend_strength = market_indicators['trend_strength']
        market_regime = market_indicators['market_regime']
        
        # Calcul de la taille de fenêtre adaptative
        if market_regime == 'high_volatility':
            # Marché très volatil → fenêtre courte pour réactivité
            base_adjustment = -0.6
        elif market_regime == 'low_volatility':
            # Marché calme → fenêtre longue pour capturer les tendances lentes
            base_adjustment = 0.4
        elif market_regime == 'trending':
            # Marché en tendance → fenêtre moyenne-longue
            base_adjustment = 0.2 * trend_strength
        else:
            # Marché neutre → fenêtre par défaut avec petits ajustements
            base_adjustment = (volatility_percentile - 0.5) * 0.3
        
        # Application de la sensibilité
        adjustment = base_adjustment * self.adaptation_sensitivity
        
        # Calcul de la nouvelle taille de fenêtre
        new_window_size = int(self.base_window * (1 + adjustment))
        
        # Contraintes min/max
        window_size = max(self.min_window, min(self.max_window, new_window_size))
        
        # Stockage pour analyse
        self.window_history.append(window_size)
        self.volatility_history.append(market_indicators['volatility'])
        
        return window_size
    
    def get_adaptive_observation(self, 
                                data: pd.DataFrame, 
                                current_step: int, 
                                feature_columns: List[str]) -> np.ndarray:
        """
        Retourne l'observation avec une fenêtre adaptative
        """
        # Déterminer la taille optimale de fenêtre
        optimal_window = self.get_optimal_window_size(data['Close'], current_step)
        
        # Calculer l'index de début de la fenêtre
        start_idx = max(0, current_step - optimal_window + 1)
        
        # Extraire les features pour la fenêtre
        window_data = data.iloc[start_idx:current_step+1][feature_columns]
        
        # Padding si nécessaire (début des données)
        if len(window_data) < optimal_window:
            padding_size = optimal_window - len(window_data)
            padding = np.zeros((padding_size, len(feature_columns)))
            window_data = np.vstack([padding, window_data.values])
        else:
            window_data = window_data.values
        
        # Flatten pour l'observation
        observation = window_data.flatten()
        
        return observation
    
    def get_window_stats(self) -> dict:
        """
        Retourne les statistiques sur l'utilisation des fenêtres
        """
        if not self.window_history:
            return {}
        
        return {
            'mean_window_size': np.mean(self.window_history),
            'min_window_used': np.min(self.window_history),
            'max_window_used': np.max(self.window_history),
            'window_std': np.std(self.window_history),
            'adaptation_frequency': len(set(self.window_history)) / len(self.window_history),
            'mean_volatility': np.mean(self.volatility_history) if self.volatility_history else 0
        }
    
    def reset(self):
        """
        Remet à zéro l'historique pour un nouvel épisode
        """
        self.window_history = []
        self.volatility_history = []
        
        # Attributs pour la compatibilité avec l'environnement
        self.last_window_size = self.base_window
        self.current_regime = 1  # 0=high_vol, 1=neutral, 2=low_vol
        self.current_volatility = 0.0
    
    def get_adaptive_window(self, df: pd.DataFrame, current_step: int, default_window: int) -> int:
        """
        Méthode de compatibilité pour l'environnement
        """
        if current_step < self.volatility_lookback:
            self.last_window_size = default_window
            return default_window
            
        # Utiliser les prix de clôture pour déterminer la fenêtre optimale
        prices = df['Close'].iloc[:current_step+1]
        optimal_window = self.get_optimal_window_size(prices, current_step)
        
        # Calculer les indicateurs de régime pour mise à jour des attributs
        regime_indicators = self.calculate_market_regime_indicators(prices)
        
        # Mettre à jour les attributs pour l'observation
        self.last_window_size = optimal_window
        self.current_volatility = regime_indicators['volatility']
        
        # Mapper le régime à un entier pour l'observation
        regime_map = {'high_volatility': 0, 'neutral': 1, 'low_volatility': 2}
        self.current_regime = regime_map.get(regime_indicators['market_regime'], 1)
        
        return optimal_window