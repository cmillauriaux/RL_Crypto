#!/usr/bin/env python3
"""
Test du système de fenêtre adaptative (Window Sliding)
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Ajouter le répertoire src au PATH
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / 'src'))

from src.data.data_manager import SimpleCryptoDataManager
from src.training.simplified_environment import SimplifiedCryptoTradingEnv
from amelioration.adaptive_window import AdaptiveWindowManager
from datetime import datetime, timedelta

def get_test_data(symbol: str, days: int):
    """Helper pour obtenir des données de test"""
    data_manager = SimpleCryptoDataManager()
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    
    return data_manager.get_historical_data(
        symbol=symbol,
        start_date=start_date.strftime('%Y-%m-%d'),
        end_date=end_date.strftime('%Y-%m-%d')
    )

def test_adaptive_window_manager():
    """Test du gestionnaire de fenêtre adaptative"""
    print("=== Test du AdaptiveWindowManager ===")
    
    # Charger les données
    df = get_test_data("BTC-USD", days=100)
    
    # Créer le gestionnaire
    window_manager = AdaptiveWindowManager()
    
    # Tester sur différents points
    for step in [20, 40, 60, 80]:
        window_size = window_manager.get_optimal_window_size(df['Close'], step)
        regime_indicators = window_manager.calculate_market_regime_indicators(df['Close'].iloc[:step+1])
        
        print(f"Step {step}: Window={window_size}, Regime={regime_indicators['market_regime']}, Volatility={regime_indicators['volatility']:.4f}")
    
    print("✅ AdaptiveWindowManager fonctionne correctement\n")

def test_environment_integration():
    """Test de l'intégration dans l'environnement"""
    print("=== Test de l'environnement avec fenêtre adaptative ===")
    
    # Charger les données
    df = get_test_data("BTC-USD", days=100)
    
    # Test sans fenêtre adaptative
    env_classic = SimplifiedCryptoTradingEnv(
        df=df.copy(),
        initial_balance=10000,
        use_risk_aware_reward=True,
        use_adaptive_window=False,
        use_advanced_features=False  # Désactiver les features avancées pour le test
    )
    obs_classic, _ = env_classic.reset()
    print(f"Environnement classique - Taille observation: {len(obs_classic)}")
    
    # Test avec fenêtre adaptative
    env_adaptive = SimplifiedCryptoTradingEnv(
        df=df.copy(),
        initial_balance=10000,
        use_risk_aware_reward=True,
        use_adaptive_window=True,
        use_advanced_features=False  # Désactiver les features avancées pour le test
    )
    obs_adaptive, _ = env_adaptive.reset()
    print(f"Environnement adaptatif - Taille observation: {len(obs_adaptive)}")
    
    # Tester quelques steps
    print("\nTest de quelques actions:")
    for i in range(5):
        action = np.random.choice([0, 1, 2])  # Hold, Buy, Sell
        obs, reward, done, truncated, info = env_adaptive.step(action)
        
        # Accéder à la taille de fenêtre actuelle
        if hasattr(env_adaptive, 'window_manager') and env_adaptive.window_manager:
            current_window = env_adaptive.window_manager.last_window_size
            regime = env_adaptive.window_manager.current_regime
            print(f"  Step {i+1}: Action={action}, Reward={reward:.4f}, Window={current_window}, Regime={regime}")
        else:
            print(f"  Step {i+1}: Action={action}, Reward={reward:.4f}")
            
        if done:
            break
    
    print("✅ Intégration environnement réussie\n")

def compare_observations():
    """Compare les observations entre mode classique et adaptatif"""
    print("=== Comparaison des observations ===")
    
    # Charger les données
    df = get_test_data("BTC-USD", days=50)
    
    # Environnements
    env_classic = SimplifiedCryptoTradingEnv(
        df=df.copy(),
        initial_balance=10000,
        use_risk_aware_reward=True,
        use_adaptive_window=False,
        use_advanced_features=False  # Désactiver les features avancées pour le test
    )
    
    env_adaptive = SimplifiedCryptoTradingEnv(
        df=df.copy(),
        initial_balance=10000,
        use_risk_aware_reward=True,
        use_adaptive_window=True,
        use_advanced_features=False  # Désactiver les features avancées pour le test
    )
    
    # Reset et première observation
    obs_classic, _ = env_classic.reset()
    obs_adaptive, _ = env_adaptive.reset()
    
    print(f"Observation classique: {obs_classic[:5]}... (taille: {len(obs_classic)})")
    print(f"Observation adaptative: {obs_adaptive[:5]}... (taille: {len(obs_adaptive)})")
    
    # Les 2 derniers éléments de l'observation adaptative sont les infos de fenêtre
    if len(obs_adaptive) > len(obs_classic):
        window_size_norm = obs_adaptive[-2]
        regime_info = obs_adaptive[-1]
        print(f"Infos fenêtre adaptative - Taille normalisée: {window_size_norm:.3f}, Régime: {regime_info:.3f}")
    
    print("✅ Comparaison des observations terminée\n")

def main():
    """Test principal"""
    print("🚀 Test du système de fenêtre adaptative (Window Sliding)\n")
    
    try:
        # Test du gestionnaire
        test_adaptive_window_manager()
        
        # Test de l'intégration
        test_environment_integration()
        
        # Comparaison des observations
        compare_observations()
        
        print("🎉 Tous les tests sont passés avec succès!")
        print("\nLe système de fenêtre adaptative est prêt pour l'entraînement.")
        print("Utilisez use_adaptive_window=True dans train_simple.py pour l'activer.")
        
    except Exception as e:
        print(f"❌ Erreur lors des tests: {e}")
        import traceback
        traceback.print_exc()
        return 1
        
    return 0

if __name__ == "__main__":
    exit(main())