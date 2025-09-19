#!/usr/bin/env python3
"""
Test de la fonction de récompense anti-passivité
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

def test_reward_with_all_hold():
    """Test avec stratégie 100% HOLD pour voir la pénalité"""
    print("=== Test Stratégie 100% HOLD (Passivité) ===")
    
    # Charger des données de test
    df = get_test_data("BTC-USD", days=50)
    
    # Créer environnement avec Risk-Aware + anti-passivité
    env = SimplifiedCryptoTradingEnv(
        df=df.copy(),
        initial_balance=10000,
        use_risk_aware_reward=True,
        use_adaptive_window=False,
        use_advanced_features=False
    )
    
    obs, _ = env.reset()
    total_reward = 0
    
    # Simuler 30 actions HOLD consécutives
    print("Simulation de 30 actions HOLD consécutives:")
    for step in range(30):
        action = 0  # HOLD seulement
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        
        if step % 5 == 0:  # Afficher tous les 5 steps
            print(f"  Step {step+1}: Action=HOLD, Reward={reward:.4f}, Hold_streak={env.hold_streak}")
        
        if done:
            break
    
    print(f"\nRésultats après {step+1} steps:")
    print(f"- Reward total: {total_reward:.4f}")
    print(f"- Hold streak final: {env.hold_streak}")
    print(f"- Nombre de trades: {env.total_trades}")
    print(f"- Valeur finale: ${env.total_asset_value:.2f}")
    
    return total_reward

def test_reward_with_mixed_strategy():
    """Test avec stratégie mixte (trading actif)"""
    print("\n=== Test Stratégie Mixte (Trading Actif) ===")
    
    # Charger des données de test
    df = get_test_data("BTC-USD", days=50)
    
    # Créer environnement avec Risk-Aware + anti-passivité
    env = SimplifiedCryptoTradingEnv(
        df=df.copy(),
        initial_balance=10000,
        use_risk_aware_reward=True,
        use_adaptive_window=False,
        use_advanced_features=False
    )
    
    obs, _ = env.reset()
    total_reward = 0
    
    # Simuler stratégie mixte: alternance HOLD/BUY/SELL
    actions_pattern = [0, 0, 1, 0, 0, 2, 0, 1, 0, 0] * 3  # Pattern répété
    
    print("Simulation de stratégie mixte (HOLD/BUY/SELL):")
    for step in range(min(30, len(actions_pattern))):
        action = actions_pattern[step]
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        
        if step % 5 == 0:  # Afficher tous les 5 steps
            action_name = ["HOLD", "BUY", "SELL"][action]
            print(f"  Step {step+1}: Action={action_name}, Reward={reward:.4f}, Hold_streak={env.hold_streak}")
        
        if done:
            break
    
    print(f"\nRésultats après {step+1} steps:")
    print(f"- Reward total: {total_reward:.4f}")
    print(f"- Hold streak final: {env.hold_streak}")
    print(f"- Nombre de trades: {env.total_trades}")
    print(f"- Valeur finale: ${env.total_asset_value:.2f}")
    
    return total_reward

def test_reward_components():
    """Test des composantes individuelles de la récompense"""
    print("\n=== Test des Composantes de Récompense ===")
    
    # Charger des données de test
    df = get_test_data("BTC-USD", days=30)
    
    env = SimplifiedCryptoTradingEnv(
        df=df.copy(),
        initial_balance=10000,
        use_risk_aware_reward=True,
        use_adaptive_window=False,
        use_advanced_features=False
    )
    
    obs, _ = env.reset()
    
    # Tester différents scénarios
    scenarios = [
        (0, "HOLD normal"),
        (0, "HOLD après 5 HOLD"),
        (1, "BUY après 10 HOLD"),
        (0, "HOLD après BUY"),
    ]
    
    print("Test des composantes de récompense:")
    
    for i, (action, description) in enumerate(scenarios):
        # Simuler quelques HOLD pour créer un streak si nécessaire
        if "après 5 HOLD" in description:
            for _ in range(5):
                env.step(0)
        elif "après 10 HOLD" in description:
            for _ in range(10):
                env.step(0)
        
        # Action principale à tester
        obs, reward, done, truncated, info = env.step(action)
        
        print(f"  {description}: Reward={reward:.4f}, Hold_streak={env.hold_streak}, Trades={env.total_trades}")
        
        if done:
            break
    
    print(f"\nPoids de la pénalité d'inactivité: {env.inactivity_penalty_weight}")

def main():
    """Test principal"""
    print("🚀 Test de la fonction de récompense anti-passivité\n")
    
    try:
        # Test stratégie passive
        reward_passive = test_reward_with_all_hold()
        
        # Test stratégie active
        reward_active = test_reward_with_mixed_strategy()
        
        # Test des composantes
        test_reward_components()
        
        # Comparaison finale
        print("\n" + "="*60)
        print("📊 COMPARAISON DES STRATÉGIES")
        print("="*60)
        print(f"Reward Stratégie Passive (100% HOLD): {reward_passive:.4f}")
        print(f"Reward Stratégie Active (mixte):     {reward_active:.4f}")
        
        if reward_active > reward_passive:
            print("✅ SUCCÈS: La stratégie active est mieux récompensée!")
            diff = reward_active - reward_passive
            print(f"   Différence: +{diff:.4f} en faveur du trading actif")
        else:
            print("⚠️  ATTENTION: La stratégie passive est encore mieux récompensée")
            diff = reward_passive - reward_active
            print(f"   Différence: +{diff:.4f} en faveur de la passivité")
            print("   Peut-être augmenter le poids de la pénalité d'inactivité")
        
        print("\n🎯 La fonction anti-passivité est implémentée!")
        print("   Testez maintenant l'entraînement complet.")
        
    except Exception as e:
        print(f"❌ Erreur lors des tests: {e}")
        import traceback
        traceback.print_exc()
        return 1
        
    return 0

if __name__ == "__main__":
    exit(main())