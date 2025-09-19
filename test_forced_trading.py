#!/usr/bin/env python3
"""
Alternative: Système de récompense avec FORÇAGE de trading
Au lieu d'une pénalité, on FORCE l'agent à trader après X HOLD consécutifs
"""

import numpy as np

class ForcedTradingReward:
    """
    Système de récompense qui force le trading après un seuil de HOLD
    """
    
    def __init__(self, max_consecutive_hold=5):
        self.max_consecutive_hold = max_consecutive_hold
        self.hold_streak = 0
        self.total_trades = 0
        self.recent_actions = []
        
    def calculate_reward_with_forced_trading(self, action, portfolio_return, market_return, 
                                          current_step, force_trade=False):
        """
        Calcule la récompense avec forçage de trading
        
        Args:
            action: Action choisie par l'agent (0=HOLD, 1=BUY, 2=SELL)
            portfolio_return: Rendement du portefeuille
            market_return: Rendement du marché
            current_step: Étape actuelle
            force_trade: Si True, force l'action à être BUY ou SELL
        """
        
        # Si on force le trading et que l'agent choisit HOLD, modifier l'action
        original_action = action
        if force_trade and action == 0:
            # Forcer une action de trading (alternance BUY/SELL ou basée sur la tendance)
            if market_return > 0:
                action = 1  # BUY si marché monte
            else:
                action = 2  # SELL si marché baisse
            
            # Pénalité pour avoir voulu faire HOLD quand c'était interdit
            forced_action_penalty = -1.0
        else:
            forced_action_penalty = 0.0
        
        # Tracking des actions
        self.recent_actions.append(action)
        if len(self.recent_actions) > 50:
            self.recent_actions.pop(0)
            
        if action == 0:  # HOLD
            self.hold_streak += 1
        else:  # BUY ou SELL
            self.hold_streak = 0
            self.total_trades += 1
        
        # Récompense de base
        base_reward = portfolio_return - market_return
        
        # Bonus pour trading actif
        activity_bonus = 0
        if action != 0:  # Action de trading
            activity_bonus = 0.02
            
            # Bonus extra si c'était une action forcée mais intelligente
            if force_trade:
                if (action == 1 and market_return > 0) or (action == 2 and market_return < 0):
                    activity_bonus += 0.03  # Bonus pour action forcée intelligente
        
        # Pénalité modérée pour inactivité (plus douce car on force après le seuil)
        inactivity_penalty = 0
        if self.hold_streak > 3:
            inactivity_penalty = -0.01 * (self.hold_streak - 3)
        
        # Récompense finale
        total_reward = (
            base_reward * 100 +           # Performance vs marché
            activity_bonus * 100 +        # Bonus activité
            inactivity_penalty * 100 +    # Pénalité modérée
            forced_action_penalty * 100   # Pénalité action forcée
        )
        
        return total_reward, action  # Retourner l'action (potentiellement modifiée)
    
    def should_force_trading(self):
        """Détermine si on doit forcer le trading"""
        return self.hold_streak >= self.max_consecutive_hold
    
    def get_stats(self):
        """Statistiques de trading"""
        total_actions = len(self.recent_actions)
        if total_actions == 0:
            return {"hold_pct": 0, "trade_pct": 0, "total_trades": 0}
            
        hold_count = self.recent_actions.count(0)
        return {
            "hold_pct": hold_count / total_actions,
            "trade_pct": (total_actions - hold_count) / total_actions,
            "total_trades": self.total_trades,
            "hold_streak": self.hold_streak
        }

# Test du système
def test_forced_trading():
    print("🚀 Test du système de récompense avec FORÇAGE de trading\n")
    
    reward_system = ForcedTradingReward(max_consecutive_hold=5)
    
    # Simulation d'actions
    actions_sequence = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # 10 HOLD consécutifs
    market_returns = [0.01, -0.02, 0.015, -0.01, 0.02, 0.005, -0.015, 0.01, -0.005, 0.02]
    portfolio_returns = [0.01, -0.015, 0.02, -0.008, 0.025, 0.003, -0.01, 0.015, -0.002, 0.025]
    
    print("Simulation de 10 tentatives de HOLD consécutifs:")
    print("="*60)
    
    total_reward = 0
    for i, (intended_action, market_ret, portfolio_ret) in enumerate(zip(actions_sequence, market_returns, portfolio_returns)):
        # Vérifier si on doit forcer le trading
        force_trade = reward_system.should_force_trading()
        
        # Calculer la récompense
        reward, actual_action = reward_system.calculate_reward_with_forced_trading(
            intended_action, portfolio_ret, market_ret, i, force_trade
        )
        
        total_reward += reward
        stats = reward_system.get_stats()
        
        action_names = ["HOLD", "BUY", "SELL"]
        intended_name = action_names[intended_action]
        actual_name = action_names[actual_action]
        forced_text = " (FORCÉ)" if force_trade else ""
        
        print(f"Step {i+1}: Voulu={intended_name}, Réel={actual_name}{forced_text}")
        print(f"        Reward={reward:.2f}, Hold_streak={stats['hold_streak']}, Trades={stats['total_trades']}")
        
        if force_trade:
            print(f"        ⚠️  TRADING FORCÉ car {stats['hold_streak']} HOLD consécutifs")
        
        print()
    
    print("="*60)
    print(f"Résultats finaux:")
    print(f"- Reward total: {total_reward:.2f}")
    final_stats = reward_system.get_stats()
    print(f"- Hold percentage: {final_stats['hold_pct']*100:.1f}%")
    print(f"- Trade percentage: {final_stats['trade_pct']*100:.1f}%")
    print(f"- Total trades: {final_stats['total_trades']}")
    print(f"- Hold streak final: {final_stats['hold_streak']}")
    
    if final_stats['total_trades'] > 0:
        print("✅ SUCCÈS: Le système a forcé du trading!")
    else:
        print("❌ ÉCHEC: Aucun trading n'a eu lieu")

if __name__ == "__main__":
    test_forced_trading()