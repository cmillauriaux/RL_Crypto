#!/usr/bin/env python3
"""
Script de test pour modèles crypto RL
Usage: python scripts/test_model.py --model models/BTC_USD_PPO_20250917/final_model.zip --symbol BTC-USD
"""

import argparse
import sys
import os
from datetime import datetime, timedelta
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

# Ajouter le répertoire parent au path Python
sys.path.append(str(Path(__file__).parent.parent))

from stable_baselines3 import PPO, A2C, DQN
from src.training.trainer import SimpleCryptoTrainer
from src.training.environment import SimpleCryptoTradingEnv
from src.data.data_manager import SimpleCryptoDataManager, DataPreprocessor


def main():
    parser = argparse.ArgumentParser(description='Tester un modèle RL crypto entraîné')
    
    # Arguments principaux
    parser.add_argument('--model', required=True,
                       help='Chemin vers le modèle (.zip)')
    parser.add_argument('--symbol', required=True,
                       help='Symbole crypto à tester (ex: BTC-USD)')
    parser.add_argument('--days', type=int, default=90,
                       help='Nombre de jours de test (défaut: 90)')
    parser.add_argument('--balance', type=float, default=10000,
                       help='Solde initial pour le test (défaut: 10000)')
    
    # Arguments optionnels
    parser.add_argument('--plot', action='store_true',
                       help='Afficher les graphiques')
    parser.add_argument('--save-results', action='store_true',
                       help='Sauvegarder les résultats')
    parser.add_argument('--compare-hold', action='store_true',
                       help='Comparer avec une stratégie buy-and-hold')
    
    args = parser.parse_args()
    
    print("🧪 TEST DU MODÈLE CRYPTO RL")
    print("=" * 50)
    print(f"Modèle: {args.model}")
    print(f"Symbole: {args.symbol}")
    print(f"Période de test: {args.days} jours")
    print(f"Balance initiale: ${args.balance:,.2f}")
    print("=" * 50)
    
    try:
        # Vérifier que le modèle existe
        if not Path(args.model).exists():
            print(f"❌ Modèle non trouvé: {args.model}")
            return
        
        # Charger le modèle
        print("📁 Chargement du modèle...")
        
        # Déterminer le type de modèle
        if 'PPO' in args.model.upper():
            model = PPO.load(args.model)
        elif 'A2C' in args.model.upper():
            model = A2C.load(args.model)
        elif 'DQN' in args.model.upper():
            model = DQN.load(args.model)
        else:
            # Essayer PPO par défaut
            model = PPO.load(args.model)
        
        print("✅ Modèle chargé avec succès")
        
        # Préparer les données de test
        print("📊 Préparation des données de test...")
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=args.days)
        
        start_str = start_date.strftime('%Y-%m-%d')
        end_str = end_date.strftime('%Y-%m-%d')
        
        data_manager = SimpleCryptoDataManager()
        raw_data = data_manager.get_historical_data(args.symbol, start_str, end_str)
        
        if len(raw_data) < 30:
            print("❌ Pas assez de données pour le test (minimum 30 jours)")
            return
        
        # Preprocesser les données
        test_data = DataPreprocessor.create_features_for_ml(raw_data)
        print(f"✅ Données préparées: {len(test_data)} jours")
        
        # Configuration de l'environnement
        env_config = {
            'initial_balance': args.balance,
            'transaction_cost': 0.001,
            'lookback_window': 20
        }
        
        # Créer le trainer pour les fonctions de test
        trainer = SimpleCryptoTrainer()
        trainer.config['env_params'] = env_config
        
        # Effectuer le backtest
        print("🔄 Exécution du backtest...")
        backtest_results = trainer.backtest_strategy(model, test_data)
        
        # Extraire les résultats
        metrics = backtest_results['metrics']
        history = backtest_results['history']
        
        # Afficher les résultats
        print("\\n📈 RÉSULTATS DU TEST:")
        print("=" * 50)
        
        important_metrics = [
            ('total_return', 'Retour total', '%'),
            ('sharpe_ratio', 'Ratio de Sharpe', ''),
            ('max_drawdown', 'Drawdown maximum', '%'),
            ('volatility', 'Volatilité annualisée', '%'),
            ('final_value', 'Valeur finale', '$'),
            ('total_trades', 'Nombre de trades', ''),
            ('win_rate', 'Taux de réussite', '%')
        ]
        
        for key, label, unit in important_metrics:
            if key in metrics:
                value = metrics[key]
                if unit == '%':
                    print(f"{label}: {value:.2%}")
                elif unit == '$':
                    print(f"{label}: ${value:,.2f}")
                else:
                    print(f"{label}: {value:.3f}")
        
        # Comparaison avec buy-and-hold si demandé
        if args.compare_hold:
            print("\\n🔄 Comparaison avec Buy-and-Hold...")
            
            start_price = test_data.iloc[0]['Close']
            end_price = test_data.iloc[-1]['Close']
            hold_return = (end_price / start_price) - 1
            hold_final_value = args.balance * (1 + hold_return)
            
            print(f"Buy-and-Hold:")
            print(f"  Retour total: {hold_return:.2%}")
            print(f"  Valeur finale: ${hold_final_value:,.2f}")
            print(f"\\nPerformance relative:")
            if metrics.get('total_return', 0) > hold_return:
                print(f"✅ Le modèle surperforme de {(metrics['total_return'] - hold_return):.2%}")
            else:
                print(f"❌ Le modèle sous-performe de {(hold_return - metrics['total_return']):.2%}")
        
        # Génération des graphiques
        if args.plot:
            print("\\n📊 Génération des graphiques...")
            plot_results(test_data, history, args.symbol, metrics)
        
        # Sauvegarde des résultats
        if args.save_results:
            print("\\n💾 Sauvegarde des résultats...")
            save_results(args.model, args.symbol, metrics, history, test_data)
        
        print("\\n✅ TEST TERMINÉ AVEC SUCCÈS!")
        
    except KeyboardInterrupt:
        print("\\n⏹️ Test interrompu par l'utilisateur")
    except Exception as e:
        print(f"\\n❌ Erreur pendant le test: {e}")
        import traceback
        traceback.print_exc()


def plot_results(test_data, history, symbol, metrics):
    """Génère des graphiques des résultats"""
    try:
        plt.style.use('seaborn-v0_8')
    except:
        plt.style.use('default')
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
    # Graphique 1: Prix et portfolio
    axes[0].plot(test_data.index, test_data['Close'], label=f'Prix {symbol}', alpha=0.7)
    axes[0].set_title(f'Prix de {symbol}')
    axes[0].set_ylabel('Prix ($)')
    axes[0].legend()
    axes[0].grid(True)
    
    # Graphique 2: Valeur du portfolio
    portfolio_values = history['portfolio_values']
    dates = test_data.index[:len(portfolio_values)]
    
    axes[1].plot(dates, portfolio_values, label='Portfolio RL', color='green')
    axes[1].axhline(y=portfolio_values[0], color='red', linestyle='--', 
                   label=f'Initial (${portfolio_values[0]:,.0f})')
    axes[1].set_title('Évolution du Portfolio')
    axes[1].set_ylabel('Valeur ($)')
    axes[1].legend()
    axes[1].grid(True)
    
    # Graphique 3: Actions du modèle
    actions = history['actions']
    action_dates = dates[:len(actions)]
    
    # Créer un mapping des couleurs pour les actions
    action_colors = {0: 'gray', 1: 'green', 2: 'red'}
    action_labels = {0: 'Hold', 1: 'Buy', 2: 'Sell'}
    
    for action_type in [0, 1, 2]:
        action_mask = [a == action_type for a in actions]
        if any(action_mask):
            action_indices = [i for i, mask in enumerate(action_mask) if mask]
            action_dates_filtered = [action_dates[i] for i in action_indices]
            action_prices = [test_data.iloc[i]['Close'] for i in action_indices]
            
            axes[2].scatter(action_dates_filtered, action_prices, 
                          c=action_colors[action_type], label=action_labels[action_type], 
                          alpha=0.7, s=30)
    
    axes[2].plot(test_data.index, test_data['Close'], alpha=0.3, color='black')
    axes[2].set_title('Actions du Modèle')
    axes[2].set_ylabel('Prix ($)')
    axes[2].set_xlabel('Date')
    axes[2].legend()
    axes[2].grid(True)
    
    plt.tight_layout()
    
    # Sauvegarder le graphique
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"results/test_results_{symbol.replace('-', '_')}_{timestamp}.png"
    Path("results").mkdir(exist_ok=True)
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Graphique sauvegardé: {filename}")
    
    plt.show()


def save_results(model_path, symbol, metrics, history, test_data):
    """Sauvegarde les résultats en CSV et JSON"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    # Sauvegarder les métriques
    import json
    metrics_file = results_dir / f"metrics_{symbol.replace('-', '_')}_{timestamp}.json"
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Sauvegarder l'historique détaillé
    history_df = pd.DataFrame({
        'date': test_data.index[:len(history['portfolio_values'])],
        'price': history['prices'],
        'portfolio_value': history['portfolio_values'],
        'action': history['actions']
    })
    
    history_file = results_dir / f"history_{symbol.replace('-', '_')}_{timestamp}.csv"
    history_df.to_csv(history_file, index=False)
    
    print(f"Métriques sauvegardées: {metrics_file}")
    print(f"Historique sauvegardé: {history_file}")


if __name__ == "__main__":
    main()