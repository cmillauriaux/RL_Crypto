#!/usr/bin/env python3
"""
Script pour entraîner plusieurs cryptos en parallèle
Usage: python scripts/train_multiple.py --symbols BTC-USD ETH-USD ADA-USD
"""

import argparse
import sys
import os
from datetime import datetime, timedelta
from pathlib import Path
import json

# Ajouter le répertoire parent au path Python
sys.path.append(str(Path(__file__).parent.parent))

from src.training.trainer import train_multiple_symbols, SimpleCryptoTrainer


def main():
    parser = argparse.ArgumentParser(description='Entraîner des modèles pour plusieurs cryptos en parallèle')
    
    # Arguments principaux
    parser.add_argument('--symbols', nargs='+', required=True,
                       help='Liste des symboles crypto (ex: BTC-USD ETH-USD ADA-USD)')
    parser.add_argument('--days', type=int, default=365,
                       help='Nombre de jours de données historiques (défaut: 365)')
    parser.add_argument('--model-type', choices=['PPO', 'A2C', 'DQN'], default='PPO',
                       help='Type de modèle RL (défaut: PPO)')
    
    # Arguments optionnels
    parser.add_argument('--jobs', type=int, default=None,
                       help='Nombre de processus parallèles (défaut: auto)')
    parser.add_argument('--timesteps', type=int, default=50000,
                       help='Nombre de pas d\'entraînement (défaut: 50000)')
    parser.add_argument('--balance', type=float, default=10000,
                       help='Solde initial (défaut: 10000)')
    parser.add_argument('--compare', action='store_true',
                       help='Comparer les performances des modèles')
    
    args = parser.parse_args()
    
    print("🚀 ENTRAÎNEMENT MULTI-CRYPTO EN PARALLÈLE")
    print("=" * 60)
    print(f"Symboles: {', '.join(args.symbols)}")
    print(f"Nombre de processus: {args.jobs or 'auto'}")
    print(f"Modèle: {args.model_type}")
    print(f"Timesteps: {args.timesteps}")
    print(f"Période: {args.days} jours")
    print("=" * 60)
    
    try:
        # Calculer les dates
        end_date = datetime.now()
        start_date = end_date - timedelta(days=args.days)
        
        start_str = start_date.strftime('%Y-%m-%d')
        end_str = end_date.strftime('%Y-%m-%d')
        
        print(f"📅 Période de données: {start_str} à {end_str}")
        
        # Configuration
        config = {
            'model_type': args.model_type,
            'total_timesteps': args.timesteps,
            'learning_rate': 0.0003,
            'n_envs': 1,
            'eval_freq': max(args.timesteps // 10, 1000),
            'save_freq': max(args.timesteps // 5, 2000),
            'env_params': {
                'initial_balance': args.balance,
                'transaction_cost': 0.001,
                'lookback_window': 20
            },
            'model_params': {
                'verbose': 1,
                'tensorboard_log': "./tensorboard_logs/"
            }
        }
        
        # Lancer l'entraînement parallèle
        print(f"\\n🔄 Démarrage de l'entraînement parallèle...")
        print("⚠️  Cela peut prendre du temps selon le nombre de symboles...")
        
        results = train_multiple_symbols(
            symbols=args.symbols,
            start_date=start_str,
            end_date=end_str,
            config=config,
            n_jobs=args.jobs
        )
        
        # Analyser les résultats
        successful_models = {}
        failed_symbols = []
        
        print("\\n📊 RÉSULTATS DE L'ENTRAÎNEMENT:")
        print("=" * 60)
        
        for symbol, result in results.items():
            if result['status'] == 'success':
                metrics = result['metrics']
                model_name = result['model_name']
                
                print(f"\\n✅ {symbol}:")
                print(f"   Modèle: {model_name}")
                print(f"   Retour total: {metrics.get('total_return', 0):.2%}")
                print(f"   Sharpe ratio: {metrics.get('sharpe_ratio', 0):.3f}")
                print(f"   Drawdown max: {metrics.get('max_drawdown', 0):.2%}")
                print(f"   Trades: {metrics.get('total_trades', 0)}")
                
                successful_models[symbol] = result
            else:
                print(f"\\n❌ {symbol}: {result['error']}")
                failed_symbols.append(symbol)
        
        # Résumé
        print(f"\\n📈 RÉSUMÉ:")
        print(f"Modèles réussis: {len(successful_models)}/{len(args.symbols)}")
        print(f"Modèles échoués: {len(failed_symbols)}")
        
        if failed_symbols:
            print(f"Symboles échoués: {', '.join(failed_symbols)}")
        
        # Comparaison des modèles si demandée
        if args.compare and len(successful_models) > 1:
            print("\\n🔍 COMPARAISON DES MODÈLES:")
            print("=" * 60)
            
            # Trier par performance
            sorted_models = sorted(
                successful_models.items(),
                key=lambda x: x[1]['metrics'].get('total_return', 0),
                reverse=True
            )
            
            print("Classement par retour total:")
            for i, (symbol, result) in enumerate(sorted_models, 1):
                metrics = result['metrics']
                print(f"{i}. {symbol}: {metrics.get('total_return', 0):.2%}")
            
            # Statistiques globales
            all_returns = [result['metrics'].get('total_return', 0) for result in successful_models.values()]
            if all_returns:
                avg_return = sum(all_returns) / len(all_returns)
                best_return = max(all_returns)
                worst_return = min(all_returns)
                
                print(f"\\nStatistiques:")
                print(f"  Retour moyen: {avg_return:.2%}")
                print(f"  Meilleur retour: {best_return:.2%}")
                print(f"  Pire retour: {worst_return:.2%}")
        
        # Sauvegarder les résultats
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)
        
        summary_file = results_dir / f"multi_training_{timestamp}.json"
        
        training_summary = {
            'timestamp': timestamp,
            'symbols': args.symbols,
            'config': config,
            'data_period': {'start': start_str, 'end': end_str},
            'successful_models': len(successful_models),
            'failed_models': len(failed_symbols),
            'failed_symbols': failed_symbols,
            'results': {
                symbol: {
                    'status': result['status'],
                    'model_name': result.get('model_name', ''),
                    'metrics': result.get('metrics', {}),
                    'error': result.get('error', '')
                }
                for symbol, result in results.items()
            }
        }
        
        with open(summary_file, 'w') as f:
            json.dump(training_summary, f, indent=2)
        
        print(f"\\n💾 Résumé sauvegardé: {summary_file}")
        
        # Recommandations
        print("\\n💡 RECOMMANDATIONS:")
        if successful_models:
            best_symbol = max(successful_models.items(), 
                             key=lambda x: x[1]['metrics'].get('total_return', 0))[0]
            print(f"1. Le meilleur modèle est pour {best_symbol}")
            print("2. Testez les modèles sur des données plus récentes")
            print("3. Considérez l'optimisation des hyperparamètres pour les meilleurs")
        
        if failed_symbols:
            print(f"4. Vérifiez les données pour: {', '.join(failed_symbols)}")
        
        print("\\n✅ ENTRAÎNEMENT MULTI-CRYPTO TERMINÉ!")
        
    except KeyboardInterrupt:
        print("\\n⏹️ Entraînement interrompu par l'utilisateur")
    except Exception as e:
        print(f"\\n❌ Erreur pendant l'entraînement: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()