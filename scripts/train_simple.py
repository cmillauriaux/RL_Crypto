#!/usr/bin/env python3
"""
Script d'entraînement simple pour modèles crypto RL
Usage: python scripts/train_simple.py --symbol BTC-USD --days 365
"""

import argparse
import sys
import os
from datetime import datetime, timedelta
from pathlib import Path

# Ajouter le répertoire parent au path Python
sys.path.append(str(Path(__file__).parent.parent))

from src.training.trainer import SimpleCryptoTrainer
from src.data.data_manager import SimpleCryptoDataManager


def main():
    parser = argparse.ArgumentParser(description='Entraîner un modèle RL simple pour le trading crypto')
    
    # Arguments principaux
    parser.add_argument('--symbol', required=True, 
                       help='Symbole crypto (ex: BTC-USD, ETH-USD)')
    parser.add_argument('--days', type=int, default=365,
                       help='Nombre de jours de données historiques (défaut: 365)')
    parser.add_argument('--model-type', choices=['PPO', 'A2C', 'DQN'], default='PPO',
                       help='Type de modèle RL (défaut: PPO)')
    parser.add_argument('--timesteps', type=int, default=50000,
                       help='Nombre de pas d\'entraînement (défaut: 50000)')
    
    # Arguments optionnels
    parser.add_argument('--balance', type=float, default=10000,
                       help='Solde initial (défaut: 10000)')
    parser.add_argument('--transaction-cost', type=float, default=0.001,
                       help='Coût de transaction (défaut: 0.001 = 0.1%%)')
    parser.add_argument('--optimize', action='store_true',
                       help='Optimiser les hyperparamètres')
    parser.add_argument('--n-trials', type=int, default=10,
                       help='Nombre d\'essais pour l\'optimisation (défaut: 10)')
    parser.add_argument('--enable-parallel', action='store_true',
                       help='Activer l\'optimisation en parallèle (expérimental)')
    parser.add_argument('--search-space', choices=['basic', 'extended'], default='basic',
                       help='Espace de recherche: basic (rapide) ou extended (complet)')
    parser.add_argument('--timesteps-variation', type=float, default=0.5,
                       help='Variation des timesteps en pourcentage (défaut: 0.5 = ±50%%)')
    parser.add_argument('--save-config', type=str, 
                       help='Sauvegarder la configuration optimisée dans un fichier')
    parser.add_argument('--load-config', type=str,
                       help='Charger une configuration depuis un fichier')
    
    args = parser.parse_args()
    
    print("DEMARRAGE DE L'ENTRAINEMENT CRYPTO RL")
    print("=" * 50)
    print(f"Symbole: {args.symbol}")
    print(f"Période: {args.days} jours")
    print(f"Modèle: {args.model_type}")
    print(f"Timesteps: {args.timesteps}")
    print(f"Balance initiale: ${args.balance:,.2f}")
    print("=" * 50)
    
    try:
        # Calculer les dates
        end_date = datetime.now()
        start_date = end_date - timedelta(days=args.days)
        
        start_str = start_date.strftime('%Y-%m-%d')
        end_str = end_date.strftime('%Y-%m-%d')
        
        print(f"Période de données: {start_str} à {end_str}")
        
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
                'transaction_cost': args.transaction_cost,
                'lookback_window': 20
            },
            'model_params': {
                'verbose': 1,
                'tensorboard_log': "./tensorboard_logs/"
            }
        }
        
        # Créer le trainer
        trainer = SimpleCryptoTrainer(config)
        
        # Charger une configuration optimisée si spécifiée
        if args.load_config:
            if os.path.exists(args.load_config):
                trainer.load_config(args.load_config)
                print(f"✅ Configuration chargée depuis: {args.load_config}")
                print("📊 Configuration chargée:")
                for key, value in trainer.config.items():
                    if key not in ['env_params', 'model_params']:
                        print(f"  {key}: {value}")
            else:
                print(f"❌ Fichier de configuration non trouvé: {args.load_config}")
                return
        
        # Préparer les données
        print("Préparation des données...")
        train_data, val_data = trainer.prepare_data(args.symbol, start_str, end_str)
        
        if len(train_data) < 50:
            print("❌ Pas assez de données pour l'entraînement (minimum 50 jours)")
            return
        
        print(f"Données préparées: {len(train_data)} jours d'entraînement, {len(val_data)} jours de validation")
        
        # Optimisation des hyperparamètres si demandée
        if args.optimize:
            print(f"🔍 Optimisation des hyperparamètres ({args.n_trials} essais)...")
            optimization_results = trainer.hyperparameter_optimization(
                train_data, val_data, 
                n_trials=args.n_trials,
                search_space=args.search_space,
                enable_parallel=args.enable_parallel,
                timesteps_variation=args.timesteps_variation
            )
            print(f"Meilleurs paramètres: {optimization_results['best_params']}")
            print(f"Score d'optimisation: {optimization_results['best_score']:.4f}")
            
            # Utiliser le type de modèle optimisé pour le nom final
            final_model_type = trainer.config.get('model_type', args.model_type)
        else:
            final_model_type = args.model_type
        
        # Entraînement avec les paramètres optimisés (si optimisation activée)
        model_name = f"{args.symbol.replace('-', '_')}_{final_model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        print(f"🤖 Entraînement du modèle {model_name}...")
        
        if args.optimize:
            print("📊 Configuration optimisée utilisée:")
            for key, value in trainer.config.items():
                if key not in ['env_params', 'model_params']:
                    print(f"  {key}: {value}")
        
        model, metrics = trainer.train_model(train_data, val_data, model_name)
        
        # Sauvegarder la configuration optimisée si demandé
        if args.optimize and args.save_config:
            trainer.save_config(args.save_config)
            print(f"💾 Configuration optimisée sauvegardée: {args.save_config}")
        
        # Afficher les résultats
        print("\\n📈 RÉSULTATS D'ENTRAÎNEMENT:")
        print("=" * 50)
        for key, value in metrics.items():
            if isinstance(value, float):
                if 'return' in key.lower() or 'ratio' in key.lower():
                    print(f"{key}: {value:.2%}")
                else:
                    print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")
        
        print("\\n💾 FICHIERS GÉNÉRÉS:")
        print(f"Modèle: models/{model_name}/final_model.zip")
        print(f"Métriques: models/{model_name}/metrics.json")
        print(f"Logs: logs/{model_name}/")
        
        # Test rapide sur les données de validation
        print("\\n🧪 Test rapide sur les données de validation...")
        backtest_results = trainer.backtest_strategy(model, val_data)
        
        test_metrics = backtest_results['metrics']
        print("Performance sur validation:")
        print(f"  Retour total: {test_metrics.get('total_return', 0):.2%}")
        print(f"  Sharpe ratio: {test_metrics.get('sharpe_ratio', 0):.3f}")
        print(f"  Drawdown max: {test_metrics.get('max_drawdown', 0):.2%}")
        print(f"  Nombre de trades: {test_metrics.get('total_trades', 0)}")
        
        print("\\nENTRAINEMENT TERMINE AVEC SUCCES!")
        print(f"Utilisez le modèle avec: python scripts/test_model.py --model models/{model_name}/final_model.zip")
        
    except KeyboardInterrupt:
        print("\\nEntraînement interrompu par l'utilisateur")
    except Exception as e:
        print(f"\\nErreur pendant l'entraînement: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()