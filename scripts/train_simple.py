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
    
    # Arguments pour l'apprentissage par imitation
    parser.add_argument('--use-imitation', action='store_true',
                       help='Utiliser l\'apprentissage par imitation avant l\'entraînement RL')
    parser.add_argument('--imitation-method', choices=['dynamic_programming', 'greedy', 'momentum'], 
                       default='dynamic_programming',
                       help='Méthode pour générer les actions optimales (défaut: dynamic_programming)')
    parser.add_argument('--imitation-epochs', type=int, default=100,
                       help='Nombre d\'époques pour l\'apprentissage par imitation (défaut: 100)')
    parser.add_argument('--use-simplified-env', action='store_true',
                       help='Utiliser l\'environnement de trading simplifié (plus de trading)')
    parser.add_argument('--use-advanced-features', action='store_true', default=True,
                       help='Utiliser l\'ingénierie des features avancées (RSI, MACD, Bollinger, etc.)')
    parser.add_argument('--use-adaptive-window', action='store_true',
                       help='Utiliser le système de fenêtre adaptative (Window Sliding)')
    parser.add_argument('--generate-visualization', action='store_true', default=True,
                       help='Générer automatiquement la visualisation de trading (défaut: True)')
    
    args = parser.parse_args()
    
    print("DEMARRAGE DE L'ENTRAINEMENT CRYPTO RL")
    print("=" * 50)
    print(f"Symbole: {args.symbol}")
    print(f"Période: {args.days} jours")
    print(f"Modèle: {args.model_type}")
    print(f"Timesteps: {args.timesteps}")
    print(f"Balance initiale: ${args.balance:,.2f}")
    if args.use_imitation:
        print(f"🧠 Apprentissage par imitation: {args.imitation_method} ({args.imitation_epochs} époques)")
    print("=" * 50)
    
    try:
        # Calculer les dates pour que le test se termine TOUJOURS aujourd'hui
        end_date = datetime.now()
        
        # Estimation initiale avec le nombre de jours demandé
        estimated_start = end_date - timedelta(days=args.days)
        
        # Télécharger les données pour voir combien de jours de trading on obtient réellement
        import yfinance as yf
        temp_data = yf.download(args.symbol, start=estimated_start, end=end_date + timedelta(days=1), progress=False)
        
        if temp_data.empty:
            raise ValueError(f"Aucune donnée trouvée pour {args.symbol}")
        
        actual_trading_days = len(temp_data)
        
        # Calculer les phases avec split 80/20
        train_days = int(actual_trading_days * 0.8)
        test_days = actual_trading_days - train_days
        
        # Calculer la vraie date de début pour avoir exactement args.days jours de trading
        # en remontant depuis aujourd'hui
        buffer_days = int(args.days * 1.4)  # Buffer pour tenir compte des weekends/fériés
        search_start = end_date - timedelta(days=buffer_days)
        
        # Télécharger plus de données pour être sûr d'avoir assez
        extended_data = yf.download(args.symbol, start=search_start, end=end_date + timedelta(days=1), progress=False)
        
        if len(extended_data) < args.days:
            # Si pas assez de données, prendre ce qu'on a
            start_date = extended_data.index[0].to_pydatetime()
            actual_days = len(extended_data)
            print(f"⚠️  Seulement {actual_days} jours de trading disponibles (demandé: {args.days})")
        else:
            # Prendre exactement args.days jours en finissant aujourd'hui
            start_idx = len(extended_data) - args.days
            start_date = extended_data.index[start_idx].to_pydatetime()
            actual_days = args.days
        
        start_str = start_date.strftime('%Y-%m-%d')
        end_str = end_date.strftime('%Y-%m-%d')
        
        print(f"Période de données: {start_str} à {end_str}")
        print(f"Jours de trading effectifs: {actual_days}")
        print(f"📅 Le test se terminera exactement aujourd'hui: {end_str}")
        
        # Configuration avec hyperparamètres optimisés
        config = {
            'model_type': args.model_type,
            'total_timesteps': args.timesteps,
            # Hyperparamètres optimisés pour de meilleures performances
            'learning_rate': 3e-4,  # Valeur empiriquement optimale pour crypto
            'batch_size': 128,      # Batch plus grand pour stabilité
            'n_epochs': 10,         # Plus d'epochs pour convergence
            'gamma': 0.99,          # Discount factor standard
            'gae_lambda': 0.95,     # GAE pour variance/bias tradeoff
            'clip_range': 0.2,      # Clip range standard pour PPO
            'ent_coef': 0.01,       # Encourager exploration
            'vf_coef': 0.5,         # Coefficient value function
            'n_envs': 1,
            'eval_freq': max(args.timesteps // 10, 1000),
            'save_freq': max(args.timesteps // 5, 2000),
            'use_simplified_env': args.use_simplified_env,  # Environnement simplifié
            'env_params': {
                'initial_balance': args.balance,
                'transaction_cost': args.transaction_cost,
                'lookback_window': 30,  # Plus de contexte historique
                'use_risk_aware_reward': True,  # Activer la fonction de récompense Risk-Aware
                'use_advanced_features': args.use_advanced_features,  # Activer l'ingénierie des features avancées
                'use_adaptive_window': args.use_adaptive_window  # Activer le système de fenêtre adaptative
            },
            'model_params': {
                'verbose': 1,
                'tensorboard_log': "./tensorboard_logs/",
                # Architecture réseau optimisée
                'policy_kwargs': {
                    'net_arch': [256, 128, 64],  # Plus profond que [64, 64] par défaut
                    'ortho_init': False
                }
            },
            # Configuration améliorée pour l'apprentissage par imitation
            'use_imitation_pretraining': args.use_imitation,
            'imitation_config': {
                'method': args.imitation_method,
                'epochs': args.imitation_epochs,
                'batch_size': 64,
                'learning_rate': 0.001,
                'hidden_dims': [256, 128, 64],  # Réseau plus profond
                'profit_threshold': 0.01,  # Seuil réduit pour plus d'opportunités
                'validation_split': 0.2,
                # Paramètres pour améliorer le transfert
                'guidance_strength': 0.4,  # Force initiale du guidance (augmentée)
                'confidence_threshold': 0.6,  # Seuil de confiance pour appliquer le guidance
                'curriculum_learning': True,  # Apprentissage progressif
                'reward_shaping_decay': 0.92  # Décroissance du reward shaping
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
        
        # Enregistrer l'heure de début d'entraînement pour la visualisation
        training_start_time = datetime.now()
        
        model, metrics = trainer.train_model(train_data, val_data, model_name)
        
        # Calculer la durée d'entraînement
        training_end_time = datetime.now()
        training_duration = (training_end_time - training_start_time).total_seconds() / 60  # en minutes
        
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
                elif 'accuracy' in key.lower():
                    print(f"{key}: {value:.3f}")
                else:
                    print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")
        
        # Afficher les résultats d'imitation si disponibles
        if args.use_imitation:
            print("\\n🧠 RÉSULTATS APPRENTISSAGE PAR IMITATION:")
            if 'imitation_accuracy' in metrics:
                print(f"Précision imitation: {metrics['imitation_accuracy']:.3f}")
            if 'optimal_strategy_return' in metrics:
                print(f"Retour stratégie optimale: {metrics['optimal_strategy_return']:.2%}")
        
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
        
        # Générer la visualisation de trading
        print("\\n📊 Génération de la visualisation de trading...")
        try:
            visualization_path = trainer.create_trading_visualization(
                model=model,
                test_data=val_data,
                model_name=model_name,
                training_start_time=training_start_time,
                training_duration_minutes=training_duration
            )
            print(f"📈 Graphique de trading généré: {visualization_path}")
        except Exception as e:
            print(f"⚠️ Erreur lors de la génération de la visualisation: {e}")
            import traceback
            traceback.print_exc()
        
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