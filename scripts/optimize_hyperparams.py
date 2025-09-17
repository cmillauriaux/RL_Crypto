#!/usr/bin/env python3
"""
Script d'optimisation d'hyperparamètres pour modèles crypto RL
Usage: python scripts/optimize_hyperparams.py --symbol BTC-USD --trials 20
"""

import argparse
import sys
import os
from datetime import datetime, timedelta
from pathlib import Path
import json

# Ajouter le répertoire parent au path Python
sys.path.append(str(Path(__file__).parent.parent))

from src.training.trainer import SimpleCryptoTrainer


def main():
    parser = argparse.ArgumentParser(description='Optimiser les hyperparamètres pour le trading crypto RL')
    
    # Arguments principaux
    parser.add_argument('--symbol', required=True,
                       help='Symbole crypto (ex: BTC-USD, ETH-USD)')
    parser.add_argument('--trials', type=int, default=20,
                       help='Nombre d\'essais d\'optimisation (défaut: 20)')
    parser.add_argument('--days', type=int, default=365,
                       help='Nombre de jours de données historiques (défaut: 365)')
    
    # Arguments optionnels
    parser.add_argument('--jobs', type=int, default=None,
                       help='Nombre de processus parallèles (défaut: auto)')
    parser.add_argument('--save-best', action='store_true',
                       help='Entraîner et sauvegarder le meilleur modèle')
    parser.add_argument('--balance', type=float, default=10000,
                       help='Solde initial (défaut: 10000)')
    
    args = parser.parse_args()
    
    print("🔍 OPTIMISATION D'HYPERPARAMÈTRES CRYPTO RL")
    print("=" * 60)
    print(f"Symbole: {args.symbol}")
    print(f"Nombre d'essais: {args.trials}")
    print(f"Période: {args.days} jours")
    print(f"Processus parallèles: {args.jobs or 'auto'}")
    print("=" * 60)
    
    try:
        # Calculer les dates
        end_date = datetime.now()
        start_date = end_date - timedelta(days=args.days)
        
        start_str = start_date.strftime('%Y-%m-%d')
        end_str = end_date.strftime('%Y-%m-%d')
        
        print(f"📅 Période de données: {start_str} à {end_str}")
        
        # Configuration de base
        base_config = {
            'model_type': 'PPO',  # Sera optimisé
            'total_timesteps': 20000,  # Réduit pour l'optimisation
            'learning_rate': 0.0003,  # Sera optimisé
            'n_envs': 1,
            'eval_freq': 2000,
            'save_freq': 5000,
            'env_params': {
                'initial_balance': args.balance,
                'transaction_cost': 0.001,
                'lookback_window': 20
            },
            'model_params': {
                'verbose': 0,  # Réduire les logs pendant l'optimisation
                'tensorboard_log': None
            }
        }
        
        # Créer le trainer
        trainer = SimpleCryptoTrainer(base_config)
        
        # Préparer les données
        print("📊 Préparation des données...")
        train_data, val_data = trainer.prepare_data(args.symbol, start_str, end_str)
        
        if len(train_data) < 50:
            print("❌ Pas assez de données pour l'optimisation (minimum 50 jours)")
            return
        
        print(f"✅ Données préparées: {len(train_data)} jours d'entraînement, {len(val_data)} jours de validation")
        
        # Lancer l'optimisation
        print(f"\\n🚀 Démarrage de l'optimisation ({args.trials} essais)...")
        print("⚠️  Cela peut prendre du temps selon le nombre d'essais...")
        
        optimization_results = trainer.hyperparameter_optimization(
            train_data, val_data, 
            n_trials=args.trials,
            n_jobs=args.jobs
        )
        
        # Afficher les résultats
        best_params = optimization_results['best_params']
        best_score = optimization_results['best_score']
        all_results = optimization_results['all_results']
        
        print("\\n🎯 RÉSULTATS DE L'OPTIMISATION:")
        print("=" * 60)
        print(f"Meilleur score (retour total): {best_score:.4f}")
        print("\\nMeilleurs paramètres:")
        for param, value in best_params.items():
            print(f"  {param}: {value}")
        
        # Statistiques sur tous les essais
        scores = [result[1] for result in all_results if result[1] != -999]
        if scores:
            print(f"\\nStatistiques sur {len(scores)} essais réussis:")
            print(f"  Score moyen: {sum(scores)/len(scores):.4f}")
            print(f"  Score médian: {sorted(scores)[len(scores)//2]:.4f}")
            print(f"  Écart-type: {(sum((s - sum(scores)/len(scores))**2 for s in scores) / len(scores))**0.5:.4f}")
        
        # Sauvegarder les résultats
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)
        
        results_file = results_dir / f"optimization_{args.symbol.replace('-', '_')}_{timestamp}.json"
        
        optimization_summary = {
            'symbol': args.symbol,
            'timestamp': timestamp,
            'n_trials': args.trials,
            'best_params': best_params,
            'best_score': best_score,
            'all_results': all_results,
            'data_period': {'start': start_str, 'end': end_str},
            'statistics': {
                'successful_trials': len(scores) if scores else 0,
                'failed_trials': args.trials - len(scores) if scores else args.trials,
                'mean_score': sum(scores)/len(scores) if scores else 0,
                'std_score': (sum((s - sum(scores)/len(scores))**2 for s in scores) / len(scores))**0.5 if scores else 0
            }
        }
        
        with open(results_file, 'w') as f:
            json.dump(optimization_summary, f, indent=2)
        
        print(f"\\n💾 Résultats sauvegardés: {results_file}")
        
        # Entraîner le meilleur modèle si demandé
        if args.save_best:
            print("\\n🤖 Entraînement du meilleur modèle...")
            
            # Créer un nouveau trainer avec les meilleurs paramètres
            best_config = base_config.copy()
            best_config.update(best_params)
            best_config['total_timesteps'] = 50000  # Plus de timesteps pour le modèle final
            best_config['model_params']['verbose'] = 1
            best_config['model_params']['tensorboard_log'] = "./tensorboard_logs/"
            
            best_trainer = SimpleCryptoTrainer(best_config)
            
            model_name = f"{args.symbol.replace('-', '_')}_optimized_{timestamp}"
            model, metrics = best_trainer.train_model(train_data, val_data, model_name)
            
            print(f"✅ Meilleur modèle sauvegardé: models/{model_name}/final_model.zip")
            print("\\n📈 Performance du meilleur modèle:")
            for key, value in metrics.items():
                if isinstance(value, float):
                    if 'return' in key.lower():
                        print(f"  {key}: {value:.2%}")
                    else:
                        print(f"  {key}: {value:.4f}")
        
        print("\\n✅ OPTIMISATION TERMINÉE AVEC SUCCÈS!")
        
        # Recommandations
        print("\\n💡 RECOMMANDATIONS:")
        print("1. Utilisez les meilleurs paramètres pour entraîner un modèle complet")
        print("2. Testez le modèle sur des données plus récentes")
        print("3. Considérez l'optimisation sur d'autres symboles crypto")
        
    except KeyboardInterrupt:
        print("\\n⏹️ Optimisation interrompue par l'utilisateur")
    except Exception as e:
        print(f"\\n❌ Erreur pendant l'optimisation: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()