"""
Système d'entraînement RL avec support multi-threading
Version simplifiée pour commencer rapidement
"""

import os
import json
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, Any, Tuple, List, Optional
import logging
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

# RL libraries
from stable_baselines3 import PPO, A2C, DQN
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.results_plotter import load_results, ts2xy

# Local imports
from src.training.environment import SimpleCryptoTradingEnv
from src.data.data_manager import SimpleCryptoDataManager, DataPreprocessor


class TrainingCallback(BaseCallback):
    """
    Callback personnalisé pour l'entraînement
    """
    def __init__(self, check_freq: int = 1000, save_path: str = "./logs/"):
        super(TrainingCallback, self).__init__()
        self.check_freq = check_freq
        self.save_path = save_path
        self.best_mean_reward = -np.inf
        
    def _init_callback(self) -> None:
        if self.save_path is not None:
            os.makedirs(self.save_path, exist_ok=True)
    
    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            # Sauvegarder les métriques d'entraînement
            x, y = ts2xy(load_results(self.save_path), 'timesteps')
            if len(x) > 0:
                mean_reward = np.mean(y[-100:])
                if mean_reward > self.best_mean_reward:
                    self.best_mean_reward = mean_reward
                    self.model.save(f"{self.save_path}/best_model")
                
                print(f"Step: {self.n_calls}, Mean reward: {mean_reward:.2f}")
        
        return True


class SimpleCryptoTrainer:
    """
    Gestionnaire d'entraînement simplifié pour les modèles RL crypto
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or self._get_default_config()
        self.data_manager = SimpleCryptoDataManager()
        self.logger = logging.getLogger(__name__)
        
        # Configuration du logging
        logging.basicConfig(level=logging.INFO)
        
        # Créer les dossiers nécessaires
        Path("models").mkdir(exist_ok=True)
        Path("logs").mkdir(exist_ok=True)
        Path("results").mkdir(exist_ok=True)
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Configuration par défaut simplifiée"""
        return {
            'model_type': 'PPO',  # PPO, A2C, DQN
            'total_timesteps': 50000,
            'learning_rate': 0.0003,
            'n_envs': 1,  # Nombre d'environnements parallèles
            'eval_freq': 5000,
            'save_freq': 10000,
            'env_params': {
                'initial_balance': 10000,
                'transaction_cost': 0.001,
                'lookback_window': 20
            },
            'model_params': {
                'verbose': 1,
                'tensorboard_log': "./tensorboard_logs/"
            }
        }
    
    def prepare_data(self, symbol: str, start_date: str, end_date: str, 
                    train_ratio: float = 0.8) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Prépare les données d'entraînement et de validation
        
        Args:
            symbol: Symbole crypto (ex: 'BTC-USD')
            start_date: Date de début
            end_date: Date de fin
            train_ratio: Proportion pour l'entraînement
        
        Returns:
            Tuple (train_data, val_data)
        """
        self.logger.info(f"Téléchargement des données pour {symbol} de {start_date} à {end_date}")
        
        # Télécharger les données
        raw_data = self.data_manager.get_historical_data(symbol, start_date, end_date)
        
        # Ajouter les indicateurs techniques
        processed_data = DataPreprocessor.create_features_for_ml(raw_data)
        
        # Diviser en train/validation
        split_index = int(len(processed_data) * train_ratio)
        train_data = processed_data.iloc[:split_index].copy()
        val_data = processed_data.iloc[split_index:].copy()
        
        self.logger.info(f"Données préparées: {len(train_data)} pour l'entraînement, {len(val_data)} pour la validation")
        
        return train_data, val_data
    
    def create_env(self, data: pd.DataFrame, monitor_path: str = None) -> DummyVecEnv:
        """Crée l'environnement d'entraînement"""
        def make_env():
            env = SimpleCryptoTradingEnv(data, **self.config['env_params'])
            if monitor_path:
                env = Monitor(env, monitor_path)
            return env
        
        if self.config['n_envs'] == 1:
            return DummyVecEnv([make_env])
        else:
            # Pour le parallélisme, utiliser SubprocVecEnv
            return SubprocVecEnv([make_env for _ in range(self.config['n_envs'])])
    
    def train_model(self, train_data: pd.DataFrame, val_data: pd.DataFrame,
                   model_name: str = None) -> Tuple[Any, Dict[str, float]]:
        """
        Entraîne un modèle RL
        
        Args:
            train_data: Données d'entraînement
            val_data: Données de validation
            model_name: Nom du modèle
        
        Returns:
            Tuple (model, metrics)
        """
        if not model_name:
            model_name = f"crypto_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Créer les dossiers pour ce modèle
        model_dir = Path(f"models/{model_name}")
        log_dir = Path(f"logs/{model_name}")
        model_dir.mkdir(exist_ok=True)
        log_dir.mkdir(exist_ok=True)
        
        self.logger.info(f"Début de l'entraînement du modèle {model_name}")
        
        # Créer les environnements
        train_env = self.create_env(train_data, str(log_dir / "train"))
        val_env = self.create_env(val_data, str(log_dir / "val"))
        
        # Créer le modèle
        model = self._create_model(train_env, model_name)
        
        # Callbacks
        eval_callback = EvalCallback(
            val_env, 
            best_model_save_path=str(model_dir),
            log_path=str(log_dir),
            eval_freq=self.config['eval_freq'],
            deterministic=True,
            n_eval_episodes=5
        )
        
        training_callback = TrainingCallback(
            check_freq=self.config['save_freq'],
            save_path=str(log_dir)
        )
        
        # Entraînement
        model.learn(
            total_timesteps=self.config['total_timesteps'],
            callback=[eval_callback, training_callback],
            tb_log_name=model_name
        )
        
        # Sauvegarder le modèle final
        model.save(str(model_dir / "final_model"))
        
        # Évaluer les performances
        metrics = self._evaluate_model(model, val_data, model_name)
        
        # Sauvegarder les métriques
        with open(model_dir / "metrics.json", 'w') as f:
            json.dump(metrics, f, indent=2)
        
        self.logger.info(f"Entraînement terminé. Modèle sauvegardé dans {model_dir}")
        
        return model, metrics
    
    def _create_model(self, env, model_name: str):
        """Crée le modèle RL selon la configuration"""
        model_params = self.config['model_params'].copy()
        model_params['tensorboard_log'] = f"./tensorboard_logs/{model_name}/"
        
        # Paramètres spécifiques au modèle
        learning_rate = self.config.get('learning_rate', 0.0003)
        gamma = self.config.get('gamma', 0.99)
        n_epochs = self.config.get('n_epochs', 10)
        batch_size = self.config.get('batch_size', 64)
        
        if self.config['model_type'] == 'PPO':
            return PPO(
                'MlpPolicy',
                env,
                learning_rate=learning_rate,
                gamma=gamma,
                n_epochs=n_epochs,
                batch_size=batch_size,
                **model_params
            )
        elif self.config['model_type'] == 'A2C':
            return A2C(
                'MlpPolicy',
                env,
                learning_rate=learning_rate,
                gamma=gamma,
                n_steps=batch_size,  # A2C utilise n_steps au lieu de batch_size
                **model_params
            )
        elif self.config['model_type'] == 'DQN':
            return DQN(
                'MlpPolicy',
                env,
                learning_rate=learning_rate,
                gamma=gamma,
                batch_size=batch_size,
                **model_params
            )
        else:
            raise ValueError(f"Type de modèle non supporté: {self.config['model_type']}")
    
    def _evaluate_model(self, model, val_data: pd.DataFrame, model_name: str) -> Dict[str, float]:
        """Évalue les performances du modèle"""
        env = SimpleCryptoTradingEnv(val_data, **self.config['env_params'])
        
        obs, info = env.reset()
        done = False
        episode_reward = 0
        
        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward
        
        # Obtenir les métriques de performance
        performance_metrics = env.get_performance_metrics()
        performance_metrics['episode_reward'] = episode_reward
        
        self.logger.info(f"Évaluation {model_name}:")
        for key, value in performance_metrics.items():
            if isinstance(value, float):
                self.logger.info(f"  {key}: {value:.4f}")
            else:
                self.logger.info(f"  {key}: {value}")
        
        return performance_metrics
    
    def hyperparameter_optimization(self, train_data: pd.DataFrame, val_data: pd.DataFrame,
                                  n_trials: int = 10, n_jobs: int = None, 
                                  search_space: str = 'basic', enable_parallel: bool = False,
                                  timesteps_variation: float = 0.5) -> Dict[str, Any]:
        """
        Optimisation des hyperparamètres avec parallélisation
        Version simplifiée utilisant une recherche sur grille
        """
        if enable_parallel and n_jobs is None:
            n_jobs = min(mp.cpu_count(), 4)
        elif not enable_parallel:
            n_jobs = 1  # Mode séquentiel par défaut
        
        self.logger.info(f"Début de l'optimisation avec {n_trials} essais sur {n_jobs} processus")
        
        # Définir l'espace de recherche selon le mode choisi
        current_timesteps = self.config.get('total_timesteps', 50000)
        
        # Calculer les variations de timesteps selon le pourcentage spécifié
        variation_factor = timesteps_variation
        min_timesteps = max(1000, int(current_timesteps * (1 - variation_factor)))  # Minimum 1000
        max_timesteps = int(current_timesteps * (1 + variation_factor))
        mid_timesteps = current_timesteps
        
        timesteps_range = [min_timesteps, mid_timesteps, max_timesteps]
        
        if search_space == 'basic':
            param_space = {
                'learning_rate': [0.0001, 0.0003, 0.001],
                'model_type': ['PPO', 'A2C'],
                'total_timesteps': timesteps_range
            }
        else:  # extended
            param_space = {
                'learning_rate': [0.00005, 0.0001, 0.0003, 0.001, 0.003],
                'model_type': ['PPO', 'A2C'],
                'total_timesteps': timesteps_range,
                'gamma': [0.95, 0.99, 0.995],
                'n_epochs': [4, 8, 10],
                'batch_size': [32, 64, 128]
            }
        
        self.logger.info(f"Espace de recherche timesteps: {timesteps_range} (±{variation_factor*100:.0f}%)")
        
        # Générer les combinaisons à tester
        import itertools
        param_combinations = []
        keys = list(param_space.keys())
        values = list(param_space.values())
        
        for combination in itertools.product(*values):
            param_dict = dict(zip(keys, combination))
            param_combinations.append(param_dict)
        
        # Limiter au nombre d'essais demandé
        param_combinations = param_combinations[:n_trials]
        
        # Fonction pour évaluer un set de paramètres
        def evaluate_params(params):
            try:
                # Créer une configuration temporaire
                temp_config = self.config.copy()
                temp_config.update(params)
                
                # Créer un trainer temporaire
                temp_trainer = SimpleCryptoTrainer(temp_config)
                
                # Entraîner et évaluer
                model_name = f"temp_{datetime.now().strftime('%H%M%S')}"
                model, metrics = temp_trainer.train_model(train_data, val_data, model_name)
                
                # Nettoyer les fichiers temporaires
                import shutil
                shutil.rmtree(f"models/{model_name}", ignore_errors=True)
                shutil.rmtree(f"logs/{model_name}", ignore_errors=True)
                
                # S'assurer que total_return est un float
                total_return = metrics.get('total_return', 0)
                if isinstance(total_return, str):
                    try:
                        total_return = float(total_return)
                    except (ValueError, TypeError):
                        total_return = 0.0
                elif not isinstance(total_return, (int, float)):
                    total_return = 0.0
                
                return params, float(total_return)
            except Exception as e:
                import traceback
                self.logger.error(f"Erreur lors de l'évaluation des paramètres {params}: {e}")
                self.logger.error(f"Traceback complet: {traceback.format_exc()}")
                return params, -999.0
        
        # Exécution parallèle
        with ThreadPoolExecutor(max_workers=n_jobs) as executor:
            results = list(executor.map(evaluate_params, param_combinations))
        
        # Trouver les meilleurs paramètres
        best_params, best_score = max(results, key=lambda x: x[1])
        
        self.logger.info(f"Meilleurs paramètres trouvés: {best_params}")
        self.logger.info(f"Meilleur score: {best_score:.4f}")
        
        # Ne mettre à jour la configuration que si le score est positif
        if best_score > 0:
            self.config.update(best_params)
            self.logger.info("Configuration mise à jour avec les meilleurs paramètres")
        else:
            self.logger.info("Aucune amélioration trouvée, conservation de la configuration originale")
        
        return {
            'best_params': best_params,
            'best_score': best_score,
            'all_results': results
        }
    
    def backtest_strategy(self, model, test_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Effectue un backtest complet de la stratégie
        
        Args:
            model: Modèle entraîné
            test_data: Données de test
        
        Returns:
            Résultats du backtest
        """
        env = SimpleCryptoTradingEnv(test_data, **self.config['env_params'])
        
        obs, info = env.reset()
        done = False
        
        # Historique pour l'analyse
        actions_history = []
        prices_history = []
        portfolio_history = []
        
        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            actions_history.append(action)
            prices_history.append(info['current_price'])
            portfolio_history.append(info['total_value'])
        
        # Calculer les métriques de performance
        performance_metrics = env.get_performance_metrics()
        
        # Ajouter des métriques supplémentaires
        returns = np.diff(portfolio_history) / portfolio_history[:-1]
        
        if len(returns) > 0:
            # Métriques de risque
            performance_metrics.update({
                'volatility': np.std(returns) * np.sqrt(252),  # Annualisée
                'mean_daily_return': np.mean(returns),
                'min_portfolio_value': min(portfolio_history),
                'max_portfolio_value': max(portfolio_history),
                'total_days': len(portfolio_history),
                'profitable_days': len([r for r in returns if r > 0]),
                'win_rate': len([r for r in returns if r > 0]) / len(returns)
            })
        
        return {
            'metrics': performance_metrics,
            'history': {
                'actions': actions_history,
                'prices': prices_history,
                'portfolio_values': portfolio_history
            }
        }
    
    def compare_models(self, models_dict: Dict[str, Any], test_data: pd.DataFrame) -> pd.DataFrame:
        """
        Compare plusieurs modèles sur les mêmes données de test
        
        Args:
            models_dict: Dictionnaire {nom_modele: modele}
            test_data: Données de test
        
        Returns:
            DataFrame avec les métriques de comparaison
        """
        results = []
        
        for model_name, model in models_dict.items():
            self.logger.info(f"Test du modèle {model_name}")
            backtest_results = self.backtest_strategy(model, test_data)
            
            result_row = {'model_name': model_name}
            result_row.update(backtest_results['metrics'])
            results.append(result_row)
        
        comparison_df = pd.DataFrame(results)
        comparison_df = comparison_df.sort_values('total_return', ascending=False)
        
        self.logger.info("Comparaison des modèles:")
        print(comparison_df[['model_name', 'total_return', 'sharpe_ratio', 'max_drawdown']])
        
        return comparison_df
    
    def save_config(self, file_path: str):
        """Sauvegarde la configuration actuelle"""
        with open(file_path, 'w') as f:
            json.dump(self.config, f, indent=2)
    
    def load_config(self, file_path: str):
        """Charge une configuration depuis un fichier"""
        with open(file_path, 'r') as f:
            self.config = json.load(f)


def train_multiple_symbols(symbols: List[str], start_date: str, end_date: str,
                          config: Dict[str, Any] = None, n_jobs: int = None) -> Dict[str, Any]:
    """
    Entraîne des modèles pour plusieurs symboles en parallèle
    
    Args:
        symbols: Liste des symboles crypto
        start_date: Date de début
        end_date: Date de fin
        config: Configuration d'entraînement
        n_jobs: Nombre de processus parallèles
    
    Returns:
        Dictionnaire avec les résultats pour chaque symbole
    """
    if n_jobs is None:
        n_jobs = min(len(symbols), mp.cpu_count())
    
    def train_single_symbol(symbol):
        try:
            trainer = SimpleCryptoTrainer(config)
            train_data, val_data = trainer.prepare_data(symbol, start_date, end_date)
            
            model_name = f"{symbol.replace('-', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            model, metrics = trainer.train_model(train_data, val_data, model_name)
            
            return symbol, {
                'model': model,
                'metrics': metrics,
                'model_name': model_name,
                'status': 'success'
            }
        except Exception as e:
            return symbol, {
                'error': str(e),
                'status': 'failed'
            }
    
    # Exécution parallèle
    with ProcessPoolExecutor(max_workers=n_jobs) as executor:
        results = dict(executor.map(train_single_symbol, symbols))
    
    return results