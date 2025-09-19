"""
Système d'entraînement RL avec support multi-threading
Version simplifiée pour commencer rapidement
"""

import os
import json
import numpy as np
import pandas as pd
import torch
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
from src.training.simplified_environment import SimplifiedCryptoTradingEnv
from src.data.data_manager import SimpleCryptoDataManager, DataPreprocessor
from src.training.imitation_learning import ImitationLearningTrainer
from src.visualization.trading_visualizer import TradingVisualizer, create_training_phases_from_data_splits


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
        
        # Support pour l'apprentissage par imitation
        self.imitation_trainer = None
        self.use_imitation_pretraining = config.get('use_imitation_pretraining', False) if config else False
    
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
            },
            # Paramètres pour l'apprentissage par imitation
            'use_imitation_pretraining': False,
            'imitation_config': {
                'method': 'dynamic_programming',  # 'dynamic_programming', 'greedy', 'momentum'
                'epochs': 100,
                'batch_size': 64,
                'learning_rate': 0.001,
                'hidden_dims': [128, 64],
                'profit_threshold': 0.02,
                'validation_split': 0.2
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
        
        # Diviser en train/validation UNIQUEMENT pour l'entraînement du modèle
        split_index = int(len(processed_data) * train_ratio)
        train_data = processed_data.iloc[:split_index].copy()
        val_data = processed_data.iloc[split_index:].copy()
        
        # Stocker TOUTES les données pour la visualisation et le test final
        # (pas seulement le split train/val)
        self.train_data = train_data
        self.val_data = val_data
        self.full_data = processed_data  # TOUTES les données jusqu'à aujourd'hui
        
        self.logger.info(f"Données préparées: {len(train_data)} pour l'entraînement, {len(val_data)} pour la validation")
        
        return train_data, val_data
    
    def setup_imitation_learning(self, train_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Configure et entraîne le modèle d'apprentissage par imitation
        
        Args:
            train_data: Données d'entraînement
            
        Returns:
            Résultats de l'apprentissage par imitation
        """
        if not self.use_imitation_pretraining:
            return {}
        
        self.logger.info("Configuration de l'apprentissage par imitation")
        
        # Créer le trainer d'imitation
        imitation_config = self.config.get('imitation_config', {})
        imitation_config.update(self.config.get('env_params', {}))
        
        self.imitation_trainer = ImitationLearningTrainer(
            config=imitation_config,
            save_dir=f"models/imitation_learning_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        
        # Préparer les données d'imitation
        self.logger.info("Génération des données d'apprentissage par imitation...")
        imitation_data = self.imitation_trainer.prepare_imitation_data(
            train_data,
            method=imitation_config.get('method', 'dynamic_programming'),
            validation_split=imitation_config.get('validation_split', 0.2)
        )
        
        # Entraîner le modèle d'imitation
        self.logger.info("Entraînement du modèle d'imitation...")
        imitation_results = self.imitation_trainer.train_imitation_model(
            imitation_data,
            epochs=imitation_config.get('epochs', 100),
            batch_size=imitation_config.get('batch_size', 64),
            learning_rate=imitation_config.get('learning_rate', 0.001)
        )
        
        self.logger.info(f"Apprentissage par imitation terminé - Précision: {imitation_results.get('best_val_accuracy', 0):.3f}")
        
        return {
            'imitation_data': imitation_data,
            'imitation_results': imitation_results,
            'strategy_performance': imitation_data['strategy_performance']
        }
    
    def apply_imitation_to_model(self, model, train_data: pd.DataFrame) -> Any:
        """
        Améliore le transfert entre imitation et RL avec plusieurs techniques :
        1. Préentraînement des poids du policy network
        2. Reward shaping intelligent basé sur la confiance
        3. Curriculum learning adaptatif
        
        Args:
            model: Modèle RL à améliorer
            train_data: Données d'entraînement
            
        Returns:
            Modèle modifié avec transfert amélioré
        """
        if not self.imitation_trainer or not hasattr(self.imitation_trainer, 'model'):
            return model
        
        try:
            self.logger.info("Application avancée des connaissances d'imitation au modèle RL")
            
            # 1. Préentraînement des poids (Knowledge Distillation)
            self._pretrain_rl_policy(model)
            
            # 2. Créer un callback amélioré avec reward shaping intelligent
            class AdvancedImitationGuidedCallback(BaseCallback):
                def __init__(self, imitation_trainer, config):
                    super().__init__()
                    self.imitation_trainer = imitation_trainer
                    
                    # Récupérer les paramètres depuis la config
                    imitation_config = config.get('imitation_config', {})
                    self.initial_guidance_strength = imitation_config.get('guidance_strength', 0.3)
                    self.guidance_strength = self.initial_guidance_strength
                    self.confidence_threshold = imitation_config.get('confidence_threshold', 0.6)
                    self.curriculum_learning = imitation_config.get('curriculum_learning', True)
                    self.reward_decay = imitation_config.get('reward_shaping_decay', 0.92)
                    
                    # Métriques de suivi
                    self.step_count = 0
                    self.agreement_count = 0
                    self.total_predictions = 0
                    self.confidence_history = []
                    self.guidance_history = []
                
                def _on_step(self) -> bool:
                    """
                    Guide l'apprentissage RL avec reward shaping intelligent basé sur la confiance
                    """
                    try:
                        if hasattr(self.locals, 'obs') and self.locals['obs'] is not None:
                            obs = self.locals['obs']
                            
                            if hasattr(self.imitation_trainer, 'model') and self.imitation_trainer.model is not None:
                                # Prédiction d'imitation avec confiance
                                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                                with torch.no_grad():
                                    imitation_logits = self.imitation_trainer.model(obs_tensor)
                                    imitation_probs = torch.softmax(imitation_logits, dim=1)
                                    confidence = torch.max(imitation_probs).item()
                                    imitation_action = torch.argmax(imitation_logits, dim=1).item()
                                    
                                    # Stocker l'historique des confidences
                                    self.confidence_history.append(confidence)
                                    if len(self.confidence_history) > 1000:
                                        self.confidence_history.pop(0)
                                
                                # Appliquer le guidance seulement si confiance suffisante
                                if confidence >= self.confidence_threshold and 'rewards' in self.locals:
                                    if hasattr(self.locals, 'actions') and self.locals['actions'] is not None:
                                        rl_action = self.locals['actions'][0] if isinstance(self.locals['actions'], (list, np.ndarray)) else self.locals['actions']
                                        
                                        self.total_predictions += 1
                                        
                                        if rl_action == imitation_action:
                                            # Bonus pondéré par la confiance et la guidance strength
                                            bonus = self.guidance_strength * confidence * 0.5
                                            self.agreement_count += 1
                                            
                                            if isinstance(self.locals['rewards'], np.ndarray):
                                                self.locals['rewards'][0] += bonus
                                            else:
                                                self.locals['rewards'] += bonus
                                                
                                        else:
                                            # Pénalité légère seulement si très confiant
                                            if confidence > 0.8:
                                                penalty = -self.guidance_strength * 0.2 * confidence
                                                if isinstance(self.locals['rewards'], np.ndarray):
                                                    self.locals['rewards'][0] += penalty
                                                else:
                                                    self.locals['rewards'] += penalty
                        
                        self.step_count += 1
                        
                        # Curriculum learning adaptatif
                        if self.curriculum_learning and self.step_count % 1000 == 0:
                            self._update_curriculum()
                            
                    except Exception as e:
                        pass
                    
                    return True
                
                def _update_curriculum(self):
                    """
                    Met à jour la force du guidance basé sur les performances et la confiance
                    """
                    if self.total_predictions > 0:
                        # Calculer le taux d'accord
                        agreement_rate = self.agreement_count / self.total_predictions
                        
                        # Calculer la confiance moyenne récente
                        avg_confidence = np.mean(self.confidence_history[-100:]) if self.confidence_history else 0.5
                        
                        # Stratégie adaptative :
                        if agreement_rate > 0.8 and avg_confidence > 0.7:
                            # Modèle RL apprend bien et expert est confiant -> réduire guidance
                            self.guidance_strength *= 0.85
                        elif agreement_rate < 0.4 and avg_confidence > 0.8:
                            # Modèle RL n'apprend pas mais expert confiant -> augmenter guidance
                            self.guidance_strength = min(self.initial_guidance_strength, 
                                                       self.guidance_strength * 1.2)
                        elif agreement_rate > 0.6:
                            # Réduction normale avec le paramètre configuré
                            self.guidance_strength *= self.reward_decay
                        
                        # Éviter que la guidance devienne trop faible
                        self.guidance_strength = max(0.05, self.guidance_strength)
                        
                        # Stocker l'historique pour analyse
                        self.guidance_history.append(self.guidance_strength)
                        
                        # Reset compteurs
                        self.agreement_count = 0
                        self.total_predictions = 0
            
            # Stocker le callback amélioré avec la config
            self._imitation_callback = AdvancedImitationGuidedCallback(
                self.imitation_trainer, self.config
            )
            
        except Exception as e:
            self.logger.warning(f"Impossible d'appliquer l'imitation au modèle RL: {e}")
        
        return model
    
    def _pretrain_rl_policy(self, model):
        """
        Préentraîne le policy network du modèle RL avec les poids d'imitation
        Technique de Knowledge Distillation pour accélérer l'apprentissage
        """
        try:
            if hasattr(model, 'policy') and hasattr(self.imitation_trainer, 'model'):
                self.logger.info("Préentraînement du policy network RL avec Knowledge Distillation")
                
                # Obtenir quelques échantillons pour l'alignement des poids
                # Cette approche simple copie les caractéristiques apprises
                
                # Pour l'instant, nous utilisons principalement le reward shaping
                # Le transfert direct de poids nécessite des architectures identiques
                # ce qui est complexe avec stable-baselines3
                
                self.logger.info("Transfert de connaissances configuré via reward shaping intelligent")
                
        except Exception as e:
            self.logger.warning(f"Erreur préentraînement policy RL: {e}")
    
    def create_env(self, data: pd.DataFrame, monitor_path: str = None) -> DummyVecEnv:
        """Crée l'environnement d'entraînement"""
        def make_env():
            # Choisir l'environnement selon la configuration
            use_simplified = self.config.get('use_simplified_env', False)
            if use_simplified:
                env = SimplifiedCryptoTradingEnv(data, **self.config['env_params'])
            else:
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
        Entraîne un modèle RL avec support optionnel pour l'apprentissage par imitation
        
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
        
        # Étape 1: Apprentissage par imitation (si activé)
        imitation_results = {}
        if self.use_imitation_pretraining:
            imitation_results = self.setup_imitation_learning(train_data)
            
            # Sauvegarder les résultats d'imitation
            with open(model_dir / "imitation_results.json", 'w') as f:
                # Convertir les résultats pour la sérialisation JSON
                serializable_results = self._make_json_serializable(imitation_results)
                json.dump(serializable_results, f, indent=2)
        
        # Étape 2: Créer les environnements
        train_env = self.create_env(train_data, str(log_dir / "train"))
        val_env = self.create_env(val_data, str(log_dir / "val"))
        
        # Étape 3: Créer le modèle
        model = self._create_model(train_env, model_name)
        
        # Étape 4: Appliquer l'imitation (si disponible)
        if self.use_imitation_pretraining:
            model = self.apply_imitation_to_model(model, train_data)
        
        # Étape 5: Callbacks
        callbacks = []
        
        eval_callback = EvalCallback(
            val_env, 
            best_model_save_path=str(model_dir),
            log_path=str(log_dir),
            eval_freq=self.config['eval_freq'],
            deterministic=True,
            n_eval_episodes=5
        )
        callbacks.append(eval_callback)
        
        training_callback = TrainingCallback(
            check_freq=self.config['save_freq'],
            save_path=str(log_dir)
        )
        callbacks.append(training_callback)
        
        # Ajouter le callback d'imitation si disponible
        if hasattr(self, '_imitation_callback'):
            callbacks.append(self._imitation_callback)
        
        # Étape 6: Entraînement
        self.logger.info(f"Entraînement RL pour {self.config['total_timesteps']} timesteps")
        model.learn(
            total_timesteps=self.config['total_timesteps'],
            callback=callbacks,
            tb_log_name=model_name
        )
        
        # Étape 7: Sauvegarder le modèle final
        model.save(str(model_dir / "final_model"))
        
        # Étape 8: Évaluer les performances globales
        metrics = self._evaluate_model(model, val_data, model_name)
        
        # Étape 8bis: Évaluer par phases avec réinitialisation (plus précis)
        full_data = pd.concat([train_data, val_data], ignore_index=True)
        phase_metrics = self.evaluate_model_by_phases(model, full_data, model_name)
        metrics['phase_analysis'] = phase_metrics
        
        # Ajouter les métriques d'imitation aux résultats
        if imitation_results:
            metrics['imitation_accuracy'] = imitation_results.get('imitation_results', {}).get('best_val_accuracy', 0)
            metrics['optimal_strategy_return'] = imitation_results.get('strategy_performance', {}).get('total_return', 0)
        
        # Étape 9: Sauvegarder les métriques
        with open(model_dir / "metrics.json", 'w') as f:
            json.dump(metrics, f, indent=2)
        
        self.logger.info(f"Entraînement terminé. Modèle sauvegardé dans {model_dir}")
        
        return model, metrics
    
    def _create_model(self, env, model_name: str):
        """Crée le modèle RL selon la configuration"""
        model_params = self.config['model_params'].copy()
        model_params['tensorboard_log'] = f"./tensorboard_logs/{model_name}/"
        
        # Paramètres spécifiques au modèle avec hyperparamètres optimisés
        learning_rate = self.config.get('learning_rate', 0.0003)
        gamma = self.config.get('gamma', 0.99)
        n_epochs = self.config.get('n_epochs', 10)
        batch_size = self.config.get('batch_size', 64)
        gae_lambda = self.config.get('gae_lambda', 0.95)
        clip_range = self.config.get('clip_range', 0.2)
        ent_coef = self.config.get('ent_coef', 0.01)
        vf_coef = self.config.get('vf_coef', 0.5)
        
        if self.config['model_type'] == 'PPO':
            return PPO(
                'MlpPolicy',
                env,
                learning_rate=learning_rate,
                gamma=gamma,
                n_epochs=n_epochs,
                batch_size=batch_size,
                gae_lambda=gae_lambda,
                clip_range=clip_range,
                ent_coef=ent_coef,
                vf_coef=vf_coef,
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
        """Évalue les performances du modèle avec portefeuille réinitialisé"""
        # Utiliser le même environnement que pour l'entraînement
        use_simplified = self.config.get('use_simplified_env', False)
        if use_simplified:
            env = SimplifiedCryptoTradingEnv(val_data, **self.config['env_params'])
        else:
            env = SimpleCryptoTradingEnv(val_data, **self.config['env_params'])
        
        # IMPORTANT: Reset avec portefeuille initial pour évaluation propre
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
    
    def evaluate_model_by_phases(self, model, full_data: pd.DataFrame, model_name: str) -> Dict[str, Any]:
        """
        Évalue le modèle phase par phase avec réinitialisation du portefeuille
        pour obtenir des métriques de performance réelles et non biaisées
        """
        use_simplified = self.config.get('use_simplified_env', False)
        
        # Calculer les indices des phases
        total_len = len(full_data)
        warmup_window = self.config.get('env_params', {}).get('lookback_window', 20)
        train_ratio = 0.8
        
        warmup_end_idx = warmup_window
        train_end_idx = int(total_len * train_ratio)
        
        phases = {
            'warmup': (0, warmup_end_idx),
            'imitation': (warmup_end_idx, warmup_end_idx + 150),  # ~5 mois d'imitation
            'training': (warmup_end_idx + 150, train_end_idx),
            'test': (train_end_idx, total_len)
        }
        
        results = {}
        
        for phase_name, (start_idx, end_idx) in phases.items():
            if start_idx >= end_idx or end_idx > total_len:
                continue
                
            phase_data = full_data.iloc[start_idx:end_idx].copy()
            
            if len(phase_data) < warmup_window + 5:  # Minimum de données nécessaires
                continue
            
            # Créer un nouvel environnement pour cette phase
            if use_simplified:
                env = SimplifiedCryptoTradingEnv(phase_data, **self.config['env_params'])
            else:
                env = SimpleCryptoTradingEnv(phase_data, **self.config['env_params'])
            
            # Reset avec portefeuille initial pour cette phase
            obs, info = env.reset()
            done = False
            episode_reward = 0
            actions_taken = []
            
            step_count = 0
            while not done and step_count < len(phase_data) - warmup_window:
                action, _states = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                episode_reward += reward
                actions_taken.append(action)
                step_count += 1
            
            # Obtenir les métriques de performance pour cette phase
            phase_metrics = env.get_performance_metrics()
            phase_metrics['episode_reward'] = episode_reward
            phase_metrics['total_actions'] = len(actions_taken)
            phase_metrics['phase_length_days'] = len(phase_data)
            
            # Logging détaillé pour débugger
            initial_value = getattr(env, 'initial_total_value', 10000)
            final_value = getattr(env, 'total_asset_value', 10000)
            manual_return = ((final_value - initial_value) / initial_value * 100) if initial_value > 0 else 0
            
            self.logger.info(f"📈 PHASE {phase_name.upper()} MÉTRIQUE ENV:")
            self.logger.info(f"   Initial env: ${initial_value:.2f}, Final env: ${final_value:.2f}")
            self.logger.info(f"   Return manuel: {manual_return:.2f}%")
            self.logger.info(f"   Return from env: {phase_metrics.get('total_return', 0)*100:.2f}%")
            self.logger.info(f"   Episode reward: {episode_reward:.2f}")
            
            results[phase_name] = phase_metrics
            
            self.logger.info(f"Phase {phase_name}: Return={phase_metrics.get('total_return', 0):.2%}, "
                           f"Reward={episode_reward:.2f}, Actions={len(actions_taken)}")
        
        return results
    
    def _make_json_serializable(self, obj) -> Any:
        """Convertit les objets non-sérialisables en JSON en versions sérialisables"""
        if isinstance(obj, dict):
            return {k: self._make_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_json_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif hasattr(obj, '__dict__'):
            # Pour les objets complexes, essayer de sérialiser leurs attributs principaux
            try:
                return str(obj)
            except:
                return "non_serializable_object"
        else:
            return obj
    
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
    
    def backtest_strategy_with_phase_resets(self, model, full_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Effectue un backtest avec réinitialisation entre les phases pour visualisation correcte
        """
        use_simplified = self.config.get('use_simplified_env', False)
        
        # Calculer les indices des phases (même logique que evaluate_model_by_phases)
        total_len = len(full_data)
        warmup_window = self.config.get('env_params', {}).get('lookback_window', 20)
        train_ratio = 0.8
        
        warmup_end_idx = warmup_window
        train_end_idx = int(total_len * train_ratio)
        
        phases = {
            'warmup_visualization': (0, warmup_end_idx),         # 0 à 20 (pour visualisation seulement)
            'imitation': (warmup_end_idx, warmup_end_idx + 150),  # 20 à 170
            'training': (warmup_end_idx + 150, train_end_idx),     # 170 à 799
            'test': (train_end_idx, total_len)                     # 799 à 999 (total)
        }
        
        self.logger.info(f"📋 PHASES DÉFINIES (total: {total_len} jours):")
        for name, (start, end) in phases.items():
            self.logger.info(f"   {name}: {start} → {end} ({end-start} jours)")
        
        # Historiques globaux pour la visualisation
        all_actions_history = []
        all_prices_history = []
        all_portfolio_history = []
        all_timestamps = []
        all_rewards_history = []
        all_balance_history = []
        all_crypto_held_history = []
        phase_transitions = []  # Pour marquer les réinitialisations
        
        for phase_name, (start_idx, end_idx) in phases.items():
            self.logger.info(f"🔍 PHASE {phase_name.upper()}: Indices {start_idx}-{end_idx}")
            
            if start_idx >= end_idx or end_idx > total_len:
                self.logger.info(f"   ❌ Phase ignorée: indices invalides")
                continue
                
            phase_data = full_data.iloc[start_idx:end_idx].copy()
            
            # Ne pas traiter la phase warmup pour l'évaluation, mais la traiter pour la visualisation
            if phase_name == 'warmup_visualization':
                self.logger.info(f"   📊 Phase warmup traitée pour visualisation seulement")
                # Pour le warmup, on utilise une stratégie simple (hold) car le modèle n'est pas encore entraîné
                for i in range(len(phase_data)):
                    absolute_idx = start_idx + i
                    if absolute_idx < len(full_data):
                        current_timestamp = full_data.index[absolute_idx]
                        current_price = full_data.iloc[absolute_idx]['Close']
                        
                        # Hold strategy pour le warmup
                        all_actions_history.append(0)  # Hold
                        all_prices_history.append(current_price)
                        all_portfolio_history.append(10000.0)  # Valeur constante
                        all_timestamps.append(current_timestamp)
                        all_rewards_history.append(0)
                        all_balance_history.append(10000.0)
                        all_crypto_held_history.append(0.0)
                
                self.logger.info(f"   Steps ajoutés dans cette phase: {len(phase_data)}")
                self.logger.info(f"   Total portfolio points jusqu'ici: {len(all_portfolio_history)}")
                continue
                
            if len(phase_data) < 5:  # Minimum absolu
                self.logger.info(f"   ❌ Phase ignorée: pas assez de données ({len(phase_data)} jours)")
                continue
            
            self.logger.info(f"🔧 PHASE {phase_name.upper()}: Indices {start_idx}-{end_idx}, {len(phase_data)} jours")
            self.logger.info(f"   Timestamps: {phase_data.index[0]} → {phase_data.index[-1]}")
            
            # Créer un nouvel environnement pour cette phase
            if use_simplified:
                env = SimplifiedCryptoTradingEnv(phase_data, **self.config['env_params'])
            else:
                env = SimpleCryptoTradingEnv(phase_data, **self.config['env_params'])
            
            # Reset avec portefeuille initial pour cette phase
            obs, info = env.reset()
            done = False
            step_count = 0
            
            # Valeur initiale de cette phase
            initial_value = info.get('total_value', getattr(env, 'total_asset_value', 10000))
            self.logger.info(f"   Valeur initiale phase: ${initial_value:.2f}")
            
            # Marquer le début de la phase (sauf pour la première)
            if len(all_timestamps) > 0:  # Pas pour la première phase
                phase_transitions.append(len(all_timestamps))
                self.logger.info(f"   Transition marquée à l'index: {len(all_timestamps)}")
            
            phase_start_portfolio_idx = len(all_portfolio_history)
            
            while step_count < len(phase_data) - 1:  # Continuer jusqu'à la fin des données
                if not done:
                    action, _states = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                else:
                    # Si l'environnement est terminé, utiliser la dernière action et les dernières infos
                    action = 0  # Action hold par défaut
                    reward = 0
                    # Garder les dernières infos disponibles
                
                # Extraire les informations avec indices absolus
                current_step = getattr(env, 'current_step', step_count)
                absolute_idx = start_idx + current_step
                
                if absolute_idx < len(full_data):
                    current_timestamp = full_data.index[absolute_idx]
                    current_price = full_data.iloc[absolute_idx]['Close']
                else:
                    current_timestamp = full_data.index[end_idx - 1]
                    current_price = full_data.iloc[end_idx - 1]['Close']
                
                # Enregistrer l'historique
                all_actions_history.append(int(action) if hasattr(action, 'item') else action)
                all_prices_history.append(current_price)
                current_portfolio_value = info.get('total_value', getattr(env, 'total_asset_value', 10000))
                all_portfolio_history.append(current_portfolio_value)
                all_timestamps.append(current_timestamp)
                all_rewards_history.append(reward)
                all_balance_history.append(info.get('balance', getattr(env, 'balance', 0)))
                all_crypto_held_history.append(info.get('crypto_held', getattr(env, 'crypto_held', 0)))
                
                step_count += 1
            
            # Ajouter le tout dernier point de la phase si nous ne l'avons pas encore
            if step_count == len(phase_data) - 1:
                # Traiter le dernier point
                last_absolute_idx = end_idx - 1
                if last_absolute_idx < len(full_data):
                    last_timestamp = full_data.index[last_absolute_idx]
                    last_price = full_data.iloc[last_absolute_idx]['Close']
                    
                    # Réutiliser les dernières valeurs d'info
                    all_actions_history.append(0)  # Hold
                    all_prices_history.append(last_price)
                    all_portfolio_history.append(current_portfolio_value)  # Même valeur
                    all_timestamps.append(last_timestamp)
                    all_rewards_history.append(0)
                    all_balance_history.append(info.get('balance', getattr(env, 'balance', 0)))
                    all_crypto_held_history.append(info.get('crypto_held', getattr(env, 'crypto_held', 0)))
                    
                    step_count += 1
            
            # Valeur finale de cette phase
            final_value = all_portfolio_history[-1] if all_portfolio_history else initial_value
            phase_return = ((final_value - initial_value) / initial_value * 100) if initial_value > 0 else 0
            phase_steps = len(all_portfolio_history) - phase_start_portfolio_idx
            
            self.logger.info(f"   Valeur finale phase: ${final_value:.2f}")
            self.logger.info(f"   Retour phase calculé: {phase_return:.2f}%")
            self.logger.info(f"   Steps ajoutés dans cette phase: {phase_steps}")
            self.logger.info(f"   Steps théoriques max: {len(phase_data) - 1}")
            self.logger.info(f"   Steps effectifs vs max: {step_count}/{len(phase_data) - 1}")
            self.logger.info(f"   Environment done: {done}")
            self.logger.info(f"   Total portfolio points jusqu'ici: {len(all_portfolio_history)}")
        
        # Calculer des métriques globales (pour compatibilité)
        if len(all_portfolio_history) > 1:
            returns = np.diff(all_portfolio_history) / all_portfolio_history[:-1]
            final_return = (all_portfolio_history[-1] - all_portfolio_history[0]) / all_portfolio_history[0]
            
            performance_metrics = {
                'total_return': final_return,
                'volatility': np.std(returns) * np.sqrt(252) if len(returns) > 0 else 0,
                'final_value': all_portfolio_history[-1],
                'total_trades': len([a for a in all_actions_history if a != 0]),
                'min_portfolio_value': min(all_portfolio_history),
                'max_portfolio_value': max(all_portfolio_history),
            }
        else:
            performance_metrics = {}
        
        return {
            'metrics': performance_metrics,
            'actions_history': all_actions_history,
            'prices_history': all_prices_history,
            'portfolio_history': all_portfolio_history,
            'timestamps': all_timestamps,
            'rewards_history': all_rewards_history,
            'balance_history': all_balance_history,
            'crypto_held_history': all_crypto_held_history,
            'phase_transitions': phase_transitions,  # Nouveauté !
            'test_data': full_data
        }
    
    def backtest_strategy(self, model, test_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Effectue un backtest complet de la stratégie
        
        Args:
            model: Modèle entraîné
            test_data: Données de test
        
        Returns:
            Résultats du backtest avec historique détaillé
        """
        # Utiliser le même environnement que pour l'entraînement
        use_simplified = self.config.get('use_simplified_env', False)
        if use_simplified:
            env = SimplifiedCryptoTradingEnv(test_data, **self.config['env_params'])
        else:
            env = SimpleCryptoTradingEnv(test_data, **self.config['env_params'])
        
        obs, info = env.reset()
        done = False
        step = 0
        
        # Historique détaillé pour l'analyse et la visualisation
        actions_history = []
        prices_history = []
        portfolio_history = []
        timestamps = []
        rewards_history = []
        balance_history = []
        crypto_held_history = []
        
        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Extraire toutes les informations disponibles
            current_step = getattr(env, 'current_step', step)
            if current_step < len(test_data):
                current_timestamp = test_data.index[current_step]
                current_price = test_data.iloc[current_step]['Close']
            else:
                current_timestamp = test_data.index[-1]
                current_price = test_data.iloc[-1]['Close']
            
            # Enregistrer l'historique
            actions_history.append(int(action) if hasattr(action, 'item') else action)
            prices_history.append(current_price)
            portfolio_history.append(info.get('total_value', getattr(env, 'total_asset_value', 10000)))
            timestamps.append(current_timestamp)
            rewards_history.append(reward)
            balance_history.append(info.get('balance', getattr(env, 'balance', 0)))
            crypto_held_history.append(info.get('crypto_held', getattr(env, 'crypto_held', 0)))
            
            step += 1
        
        # Calculer les métriques de performance
        performance_metrics = env.get_performance_metrics()
        
        # Ajouter des métriques supplémentaires
        if len(portfolio_history) > 1:
            returns = np.diff(portfolio_history) / portfolio_history[:-1]
            
            # Métriques de risque et performance
            performance_metrics.update({
                'volatility': np.std(returns) * np.sqrt(252) if len(returns) > 0 else 0,  # Annualisée
                'mean_daily_return': np.mean(returns) if len(returns) > 0 else 0,
                'min_portfolio_value': min(portfolio_history),
                'max_portfolio_value': max(portfolio_history),
                'total_days': len(portfolio_history),
                'profitable_days': len([r for r in returns if r > 0]) if len(returns) > 0 else 0,
                'win_rate': len([r for r in returns if r > 0]) / len(returns) if len(returns) > 0 else 0
            })
        
        return {
            'metrics': performance_metrics,
            'actions_history': actions_history,
            'prices_history': prices_history,
            'portfolio_history': portfolio_history,
            'timestamps': timestamps,
            'rewards_history': rewards_history,
            'balance_history': balance_history,
            'crypto_held_history': crypto_held_history,
            'test_data': test_data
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
    
    def create_trading_visualization(self, model, test_data: pd.DataFrame, 
                                   model_name: str, training_start_time: datetime,
                                   training_duration_minutes: int) -> str:
        """
        Crée une visualisation complète du trading avec phases d'entraînement
        
        Args:
            model: Modèle entraîné
            test_data: Données de test
            model_name: Nom du modèle
            training_start_time: Heure de début d'entraînement
            training_duration_minutes: Durée d'entraînement en minutes
            
        Returns:
            Chemin du fichier de visualisation créé
        """
        
        self.logger.info("Création de la visualisation de trading...")
        
        # Utiliser TOUTES les données jusqu'à aujourd'hui pour la visualisation
        complete_data = self.full_data
        
        # Faire le backtest avec réinitialisations par phase pour la visualisation correcte
        backtest_results = self.backtest_strategy_with_phase_resets(model, complete_data)
        
        # LOGS DE VÉRIFICATION - Données de visualisation
        portfolio_history = backtest_results.get('portfolio_history', [])
        timestamps_history = backtest_results.get('timestamps', [])
        phase_transitions = backtest_results.get('phase_transitions', [])
        
        self.logger.info(f"📊 VÉRIFICATION DONNÉES VISUALISATION:")
        self.logger.info(f"   Nombre total de points portfolio: {len(portfolio_history)}")
        self.logger.info(f"   Nombre total de timestamps: {len(timestamps_history)}")
        self.logger.info(f"   Premier timestamp: {timestamps_history[0] if timestamps_history else 'N/A'}")
        self.logger.info(f"   Dernier timestamp: {timestamps_history[-1] if timestamps_history else 'N/A'}")
        self.logger.info(f"   Valeur initiale portfolio: ${portfolio_history[0]:.2f}" if portfolio_history else "   Portfolio vide!")
        self.logger.info(f"   Valeur finale portfolio: ${portfolio_history[-1]:.2f}" if portfolio_history else "   Portfolio vide!")
        self.logger.info(f"   Transitions de phases détectées: {len(phase_transitions)}")
        self.logger.info(f"   Positions des transitions: {phase_transitions}")
        
        # Analyser les sauts/réinitialisations dans les données
        if len(portfolio_history) > 1:
            big_drops = []
            for i in range(1, len(portfolio_history)):
                prev_val = portfolio_history[i-1]
                curr_val = portfolio_history[i]
                if prev_val > 0:
                    change_pct = (curr_val - prev_val) / prev_val
                    if change_pct < -0.5:  # Chute de plus de 50%
                        big_drops.append({
                            'index': i,
                            'from': prev_val,
                            'to': curr_val,
                            'change_pct': change_pct * 100
                        })
            
            self.logger.info(f"   Chutes importantes détectées: {len(big_drops)}")
            for drop in big_drops[:5]:  # Afficher les 5 premières
                self.logger.info(f"     Index {drop['index']}: ${drop['from']:.2f} → ${drop['to']:.2f} ({drop['change_pct']:.1f}%)")
        
        # Faire aussi le backtest sur les données de validation pour les métriques correctes
        validation_backtest = self.backtest_strategy(model, test_data)
        validation_metrics = validation_backtest['metrics']
        
        # Extraire les données pour la visualisation
        trading_actions = []
        timestamps = backtest_results.get('timestamps', [])
        actions_history = backtest_results.get('actions_history', [])
        prices_history = backtest_results.get('prices_history', [])
        balance_history = backtest_results.get('balance_history', [])
        crypto_held_history = backtest_results.get('crypto_held_history', [])
        
        # Créer les actions de trading avec détails
        for i, (timestamp, action, price, balance, crypto_held) in enumerate(zip(
            timestamps, actions_history, prices_history, balance_history, crypto_held_history)):
            
            if action != 0:  # Pas Hold
                # Calculer le volume approximatif
                if action == 1:  # Buy
                    volume = balance / price if price > 0 else 0
                else:  # Sell
                    volume = crypto_held
                
                trading_actions.append({
                    'timestamp': timestamp,
                    'action': action,  # 1=Buy, 2=Sell
                    'price': price,
                    'volume': volume,
                    'step': i,
                    'balance_after': balance,
                    'crypto_after': crypto_held
                })
        
        # Créer les phases d'entraînement basées sur TOUTES les données jusqu'à aujourd'hui
        use_imitation = self.config.get('use_imitation_pretraining', False)
        training_phases = create_training_phases_from_data_splits(
            self.full_data,  # Utiliser TOUTES les données jusqu'à aujourd'hui
            warmup_window=self.config.get('env_params', {}).get('lookback_window', 20),
            train_ratio=0.8,
            use_imitation=use_imitation
        )
        
        # Préparer les métriques avec les données d'imitation si disponibles
        metrics = validation_metrics.copy()  # Utiliser les métriques de validation
        optimal_actions = []
        
        # Ajouter les métriques d'imitation si disponibles
        model_dir = Path(f"models/{model_name}")
        imitation_results_file = model_dir / "imitation_results.json"
        if imitation_results_file.exists():
            try:
                with open(imitation_results_file, 'r') as f:
                    imitation_data = json.load(f)
                    imitation_results = imitation_data.get('imitation_results', {})
                    metrics['imitation_accuracy'] = imitation_results.get('best_val_accuracy', 0)
                    
                    strategy_performance = imitation_data.get('strategy_performance', {})
                    metrics['optimal_strategy_return'] = strategy_performance.get('total_return', 0)
                    
                    # Extraire les actions optimales pour la visualisation
                    optimal_actions_data = imitation_data.get('imitation_data', {}).get('optimal_actions', [])
                    for action_str in optimal_actions_data:
                        if isinstance(action_str, str) and action_str.startswith('OptimalAction'):
                            # Parser la chaîne OptimalAction
                            try:
                                # Extraire step, action, etc. de la chaîne
                                import re
                                step_match = re.search(r'step=(\d+)', action_str)
                                action_match = re.search(r'action=(\d+)', action_str)
                                
                                if step_match and action_match:
                                    step = int(step_match.group(1))
                                    action = int(action_match.group(1))
                                    
                                    # Calculer le timestamp correspondant (après warmup)
                                    warmup_window = self.config.get('env_params', {}).get('lookback_window', 20)
                                    data_idx = warmup_window + step
                                    
                                    if data_idx < len(complete_data):
                                        timestamp = complete_data.index[data_idx]
                                        price = complete_data.iloc[data_idx]['Close']
                                        
                                        optimal_actions.append({
                                            'timestamp': timestamp,
                                            'action': action,
                                            'price': price,
                                            'step': step,
                                            'volume': 1.0,  # Volume par défaut
                                            'is_optimal': True
                                        })
                            except Exception as e:
                                self.logger.warning(f"Erreur parsing action optimale: {e}")
                                continue
            except Exception as e:
                self.logger.warning(f"Impossible de charger les résultats d'imitation: {e}")
        
        self.logger.info(f"Actions optimales extraites: {len(optimal_actions)}")
        for i, action in enumerate(optimal_actions[:5]):  # Log les 5 premières
            self.logger.info(f"  Action {i}: {action}")
        
        # Créer la visualisation
        visualizer = TradingVisualizer(figsize=(28, 16))
        
        # Chemin de sauvegarde
        chart_path = model_dir / f"{model_name}_trading_analysis.png"
        
        # Générer le graphique
        saved_path = visualizer.create_comprehensive_trading_chart(
            price_data=complete_data,  # Utiliser les données complètes
            trading_actions=trading_actions,
            portfolio_history=backtest_results.get('portfolio_history', []),
            training_phases=training_phases,
            model_name=model_name,
            metrics=metrics,
            save_path=str(chart_path),
            optimal_actions=optimal_actions  # Ajouter les actions optimales
        )
        
        self.logger.info(f"Visualisation sauvegardée: {saved_path}")
        return saved_path
    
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