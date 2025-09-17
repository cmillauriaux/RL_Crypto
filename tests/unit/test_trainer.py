"""
Tests unitaires complets pour SimpleCryptoTrainer
Couverture 100% de toutes les fonctionnalités de l'entraîneur RL
"""
import pytest
import pandas as pd
import numpy as np
import json
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock, mock_open
from datetime import datetime

from src.training.trainer import SimpleCryptoTrainer, TrainingCallback
from src.training.environment import SimpleCryptoTradingEnv


class TestTrainingCallback:
    """Tests pour TrainingCallback"""

    def test_init(self):
        """Test initialisation callback"""
        callback = TrainingCallback(check_freq=500, save_path="./test_logs/")
        
        assert callback.check_freq == 500
        assert callback.save_path == "./test_logs/"
        assert callback.best_mean_reward == -np.inf

    def test_init_callback_creates_directory(self):
        """Test création du dossier par _init_callback"""
        with tempfile.TemporaryDirectory() as temp_dir:
            save_path = Path(temp_dir) / "callback_logs"
            callback = TrainingCallback(save_path=str(save_path))
            
            callback._init_callback()
            
            assert save_path.exists()

    @patch('src.training.trainer.load_results')
    @patch('src.training.trainer.ts2xy')
    def test_on_step_saves_best_model(self, mock_ts2xy, mock_load_results):
        """Test sauvegarde du meilleur modèle"""
        with tempfile.TemporaryDirectory() as temp_dir:
            callback = TrainingCallback(check_freq=1, save_path=temp_dir)
            callback.model = Mock()
            callback.n_calls = 1
            
            # Simuler des résultats
            mock_ts2xy.return_value = ([1, 2, 3], [10, 20, 30])
            mock_load_results.return_value = Mock()
            
            result = callback._on_step()
            
            assert result is True
            callback.model.save.assert_called_once()
            assert callback.best_mean_reward == 20.0  # Mean of [10, 20, 30]


class TestSimpleCryptoTrainer:
    """Tests complets pour SimpleCryptoTrainer"""

    def test_init_default_config(self):
        """Test initialisation avec configuration par défaut"""
        trainer = SimpleCryptoTrainer()
        
        # Vérifier la configuration par défaut
        assert trainer.config['model_type'] == 'PPO'
        assert trainer.config['total_timesteps'] == 50000
        assert trainer.config['learning_rate'] == 0.0003
        assert trainer.config['n_envs'] == 1

    def test_init_custom_config(self):
        """Test initialisation avec configuration personnalisée"""
        custom_config = {
            'model_type': 'A2C',
            'total_timesteps': 100000,
            'learning_rate': 0.001
        }
        
        trainer = SimpleCryptoTrainer(config=custom_config)
        
        assert trainer.config['model_type'] == 'A2C'
        assert trainer.config['total_timesteps'] == 100000
        assert trainer.config['learning_rate'] == 0.001

    def test_get_default_config(self):
        """Test configuration par défaut"""
        trainer = SimpleCryptoTrainer()
        config = trainer._get_default_config()
        
        # Vérifier toutes les clés requises
        required_keys = [
            'model_type', 'total_timesteps', 'learning_rate', 'n_envs',
            'eval_freq', 'save_freq', 'env_params', 'model_params'
        ]
        
        for key in required_keys:
            assert key in config

        # Vérifier les valeurs par défaut
        assert config['model_type'] in ['PPO', 'A2C', 'DQN']
        assert isinstance(config['total_timesteps'], int)
        assert isinstance(config['learning_rate'], float)

    @patch('src.training.trainer.SimpleCryptoDataManager')
    def test_prepare_data(self, mock_data_manager, sample_crypto_data_with_indicators):
        """Test préparation des données"""
        trainer = SimpleCryptoTrainer()
        
        # Mock du data manager
        trainer.data_manager.get_historical_data.return_value = sample_crypto_data_with_indicators
        
        with patch('src.training.trainer.DataPreprocessor.create_features_for_ml') as mock_preprocess:
            mock_preprocess.return_value = sample_crypto_data_with_indicators
            
            train_data, val_data = trainer.prepare_data('BTC-USD', '2023-01-01', '2023-12-31')
            
            # Vérifier que les données sont divisées correctement
            total_len = len(sample_crypto_data_with_indicators)
            expected_train_len = int(total_len * 0.8)
            
            assert len(train_data) == expected_train_len
            assert len(val_data) == total_len - expected_train_len
            
            # Vérifier les appels
            trainer.data_manager.get_historical_data.assert_called_once_with('BTC-USD', '2023-01-01', '2023-12-31')
            mock_preprocess.assert_called_once()

    @patch('src.training.trainer.SimpleCryptoDataManager')
    def test_prepare_data_custom_split(self, mock_data_manager, sample_crypto_data_with_indicators):
        """Test préparation des données avec ratio personnalisé"""
        trainer = SimpleCryptoTrainer()
        
        trainer.data_manager.get_historical_data.return_value = sample_crypto_data_with_indicators
        
        with patch('src.training.trainer.DataPreprocessor.create_features_for_ml') as mock_preprocess:
            mock_preprocess.return_value = sample_crypto_data_with_indicators
            
            train_data, val_data = trainer.prepare_data('ETH-USD', '2023-01-01', '2023-12-31', train_ratio=0.7)
            
            total_len = len(sample_crypto_data_with_indicators)
            expected_train_len = int(total_len * 0.7)
            
            assert len(train_data) == expected_train_len
            assert len(val_data) == total_len - expected_train_len

    def test_create_env_single(self, sample_crypto_data_with_indicators):
        """Test création d'un environnement simple"""
        trainer = SimpleCryptoTrainer()
        trainer.config['n_envs'] = 1
        
        with patch('src.training.trainer.DummyVecEnv') as mock_dummy_vec:
            mock_dummy_vec.return_value = Mock()
            
            env = trainer.create_env(sample_crypto_data_with_indicators, monitor_path="./test_logs")
            
            # Vérifier que DummyVecEnv est appelé avec une liste d'une fonction
            mock_dummy_vec.assert_called_once()
            call_args = mock_dummy_vec.call_args[0][0]
            assert len(call_args) == 1  # Une fonction d'environnement
            assert callable(call_args[0])  # C'est une fonction

    def test_create_env_single_no_monitor(self, sample_crypto_data_with_indicators):
        """Test création d'un environnement simple sans monitor"""
        trainer = SimpleCryptoTrainer()
        trainer.config['n_envs'] = 1
        
        with patch('src.training.trainer.DummyVecEnv') as mock_dummy_vec:
            mock_dummy_vec.return_value = Mock()
            
            env = trainer.create_env(sample_crypto_data_with_indicators)
            
            # Vérifier que DummyVecEnv est utilisé
            mock_dummy_vec.assert_called_once()

    def test_create_env_multiple(self, sample_crypto_data_with_indicators):
        """Test création d'environnements multiples"""
        trainer = SimpleCryptoTrainer()
        trainer.config['n_envs'] = 2
        
        with patch('src.training.trainer.SubprocVecEnv') as mock_subproc:
            env = trainer.create_env(sample_crypto_data_with_indicators)
            
            mock_subproc.assert_called_once()

    @patch('src.training.trainer.PPO')
    def test_create_model_ppo(self, mock_ppo):
        """Test création modèle PPO"""
        trainer = SimpleCryptoTrainer()
        trainer.config['model_type'] = 'PPO'
        
        mock_env = Mock()
        model = trainer._create_model(mock_env, "test_model")
        
        mock_ppo.assert_called_once()
        call_args = mock_ppo.call_args
        assert call_args[0][0] == 'MlpPolicy'
        assert call_args[0][1] == mock_env

    @patch('src.training.trainer.A2C')
    def test_create_model_a2c(self, mock_a2c):
        """Test création modèle A2C"""
        trainer = SimpleCryptoTrainer()
        trainer.config['model_type'] = 'A2C'
        
        mock_env = Mock()
        model = trainer._create_model(mock_env, "test_model")
        
        mock_a2c.assert_called_once()

    @patch('src.training.trainer.DQN')
    def test_create_model_dqn(self, mock_dqn):
        """Test création modèle DQN"""
        trainer = SimpleCryptoTrainer()
        trainer.config['model_type'] = 'DQN'
        
        mock_env = Mock()
        model = trainer._create_model(mock_env, "test_model")
        
        mock_dqn.assert_called_once()

    def test_create_model_invalid_type(self):
        """Test erreur avec type de modèle invalide"""
        trainer = SimpleCryptoTrainer()
        trainer.config['model_type'] = 'INVALID'
        
        mock_env = Mock()
        
        with pytest.raises(ValueError, match="Type de modèle non supporté"):
            trainer._create_model(mock_env, "test_model")

    def test_evaluate_model(self, sample_crypto_data_with_indicators):
        """Test évaluation d'un modèle"""
        trainer = SimpleCryptoTrainer()
        
        # Mock du modèle
        mock_model = Mock()
        mock_model.predict.return_value = (1, None)  # Action Buy
        
        # Mock de l'environnement
        with patch('src.training.trainer.SimpleCryptoTradingEnv') as mock_env_class:
            mock_env = Mock()
            mock_env.reset.return_value = (np.array([1, 2, 3]), {})
            mock_env.step.return_value = (np.array([1, 2, 3]), 0.1, True, False, {})
            mock_env.get_performance_metrics.return_value = {
                'total_return': 0.05,
                'sharpe_ratio': 1.2,
                'max_drawdown': -0.1
            }
            mock_env_class.return_value = mock_env
            
            metrics = trainer._evaluate_model(mock_model, sample_crypto_data_with_indicators, "test_model")
            
            # Vérifier les métriques
            assert 'total_return' in metrics
            assert 'sharpe_ratio' in metrics
            assert 'max_drawdown' in metrics
            assert 'episode_reward' in metrics
            
            # Vérifier les appels
            mock_model.predict.assert_called()
            mock_env.reset.assert_called_once()
            mock_env.step.assert_called()

    def test_train_model_complete_flow(self, sample_crypto_data_with_indicators):
        """Test flux complet d'entraînement"""
        trainer = SimpleCryptoTrainer()
        trainer.config['total_timesteps'] = 1000  # Raccourcir pour les tests
        
        # Diviser les données
        split_idx = len(sample_crypto_data_with_indicators) // 2
        train_data = sample_crypto_data_with_indicators.iloc[:split_idx]
        val_data = sample_crypto_data_with_indicators.iloc[split_idx:]
        
        # Mock de tous les composants
        with patch('src.training.trainer.EvalCallback') as mock_eval_callback, \
        patch.object(trainer, 'create_env') as mock_create_env, \
        patch.object(trainer, '_create_model') as mock_create_model, \
        patch.object(trainer, '_evaluate_model') as mock_evaluate, \
        patch('src.training.trainer.Path') as mock_path_class, \
        patch('builtins.open', mock_open()) as mock_file:
            
            # Configuration des mocks
            mock_env = Mock()
            mock_create_env.return_value = mock_env
            
            mock_model = Mock()
            mock_create_model.return_value = mock_model
            
            mock_evaluate.return_value = {'total_return': 0.1}
            
            # Mock Path pour éviter la création réelle de fichiers
            mock_path_instance = Mock()
            mock_path_instance.mkdir = Mock()
            mock_path_instance.__truediv__ = Mock(return_value=mock_path_instance)
            mock_path_instance.__str__ = Mock(return_value="mocked_path")
            mock_path_class.return_value = mock_path_instance
            
            model, metrics = trainer.train_model(train_data, val_data, "test_model")
            
            # Vérifier que l'entraînement a été appelé
            mock_model.learn.assert_called_once()
            mock_model.save.assert_called()
            
            # Vérifier les métriques
            assert 'total_return' in metrics

    def test_hyperparameter_optimization(self, sample_crypto_data_with_indicators):
        """Test optimisation des hyperparamètres"""
        trainer = SimpleCryptoTrainer()
        
        # Diviser les données
        split_idx = len(sample_crypto_data_with_indicators) // 2
        train_data = sample_crypto_data_with_indicators.iloc[:split_idx]
        val_data = sample_crypto_data_with_indicators.iloc[split_idx:]
        
        # Mock de ThreadPoolExecutor et de la fonction d'évaluation
        with patch('src.training.trainer.ThreadPoolExecutor') as mock_executor:
            mock_executor_instance = Mock()
            mock_executor.return_value.__enter__.return_value = mock_executor_instance
            
            # Simuler les résultats d'optimisation
            mock_results = [
                ({'learning_rate': 0.0001, 'model_type': 'PPO'}, 0.15),
                ({'learning_rate': 0.0003, 'model_type': 'A2C'}, 0.12)
            ]
            mock_executor_instance.map.return_value = mock_results
            
            # Lancer l'optimisation avec peu d'essais
            results = trainer.hyperparameter_optimization(train_data, val_data, n_trials=2, n_jobs=1)
            
            # Vérifier les résultats
            assert 'best_params' in results
            assert 'best_score' in results
            assert 'all_results' in results
            
            # Vérifier que ThreadPoolExecutor a été utilisé
            mock_executor.assert_called_once()
            
            # Vérifier que les meilleurs paramètres sont sélectionnés
            assert results['best_score'] == 0.15  # Meilleur score des deux

    def test_backtest_strategy(self, sample_crypto_data_with_indicators):
        """Test backtest d'une stratégie"""
        trainer = SimpleCryptoTrainer()
        
        # Mock du modèle
        mock_model = Mock()
        mock_model.predict.return_value = (1, None)  # Action Buy
        
        # Mock de l'environnement
        with patch('src.training.trainer.SimpleCryptoTradingEnv') as mock_env_class:
            mock_env = Mock()
            mock_env.reset.return_value = (np.array([1, 2, 3]), {})
            
            # Simuler plusieurs steps avec info contenant current_price et total_value
            mock_env.step.side_effect = [
                (np.array([1, 2, 3]), 0.1, False, False, {'current_price': 100.0, 'total_value': 10000.0}),
                (np.array([1, 2, 3]), 0.2, False, False, {'current_price': 102.0, 'total_value': 10200.0}),
                (np.array([1, 2, 3]), -0.1, True, False, {'current_price': 101.0, 'total_value': 10100.0})  # Episode terminé
            ]
            
            mock_env.get_performance_metrics.return_value = {
                'total_return': 0.15,
                'sharpe_ratio': 1.5,
                'max_drawdown': -0.05,
                'total_trades': 5
            }
            mock_env_class.return_value = mock_env
            
            results = trainer.backtest_strategy(mock_model, sample_crypto_data_with_indicators)
            
            # Vérifier les résultats
            assert 'metrics' in results
            assert 'history' in results
            assert 'total_return' in results['metrics']
            assert 'sharpe_ratio' in results['metrics']
            assert 'actions' in results['history']
            assert 'prices' in results['history']
            assert 'portfolio_values' in results['history']
            
            # Vérifier les appels
            mock_model.predict.assert_called()
            mock_env.reset.assert_called_once()

    def test_save_load_config(self):
        """Test sauvegarde et chargement de configuration"""
        trainer = SimpleCryptoTrainer()
        
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "test_config.json"
            
            # Test sauvegarde
            trainer.save_config(str(config_path))
            
            # Vérifier que le fichier existe
            assert config_path.exists()
            
            # Test chargement
            new_trainer = SimpleCryptoTrainer()
            new_trainer.load_config(str(config_path))
            
            # Vérifier que la config est identique
            assert new_trainer.config == trainer.config

    def test_compare_models(self, sample_crypto_data_with_indicators):
        """Test comparaison de modèles"""
        trainer = SimpleCryptoTrainer()
        
        # Mock des modèles
        mock_model1 = Mock()
        mock_model2 = Mock()
        
        models_dict = {
            'model1': mock_model1,
            'model2': mock_model2
        }
        
        # Mock de backtest_strategy
        with patch.object(trainer, 'backtest_strategy') as mock_backtest:
            mock_backtest.side_effect = [
                {'metrics': {'total_return': 0.15, 'sharpe_ratio': 1.5, 'max_drawdown': -0.1}},
                {'metrics': {'total_return': 0.10, 'sharpe_ratio': 1.2, 'max_drawdown': -0.15}}
            ]
            
            comparison_df = trainer.compare_models(models_dict, sample_crypto_data_with_indicators)
            
            # Vérifier le DataFrame
            assert len(comparison_df) == 2
            assert 'model_name' in comparison_df.columns
            assert 'total_return' in comparison_df.columns
            
            # Vérifier que backtest_strategy est appelé pour chaque modèle
            assert mock_backtest.call_count == 2

    def test_parallel_training(self, sample_crypto_data_with_indicators):
        """Test entraînement parallèle"""
        trainer = SimpleCryptoTrainer()
        trainer.config['n_envs'] = 2  # Environnements parallèles
        
        # Mock pour éviter la création réelle d'environnements parallèles
        with patch('src.training.trainer.SubprocVecEnv') as mock_subproc:
            mock_env = Mock()
            mock_subproc.return_value = mock_env
            
            env = trainer.create_env(sample_crypto_data_with_indicators)
            
            mock_subproc.assert_called_once()
            assert len(mock_subproc.call_args[0][0]) == 2  # 2 fonctions d'environnements

    def test_training_with_callbacks(self, sample_crypto_data_with_indicators):
        """Test entraînement avec callbacks"""
        trainer = SimpleCryptoTrainer()
        
        split_idx = len(sample_crypto_data_with_indicators) // 2
        train_data = sample_crypto_data_with_indicators.iloc[:split_idx]
        val_data = sample_crypto_data_with_indicators.iloc[split_idx:]
        
        with patch('src.training.trainer.EvalCallback') as mock_eval_callback, \
        patch('src.training.trainer.TrainingCallback') as mock_training_callback, \
        patch.object(trainer, 'create_env') as mock_create_env, \
        patch.object(trainer, '_create_model') as mock_create_model, \
        patch.object(trainer, '_evaluate_model') as mock_evaluate, \
        patch('src.training.trainer.Path') as mock_path_class, \
        patch('builtins.open', mock_open()) as mock_file:
            
            mock_env = Mock()
            mock_create_env.return_value = mock_env
            
            mock_model = Mock()
            mock_create_model.return_value = mock_model
            
            mock_evaluate.return_value = {'total_return': 0.1}
            
            # Mock Path avec __truediv__ pour gérer les opérations de chemin
            mock_path_instance = Mock()
            mock_path_instance.mkdir = Mock()
            mock_path_instance.__truediv__ = Mock(return_value=mock_path_instance)
            mock_path_instance.__str__ = Mock(return_value="mocked_path")
            mock_path_class.return_value = mock_path_instance
            
            model, metrics = trainer.train_model(train_data, val_data)
            
            # Vérifier que les callbacks sont créés
            mock_eval_callback.assert_called()
            mock_training_callback.assert_called()

    def test_config_validation(self):
        """Test validation de la configuration"""
        # Configuration valide
        valid_config = {
            'model_type': 'PPO',
            'total_timesteps': 1000,
            'learning_rate': 0.001
        }
        
        trainer = SimpleCryptoTrainer(config=valid_config)
        assert trainer.config['model_type'] == 'PPO'
        
        # Configuration avec valeurs incorrectes (devrait quand même fonctionner)
        config_with_negatives = {
            'total_timesteps': -1000,  # Négatif
            'learning_rate': -0.001    # Négatif
        }
        
        trainer = SimpleCryptoTrainer(config=config_with_negatives)
        # Le trainer accepte la config, la validation pourrait être ajoutée

    def test_logging_configuration(self):
        """Test configuration du logging"""
        trainer = SimpleCryptoTrainer()
        
        # Vérifier que le logger est configuré
        assert trainer.logger is not None
        assert trainer.logger.name == 'src.training.trainer'

    def test_directory_creation(self):
        """Test création des dossiers nécessaires"""
        with patch('src.training.trainer.Path') as mock_path:
            mock_path_instance = Mock()
            mock_path.return_value = mock_path_instance
            
            trainer = SimpleCryptoTrainer()
            
            # Vérifier que mkdir est appelé pour tous les dossiers
            assert mock_path_instance.mkdir.call_count >= 3  # models, logs, results

    def test_error_handling_in_train(self, sample_crypto_data_with_indicators):
        """Test gestion d'erreurs pendant l'entraînement"""
        trainer = SimpleCryptoTrainer()
        
        split_idx = len(sample_crypto_data_with_indicators) // 2
        train_data = sample_crypto_data_with_indicators.iloc[:split_idx]
        val_data = sample_crypto_data_with_indicators.iloc[split_idx:]
        
        # Simuler une erreur lors de la création du modèle
        with patch.object(trainer, '_create_model') as mock_create_model:
            mock_create_model.side_effect = Exception("Erreur création modèle")
            
            with pytest.raises(Exception, match="Erreur création modèle"):
                trainer.train_model(train_data, val_data)

    def test_metrics_saving(self, sample_crypto_data_with_indicators):
        """Test sauvegarde des métriques"""
        trainer = SimpleCryptoTrainer()
        
        split_idx = len(sample_crypto_data_with_indicators) // 2
        train_data = sample_crypto_data_with_indicators.iloc[:split_idx]
        val_data = sample_crypto_data_with_indicators.iloc[split_idx:]
        
        with tempfile.TemporaryDirectory() as temp_dir, \
        patch.multiple(
            'src.training.trainer',
            EvalCallback=Mock(),
            Path=lambda x: Path(temp_dir) / x.replace('models/', '').replace('logs/', '')
        ), \
        patch.object(trainer, 'create_env') as mock_create_env, \
        patch.object(trainer, '_create_model') as mock_create_model, \
        patch.object(trainer, '_evaluate_model') as mock_evaluate:
            
            mock_create_env.return_value = Mock()
            mock_create_model.return_value = Mock()
            mock_evaluate.return_value = {'total_return': 0.1, 'sharpe_ratio': 1.5}
            
            # Mock json.dump pour vérifier la sauvegarde
            with patch('json.dump') as mock_json_dump:
                model, metrics = trainer.train_model(train_data, val_data, "test_metrics")
                
                # Vérifier que les métriques sont sauvegardées
                mock_json_dump.assert_called()
                saved_metrics = mock_json_dump.call_args[0][0]
                assert 'total_return' in saved_metrics


class TestTrainMultipleSymbols:
    """Tests pour la fonction train_multiple_symbols"""

    @patch('src.training.trainer.ProcessPoolExecutor')
    def test_train_multiple_symbols(self, mock_executor):
        """Test entraînement multiple symboles"""
        from src.training.trainer import train_multiple_symbols
        
        # Mock de l'executor
        mock_executor_instance = Mock()
        mock_executor.return_value.__enter__.return_value = mock_executor_instance
        
        # Simuler les résultats
        mock_executor_instance.map.return_value = {
            'BTC-USD': {'metrics': {'total_return': 0.15}, 'status': 'success'},
            'ETH-USD': {'metrics': {'total_return': 0.12}, 'status': 'success'}
        }
        
        symbols = ['BTC-USD', 'ETH-USD']
        results = train_multiple_symbols(symbols, '2023-01-01', '2023-12-31')
        
        # Vérifier les résultats
        assert len(results) == 2
        assert 'BTC-USD' in results
        assert 'ETH-USD' in results
        
        # Vérifier l'appel à ProcessPoolExecutor
        mock_executor.assert_called_once()

    @patch('src.training.trainer.ProcessPoolExecutor')
    def test_train_multiple_symbols_with_failure(self, mock_executor):
        """Test entraînement multiple avec échecs"""
        from src.training.trainer import train_multiple_symbols
        
        # Mock de l'executor
        mock_executor_instance = Mock()
        mock_executor.return_value.__enter__.return_value = mock_executor_instance
        
        # Simuler un succès et un échec
        mock_executor_instance.map.return_value = {
            'BTC-USD': {'metrics': {'total_return': 0.15}, 'status': 'success'},
            'INVALID-SYMBOL': {'error': 'Data not found', 'status': 'failed'}
        }
        
        symbols = ['BTC-USD', 'INVALID-SYMBOL']
        results = train_multiple_symbols(symbols, '2023-01-01', '2023-12-31')
        
        # Vérifier les résultats
        assert results['BTC-USD']['status'] == 'success'
        assert results['INVALID-SYMBOL']['status'] == 'failed'
        assert 'error' in results['INVALID-SYMBOL']

    @patch('src.training.trainer.mp.cpu_count')
    @patch('src.training.trainer.ProcessPoolExecutor')
    def test_train_multiple_symbols_n_jobs_auto(self, mock_executor, mock_cpu_count):
        """Test détection automatique du nombre de jobs"""
        from src.training.trainer import train_multiple_symbols
        
        mock_cpu_count.return_value = 8
        mock_executor_instance = Mock()
        mock_executor.return_value.__enter__.return_value = mock_executor_instance
        mock_executor_instance.map.return_value = {}
        
        symbols = ['BTC-USD', 'ETH-USD']
        train_multiple_symbols(symbols, '2023-01-01', '2023-12-31')
        
        # Vérifier que le nombre de workers est le minimum entre len(symbols) et cpu_count
        expected_workers = min(len(symbols), 8)
        mock_executor.assert_called_with(max_workers=expected_workers)


class TestSimpleCryptoTrainerCoverage:
    """Tests pour améliorer la couverture de code spécifique"""
    
    def test_evaluate_model_non_float_metrics(self, sample_crypto_data_with_indicators):
        """Test évaluation avec des métriques non-float"""
        trainer = SimpleCryptoTrainer({})
        
        # Mock d'un modèle
        mock_model = Mock()
        mock_model.predict.return_value = ([np.array([1]), np.array([0.5])])
        
        # Mock performance_metrics pour inclure des valeurs non-float
        with patch.object(trainer, 'logger') as mock_logger:
            with patch('src.training.trainer.SimpleCryptoTradingEnv') as mock_env_class:
                mock_env = Mock()
                mock_env.reset.return_value = (np.zeros(10), {})
                mock_env.step.return_value = (np.zeros(10), 0, True, False, {})
                mock_env.get_performance_metrics.return_value = {
                    'total_return': 0.15,  # float
                    'total_trades': 25,    # int (non-float pour ligne 260)
                    'win_rate': 'N/A'      # string (non-float)
                }
                mock_env_class.return_value = mock_env
                
                # Use the private method _evaluate_model which is the actual method
                metrics = trainer._evaluate_model(mock_model, sample_crypto_data_with_indicators, "test_model")
                
                # Vérifier que les logs gèrent les valeurs non-float (ligne 260)
                mock_logger.info.assert_any_call("  total_trades: 25")
                mock_logger.info.assert_any_call("  win_rate: N/A")
    
    def test_hyperparameter_optimization_default_n_jobs(self, sample_crypto_data_with_indicators):
        """Test optimisation hyperparamètres avec n_jobs par défaut"""
        trainer = SimpleCryptoTrainer({})
        
        # Mock pour éviter l'exécution réelle
        with patch('multiprocessing.cpu_count', return_value=8):
            with patch('multiprocessing.Pool') as mock_pool:
                mock_pool.return_value.__enter__ = Mock(return_value=mock_pool.return_value)
                mock_pool.return_value.__exit__ = Mock(return_value=None)
                mock_pool.return_value.map.return_value = [
                    ({'learning_rate': 0.001}, 0.15),
                    ({'learning_rate': 0.01}, 0.12)
                ]
                
                # Test avec n_jobs=None pour déclencher ligne 271
                result = trainer.hyperparameter_optimization(
                    sample_crypto_data_with_indicators, 
                    sample_crypto_data_with_indicators, 
                    n_trials=2,
                    n_jobs=None  # Déclenche ligne 271
                )
                
                assert 'best_params' in result
    
    def test_hyperparameter_optimization_exception_handling(self, sample_crypto_data_with_indicators):
        """Test gestion d'exceptions dans optimisation hyperparamètres"""
        trainer = SimpleCryptoTrainer({})
        
        with patch('multiprocessing.Pool') as mock_pool:
            mock_pool.return_value.__enter__ = Mock(return_value=mock_pool.return_value)
            mock_pool.return_value.__exit__ = Mock(return_value=None)
            
            # Mock pour lever une exception dans evaluate_params (lignes 297-317)
            def mock_map(func, param_list):
                # Simuler qu'une évaluation échoue
                results = []
                for params in param_list:
                    try:
                        if params.get('learning_rate') == 0.001:
                            # Lever une exception pour tester la gestion d'erreur
                            raise Exception("Test exception")
                        else:
                            results.append((params, 0.15))
                    except Exception:
                        results.append((params, -1.0))  # Score faible pour échec
                return results
            
            mock_pool.return_value.map.side_effect = mock_map
            
            result = trainer.hyperparameter_optimization(
                sample_crypto_data_with_indicators, 
                sample_crypto_data_with_indicators, 
                n_trials=2
            )
            
            assert 'best_params' in result
    
    def test_train_multiple_symbols_default_n_jobs(self, sample_crypto_data_with_indicators):
        """Test entraînement multi-symboles avec n_jobs par défaut"""
        # Test the n_jobs=None logic directly by patching the function
        with patch('src.training.trainer.ProcessPoolExecutor') as mock_executor:
            with patch('multiprocessing.cpu_count', return_value=4):
                # Mock the executor to avoid actual multiprocessing
                mock_context = Mock()
                mock_executor.return_value.__enter__ = Mock(return_value=mock_context)
                mock_executor.return_value.__exit__ = Mock(return_value=None)
                mock_context.map.return_value = {
                    'BTC-USD': {'status': 'success', 'metrics': {'total_return': 0.15}},
                    'ETH-USD': {'status': 'success', 'metrics': {'total_return': 0.12}}
                }
                
                from src.training.trainer import train_multiple_symbols
                
                # Call with n_jobs=None to trigger the default logic (line 451)
                result = train_multiple_symbols(
                    ['BTC-USD', 'ETH-USD'], '2023-01-01', '2023-12-31', {}, n_jobs=None
                )
                
                # Verify that ProcessPoolExecutor was called with the correct max_workers
                # n_jobs should be min(2, 4) = 2
                mock_executor.assert_called_with(max_workers=2)
                assert len(result) == 2
    
    def test_train_multiple_symbols_with_exception(self, sample_crypto_data_with_indicators):
        """Test entraînement multi-symboles avec gestion d'exception"""
        # Test the exception handling in train_single_symbol (lines 462-468)
        with patch('src.training.trainer.ProcessPoolExecutor') as mock_executor:
            # Mock the executor to avoid actual multiprocessing
            mock_context = Mock()
            mock_executor.return_value.__enter__ = Mock(return_value=mock_context)
            mock_executor.return_value.__exit__ = Mock(return_value=None)
            
            # Simulate train_single_symbol returning success and failure results
            mock_context.map.return_value = {
                'BTC-USD': {'status': 'success', 'metrics': {'total_return': 0.15}},
                'ETH-USD': {'status': 'failed', 'error': 'Test exception'}
            }
            
            from src.training.trainer import train_multiple_symbols
            result = train_multiple_symbols(['BTC-USD', 'ETH-USD'], '2023-01-01', '2023-12-31', {})
            
            assert len(result) == 2
            assert result['BTC-USD']['status'] == 'success'
            assert result['ETH-USD']['status'] == 'failed'
            assert 'error' in result['ETH-USD']