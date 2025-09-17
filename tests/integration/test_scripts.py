"""
Tests d'intégration pour les scripts de crypto RL trading
Tests end-to-end pour train_simple.py et autres scripts
"""
import pytest
import subprocess
import sys
import tempfile
import os
import json
from pathlib import Path
from unittest.mock import patch, Mock, MagicMock
import pandas as pd
import numpy as np

# Ajouter le répertoire parent au path Python
sys.path.append(str(Path(__file__).parent.parent.parent))

from scripts.train_simple import main as train_simple_main


class TestTrainSimpleScript:
    """Tests d'intégration pour le script train_simple.py"""

    def test_script_help(self):
        """Test que le script affiche l'aide correctement"""
        result = subprocess.run([
            sys.executable, 'scripts/train_simple.py', '--help'
        ], capture_output=True, text=True, cwd=Path(__file__).parent.parent.parent)
        
        assert result.returncode == 0
        assert 'Entraîner un modèle RL simple' in result.stdout
        assert '--symbol' in result.stdout
        assert '--days' in result.stdout
        assert '--model-type' in result.stdout

    def test_script_missing_symbol(self):
        """Test que le script échoue sans symbole"""
        result = subprocess.run([
            sys.executable, 'scripts/train_simple.py'
        ], capture_output=True, text=True, cwd=Path(__file__).parent.parent.parent)
        
        assert result.returncode != 0
        assert 'required' in result.stderr or 'symbol' in result.stderr

    @patch('scripts.train_simple.SimpleCryptoTrainer')
    def test_main_function_basic_flow(self, mock_trainer_class):
        """Test flux principal de la fonction main"""
        # Mock du trainer
        mock_trainer = Mock()
        mock_trainer_class.return_value = mock_trainer
        
        # Mock des données
        mock_train_data = pd.DataFrame({
            'Close': np.random.randn(100) + 100,
            'Open': np.random.randn(100) + 100,
            'High': np.random.randn(100) + 105,
            'Low': np.random.randn(100) + 95,
            'Volume': np.random.randint(1000, 10000, 100)
        })
        
        mock_val_data = pd.DataFrame({
            'Close': np.random.randn(30) + 100,
            'Open': np.random.randn(30) + 100,
            'High': np.random.randn(30) + 105,
            'Low': np.random.randn(30) + 95,
            'Volume': np.random.randint(1000, 10000, 30)
        })
        
        mock_trainer.prepare_data.return_value = (mock_train_data, mock_val_data)
        
        # Mock du modèle et métriques
        mock_model = Mock()
        mock_metrics = {
            'total_return': 0.15,
            'sharpe_ratio': 1.5,
            'max_drawdown': -0.1,
            'total_trades': 25
        }
        mock_trainer.train_model.return_value = (mock_model, mock_metrics)
        
        # Mock du backtest
        mock_backtest_results = {
            'metrics': {
                'total_return': 0.12,
                'sharpe_ratio': 1.3,
                'max_drawdown': -0.08,
                'total_trades': 20
            }
        }
        mock_trainer.backtest_strategy.return_value = mock_backtest_results
        
        # Mock des arguments
        with patch('sys.argv', ['train_simple.py', '--symbol', 'BTC-USD', '--days', '30', '--timesteps', '1000']):
            # Capturer la sortie
            with patch('builtins.print') as mock_print:
                train_simple_main()
                
                # Vérifier que les méthodes importantes sont appelées
                mock_trainer.prepare_data.assert_called_once()
                mock_trainer.train_model.assert_called_once()
                mock_trainer.backtest_strategy.assert_called_once()
                
                # Vérifier que les résultats sont affichés
                print_calls = [call[0][0] for call in mock_print.call_args_list if call[0]]
                assert any('DEMARRAGE DE L\'ENTRAINEMENT' in str(call) for call in print_calls)
                assert any('ENTRAINEMENT TERMINE AVEC SUCCES' in str(call) for call in print_calls)

    @patch('scripts.train_simple.SimpleCryptoTrainer')
    def test_main_function_with_optimization(self, mock_trainer_class):
        """Test flux principal avec optimisation des hyperparamètres"""
        mock_trainer = Mock()
        mock_trainer_class.return_value = mock_trainer
        
        # Mock des données suffisantes
        mock_train_data = pd.DataFrame({
            'Close': np.random.randn(100) + 100,
            'Open': np.random.randn(100) + 100,
            'High': np.random.randn(100) + 105,
            'Low': np.random.randn(100) + 95,
            'Volume': np.random.randint(1000, 10000, 100)
        })
        
        mock_val_data = pd.DataFrame({
            'Close': np.random.randn(30) + 100,
            'Open': np.random.randn(30) + 100,
            'High': np.random.randn(30) + 105,
            'Low': np.random.randn(30) + 95,
            'Volume': np.random.randint(1000, 10000, 30)
        })
        
        mock_trainer.prepare_data.return_value = (mock_train_data, mock_val_data)
        
        # Mock de l'optimisation
        mock_optimization_results = {
            'best_params': {'learning_rate': 0.001, 'model_type': 'PPO'},
            'best_score': 0.15
        }
        mock_trainer.hyperparameter_optimization.return_value = mock_optimization_results
        
        # Mock du training et backtest
        mock_model = Mock()
        mock_metrics = {'total_return': 0.15}
        mock_trainer.train_model.return_value = (mock_model, mock_metrics)
        mock_trainer.backtest_strategy.return_value = {'metrics': {'total_return': 0.12}}
        
        # Test avec optimisation
        with patch('sys.argv', ['train_simple.py', '--symbol', 'BTC-USD', '--optimize', '--n-trials', '2']):
            with patch('builtins.print'):
                train_simple_main()
                
                # Vérifier que l'optimisation est appelée
                mock_trainer.hyperparameter_optimization.assert_called_once()

    @patch('scripts.train_simple.SimpleCryptoTrainer')
    def test_main_function_insufficient_data(self, mock_trainer_class):
        """Test comportement avec données insuffisantes"""
        mock_trainer = Mock()
        mock_trainer_class.return_value = mock_trainer
        
        # Mock de données insuffisantes (< 50 jours)
        mock_train_data = pd.DataFrame({'Close': [100, 101, 102]})  # Seulement 3 jours
        mock_val_data = pd.DataFrame({'Close': [103]})
        
        mock_trainer.prepare_data.return_value = (mock_train_data, mock_val_data)
        
        with patch('sys.argv', ['train_simple.py', '--symbol', 'BTC-USD']):
            with patch('builtins.print') as mock_print:
                train_simple_main()
                
                # Vérifier que le message d'erreur est affiché
                print_calls = [call[0][0] for call in mock_print.call_args_list if call[0]]
                assert any('Pas assez de données' in str(call) for call in print_calls)
                
                # Vérifier que l'entraînement n'est pas appelé
                mock_trainer.train_model.assert_not_called()

    @patch('scripts.train_simple.SimpleCryptoTrainer')
    def test_main_function_keyboard_interrupt(self, mock_trainer_class):
        """Test gestion de l'interruption clavier"""
        mock_trainer = Mock()
        mock_trainer_class.return_value = mock_trainer
        
        # Simuler une interruption clavier
        mock_trainer.prepare_data.side_effect = KeyboardInterrupt()
        
        with patch('sys.argv', ['train_simple.py', '--symbol', 'BTC-USD']):
            with patch('builtins.print') as mock_print:
                train_simple_main()
                
                # Vérifier le message d'interruption
                print_calls = [call[0][0] for call in mock_print.call_args_list if call[0]]
                assert any('interrompu par l\'utilisateur' in str(call) for call in print_calls)

    @patch('scripts.train_simple.SimpleCryptoTrainer')
    def test_main_function_exception_handling(self, mock_trainer_class):
        """Test gestion des exceptions"""
        mock_trainer = Mock()
        mock_trainer_class.return_value = mock_trainer
        
        # Simuler une exception
        mock_trainer.prepare_data.side_effect = ValueError("Erreur de test")
        
        with patch('sys.argv', ['train_simple.py', '--symbol', 'BTC-USD']):
            with patch('builtins.print') as mock_print, \
                 patch('traceback.print_exc') as mock_traceback:
                train_simple_main()
                
                # Vérifier le message d'erreur
                print_calls = [call[0][0] for call in mock_print.call_args_list if call[0]]
                assert any('Erreur pendant l\'entraînement' in str(call) for call in print_calls)
                
                # Vérifier que la stack trace est affichée
                mock_traceback.assert_called_once()

    def test_argument_parsing_valid_arguments(self):
        """Test parsing d'arguments valides"""
        test_args = [
            '--symbol', 'ETH-USD',
            '--days', '180',
            '--model-type', 'A2C',
            '--timesteps', '25000',
            '--balance', '5000',
            '--transaction-cost', '0.002',
            '--optimize',
            '--n-trials', '5'
        ]
        
        with patch('sys.argv', ['train_simple.py'] + test_args), \
             patch('scripts.train_simple.SimpleCryptoTrainer') as mock_trainer_class:
            
            mock_trainer = Mock()
            mock_trainer_class.return_value = mock_trainer
            
            # Mock avec données suffisantes
            mock_train_data = pd.DataFrame({'Close': np.random.randn(200) + 100})
            mock_val_data = pd.DataFrame({'Close': np.random.randn(50) + 100})
            mock_trainer.prepare_data.return_value = (mock_train_data, mock_val_data)
            mock_trainer.hyperparameter_optimization.return_value = {'best_params': {}, 'best_score': 0.1}
            mock_trainer.train_model.return_value = (Mock(), {'total_return': 0.1})
            mock_trainer.backtest_strategy.return_value = {'metrics': {'total_return': 0.1}}
            
            with patch('builtins.print'):
                train_simple_main()
                
                # Vérifier que les arguments sont bien passés au trainer
                mock_trainer_class.assert_called_once()
                config = mock_trainer_class.call_args[0][0]
                
                assert config['model_type'] == 'A2C'
                assert config['total_timesteps'] == 25000
                assert config['env_params']['initial_balance'] == 5000
                assert config['env_params']['transaction_cost'] == 0.002

    def test_model_types_validation(self):
        """Test validation des types de modèles"""
        valid_types = ['PPO', 'A2C', 'DQN']
        
        for model_type in valid_types:
            with patch('scripts.train_simple.SimpleCryptoTrainer') as mock_trainer_class:
                mock_trainer = Mock()
                mock_trainer_class.return_value = mock_trainer
                
                # Mock avec données suffisantes
                mock_train_data = pd.DataFrame({'Close': np.random.randn(100) + 100})
                mock_val_data = pd.DataFrame({'Close': np.random.randn(30) + 100})
                mock_trainer.prepare_data.return_value = (mock_train_data, mock_val_data)
                mock_trainer.train_model.return_value = (Mock(), {'total_return': 0.1})
                mock_trainer.backtest_strategy.return_value = {'metrics': {'total_return': 0.1}}
                
                with patch('sys.argv', ['train_simple.py', '--symbol', 'BTC-USD', '--model-type', model_type]):
                    with patch('builtins.print'):
                        train_simple_main()
                        
                        # Vérifier que le bon type de modèle est configuré
                        config = mock_trainer_class.call_args[0][0]
                        assert config['model_type'] == model_type

    def test_config_generation(self):
        """Test génération de la configuration"""
        with patch('scripts.train_simple.SimpleCryptoTrainer') as mock_trainer_class:
            mock_trainer = Mock()
            mock_trainer_class.return_value = mock_trainer
            
            # Mock avec données suffisantes
            mock_train_data = pd.DataFrame({'Close': np.random.randn(100) + 100})
            mock_val_data = pd.DataFrame({'Close': np.random.randn(30) + 100})
            mock_trainer.prepare_data.return_value = (mock_train_data, mock_val_data)
            mock_trainer.train_model.return_value = (Mock(), {'total_return': 0.1})
            mock_trainer.backtest_strategy.return_value = {'metrics': {'total_return': 0.1}}
            
            with patch('sys.argv', ['train_simple.py', '--symbol', 'BTC-USD', '--timesteps', '1000']):
                with patch('builtins.print'):
                    train_simple_main()
                    
                    # Vérifier la structure de configuration
                    config = mock_trainer_class.call_args[0][0]
                    
                    # Vérifier les clés principales
                    assert 'model_type' in config
                    assert 'total_timesteps' in config
                    assert 'learning_rate' in config
                    assert 'env_params' in config
                    assert 'model_params' in config
                    
                    # Vérifier les paramètres d'environnement
                    env_params = config['env_params']
                    assert 'initial_balance' in env_params
                    assert 'transaction_cost' in env_params
                    assert 'lookback_window' in env_params
                    
                    # Vérifier les fréquences d'évaluation et sauvegarde
                    assert config['eval_freq'] >= 1000
                    assert config['save_freq'] >= 2000


class TestScriptIntegration:
    """Tests d'intégration pour l'exécution des scripts"""

    def test_script_import(self):
        """Test que le script peut être importé sans erreur"""
        try:
            import scripts.train_simple
            assert hasattr(scripts.train_simple, 'main')
        except ImportError as e:
            pytest.fail(f"Impossible d'importer le script: {e}")

    def test_script_execution_dry_run(self):
        """Test d'exécution en mode dry-run (sans vraies données)"""
        with patch('scripts.train_simple.SimpleCryptoTrainer') as mock_trainer_class:
            mock_trainer = Mock()
            mock_trainer_class.return_value = mock_trainer
            
            # Mock de tout le flux
            mock_trainer.prepare_data.return_value = (
                pd.DataFrame({'Close': [100] * 60}),  # 60 jours minimum
                pd.DataFrame({'Close': [100] * 15})
            )
            mock_trainer.train_model.return_value = (Mock(), {'total_return': 0.1})
            mock_trainer.backtest_strategy.return_value = {'metrics': {'total_return': 0.1}}
            
            # Test d'exécution complète
            result = subprocess.run([
                sys.executable, '-c',
                """
import sys
from pathlib import Path
sys.path.append(str(Path('.').absolute()))
from unittest.mock import patch, Mock
import pandas as pd

with patch('scripts.train_simple.SimpleCryptoTrainer') as mock_trainer_class:
    mock_trainer = Mock()
    mock_trainer_class.return_value = mock_trainer
    mock_trainer.prepare_data.return_value = (
        pd.DataFrame({'Close': [100] * 60}),
        pd.DataFrame({'Close': [100] * 15})
    )
    mock_trainer.train_model.return_value = (Mock(), {'total_return': 0.1})
    mock_trainer.backtest_strategy.return_value = {'metrics': {'total_return': 0.1}}
    
    import scripts.train_simple
    import sys
    sys.argv = ['train_simple.py', '--symbol', 'BTC-USD', '--timesteps', '100']
    scripts.train_simple.main()
                """
            ], capture_output=True, text=True, cwd=Path(__file__).parent.parent.parent)
            
            # Vérifier que l'exécution réussit
            assert result.returncode == 0

    def test_path_resolution(self):
        """Test que les chemins sont correctement résolus"""
        # Test que le script peut trouver les modules src
        script_path = Path(__file__).parent.parent.parent / 'scripts' / 'train_simple.py'
        assert script_path.exists(), f"Script non trouvé: {script_path}"
        
        # Test que le répertoire src est accessible
        src_path = Path(__file__).parent.parent.parent / 'src'
        assert src_path.exists(), f"Répertoire src non trouvé: {src_path}"
        
        # Test des imports
        try:
            sys.path.insert(0, str(Path(__file__).parent.parent.parent))
            from src.training.trainer import SimpleCryptoTrainer
            from src.data.data_manager import SimpleCryptoDataManager
        except ImportError as e:
            pytest.fail(f"Impossible d'importer les modules: {e}")
        finally:
            if str(Path(__file__).parent.parent.parent) in sys.path:
                sys.path.remove(str(Path(__file__).parent.parent.parent))