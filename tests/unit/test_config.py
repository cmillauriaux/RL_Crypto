"""
Tests unitaires pour src/utils/config.py
"""

import pytest
import yaml
import json
import tempfile
import os
from pathlib import Path
from unittest.mock import patch, mock_open, MagicMock

from src.utils.config import (
    load_config,
    save_config,
    get_default_config,
    validate_config,
    get_available_symbols,
    setup_logging,
    ConfigManager
)


class TestConfigLoading:
    """Tests pour le chargement de configuration"""
    
    def test_load_config_existing_file(self):
        """Test chargement d'un fichier de config existant"""
        config_data = {
            'model': {'type': 'PPO'},
            'data': {'default_period_days': 365}
        }
        
        with patch('pathlib.Path.exists', return_value=True):
            with patch('builtins.open', mock_open(read_data=yaml.dump(config_data))):
                result = load_config('test_config.yaml')
                assert result == config_data
    
    def test_load_config_nonexistent_file(self):
        """Test création de config par défaut si fichier inexistant"""
        with patch('pathlib.Path.exists', return_value=False):
            with patch('src.utils.config.get_default_config') as mock_default:
                with patch('src.utils.config.save_config') as mock_save:
                    mock_default.return_value = {'default': 'config'}
                    
                    result = load_config('nonexistent.yaml')
                    
                    mock_default.assert_called_once()
                    mock_save.assert_called_once_with({'default': 'config'}, 'nonexistent.yaml')
                    assert result == {'default': 'config'}
    
    def test_load_config_yaml_error(self):
        """Test gestion d'erreur YAML"""
        with patch('pathlib.Path.exists', return_value=True):
            with patch('builtins.open', mock_open(read_data='invalid: yaml: content:')):
                with patch('logging.warning') as mock_warning:
                    with patch('src.utils.config.get_default_config') as mock_default:
                        mock_default.return_value = {'default': 'fallback'}
                        result = load_config('invalid.yaml')
                        
                        mock_warning.assert_called_once()
                        assert result == {'default': 'fallback'}
    
    def test_load_config_file_error(self):
        """Test gestion d'erreur de fichier"""
        with patch('pathlib.Path.exists', return_value=True):
            with patch('builtins.open', side_effect=IOError("File error")):
                with patch('logging.warning') as mock_warning:
                    with patch('src.utils.config.get_default_config') as mock_default:
                        mock_default.return_value = {'default': 'fallback'}
                        result = load_config('error.yaml')
                        
                        mock_warning.assert_called_once()
                        assert result == {'default': 'fallback'}


class TestConfigSaving:
    """Tests pour la sauvegarde de configuration"""
    
    def test_save_config_success(self):
        """Test sauvegarde réussie"""
        config = {'test': 'data'}
        
        with patch('src.utils.config.Path') as mock_path_class:
            mock_path_instance = MagicMock()
            mock_path_class.return_value = mock_path_instance
            mock_path_instance.parent.mkdir = MagicMock()
            
            with patch('builtins.open', mock_open()) as mock_file:
                with patch('yaml.dump') as mock_yaml_dump:
                    save_config(config, 'test.yaml')
                    
                    mock_path_class.assert_called_once_with('test.yaml')
                    mock_path_instance.parent.mkdir.assert_called_once_with(exist_ok=True)
                    mock_file.assert_called_once_with(mock_path_instance, 'w', encoding='utf-8')
                    mock_yaml_dump.assert_called_once_with(config, mock_file.return_value.__enter__.return_value, default_flow_style=False, indent=2)
    
    def test_save_config_write_error(self):
        """Test gestion d'erreur d'écriture"""
        config = {'test': 'data'}
        
        with patch('src.utils.config.Path') as mock_path_class:
            mock_path_instance = MagicMock()
            mock_path_class.return_value = mock_path_instance
            mock_path_instance.parent.mkdir = MagicMock()
            
            with patch('builtins.open', side_effect=IOError("Write error")):
                with patch('logging.error') as mock_error:
                    save_config(config, 'error.yaml')
                    mock_error.assert_called_once()


class TestDefaultConfig:
    """Tests pour la configuration par défaut"""
    
    def test_get_default_config_structure(self):
        """Test structure de la config par défaut"""
        config = get_default_config()
        
        # Vérifier les sections principales
        assert 'model' in config
        assert 'environment' in config
        assert 'data' in config
        assert 'evaluation' in config
        assert 'symbols' in config
        
        # Vérifier quelques valeurs par défaut
        assert config['model']['type'] == 'PPO'
        assert config['environment']['initial_balance'] == 10000.0
        assert isinstance(config['model']['total_timesteps'], int)
    
    def test_get_default_config_model_section(self):
        """Test section modèle de la config par défaut"""
        config = get_default_config()
        model_config = config['model']
        
        assert model_config['type'] == 'PPO'
        assert isinstance(model_config['learning_rate'], float)
        assert isinstance(model_config['total_timesteps'], int)
        assert isinstance(model_config['verbose'], int)
    
    def test_get_default_config_environment_section(self):
        """Test section environnement de la config par défaut"""
        config = get_default_config()
        env_config = config['environment']
        
        assert isinstance(env_config['initial_balance'], float)
        assert isinstance(env_config['transaction_cost'], float)
        assert isinstance(env_config['lookback_window'], int)
    
    def test_get_default_config_symbols_section(self):
        """Test section symboles de la config par défaut"""
        config = get_default_config()
        symbols_config = config['symbols']
        
        assert 'major' in symbols_config
        assert 'altcoins' in symbols_config
        assert isinstance(symbols_config['major'], list)
        assert isinstance(symbols_config['altcoins'], list)
        assert 'BTC-USD' in symbols_config['major']


class TestConfigValidation:
    """Tests pour la validation de configuration"""
    
    def test_validate_config_valid(self):
        """Test validation d'une config valide"""
        config = get_default_config()
        assert validate_config(config) is True
    
    def test_validate_config_missing_section(self):
        """Test validation avec section manquante"""
        config = {'model': {'type': 'PPO'}}  # manque les autres sections
        assert validate_config(config) is False
    
    def test_validate_config_invalid_model_type(self):
        """Test validation avec type de modèle invalide"""
        config = get_default_config()
        config['model']['type'] = 'INVALID_MODEL'
        assert validate_config(config) is False
    
    def test_validate_config_empty_config(self):
        """Test validation avec config vide"""
        config = {}
        assert validate_config(config) is False


class TestAvailableSymbols:
    """Tests pour get_available_symbols"""
    
    def test_get_available_symbols_structure(self):
        """Test structure des symboles disponibles"""
        symbols = get_available_symbols()

        assert isinstance(symbols, dict)
        assert 'major' in symbols
        assert 'defi' in symbols
        assert 'layer1' in symbols
        assert 'layer2' in symbols
        assert 'meme' in symbols
        assert 'stable' in symbols
    
    def test_get_available_symbols_content(self):
        """Test contenu des symboles disponibles"""
        symbols = get_available_symbols()
        
        # Vérifier que les listes contiennent des chaînes
        for category, symbol_list in symbols.items():
            assert isinstance(symbol_list, list)
            for symbol in symbol_list:
                assert isinstance(symbol, str)
                assert '-' in symbol  # Format attendu: XXX-YYY


class TestConfigManager:
    """Tests pour la classe ConfigManager"""
    
    def test_config_manager_init(self):
        """Test initialisation ConfigManager"""
        # Test avec une configuration valide
        valid_config = {
            'model': {'type': 'PPO', 'learning_rate': 0.001},
            'environment': {'initial_balance': 10000, 'transaction_cost': 0.001},
            'data': {'default_period_days': 365}
        }
        
        with patch('src.utils.config.load_config') as mock_load:
            mock_load.return_value = valid_config

            manager = ConfigManager('test.yaml')

            mock_load.assert_called_once_with('test.yaml')
            assert manager.config == valid_config
    
    def test_config_manager_get_existing_key(self):
        """Test récupération de valeur existante"""
        valid_config = {
            'model': {'type': 'PPO', 'learning_rate': 0.001, 'params': {'lr': 0.001}},
            'environment': {'initial_balance': 10000, 'transaction_cost': 0.001},
            'data': {'default_period_days': 365}
        }
        
        with patch('src.utils.config.load_config') as mock_load:
            mock_load.return_value = valid_config

            manager = ConfigManager('test.yaml')

            assert manager.get('model.type') == 'PPO'
            assert manager.get('model.params.lr') == 0.001
    
    def test_config_manager_get_missing_key(self):
        """Test récupération de valeur manquante"""
        with patch('src.utils.config.load_config') as mock_load:
            mock_load.return_value = {'model': {'type': 'PPO'}}
            
            manager = ConfigManager('test.yaml')
            
            assert manager.get('model.missing') is None
            assert manager.get('model.missing', 'default') == 'default'
    
    def test_config_manager_set_value(self):
        """Test modification de valeur"""
        with patch('src.utils.config.load_config') as mock_load:
            mock_load.return_value = {'model': {'type': 'PPO'}}
            
            manager = ConfigManager('test.yaml')
            manager.set('model.type', 'A2C')
            
            assert manager.get('model.type') == 'A2C'
    
    def test_config_manager_set_new_nested_value(self):
        """Test création de nouvelle valeur imbriquée"""
        with patch('src.utils.config.load_config') as mock_load:
            mock_load.return_value = {'model': {}}
            
            manager = ConfigManager('test.yaml')
            manager.set('model.new.deep.value', 42)
            
            assert manager.get('model.new.deep.value') == 42
    
    def test_config_manager_save(self):
        """Test sauvegarde"""
        valid_config = {
            'model': {'type': 'PPO', 'learning_rate': 0.001},
            'environment': {'initial_balance': 10000, 'transaction_cost': 0.001},
            'data': {'default_period_days': 365}
        }
        
        with patch('src.utils.config.load_config') as mock_load:
            with patch('src.utils.config.save_config') as mock_save:
                mock_load.return_value = valid_config

                manager = ConfigManager('test.yaml')
                manager.save()

                mock_save.assert_called_once_with(valid_config, 'test.yaml')
    
    def test_config_manager_reload(self):
        """Test rechargement"""
        valid_config = {
            'model': {'type': 'PPO', 'learning_rate': 0.001},
            'environment': {'initial_balance': 10000, 'transaction_cost': 0.001},
            'data': {'default_period_days': 365}
        }
        
        with patch('src.utils.config.load_config') as mock_load:
            mock_load.return_value = valid_config
            
            manager = ConfigManager('test.yaml')
            assert manager.config == valid_config
            
            # Changer la config retournée par load_config
            new_config = {
                'model': {'type': 'A2C', 'learning_rate': 0.002},
                'environment': {'initial_balance': 5000, 'transaction_cost': 0.002},
                'data': {'default_period_days': 180}
            }
            mock_load.return_value = new_config
            manager.reload()
            
            assert manager.config == new_config
    
    def test_config_manager_to_dict(self):
        """Test conversion en dictionnaire"""
        valid_config = {
            'model': {'type': 'PPO', 'learning_rate': 0.001},
            'environment': {'initial_balance': 10000, 'transaction_cost': 0.001},
            'data': {'default_period_days': 365}
        }
        
        with patch('src.utils.config.load_config') as mock_load:
            mock_load.return_value = valid_config

            manager = ConfigManager('test.yaml')
            result = manager.to_dict()

            assert result == valid_config
    
    def test_config_manager_update(self):
        """Test mise à jour avec dictionnaire"""
        valid_config = {
            'model': {'type': 'PPO', 'learning_rate': 0.001, 'lr': 0.001},
            'environment': {'initial_balance': 10000, 'transaction_cost': 0.001},
            'data': {'default_period_days': 365}
        }
        
        with patch('src.utils.config.load_config') as mock_load:
            mock_load.return_value = valid_config

            manager = ConfigManager('test.yaml')
            updates = {'model': {'type': 'A2C', 'new_param': 42}, 'new_section': {'value': 'test'}}

            manager.update(updates)

            # Vérifier que les valeurs sont mises à jour
            assert manager.get('model.type') == 'A2C'
            assert manager.get('model.lr') == 0.001  # Valeur existante préservée
            assert manager.get('model.new_param') == 42
            assert manager.get('new_section.value') == 'test'


class TestSetupLogging:
    """Tests pour setup_logging"""
    
    def test_setup_logging_default(self):
        """Test configuration logging par défaut"""
        with patch('logging.basicConfig') as mock_config:
            setup_logging()
            mock_config.assert_called_once()
    
    def test_setup_logging_with_file(self):
        """Test configuration logging avec fichier"""
        with patch('logging.basicConfig') as mock_config:
            with patch('pathlib.Path.parent') as mock_parent:
                mock_parent.mkdir = MagicMock()
                
                setup_logging(log_level='DEBUG', log_file='test.log')
                
                mock_config.assert_called_once()
                mock_parent.mkdir.assert_called_once()
    
    def test_setup_logging_invalid_level(self):
        """Test gestion niveau de log invalide"""
        with patch('logging.basicConfig') as mock_config:
            # Cette fonction doit lever une exception avec un niveau invalide
            with pytest.raises(AttributeError):
                setup_logging(log_level='INVALID')
                mock_config.assert_called_once()


# Tests d'intégration
class TestConfigIntegration:
    """Tests d'intégration pour les configurations"""
    
    def test_full_config_workflow(self):
        """Test workflow complet de configuration"""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = os.path.join(temp_dir, 'test_config.yaml')
            
            # 1. Créer config par défaut
            config = get_default_config()
            
            # 2. Modifier quelques valeurs
            config['model']['type'] = 'A2C'
            config['model']['total_timesteps'] = 50000
            
            # 3. Sauvegarder
            save_config(config, config_path)
            
            # 4. Recharger
            loaded_config = load_config(config_path)
            
            # 5. Vérifier
            assert loaded_config['model']['type'] == 'A2C'
            assert loaded_config['model']['total_timesteps'] == 50000
    
    def test_config_manager_workflow(self):
        """Test workflow avec ConfigManager"""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = os.path.join(temp_dir, 'manager_test.yaml')
            
            # Créer config initiale
            initial_config = get_default_config()
            save_config(initial_config, config_path)
            
            # Utiliser ConfigManager
            manager = ConfigManager(config_path)
            
            # Modifier et sauvegarder
            manager.set('model.type', 'DQN')
            manager.set('environment.initial_balance', 20000.0)
            manager.save()
            
            # Créer nouveau manager et vérifier
            new_manager = ConfigManager(config_path)
            assert new_manager.get('model.type') == 'DQN'
            assert new_manager.get('environment.initial_balance') == 20000.0