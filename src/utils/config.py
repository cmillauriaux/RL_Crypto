"""
Utilitaires de configuration pour le projet crypto RL
"""

import yaml
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional


def load_config(config_path: str = "config/simple_config.yaml") -> Dict[str, Any]:
    """
    Charge la configuration depuis un fichier YAML
    
    Args:
        config_path: Chemin vers le fichier de configuration
    
    Returns:
        Dictionnaire de configuration
    """
    config_file = Path(config_path)
    
    if not config_file.exists():
        # Créer une configuration par défaut si le fichier n'existe pas
        default_config = get_default_config()
        save_config(default_config, config_path)
        return default_config
    
    try:
        with open(config_file, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        logging.warning(f"Erreur lors du chargement de la configuration: {e}")
        return get_default_config()


def save_config(config: Dict[str, Any], config_path: str = "config/simple_config.yaml"):
    """
    Sauvegarde la configuration dans un fichier YAML
    
    Args:
        config: Dictionnaire de configuration
        config_path: Chemin de sauvegarde
    """
    config_file = Path(config_path)
    config_file.parent.mkdir(exist_ok=True)
    
    try:
        with open(config_file, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, indent=2)
    except Exception as e:
        logging.error(f"Erreur lors de la sauvegarde de la configuration: {e}")


def get_default_config() -> Dict[str, Any]:
    """
    Retourne la configuration par défaut
    """
    return {
        'model': {
            'type': 'PPO',
            'learning_rate': 0.0003,
            'total_timesteps': 50000,
            'verbose': 1
        },
        'environment': {
            'initial_balance': 10000.0,
            'transaction_cost': 0.001,
            'lookback_window': 20
        },
        'data': {
            'default_period_days': 365,
            'train_ratio': 0.8,
            'cache_ttl_hours': 24
        },
        'evaluation': {
            'eval_freq': 5000,
            'save_freq': 10000,
            'n_eval_episodes': 5
        },
        'symbols': {
            'major': ['BTC-USD', 'ETH-USD', 'BNB-USD'],
            'altcoins': ['ADA-USD', 'SOL-USD', 'DOT-USD', 'MATIC-USD', 'LINK-USD']
        },
        'optimization': {
            'default_trials': 20,
            'max_parallel_jobs': 4,
            'quick_timesteps': 20000
        }
    }


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None):
    """
    Configure le système de logging
    
    Args:
        log_level: Niveau de log (DEBUG, INFO, WARNING, ERROR)
        log_file: Fichier de log optionnel
    """
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # Configuration de base
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=[]
    )
    
    # Handler pour la console
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter(log_format))
    logging.getLogger().addHandler(console_handler)
    
    # Handler pour fichier si spécifié
    if log_file:
        Path(log_file).parent.mkdir(exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(logging.Formatter(log_format))
        logging.getLogger().addHandler(file_handler)


def get_available_symbols() -> Dict[str, list]:
    """
    Retourne la liste des symboles crypto disponibles
    """
    return {
        'major': [
            'BTC-USD', 'ETH-USD', 'BNB-USD', 'XRP-USD', 'ADA-USD'
        ],
        'defi': [
            'UNI-USD', 'LINK-USD', 'AAVE-USD', 'SUSHI-USD', 'COMP-USD'
        ],
        'layer1': [
            'SOL-USD', 'DOT-USD', 'AVAX-USD', 'ATOM-USD', 'NEAR-USD'
        ],
        'layer2': [
            'MATIC-USD', 'OP-USD', 'ARB-USD'
        ],
        'meme': [
            'DOGE-USD', 'SHIB-USD'
        ],
        'stable': [
            'USDT-USD', 'USDC-USD'
        ]
    }


def validate_config(config: Dict[str, Any]) -> bool:
    """
    Valide la configuration
    
    Args:
        config: Configuration à valider
    
    Returns:
        True si la configuration est valide
    """
    required_sections = ['model', 'environment', 'data']
    
    for section in required_sections:
        if section not in config:
            logging.error(f"Section manquante dans la configuration: {section}")
            return False
    
    # Validation du modèle
    model_config = config['model']
    if model_config.get('type') not in ['PPO', 'A2C', 'DQN']:
        logging.error(f"Type de modèle invalide: {model_config.get('type')}")
        return False
    
    if not isinstance(model_config.get('learning_rate'), (int, float)):
        logging.error("Learning rate doit être numérique")
        return False
    
    # Validation de l'environnement
    env_config = config['environment']
    if env_config.get('initial_balance', 0) <= 0:
        logging.error("Initial balance doit être positif")
        return False
    
    if not 0 < env_config.get('transaction_cost', 0) < 1:
        logging.error("Transaction cost doit être entre 0 et 1")
        return False
    
    return True


class ConfigManager:
    """
    Gestionnaire de configuration centralisé
    """
    
    def __init__(self, config_path: str = "config/simple_config.yaml"):
        self.config_path = config_path
        self.config = load_config(config_path)
        
        if not validate_config(self.config):
            logging.warning("Configuration invalide, utilisation des valeurs par défaut")
            self.config = get_default_config()
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Récupère une valeur de configuration avec support des clés imbriquées
        
        Args:
            key: Clé de configuration (ex: 'model.learning_rate')
            default: Valeur par défaut
        
        Returns:
            Valeur de configuration
        """
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any):
        """
        Définit une valeur de configuration
        
        Args:
            key: Clé de configuration (ex: 'model.learning_rate')
            value: Nouvelle valeur
        """
        keys = key.split('.')
        config_section = self.config
        
        # Navigator jusqu'à la dernière clé
        for k in keys[:-1]:
            if k not in config_section:
                config_section[k] = {}
            config_section = config_section[k]
        
        # Définir la valeur
        config_section[keys[-1]] = value
    
    def save(self):
        """Sauvegarde la configuration actuelle"""
        save_config(self.config, self.config_path)
    
    def reload(self):
        """Recharge la configuration depuis le fichier"""
        self.config = load_config(self.config_path)
    
    def to_dict(self) -> Dict[str, Any]:
        """Retourne la configuration sous forme de dictionnaire"""
        return self.config.copy()
    
    def update(self, updates: Dict[str, Any]):
        """
        Met à jour la configuration avec un dictionnaire
        
        Args:
            updates: Dictionnaire de mises à jour
        """
        def deep_update(base_dict, update_dict):
            for key, value in update_dict.items():
                if isinstance(value, dict) and key in base_dict and isinstance(base_dict[key], dict):
                    deep_update(base_dict[key], value)
                else:
                    base_dict[key] = value
        
        deep_update(self.config, updates)