"""
Système d'apprentissage par imitation pour le trading crypto
Pré-entraîne les modèles RL avec des actions optimales
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Any, Optional
import logging
from pathlib import Path
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

from .optimal_actions import OptimalActionGenerator, OptimalAction


class TradingActionDataset(Dataset):
    """Dataset pour l'apprentissage supervisé des actions de trading"""
    
    def __init__(self, observations: np.ndarray, actions: np.ndarray, weights: np.ndarray):
        self.observations = torch.FloatTensor(observations)
        self.actions = torch.LongTensor(actions)
        self.weights = torch.FloatTensor(weights)
        
    def __len__(self):
        return len(self.observations)
    
    def __getitem__(self, idx):
        return self.observations[idx], self.actions[idx], self.weights[idx]


class TradingPolicyNetwork(nn.Module):
    """Réseau de neurones pour imiter la politique optimale"""
    
    def __init__(self, input_dim: int, hidden_dims: List[int] = [128, 64], num_actions: int = 3):
        super(TradingPolicyNetwork, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, num_actions))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x)


class ImitationLearningTrainer:
    """
    Entraîneur pour l'apprentissage par imitation
    """
    
    def __init__(self, 
                 config: Dict[str, Any],
                 save_dir: str = "models/imitation_learning"):
        
        self.config = config
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # Configuration du device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger.info(f"Utilisation du device: {self.device}")
        
        # Générateur d'actions optimales
        self.action_generator = OptimalActionGenerator(
            transaction_cost=config.get('transaction_cost', 0.001),
            profit_threshold=config.get('profit_threshold', 0.02),
            lookback_window=config.get('lookback_window', 20)
        )
        
        # Modèle
        self.model = None
        self.optimizer = None
        self.criterion = None
        
    def prepare_imitation_data(self, 
                             df: pd.DataFrame,
                             method: str = 'dynamic_programming',
                             validation_split: float = 0.2) -> Dict[str, Any]:
        """
        Prépare les données d'apprentissage par imitation
        
        Args:
            df: DataFrame avec les données de prix et indicateurs
            method: Méthode pour générer les actions optimales
            validation_split: Proportion des données pour la validation
            
        Returns:
            Dictionnaire contenant les datasets d'entraînement et de validation
        """
        
        self.logger.info(f"Génération des actions optimales avec la méthode: {method}")
        
        # Générer les actions optimales
        optimal_actions = self.action_generator.generate_optimal_actions(df, method=method)
        
        if not optimal_actions:
            raise ValueError("Aucune action optimale générée")
        
        self.logger.info(f"Généré {len(optimal_actions)} actions optimales")
        
        # Analyser les performances de la stratégie optimale
        strategy_performance = self.action_generator.analyze_strategy_performance(
            optimal_actions, df
        )
        
        self.logger.info(f"Performance stratégie optimale: {strategy_performance.get('total_return', 0):.2%}")
        
        # Créer le dataset supervisé
        observations, actions, weights = self.action_generator.create_supervised_dataset(
            df, optimal_actions
        )
        
        # Équilibrer le dataset
        observations, actions, weights = self._balance_dataset(observations, actions, weights)
        
        # Split train/validation
        if validation_split > 0:
            (X_train, X_val, 
             y_train, y_val, 
             w_train, w_val) = train_test_split(
                observations, actions, weights,
                test_size=validation_split,
                stratify=actions,
                random_state=42
            )
        else:
            X_train, y_train, w_train = observations, actions, weights
            X_val = y_val = w_val = None
        
        # Créer les datasets PyTorch
        train_dataset = TradingActionDataset(X_train, y_train, w_train)
        val_dataset = TradingActionDataset(X_val, y_val, w_val) if X_val is not None else None
        
        # Sauvegarder les actions optimales pour analyse
        self._save_optimal_actions(optimal_actions, strategy_performance)
        
        return {
            'train_dataset': train_dataset,
            'val_dataset': val_dataset,
            'optimal_actions': optimal_actions,
            'strategy_performance': strategy_performance,
            'num_features': observations.shape[1]
        }
    
    def _balance_dataset(self, 
                        observations: np.ndarray, 
                        actions: np.ndarray, 
                        weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Équilibre le dataset pour éviter le biais vers une action"""
        
        # Compter les actions
        unique_actions, counts = np.unique(actions, return_counts=True)
        
        self.logger.info(f"Distribution des actions avant équilibrage:")
        for action, count in zip(unique_actions, counts):
            action_names = {0: "Hold", 1: "Buy", 2: "Sell"}
            self.logger.info(f"  {action_names.get(action, action)}: {count} ({count/len(actions):.1%})")
        
        # Si une action est trop dominante, sous-échantillonner
        max_samples_per_action = min(counts) * 3  # Maximum 3x la classe minoritaire
        
        balanced_indices = []
        for action in unique_actions:
            action_indices = np.where(actions == action)[0]
            if len(action_indices) > max_samples_per_action:
                # Prioriser les échantillons avec poids élevé
                action_weights = weights[action_indices]
                sorted_indices = action_indices[np.argsort(action_weights)[::-1]]
                selected_indices = sorted_indices[:max_samples_per_action]
            else:
                selected_indices = action_indices
            
            balanced_indices.extend(selected_indices)
        
        balanced_indices = np.array(balanced_indices)
        
        self.logger.info(f"Dataset équilibré: {len(balanced_indices)} échantillons (était {len(actions)})")
        
        return (
            observations[balanced_indices],
            actions[balanced_indices],
            weights[balanced_indices]
        )
    
    def train_imitation_model(self, 
                            data_dict: Dict[str, Any],
                            epochs: int = 100,
                            batch_size: int = 64,
                            learning_rate: float = 0.001) -> Dict[str, Any]:
        """
        Entraîne le modèle d'imitation
        """
        
        train_dataset = data_dict['train_dataset']
        val_dataset = data_dict['val_dataset']
        num_features = data_dict['num_features']
        
        # Configuration améliorée
        hidden_dims = self.config.get('hidden_dims', [256, 128, 64])  # Réseau plus profond
        self.model = TradingPolicyNetwork(
            input_dim=num_features,
            hidden_dims=hidden_dims,
            num_actions=3
        ).to(self.device)
        
        # Optimiseur avec scheduler
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.7, patience=5
        )
        self.criterion = nn.CrossEntropyLoss(reduction='none')  # Pour utiliser les poids
        
        # DataLoaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True,
            num_workers=0
        )
        
        val_loader = None
        if val_dataset:
            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=0
            )
        
        # Entraînement avec paramètres améliorés
        train_losses = []
        val_losses = []
        val_accuracies = []
        
        best_val_accuracy = 0
        patience = 20  # Plus de patience
        patience_counter = 0
        
        self.logger.info(f"Début de l'entraînement pour {epochs} époques")
        
        for epoch in range(epochs):
            # Phase d'entraînement
            self.model.train()
            epoch_train_loss = 0
            
            for batch_obs, batch_actions, batch_weights in train_loader:
                batch_obs = batch_obs.to(self.device)
                batch_actions = batch_actions.to(self.device)
                batch_weights = batch_weights.to(self.device)
                
                self.optimizer.zero_grad()
                
                outputs = self.model(batch_obs)
                losses = self.criterion(outputs, batch_actions)
                weighted_loss = (losses * batch_weights).mean()
                
                weighted_loss.backward()
                self.optimizer.step()
                
                epoch_train_loss += weighted_loss.item()
            
            avg_train_loss = epoch_train_loss / len(train_loader)
            train_losses.append(avg_train_loss)
            
            # Phase de validation
            val_accuracy = 0
            avg_val_loss = 0
            
            if val_loader:
                self.model.eval()
                epoch_val_loss = 0
                correct_predictions = 0
                total_predictions = 0
                
                with torch.no_grad():
                    for batch_obs, batch_actions, batch_weights in val_loader:
                        batch_obs = batch_obs.to(self.device)
                        batch_actions = batch_actions.to(self.device)
                        batch_weights = batch_weights.to(self.device)
                        
                        outputs = self.model(batch_obs)
                        losses = self.criterion(outputs, batch_actions)
                        weighted_loss = (losses * batch_weights).mean()
                        
                        epoch_val_loss += weighted_loss.item()
                        
                        _, predicted = torch.max(outputs.data, 1)
                        total_predictions += batch_actions.size(0)
                        correct_predictions += (predicted == batch_actions).sum().item()
                
                avg_val_loss = epoch_val_loss / len(val_loader)
                val_accuracy = correct_predictions / total_predictions
                
                val_losses.append(avg_val_loss)
                val_accuracies.append(val_accuracy)
                
                # Early stopping et scheduler
                if val_accuracy > best_val_accuracy:
                    best_val_accuracy = val_accuracy
                    patience_counter = 0
                    # Sauvegarder le meilleur modèle
                    self._save_model('best_imitation_model.pth')
                else:
                    patience_counter += 1
                
                # Update learning rate
                self.scheduler.step(val_accuracy)
            
            # Log
            if (epoch + 1) % 10 == 0:
                log_msg = f"Époque {epoch + 1}/{epochs} - Train Loss: {avg_train_loss:.4f}"
                if val_loader:
                    log_msg += f" - Val Loss: {avg_val_loss:.4f} - Val Acc: {val_accuracy:.3f}"
                self.logger.info(log_msg)
            
            # Early stopping
            if val_loader and patience_counter >= patience:
                self.logger.info(f"Early stopping à l'époque {epoch + 1}")
                break
        
        # Sauvegarder le modèle final
        self._save_model('final_imitation_model.pth')
        
        # Résultats
        results = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'val_accuracies': val_accuracies,
            'best_val_accuracy': best_val_accuracy,
            'final_train_loss': train_losses[-1],
            'epochs_trained': len(train_losses)
        }
        
        # Évaluation finale
        if val_dataset:
            eval_results = self._evaluate_model(val_dataset)
            results.update(eval_results)
        
        return results
    
    def _evaluate_model(self, dataset: TradingActionDataset) -> Dict[str, Any]:
        """Évalue le modèle sur un dataset"""
        
        self.model.eval()
        
        dataloader = DataLoader(dataset, batch_size=64, shuffle=False)
        
        all_predictions = []
        all_true_actions = []
        all_confidences = []
        
        with torch.no_grad():
            for batch_obs, batch_actions, _ in dataloader:
                batch_obs = batch_obs.to(self.device)
                
                outputs = self.model(batch_obs)
                probabilities = torch.softmax(outputs, dim=1)
                
                _, predicted = torch.max(outputs, 1)
                max_probs = torch.max(probabilities, 1)[0]
                
                all_predictions.extend(predicted.cpu().numpy())
                all_true_actions.extend(batch_actions.cpu().numpy())
                all_confidences.extend(max_probs.cpu().numpy())
        
        # Métriques
        accuracy = accuracy_score(all_true_actions, all_predictions)
        
        action_names = ['Hold', 'Buy', 'Sell']
        class_report = classification_report(
            all_true_actions, 
            all_predictions,
            target_names=action_names,
            output_dict=True
        )
        
        return {
            'test_accuracy': accuracy,
            'avg_confidence': np.mean(all_confidences),
            'classification_report': class_report,
            'predictions': all_predictions,
            'true_actions': all_true_actions,
            'confidences': all_confidences
        }
    
    def _save_model(self, filename: str):
        """Sauvegarde le modèle"""
        if self.model:
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'config': self.config
            }, self.save_dir / filename)
    
    def _save_optimal_actions(self, 
                            optimal_actions: List[OptimalAction], 
                            performance: Dict[str, Any]):
        """Sauvegarde les actions optimales pour analyse"""
        
        data = {
            'optimal_actions': optimal_actions,
            'performance': performance,
            'config': self.config
        }
        
        with open(self.save_dir / 'optimal_actions.pkl', 'wb') as f:
            pickle.dump(data, f)
        
        self.logger.info(f"Actions optimales sauvegardées dans {self.save_dir / 'optimal_actions.pkl'}")
    
    def load_model(self, filename: str) -> bool:
        """Charge un modèle sauvegardé"""
        
        model_path = self.save_dir / filename
        if not model_path.exists():
            self.logger.error(f"Modèle non trouvé: {model_path}")
            return False
        
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Recréer le modèle avec la même architecture
        if 'config' in checkpoint:
            saved_config = checkpoint['config']
            hidden_dims = saved_config.get('hidden_dims', [128, 64])
        else:
            hidden_dims = [128, 64]
        
        # On doit connaître input_dim, donc on le suppose ou le sauvegarde
        input_dim = 10  # Valeur par défaut, devrait être sauvegardée
        
        self.model = TradingPolicyNetwork(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            num_actions=3
        ).to(self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        self.logger.info(f"Modèle chargé depuis {model_path}")
        return True
    
    def predict_action(self, observation: np.ndarray) -> Tuple[int, float]:
        """
        Prédit l'action pour une observation donnée
        
        Returns:
            action, confidence
        """
        if self.model is None:
            raise ValueError("Modèle non entraîné. Appelez train_imitation_model() d'abord.")
        
        self.model.eval()
        
        obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(obs_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            
            predicted_action = torch.argmax(outputs, dim=1).item()
            confidence = torch.max(probabilities, dim=1)[0].item()
        
        return predicted_action, confidence


def create_imitation_trainer(config: Dict[str, Any]) -> ImitationLearningTrainer:
    """Factory function pour créer un entraîneur d'imitation"""
    return ImitationLearningTrainer(
        config=config,
        save_dir=config.get('save_dir', 'models/imitation_learning')
    )