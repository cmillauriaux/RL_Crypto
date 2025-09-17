# Crypto RL Trading - Version Simplifiée

Un système d'apprentissage par renforcement (RL) simplifié pour le trading de cryptomonnaies.

## Caractéristiques

- ✅ **Sans Redis** - Cache fichier simple
- ✅ **Source de données fiable** - yfinance (pas de clé API nécessaire)  
- ✅ **Multi-threading** - Optimisation parallèle des hyperparamètres
- ✅ **Version minimale** - Idéal pour débuter et expérimenter
- ✅ **Focus entraînement** - Pas de trading en temps réel pour commencer

## Installation Rapide

```bash
# Cloner ou télécharger le projet
cd rl_crypto

# Créer un environnement virtuel
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Installer les dépendances
pip install -r requirements.txt
```

## Utilisation Basique

### 1. Entraîner un modèle simple

```bash
# Entraîner sur Bitcoin avec 1 an de données
python scripts/train_simple.py --symbol BTC-USD --days 365 --timesteps 50000

# Avec optimisation des hyperparamètres
python scripts/train_simple.py --symbol BTC-USD --days 365 --optimize --n-trials 10
```

### 2. Tester un modèle

```bash
# Tester un modèle entraîné
python scripts/test_model.py --model models/BTC_USD_PPO_20250917_143022/final_model.zip --symbol BTC-USD --days 90 --plot --compare-hold
```

### 3. Optimiser les hyperparamètres

```bash
# Optimisation dédiée avec plus d'essais
python scripts/optimize_hyperparams.py --symbol ETH-USD --trials 30 --save-best
```

### 4. Entraîner plusieurs cryptos en parallèle

```bash
# Entraîner sur plusieurs symboles
python scripts/train_multiple.py --symbols BTC-USD ETH-USD ADA-USD --jobs 3 --compare
```

## Structure du Projet

```
rl_crypto/
├── src/
│   ├── data/
│   │   └── data_manager.py     # Gestionnaire de données avec cache fichier
│   ├── training/
│   │   ├── environment.py      # Environnement RL simplifié
│   │   └── trainer.py          # Système d'entraînement avec multi-threading
│   └── utils/
├── scripts/
│   ├── train_simple.py         # Entraînement basique
│   ├── test_model.py           # Test et évaluation
│   ├── optimize_hyperparams.py # Optimisation des hyperparamètres
│   └── train_multiple.py       # Entraînement multi-crypto
├── config/
│   └── simple_config.yaml      # Configuration par défaut
├── cache/                      # Cache des données (créé automatiquement)
├── models/                     # Modèles entraînés
├── logs/                       # Logs d'entraînement
└── results/                    # Résultats et graphiques
```

## Exemples d'Utilisation

### Démarrage Rapide - Bitcoin

```bash
# 1. Entraînement simple (5-10 minutes)
python scripts/train_simple.py --symbol BTC-USD --days 180 --timesteps 30000

# 2. Test du modèle
python scripts/test_model.py --model models/BTC_USD_PPO_*/final_model.zip --symbol BTC-USD --plot
```

### Optimisation Avancée

```bash
# 1. Optimisation (peut prendre 1-2 heures)
python scripts/optimize_hyperparams.py --symbol BTC-USD --trials 20 --save-best

# 2. Comparaison multi-crypto
python scripts/train_multiple.py --symbols BTC-USD ETH-USD BNB-USD --compare
```

## Configuration

Modifiez `config/simple_config.yaml` pour ajuster:
- Types de modèles (PPO, A2C, DQN)
- Paramètres d'entraînement
- Configuration de l'environnement
- Symboles par défaut

## Paramètres Clés à Optimiser

1. **Learning Rate** (0.0001 - 0.003)
2. **Timesteps** (20000 - 100000)
3. **Transaction Cost** (0.001 - 0.01)
4. **Initial Balance** (1000 - 100000)

## Métriques de Performance

- **Total Return** - Retour total sur la période
- **Sharpe Ratio** - Ratio rendement/risque
- **Max Drawdown** - Perte maximale
- **Win Rate** - Pourcentage de trades gagnants
- **Volatility** - Volatilité du portefeuille

## Symboles Supportés

Tous les symboles crypto disponibles sur Yahoo Finance:
- BTC-USD, ETH-USD, BNB-USD
- ADA-USD, SOL-USD, DOT-USD
- MATIC-USD, LINK-USD, UNI-USD
- Et bien d'autres...

## Prochaines Étapes

Une fois que vous avez trouvé des paramètres optimaux:

1. **Augmenter les timesteps** pour un entraînement plus long
2. **Tester sur différentes périodes** (bear/bull markets)
3. **Implémenter des features avancées** (sentiment, volume, etc.)
4. **Ajouter plus d'indicateurs techniques**
5. **Développer le trading en temps réel**

## Conseils d'Utilisation

- ⏰ **Commencez petit** - 30k timesteps pour tester
- 📊 **Utilisez les graphiques** - Flag `--plot` pour visualiser
- 🔄 **Optimisez par étapes** - Pas trop d'essais au début
- 💾 **Sauvegardez les bons modèles** - Flag `--save-best`
- 📈 **Comparez avec buy-and-hold** - Flag `--compare-hold`

## Dépannage

**Erreur de données**: Vérifiez la connexion internet et les symboles
**Mémoire insuffisante**: Réduisez les timesteps ou le nombre de processus parallèles
**Modèle converge mal**: Essayez différents learning rates ou modèles

---

🚀 **Bon trading avec l'IA !**