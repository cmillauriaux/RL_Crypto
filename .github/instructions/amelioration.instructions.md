---
applyTo: '**'
---
Le but est d'améliorer le rendement du réseau de neuronne. Pour comparer les performances on va change une chose à la fois, pour être en mesure de mesurer si le changement a eu un impact positif ou négatif.
On va utiliser la commande suivante pour comparer les performances:
```
python scripts/train_simple.py --symbol BTC-USD --days 1000 --model-type PPO --timesteps 50000 --use-simplified-env --generate-visualization
```
Tu peux faire un premier run, si le répertoire models est vide, pour avoir une base de comparaison. Tu pourras ensuite, grace au fichier metrics.json dans le répertoire models, comparer les performances de chaque modèle.