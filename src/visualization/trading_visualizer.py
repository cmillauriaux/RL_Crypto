"""
Module de visualisation pour l'analyse des performances de trading RL
Génère des graphiques détaillés montrant les phases d'entraînement et les actions de trading
"""

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
import seaborn as sns
from pathlib import Path
import json

# Configuration du style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class TradingVisualizer:
    """
    Visualiseur pour l'analyse des performances de trading RL
    """
    
    def __init__(self, figsize: Tuple[int, int] = (24, 14)):
        self.figsize = figsize
        self.colors = {
            'price': '#2E86AB',
            'buy': '#A23B72',
            'sell': '#F18F01',
            'hold': '#C73E1D',
            'profit': '#2ECC71',
            'loss': '#E74C3C',
            'portfolio': '#9B59B6',
            'training': '#3498DB',
            'imitation': '#E67E22',
            'test': '#27AE60',
            'validation': '#F39C12'
        }
    
    def create_comprehensive_trading_chart(self, 
                                         price_data: pd.DataFrame,
                                         trading_actions: List[Dict],
                                         portfolio_history: List[float],
                                         training_phases: Dict[str, Dict],
                                         model_name: str,
                                         metrics: Dict,
                                         save_path: str,
                                         optimal_actions: List[Dict] = None) -> str:
        """
        Crée un graphique complet avec toutes les informations de trading
        
        Args:
            price_data: DataFrame avec les prix (colonnes: Close, High, Low, Volume)
            trading_actions: Liste des actions de trading avec timestamps
            portfolio_history: Historique de la valeur du portefeuille
            training_phases: Dict avec les phases d'entraînement
            model_name: Nom du modèle
            metrics: Métriques de performance
            save_path: Chemin de sauvegarde
            optimal_actions: Actions optimales de l'imitation (optionnel)
            
        Returns:
            Chemin du fichier sauvegardé
        """
        
        # Créer la figure avec sous-graphiques - Layout plus aéré
        fig = plt.figure(figsize=self.figsize)
        gs = fig.add_gridspec(4, 3, height_ratios=[2.5, 2, 1, 1], width_ratios=[2, 1, 1], 
                             hspace=0.3, wspace=0.3)
        
        # Graphique principal: Prix + Actions de trading (plus large)
        ax_main = fig.add_subplot(gs[0, :])  # Prend toute la largeur
        self._plot_price_and_actions(ax_main, price_data, trading_actions, training_phases, optimal_actions)
        
        # Graphique portfolio (plus large)
        ax_portfolio = fig.add_subplot(gs[1, :])  # Prend toute la largeur
        self._plot_portfolio_evolution(ax_portfolio, portfolio_history, price_data.index[:len(portfolio_history)], training_phases)
        
        # Volume (plus large)
        ax_volume = fig.add_subplot(gs[2, :])  # Prend toute la largeur
        self._plot_volume(ax_volume, price_data, training_phases)
        
        # Métriques de performance (en bas à gauche)
        ax_metrics = fig.add_subplot(gs[3, 0])
        self._plot_performance_metrics(ax_metrics, metrics, trading_actions)
        
        # Statistiques des trades (en bas au centre)
        ax_trades = fig.add_subplot(gs[3, 1])
        self._plot_trade_statistics(ax_trades, trading_actions)
        
        # Tableau des phases avec trades (en bas à droite)
        ax_phases_table = fig.add_subplot(gs[3, 2])
        self._plot_phases_table(ax_phases_table, training_phases, trading_actions, optimal_actions)
        
        # Titre principal
        fig.suptitle(f'Analyse Complète du Trading RL - {model_name}', 
                    fontsize=16, fontweight='bold', y=0.98)
        
        # Ajuster l'espacement
        plt.subplots_adjust(hspace=0.4, wspace=0.3)
        plt.subplots_adjust(top=0.95, hspace=0.3, wspace=0.3)
        
        # Sauvegarder
        full_path = Path(save_path)
        full_path.parent.mkdir(parents=True, exist_ok=True)
        
        plt.savefig(full_path, dpi=300, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        plt.close()
        
        print(f"📊 Graphique de trading sauvegardé: {full_path}")
        return str(full_path)
    
    def _plot_price_and_actions(self, ax, price_data: pd.DataFrame, 
                               trading_actions: List[Dict], 
                               training_phases: Dict[str, Dict],
                               optimal_actions: List[Dict] = None):
        """Graphique principal avec prix et actions de trading"""
        
        # Prix de clôture
        ax.plot(price_data.index, price_data['Close'], 
               color=self.colors['price'], linewidth=2, label='Prix BTC', alpha=0.8)
        
        # Actions de trading
        buy_actions = [a for a in trading_actions if a['action'] == 1]
        sell_actions = [a for a in trading_actions if a['action'] == 2]
        
        if buy_actions:
            buy_times = [a['timestamp'] for a in buy_actions]
            buy_prices = [a['price'] for a in buy_actions]
            buy_volumes = [a['volume'] for a in buy_actions]
            
            # Scatter plot avec tailles proportionnelles au volume
            sizes = [min(max(v * 100, 50), 500) for v in buy_volumes]
            ax.scatter(buy_times, buy_prices, color=self.colors['buy'], 
                      s=sizes, alpha=0.8, marker='^', 
                      label=f'Achats ({len(buy_actions)})', zorder=5)
        
        if sell_actions:
            sell_times = [a['timestamp'] for a in sell_actions]
            sell_prices = [a['price'] for a in sell_actions]
            sell_volumes = [a['volume'] for a in sell_actions]
            
            sizes = [min(max(v * 100, 50), 500) for v in sell_volumes]
            ax.scatter(sell_times, sell_prices, color=self.colors['sell'], 
                      s=sizes, alpha=0.8, marker='v', 
                      label=f'Ventes ({len(sell_actions)})', zorder=5)
        
        # Phases d'entraînement (zones colorées)
        self._add_training_phases_background(ax, training_phases, price_data)
        
        # Actions optimales d'imitation (si disponibles)
        if optimal_actions:
            self._plot_optimal_actions(ax, optimal_actions)
        
        # Annotations pour les profits/pertes importants
        self._add_profit_loss_annotations(ax, trading_actions)
        
        ax.set_title('Prix et Actions de Trading', fontweight='bold')
        ax.set_ylabel('Prix ($)', fontweight='bold')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        # Formater l'axe des dates
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
        ax.xaxis.set_major_locator(mdates.WeekdayLocator())
    
    def _plot_portfolio_evolution(self, ax, portfolio_history: List[float], 
                                 timestamps, training_phases: Dict[str, Dict]):
        """Évolution de la valeur du portefeuille"""
        
        if len(portfolio_history) == 0:
            ax.text(0.5, 0.5, 'Pas de données de portefeuille', 
                   ha='center', va='center', transform=ax.transAxes)
            return
        
        # Utiliser directement l'historique du portefeuille sans modification
        # Ajuster les timestamps pour correspondre à l'historique
        warmup_window = 20
        
        # L'historique du portefeuille commence après le warmup
        if len(timestamps) > warmup_window:
            # Prendre les timestamps correspondant à la période de trading
            trading_timestamps = timestamps[warmup_window:warmup_window + len(portfolio_history)]
        else:
            trading_timestamps = timestamps[:len(portfolio_history)]
        
        # S'assurer que les longueurs correspondent
        min_length = min(len(trading_timestamps), len(portfolio_history))
        trading_timestamps = trading_timestamps[:min_length]
        portfolio_values = portfolio_history[:min_length]
        
        if len(portfolio_values) == 0:
            ax.text(0.5, 0.5, 'Pas de données de portefeuille alignées', 
                   ha='center', va='center', transform=ax.transAxes)
            return
        
        # Créer l'historique complet avec warmup
        full_timestamps = timestamps[:len(timestamps)]
        full_portfolio = []
        
        # Phase warmup : valeur initiale constante
        initial_value = portfolio_values[0] if portfolio_values else 10000.0
        for i in range(min(warmup_window, len(full_timestamps))):
            full_portfolio.append(initial_value)
        
        # Phase trading : vraies valeurs du portefeuille
        for i in range(len(portfolio_values)):
            if warmup_window + i < len(full_timestamps):
                full_portfolio.append(portfolio_values[i])
        
        # Combler le reste si nécessaire
        while len(full_portfolio) < len(full_timestamps):
            full_portfolio.append(full_portfolio[-1] if full_portfolio else initial_value)
        
        # Ajuster à la même longueur
        min_length = min(len(full_timestamps), len(full_portfolio))
        full_timestamps = full_timestamps[:min_length]
        full_portfolio = full_portfolio[:min_length]
        
        # Valeur du portefeuille
        ax.plot(full_timestamps, full_portfolio, 
               color=self.colors['portfolio'], linewidth=2.5, 
               label='Valeur Portefeuille')
        
        # Ligne de référence (valeur initiale)
        ax.axhline(y=initial_value, color='gray', linestyle='--', 
                  alpha=0.7, label='Valeur Initiale')
        
        # Zones profit/perte
        profits = [v - initial_value for v in full_portfolio]
        ax.fill_between(full_timestamps, initial_value, full_portfolio,
                       where=[p >= 0 for p in profits], 
                       color=self.colors['profit'], alpha=0.3, label='Profit')
        ax.fill_between(full_timestamps, initial_value, full_portfolio,
                       where=[p < 0 for p in profits], 
                       color=self.colors['loss'], alpha=0.3, label='Perte')
        
        # Phases d'entraînement
        self._add_training_phases_background(ax, training_phases, 
                                           pd.DataFrame(index=full_timestamps))
        
        ax.set_title('Évolution du Portefeuille', fontweight='bold')
        ax.set_ylabel('Valeur ($)', fontweight='bold')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        # Formater l'axe des dates
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
    
    def _plot_volume(self, ax, price_data: pd.DataFrame, training_phases: Dict[str, Dict]):
        """Volume de trading"""
        
        if 'Volume' not in price_data.columns:
            ax.text(0.5, 0.5, 'Pas de données de volume', 
                   ha='center', va='center', transform=ax.transAxes)
            return
        
        # Volume en barres
        ax.bar(price_data.index, price_data['Volume'], 
              color=self.colors['price'], alpha=0.6, width=0.8)
        
        # Phases d'entraînement
        self._add_training_phases_background(ax, training_phases, price_data)
        
        ax.set_title('Volume de Trading', fontweight='bold')
        ax.set_ylabel('Volume', fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Formater les nombres en notation scientifique si nécessaire
        ax.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
    
    def _plot_training_timeline(self, ax, training_phases: Dict[str, Dict], timestamps):
        """Timeline des phases d'entraînement"""
        
        # Créer une timeline horizontale
        y_pos = 0.5
        
        for phase_name, phase_info in training_phases.items():
            start_time = phase_info.get('start_time')
            end_time = phase_info.get('end_time')
            color = phase_info.get('color', self.colors.get(phase_name.lower(), 'gray'))
            
            if start_time and end_time:
                # Convertir en datetime si nécessaire
                if isinstance(start_time, str):
                    start_time = pd.to_datetime(start_time)
                if isinstance(end_time, str):
                    end_time = pd.to_datetime(end_time)
                
                # Dessiner la barre de phase
                ax.barh(y_pos, (end_time - start_time).total_seconds(), 
                       left=start_time, height=0.3, color=color, alpha=0.7,
                       label=phase_name)
                
                # Ajouter le texte de la phase
                mid_time = start_time + (end_time - start_time) / 2
                ax.text(mid_time, y_pos, phase_name, ha='center', va='center',
                       fontweight='bold', fontsize=10)
        
        ax.set_ylim(0, 1)
        ax.set_xlim(timestamps[0], timestamps[-1])
        ax.set_title('Timeline des Phases d\'Entraînement', fontweight='bold')
        ax.set_yticks([])
        ax.grid(True, alpha=0.3)
        
        # Formater l'axe des dates
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
    
    def _plot_performance_metrics(self, ax, metrics: Dict, trading_actions: List[Dict]):
        """Métriques de performance sous forme de tableau"""
        
        ax.axis('off')
        
        # Préparer les métriques
        key_metrics = [
            ('Retour Total', f"{metrics.get('total_return', 0):.2%}"),
            ('Ratio Sharpe', f"{metrics.get('sharpe_ratio', 0):.3f}"),
            ('Drawdown Max', f"{metrics.get('max_drawdown', 0):.2%}"),
            ('Nb Trades', f"{metrics.get('total_trades', 0)}"),
            ('Win Rate', f"{metrics.get('win_rate', 0):.1%}"),
            ('Volatilité', f"{metrics.get('volatility', 0):.3f}"),
        ]
        
        # Ajouter les métriques d'imitation si disponibles
        if 'imitation_accuracy' in metrics:
            key_metrics.extend([
                ('Précision Imitation', f"{metrics['imitation_accuracy']:.1%}"),
                ('Retour Optimal', f"{metrics.get('optimal_strategy_return', 0):.1%}")
            ])
        
        # Créer le tableau
        table_data = []
        colors_list = []
        
        for i, (label, value) in enumerate(key_metrics):
            table_data.append([label, value])
            # Colorier selon la performance
            if 'retour' in label.lower() or 'win' in label.lower():
                try:
                    val = float(value.replace('%', ''))
                    color = self.colors['profit'] if val > 0 else self.colors['loss']
                except:
                    color = 'lightgray'
            else:
                color = 'lightblue'
            colors_list.append(['lightgray', color])
        
        # Dessiner le tableau
        table = ax.table(cellText=table_data,
                        colLabels=['Métrique', 'Valeur'],
                        cellLoc='center',
                        loc='center',
                        cellColours=colors_list)
        
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # Style du tableau
        for i in range(len(table_data) + 1):
            for j in range(2):
                cell = table[(i, j)]
                if i == 0:  # Header
                    cell.set_text_props(weight='bold')
                    cell.set_facecolor('#4472C4')
                    cell.set_text_props(color='white')
                cell.set_edgecolor('white')
                cell.set_linewidth(2)
        
        ax.set_title('Métriques de Performance', fontweight='bold', pad=20)
    
    def _plot_trade_statistics(self, ax, trading_actions: List[Dict]):
        """Statistiques détaillées des trades"""
        
        ax.axis('off')
        
        if not trading_actions:
            ax.text(0.5, 0.5, 'Aucun trade effectué', 
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=12, style='italic')
            return
        
        # Analyser les trades
        buy_actions = [a for a in trading_actions if a['action'] == 1]
        sell_actions = [a for a in trading_actions if a['action'] == 2]
        
        # Calculer les profits/pertes
        profits = []
        trade_pairs = []
        
        # Apparier les achats et ventes pour calculer les profits
        buy_idx = 0
        for sell in sell_actions:
            if buy_idx < len(buy_actions):
                buy = buy_actions[buy_idx]
                profit_pct = ((sell['price'] - buy['price']) / buy['price']) * 100
                profit_abs = (sell['price'] - buy['price']) * min(buy['volume'], sell['volume'])
                profits.append(profit_pct)
                trade_pairs.append({
                    'buy_price': buy['price'],
                    'sell_price': sell['price'],
                    'profit_pct': profit_pct,
                    'profit_abs': profit_abs,
                    'volume': min(buy['volume'], sell['volume'])
                })
                buy_idx += 1
        
        # Statistiques
        if profits:
            avg_profit = np.mean(profits)
            win_trades = len([p for p in profits if p > 0])
            total_profit_abs = sum([t['profit_abs'] for t in trade_pairs])
        else:
            avg_profit = 0
            win_trades = 0
            total_profit_abs = 0
        
        stats_data = [
            ['Achats', f"{len(buy_actions)}"],
            ['Ventes', f"{len(sell_actions)}"],
            ['Trades Gagnants', f"{win_trades}/{len(profits) if profits else 0}"],
            ['Profit Moyen', f"{avg_profit:.2f}%"],
            ['Profit Total', f"${total_profit_abs:.2f}"],
        ]
        
        # Ajouter les meilleurs/pires trades
        if trade_pairs:
            best_trade = max(trade_pairs, key=lambda x: x['profit_pct'])
            worst_trade = min(trade_pairs, key=lambda x: x['profit_pct'])
            
            stats_data.extend([
                ['Meilleur Trade', f"{best_trade['profit_pct']:.2f}%"],
                ['Pire Trade', f"{worst_trade['profit_pct']:.2f}%"],
            ])
        
        # Créer le tableau
        colors_list = []
        for label, value in stats_data:
            if 'profit' in label.lower() or 'meilleur' in label.lower():
                try:
                    val = float(value.replace('%', '').replace('$', ''))
                    color = self.colors['profit'] if val > 0 else self.colors['loss']
                except:
                    color = 'lightgray'
            elif 'pire' in label.lower():
                color = self.colors['loss']
            else:
                color = 'lightblue'
            colors_list.append(['lightgray', color])
        
        table = ax.table(cellText=stats_data,
                        colLabels=['Statistique', 'Valeur'],
                        cellLoc='center',
                        loc='center',
                        cellColours=colors_list)
        
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.5)
        
        # Style du tableau
        for i in range(len(stats_data) + 1):
            for j in range(2):
                cell = table[(i, j)]
                if i == 0:  # Header
                    cell.set_text_props(weight='bold')
                    cell.set_facecolor('#4472C4')
                    cell.set_text_props(color='white')
                cell.set_edgecolor('white')
                cell.set_linewidth(1)
        
        ax.set_title('Statistiques des Trades', fontweight='bold', pad=10)
    
    def _add_training_phases_background(self, ax, training_phases: Dict[str, Dict], 
                                      price_data: pd.DataFrame):
        """Ajoute les zones colorées pour les phases d'entraînement"""
        
        for phase_name, phase_info in training_phases.items():
            start_time = phase_info.get('start_time')
            end_time = phase_info.get('end_time')
            color = phase_info.get('color', self.colors.get(phase_name.lower(), 'gray'))
            
            if start_time and end_time:
                # Convertir en datetime si nécessaire
                if isinstance(start_time, str):
                    start_time = pd.to_datetime(start_time)
                if isinstance(end_time, str):
                    end_time = pd.to_datetime(end_time)
                
                # Ajouter la zone colorée avec plus d'opacité
                ax.axvspan(start_time, end_time, alpha=0.3, color=color, 
                          label=f'{phase_name}', zorder=0)
                
                # Ajouter des lignes verticales plus visibles au début et à la fin
                ax.axvline(x=start_time, color=color, linestyle='-', 
                          alpha=0.9, linewidth=3, zorder=2)
                ax.axvline(x=end_time, color=color, linestyle='--', 
                          alpha=0.7, linewidth=2, zorder=2)
                
                # Ajouter un label en haut du graphique
                y_pos = ax.get_ylim()[1] * 0.95
                mid_time = start_time + (end_time - start_time) / 2
                ax.text(mid_time, y_pos, phase_name, ha='center', va='top',
                       fontweight='bold', fontsize=9, color=color,
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                                alpha=0.8, edgecolor=color))

    def _plot_optimal_actions(self, ax, optimal_actions: List[Dict]):
        """Ajoute les actions optimales d'imitation sur le graphique"""
        
        if not optimal_actions:
            return
        
        # Séparer par type d'action
        optimal_buys = [a for a in optimal_actions if a['action'] == 1]
        optimal_sells = [a for a in optimal_actions if a['action'] == 2]
        
        # Actions d'achat optimales
        if optimal_buys:
            buy_times = [a['timestamp'] for a in optimal_buys]
            buy_prices = [a['price'] for a in optimal_buys]
            
            ax.scatter(buy_times, buy_prices, color='lightgreen', 
                      s=80, alpha=0.6, marker='s', 
                      label=f'Achats optimaux ({len(optimal_buys)})', zorder=3,
                      edgecolors='darkgreen', linewidth=1)
        
        # Actions de vente optimales
        if optimal_sells:
            sell_times = [a['timestamp'] for a in optimal_sells]
            sell_prices = [a['price'] for a in optimal_sells]
            
            ax.scatter(sell_times, sell_prices, color='lightcoral', 
                      s=80, alpha=0.6, marker='s', 
                      label=f'Ventes optimales ({len(optimal_sells)})', zorder=3,
                      edgecolors='darkred', linewidth=1)
    
    def _add_profit_loss_annotations(self, ax, trading_actions: List[Dict]):
        """Ajoute des annotations pour les profits/pertes significatifs"""
        
        # Trouver les trades avec de gros profits/pertes
        buy_actions = [a for a in trading_actions if a['action'] == 1]
        sell_actions = [a for a in trading_actions if a['action'] == 2]
        
        for i, sell in enumerate(sell_actions):
            if i < len(buy_actions):
                buy = buy_actions[i]
                profit_pct = ((sell['price'] - buy['price']) / buy['price']) * 100
                
                # Annoter seulement les gros profits/pertes (>5%)
                if abs(profit_pct) > 5:
                    color = self.colors['profit'] if profit_pct > 0 else self.colors['loss']
                    annotation = f"{profit_pct:+.1f}%"
                    
                    ax.annotate(annotation, 
                              xy=(sell['timestamp'], sell['price']),
                              xytext=(10, 10), textcoords='offset points',
                              bbox=dict(boxstyle='round,pad=0.3', fc=color, alpha=0.7),
                              arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'),
                              fontsize=8, fontweight='bold')

    def _plot_phases_table(self, ax, training_phases: Dict, trading_actions: List[Dict], optimal_actions: List[Dict] = None):
        """
        Crée un tableau détaillé des phases avec dates et nombre de trades
        """
        ax.axis('off')
        ax.set_title('Détail des Phases d\'Entraînement', fontsize=12, fontweight='bold', pad=20)
        
        # Préparer les données du tableau
        table_data = []
        
        for phase_name, phase_info in training_phases.items():
            start_date = phase_info['start_time'].strftime('%d/%m/%Y')
            end_date = phase_info['end_time'].strftime('%d/%m/%Y')
            
            # Compter les trades dans cette phase
            buy_count = 0
            sell_count = 0
            
            if phase_name == 'Imitation' and optimal_actions:
                # Compter les actions optimales
                for action in optimal_actions:
                    try:
                        action_time = action['timestamp'].tz_localize(None) if hasattr(action['timestamp'], 'tz_localize') else action['timestamp']
                        phase_start = phase_info['start_time'].replace(tzinfo=None) if hasattr(phase_info['start_time'], 'replace') else phase_info['start_time']
                        phase_end = phase_info['end_time'].replace(tzinfo=None) if hasattr(phase_info['end_time'], 'replace') else phase_info['end_time']
                        
                        if phase_start <= action_time <= phase_end:
                            if action['action'] == 1:
                                buy_count += 1
                            elif action['action'] == 2:
                                sell_count += 1
                    except:
                        continue
            else:
                # Compter les trades réels
                for action in trading_actions:
                    try:
                        action_time = action['timestamp'].tz_localize(None) if hasattr(action['timestamp'], 'tz_localize') else action['timestamp']
                        phase_start = phase_info['start_time'].replace(tzinfo=None) if hasattr(phase_info['start_time'], 'replace') else phase_info['start_time']
                        phase_end = phase_info['end_time'].replace(tzinfo=None) if hasattr(phase_info['end_time'], 'replace') else phase_info['end_time']
                        
                        if phase_start <= action_time <= phase_end:
                            if action['action'] == 1:
                                buy_count += 1
                            elif action['action'] == 2:
                                sell_count += 1
                    except:
                        continue
            
            table_data.append([
                phase_name,
                start_date,
                end_date,
                str(buy_count),
                str(sell_count),
                str(buy_count + sell_count)
            ])
        
        # Créer le tableau
        headers = ['Phase', 'Date Début', 'Date Fin', 'Achats', 'Ventes', 'Total']
        
        # Couleurs alternées pour les lignes
        colors = []
        for i, (phase_name, _) in enumerate(training_phases.items()):
            if i % 2 == 0:
                colors.append(['#f0f0f0'] * 6)
            else:
                colors.append(['white'] * 6)
        
        table = ax.table(cellText=table_data,
                        colLabels=headers,
                        cellLoc='center',
                        loc='center',
                        cellColours=colors)
        
        # Style du tableau
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)
        
        # Style des en-têtes
        for i in range(len(headers)):
            table[(0, i)].set_facecolor('#4472C4')
            table[(0, i)].set_text_props(weight='bold', color='white')
            table[(0, i)].set_height(0.15)
        
        # Style des cellules
        for i in range(1, len(table_data) + 1):
            for j in range(len(headers)):
                table[(i, j)].set_height(0.1)
                if j >= 3:  # Colonnes numériques
                    table[(i, j)].set_text_props(weight='bold')


def extract_trading_data_from_backtest(backtest_results: Dict) -> Tuple[List[Dict], List[float]]:
    """
    Extrait les données de trading depuis les résultats de backtest
    
    Args:
        backtest_results: Résultats du backtest
        
    Returns:
        Tuple (trading_actions, portfolio_history)
    """
    
    trading_actions = []
    portfolio_history = backtest_results.get('portfolio_history', [])
    
    # Extraire les actions de trading
    actions_history = backtest_results.get('actions_history', [])
    prices_history = backtest_results.get('prices_history', [])
    timestamps = backtest_results.get('timestamps', [])
    
    for i, (action, price, timestamp) in enumerate(zip(actions_history, prices_history, timestamps)):
        if action != 0:  # Pas Hold
            trading_actions.append({
                'timestamp': timestamp,
                'action': action,  # 1=Buy, 2=Sell
                'price': price,
                'volume': 1.0,  # Volume simulé
                'step': i
            })
    
    return trading_actions, portfolio_history


def create_training_phases_from_data_splits(price_data: pd.DataFrame, 
                                          warmup_window: int = 20,
                                          train_ratio: float = 0.8,
                                          use_imitation: bool = False) -> Dict[str, Dict]:
    """
    Crée les phases d'entraînement basées sur les vraies périodes de données
    
    Args:
        price_data: DataFrame avec les données de prix indexées par date
        warmup_window: Nombre de jours de warmup
        train_ratio: Ratio des données pour l'entraînement (le reste pour le test)
        use_imitation: Si l'apprentissage par imitation est utilisé
        
    Returns:
        Dict des phases d'entraînement
    """
    
    phases = {}
    
    # Obtenir les timestamps correspondants
    timestamps = price_data.index
    total_days = len(timestamps)
    
    print(f"\n🔍 ANALYSE DES PHASES D'ENTRAÎNEMENT:")
    print(f"Données totales: {total_days} jours")
    print(f"Période complète: {timestamps[0].strftime('%d/%m/%Y')} → {timestamps[-1].strftime('%d/%m/%Y')}")
    print(f"Warmup: {warmup_window} jours")
    print(f"Ratio train/test: {train_ratio:.0%}/{(1-train_ratio):.0%}")
    
    # Calculer les indices de séparation basés sur la vraie structure des données
    # Les données sont divisées en train (80%) et validation (20%)
    # Nous supposons que price_data contient train + validation
    
    # Phase de warmup (début des données)
    warmup_end_idx = warmup_window
    
    # Phase d'entraînement (80% des données après warmup)
    training_data_length = total_days - warmup_window
    train_length = int(training_data_length * 0.8)  # 80% pour l'entraînement
    train_end_idx = warmup_end_idx + train_length
    
    # Phase de validation/test (20% restant)
    test_start_idx = train_end_idx
    
    print(f"\nCalcul des indices:")
    print(f"  warmup_end_idx: {warmup_end_idx} (jusqu'au {timestamps[warmup_end_idx-1].strftime('%d/%m/%Y')})")
    print(f"  train_end_idx: {train_end_idx} (jusqu'au {timestamps[min(train_end_idx-1, len(timestamps)-1)].strftime('%d/%m/%Y')})")
    print(f"  test_start_idx: {test_start_idx} (depuis le {timestamps[min(test_start_idx, len(timestamps)-1)].strftime('%d/%m/%Y')})")
    
    # Phase de warmup
    if warmup_end_idx < len(timestamps):
        phases['Warmup'] = {
            'start_time': timestamps[0],
            'end_time': timestamps[warmup_end_idx - 1],
            'color': '#95A5A6',
            'description': 'Période de warmup (initialisation des indicateurs)'
        }
        print(f"\n📍 Phase Warmup: {timestamps[0].strftime('%d/%m/%Y')} → {timestamps[warmup_end_idx-1].strftime('%d/%m/%Y')}")
    
    # Phase d'imitation (si utilisée) - au début de la période de trading
    if use_imitation and warmup_end_idx < len(timestamps):
        # L'imitation prend environ 20% de la période d'entraînement
        imitation_duration = int(train_length * 0.2)
        imitation_end_idx = warmup_end_idx + imitation_duration
        
        phases['Imitation'] = {
            'start_time': timestamps[warmup_end_idx],
            'end_time': timestamps[min(imitation_end_idx - 1, len(timestamps) - 1)],
            'color': '#E67E22',
            'description': 'Apprentissage par imitation'
        }
        print(f"📍 Phase Imitation: {timestamps[warmup_end_idx].strftime('%d/%m/%Y')} → {timestamps[min(imitation_end_idx-1, len(timestamps)-1)].strftime('%d/%m/%Y')}")
        
        # Phase d'entraînement RL (après imitation)
        phases['Entraînement'] = {
            'start_time': timestamps[min(imitation_end_idx, len(timestamps) - 1)],
            'end_time': timestamps[train_end_idx - 1],
            'color': '#3498DB',
            'description': 'Entraînement RL'
        }
        print(f"📍 Phase Entraînement: {timestamps[min(imitation_end_idx, len(timestamps)-1)].strftime('%d/%m/%Y')} → {timestamps[train_end_idx-1].strftime('%d/%m/%Y')}")
    else:
        # Phase d'entraînement (sans imitation)
        if train_end_idx < len(timestamps):
            phases['Entraînement'] = {
                'start_time': timestamps[warmup_end_idx],
                'end_time': timestamps[train_end_idx - 1],
                'color': '#3498DB',
                'description': 'Période d\'entraînement'
            }
            print(f"📍 Phase Entraînement: {timestamps[warmup_end_idx].strftime('%d/%m/%Y')} → {timestamps[train_end_idx-1].strftime('%d/%m/%Y')}")
    
    # Phase de test/validation
    if test_start_idx < len(timestamps):
        phases['Test'] = {
            'start_time': timestamps[test_start_idx],
            'end_time': timestamps[-1],
            'color': '#27AE60',
            'description': 'Période de validation/test'
        }
        print(f"📍 Phase Test: {timestamps[test_start_idx].strftime('%d/%m/%Y')} → {timestamps[-1].strftime('%d/%m/%Y')}")
    
    print(f"=" * 60)
    
    return phases


def create_training_phases_from_logs(model_dir: str, 
                                   train_start: datetime, 
                                   train_duration_minutes: int,
                                   use_imitation: bool = False) -> Dict[str, Dict]:
    """
    DEPRECATED: Utiliser create_training_phases_from_data_splits à la place
    
    Crée les phases d'entraînement basées sur les logs et la configuration
    """
    
    phases = {}
    current_time = train_start
    
    if use_imitation:
        # Phase d'imitation (environ 10% du temps total)
        imitation_duration = timedelta(minutes=train_duration_minutes * 0.1)
        phases['Imitation'] = {
            'start_time': current_time,
            'end_time': current_time + imitation_duration,
            'color': '#E67E22',
            'description': 'Apprentissage par imitation'
        }
        current_time += imitation_duration
    
    # Phase d'entraînement RL
    rl_duration = timedelta(minutes=train_duration_minutes * 0.8)
    phases['Entraînement'] = {
        'start_time': current_time,
        'end_time': current_time + rl_duration,
        'color': '#3498DB',
        'description': 'Entraînement RL'
    }
    current_time += rl_duration
    
    # Phase de test
    test_duration = timedelta(minutes=train_duration_minutes * 0.1)
    phases['Test'] = {
        'start_time': current_time,
        'end_time': current_time + test_duration,
        'color': '#27AE60',
        'description': 'Phase de test'
    }
    
    return phases