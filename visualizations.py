"""
Enhanced Financial Data Visualization Module
Provides advanced charting capabilities with interactive features and modern styling
"""

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
from matplotlib.widgets import Cursor
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
import warnings

# Suppress matplotlib warnings
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')

class FinancialVisualizer:
    """Enhanced financial data visualization with modern styling and interactive features"""
    
    def __init__(self, style_theme: str = 'modern'):
        """Initialize the visualizer with specified theme"""
        self.style_theme = style_theme
        self.setup_style()
        
        # Color palettes for different chart types
        self.color_palettes = {
            'stock': ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'],
            'yield_curve': ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D'],
            'market': ['#264653', '#2a9d8f', '#e9c46a', '#f4a261', '#e76f51'],
            'quality': ['#06d6a0', '#118ab2', '#073b4c', '#ffd166', '#f72585']
        }
        
        # Chart configurations
        self.chart_configs = {
            'dpi': 100,
            'figsize': (12, 8),
            'grid_alpha': 0.3,
            'line_width': 2.5,
            'marker_size': 8,
            'title_size': 14,
            'label_size': 11,
            'tick_size': 9
        }
    
    def setup_style(self):
        """Setup matplotlib style for enhanced visuals"""
        plt.style.use('default')  # Reset to default first
        
        # Modern styling parameters
        style_params = {
            'figure.facecolor': '#ffffff',
            'axes.facecolor': '#fafafa',
            'axes.edgecolor': '#cccccc',
            'axes.linewidth': 1.2,
            'axes.grid': True,
            'grid.color': '#e0e0e0',
            'grid.linewidth': 0.8,
            'grid.alpha': 0.7,
            'font.family': 'sans-serif',
            'font.sans-serif': ['Arial', 'DejaVu Sans', 'Liberation Sans'],
            'font.size': 10,
            'axes.titlesize': 14,
            'axes.labelsize': 11,
            'xtick.labelsize': 9,
            'ytick.labelsize': 9,
            'legend.fontsize': 10,
            'legend.frameon': True,
            'legend.fancybox': True,
            'legend.shadow': True,
            'legend.framealpha': 0.9,
            'lines.linewidth': 2,
            'lines.markersize': 6,
            'patch.linewidth': 0.5,
            'patch.facecolor': '#348ABD',
            'patch.edgecolor': '#eeeeee',
            'patch.antialiased': True,
            'axes.spines.left': True,
            'axes.spines.bottom': True,
            'axes.spines.top': False,
            'axes.spines.right': False
        }
        
        plt.rcParams.update(style_params)
    
    def create_enhanced_stock_chart(self, stock_data: Dict, symbol: str, 
                                  chart_type: str = 'candlestick') -> plt.Figure:
        """Create enhanced stock price chart with multiple visualization options"""
        fig, axes = plt.subplots(2, 1, figsize=(14, 10), 
                                gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.1})
        
        data = stock_data['data']
        if data.empty:
            axes[0].text(0.5, 0.5, 'No data available', ha='center', va='center',
                        transform=axes[0].transAxes, fontsize=16)
            return fig
        
        # Main price chart
        ax_price = axes[0]
        
        if chart_type == 'candlestick' and all(col in data.columns for col in ['Open', 'High', 'Low', 'Close']):
            self._plot_candlestick(ax_price, data)
        else:
            # Line chart with enhanced styling
            ax_price.plot(data.index, data['Close'], 
                         color=self.color_palettes['stock'][0], 
                         linewidth=2.5, label='Close Price', alpha=0.9)
        
        # Add moving averages with enhanced styling
        if 'SMA_20' in data.columns:
            ax_price.plot(data.index, data['SMA_20'], 
                         color=self.color_palettes['stock'][1], 
                         linewidth=2, label='SMA 20', alpha=0.8, linestyle='--')
        
        if 'SMA_50' in data.columns:
            ax_price.plot(data.index, data['SMA_50'], 
                         color=self.color_palettes['stock'][2], 
                         linewidth=2, label='SMA 50', alpha=0.8, linestyle='-.')
        
        # Add Bollinger Bands if available
        if all(col in data.columns for col in ['BB_Upper', 'BB_Lower']):
            ax_price.fill_between(data.index, data['BB_Upper'], data['BB_Lower'],
                                 alpha=0.2, color=self.color_palettes['stock'][3],
                                 label='Bollinger Bands')
        
        # Enhanced title and labels
        ax_price.set_title(f'{symbol} Stock Analysis - {chart_type.title()} Chart', 
                          fontsize=16, fontweight='bold', pad=20)
        ax_price.set_ylabel('Price ($)', fontsize=12, fontweight='bold')
        ax_price.legend(loc='upper left', framealpha=0.9)
        ax_price.grid(True, alpha=0.3, linestyle='--')
        
        # Volume chart
        ax_volume = axes[1]
        if 'Volume' in data.columns:
            colors = ['red' if close < open_price else 'green' 
                     for close, open_price in zip(data['Close'], data['Open'])]
            ax_volume.bar(data.index, data['Volume'], color=colors, alpha=0.6, width=0.8)
            ax_volume.set_ylabel('Volume', fontsize=11, fontweight='bold')
            ax_volume.set_xlabel('Date', fontsize=11, fontweight='bold')
        
        # Format x-axis
        for ax in axes:
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # Add performance metrics annotation
        self._add_performance_metrics(ax_price, stock_data)
        
        plt.tight_layout()
        return fig
    
    def _plot_candlestick(self, ax, data):
        """Plot candlestick chart"""
        for i, (date, row) in enumerate(data.iterrows()):
            open_price, high, low, close = row['Open'], row['High'], row['Low'], row['Close']
            
            # Determine color
            color = 'green' if close >= open_price else 'red'
            alpha = 0.8
            
            # Draw the high-low line
            ax.plot([date, date], [low, high], color='black', linewidth=1, alpha=0.8)
            
            # Draw the open-close rectangle
            height = abs(close - open_price)
            bottom = min(open_price, close)
            
            rect = Rectangle((mdates.date2num(date) - 0.3, bottom), 0.6, height,
                           facecolor=color, alpha=alpha, edgecolor='black', linewidth=0.5)
            ax.add_patch(rect)
    
    def _add_performance_metrics(self, ax, stock_data):
        """Add performance metrics annotation to the chart"""
        if 'current_price' in stock_data and 'price_change' in stock_data:
            current_price = stock_data['current_price']
            price_change = stock_data['price_change']
            change_percent = (price_change / current_price) * 100 if current_price != 0 else 0
            
            # Create annotation box
            metrics_text = f"Current: ${current_price:.2f}\n"
            metrics_text += f"Change: ${price_change:+.2f} ({change_percent:+.2f}%)"
            
            color = 'green' if price_change >= 0 else 'red'
            
            ax.annotate(metrics_text, xy=(0.02, 0.98), xycoords='axes fraction',
                       bbox=dict(boxstyle="round,pad=0.5", facecolor=color, alpha=0.2),
                       fontsize=10, verticalalignment='top', fontweight='bold')
    
    def create_enhanced_yield_curve_chart(self, analysis: Dict) -> plt.Figure:
        """Create enhanced yield curve visualization with multiple models and analysis"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # Main yield curve comparison (top-left)
        self._plot_yield_curve_comparison(ax1, analysis)
        
        # Residuals analysis (top-right)
        self._plot_model_residuals(ax2, analysis)
        
        # Parameter evolution (bottom-left)
        self._plot_nelson_siegel_parameters(ax3, analysis)
        
        # Curve shape analysis (bottom-right)
        self._plot_curve_shape_analysis(ax4, analysis)
        
        plt.suptitle('Comprehensive Yield Curve Analysis', fontsize=18, fontweight='bold', y=0.98)
        plt.tight_layout()
        return fig
    
    def _plot_yield_curve_comparison(self, ax, analysis):
        """Plot yield curve model comparison"""
        orig = analysis['original_data']
        
        # Original data points with enhanced styling
        ax.scatter(orig['maturities'], orig['yields'], 
                  color='darkred', s=100, label='Actual Yields', zorder=5, 
                  alpha=0.9, edgecolors='black', linewidth=1.5)
        
        # Nelson-Siegel curve
        ns = analysis['nelson_siegel']['curve']
        ax.plot(ns['maturities'], ns['yields'], 
               label=f"Nelson-Siegel (RMSE: {analysis['nelson_siegel']['rmse']:.4f})", 
               linewidth=3, color=self.color_palettes['yield_curve'][0], alpha=0.8)
        
        # Cubic Spline curve
        spline = analysis['cubic_spline']['curve']
        ax.plot(spline['maturities'], spline['yields'], 
               label=f"Cubic Spline (RMSE: {analysis['cubic_spline']['rmse']:.4f})", 
               linewidth=2.5, color=self.color_palettes['yield_curve'][1], 
               linestyle='--', alpha=0.8)
        
        # Add confidence bands if available
        if 'confidence_bands' in analysis:
            bands = analysis['confidence_bands']
            ax.fill_between(bands['maturities'], bands['lower'], bands['upper'],
                           alpha=0.2, color=self.color_palettes['yield_curve'][0], 
                           label='95% Confidence')
        
        ax.set_title('Yield Curve Model Comparison', fontsize=14, fontweight='bold')
        ax.set_xlabel('Maturity (Years)', fontsize=11)
        ax.set_ylabel('Yield (%)', fontsize=11)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        # Add curve shape annotation
        self._add_curve_shape_annotation(ax, orig)
    
    def _plot_model_residuals(self, ax, analysis):
        """Plot model residuals for comparison"""
        orig = analysis['original_data']
        ns_curve = analysis['nelson_siegel']['curve']
        spline_curve = analysis['cubic_spline']['curve']
        
        # Calculate residuals
        ns_residuals = np.array(orig['yields']) - np.interp(orig['maturities'], 
                                                           ns_curve['maturities'], 
                                                           ns_curve['yields'])
        spline_residuals = np.array(orig['yields']) - np.interp(orig['maturities'], 
                                                               spline_curve['maturities'], 
                                                               spline_curve['yields'])
        
        # Plot residuals
        ax.scatter(orig['maturities'], ns_residuals, 
                  color=self.color_palettes['yield_curve'][0], 
                  label='Nelson-Siegel Residuals', alpha=0.7, s=60)
        ax.scatter(orig['maturities'], spline_residuals, 
                  color=self.color_palettes['yield_curve'][1], 
                  label='Cubic Spline Residuals', alpha=0.7, s=60, marker='^')
        
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        ax.set_title('Model Residuals Analysis', fontsize=14, fontweight='bold')
        ax.set_xlabel('Maturity (Years)', fontsize=11)
        ax.set_ylabel('Residual (%)', fontsize=11)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_nelson_siegel_parameters(self, ax, analysis):
        """Plot Nelson-Siegel parameter interpretation"""
        ns_params = analysis['nelson_siegel']['parameters']
        
        # Handle different parameter naming conventions
        lambda_val = ns_params.get('lambda', ns_params.get('tau', 0.5))
        
        params = ['β₀ (Level)', 'β₁ (Slope)', 'β₂ (Curvature)', 'λ (Decay)']
        values = [ns_params['beta0'], ns_params['beta1'], ns_params['beta2'], lambda_val]
        colors = self.color_palettes['yield_curve']
        
        bars = ax.bar(params, values, color=colors, alpha=0.8, edgecolor='black', linewidth=1)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01 if height >= 0 else height - 0.01,
                   f'{value:.3f}', ha='center', va='bottom' if height >= 0 else 'top', 
                   fontweight='bold')
        
        ax.set_title('Nelson-Siegel Parameters', fontsize=14, fontweight='bold')
        ax.set_ylabel('Parameter Value', fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    def _plot_curve_shape_analysis(self, ax, analysis):
        """Plot curve shape analysis and economic indicators"""
        orig = analysis['original_data']
        
        if len(orig['yields']) < 3:
            ax.text(0.5, 0.5, 'Insufficient data for shape analysis', 
                   ha='center', va='center', transform=ax.transAxes)
            return
        
        # Calculate slope and curvature metrics
        short_yield = orig['yields'][0]
        medium_yield = orig['yields'][len(orig['yields'])//2] if len(orig['yields']) > 2 else orig['yields'][1]
        long_yield = orig['yields'][-1]
        
        slope_2_10 = long_yield - short_yield
        curvature = 2 * medium_yield - short_yield - long_yield
        
        # Create shape indicators
        indicators = ['2Y-10Y Spread', 'Curvature', 'Level (10Y)']
        values = [slope_2_10, curvature, long_yield]
        colors = ['red' if v < 0 else 'green' for v in values]
        
        bars = ax.bar(indicators, values, color=colors, alpha=0.7, edgecolor='black', linewidth=1)
        
        # Add value labels
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01 if height >= 0 else height - 0.01,
                   f'{value:.2f}%', ha='center', va='bottom' if height >= 0 else 'top', 
                   fontweight='bold')
        
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        ax.set_title('Yield Curve Shape Indicators', fontsize=14, fontweight='bold')
        ax.set_ylabel('Basis Points (%)', fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
    
    def _add_curve_shape_annotation(self, ax, orig):
        """Add curve shape annotation"""
        if len(orig['yields']) >= 2:
            short_yield = orig['yields'][0]
            long_yield = orig['yields'][-1]
            
            if long_yield > short_yield + 0.5:
                shape = "Normal (Upward Sloping)"
                color = "green"
            elif abs(long_yield - short_yield) <= 0.5:
                shape = "Flat"
                color = "orange"
            else:
                shape = "Inverted (Downward Sloping)"
                color = "red"
            
            ax.annotate(f'Shape: {shape}', 
                       xy=(0.02, 0.98), xycoords='axes fraction',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.3),
                       fontsize=10, verticalalignment='top', fontweight='bold')
    
    def create_market_overview_dashboard(self, market_data: Dict) -> plt.Figure:
        """Create comprehensive market overview dashboard"""
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # Market indices performance (top row)
        ax1 = fig.add_subplot(gs[0, :2])
        self._plot_market_performance(ax1, market_data)
        
        # Market sentiment gauge (top right)
        ax2 = fig.add_subplot(gs[0, 2])
        self._plot_market_sentiment_gauge(ax2, market_data)
        
        # Sector performance heatmap (middle row)
        ax3 = fig.add_subplot(gs[1, :])
        self._plot_sector_heatmap(ax3, market_data)
        
        # Volume analysis (bottom left)
        ax4 = fig.add_subplot(gs[2, 0])
        self._plot_volume_analysis(ax4, market_data)
        
        # Volatility indicators (bottom middle)
        ax5 = fig.add_subplot(gs[2, 1])
        self._plot_volatility_indicators(ax5, market_data)
        
        # Market breadth (bottom right)
        ax6 = fig.add_subplot(gs[2, 2])
        self._plot_market_breadth(ax6, market_data)
        
        plt.suptitle('Market Overview Dashboard', fontsize=18, fontweight='bold', y=0.98)
        return fig
    
    def _plot_market_performance(self, ax, market_data):
        """Plot market indices performance"""
        indices = []
        prices = []
        changes = []
        
        for name, data in market_data.items():
            if name != 'status_messages' and isinstance(data, dict) and 'current' in data:
                indices.append(name)
                prices.append(data['current'])
                changes.append(data['change_percent'])
        
        if not indices:
            ax.text(0.5, 0.5, 'No market data available', ha='center', va='center')
            return
        
        # Create bar chart with color coding
        colors = ['green' if change >= 0 else 'red' for change in changes]
        bars = ax.bar(indices, changes, color=colors, alpha=0.7, edgecolor='black', linewidth=1)
        
        # Add value labels
        for bar, change in zip(bars, changes):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01 if height >= 0 else height - 0.01,
                   f'{change:+.2f}%', ha='center', va='bottom' if height >= 0 else 'top', 
                   fontweight='bold', fontsize=10)
        
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        ax.set_title('Market Indices Performance', fontsize=14, fontweight='bold')
        ax.set_ylabel('Change (%)', fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    def _plot_market_sentiment_gauge(self, ax, market_data):
        """Plot market sentiment gauge"""
        # Calculate overall market sentiment
        changes = []
        for name, data in market_data.items():
            if name != 'status_messages' and isinstance(data, dict) and 'change_percent' in data:
                changes.append(data['change_percent'])
        
        if not changes:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center')
            return
        
        avg_change = np.mean(changes)
        
        # Create gauge visualization
        theta = np.linspace(0, np.pi, 100)
        r = 1
        
        # Background semicircle
        ax.fill_between(theta, 0, r, alpha=0.3, color='lightgray')
        
        # Sentiment zones
        ax.fill_between(theta[:33], 0, r, alpha=0.5, color='red', label='Bearish')
        ax.fill_between(theta[33:66], 0, r, alpha=0.5, color='yellow', label='Neutral')
        ax.fill_between(theta[66:], 0, r, alpha=0.5, color='green', label='Bullish')
        
        # Needle position based on sentiment
        needle_angle = np.pi * (0.5 + avg_change / 10)  # Scale to 0-π range
        needle_angle = max(0, min(np.pi, needle_angle))
        
        ax.arrow(0, 0, 0.8 * np.cos(needle_angle), 0.8 * np.sin(needle_angle),
                head_width=0.1, head_length=0.1, fc='black', ec='black', linewidth=3)
        
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-0.2, 1.2)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(f'Market Sentiment\n{avg_change:+.2f}%', fontsize=12, fontweight='bold')
    
    def _plot_sector_heatmap(self, ax, market_data):
        """Plot sector performance heatmap (simulated data)"""
        # Simulate sector data
        sectors = ['Technology', 'Healthcare', 'Financials', 'Energy', 'Consumer', 'Industrials']
        performance = np.random.normal(0, 2, len(sectors))  # Simulated performance
        
        # Create heatmap data
        data = performance.reshape(2, 3)
        sector_labels = np.array(sectors).reshape(2, 3)
        
        # Create heatmap
        im = ax.imshow(data, cmap='RdYlGn', aspect='auto', vmin=-5, vmax=5)
        
        # Add sector labels
        for i in range(2):
            for j in range(3):
                text = ax.text(j, i, f'{sector_labels[i, j]}\n{data[i, j]:.1f}%',
                             ha="center", va="center", color="black", fontweight='bold')
        
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title('Sector Performance Heatmap', fontsize=14, fontweight='bold')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.1, shrink=0.8)
        cbar.set_label('Performance (%)', fontsize=10)
    
    def _plot_volume_analysis(self, ax, market_data):
        """Plot volume analysis"""
        # Simulate volume data
        dates = pd.date_range(end=datetime.now(), periods=20, freq='D')
        volumes = np.random.lognormal(15, 0.5, 20)
        
        ax.bar(dates, volumes, color=self.color_palettes['market'][1], alpha=0.7)
        ax.set_title('Trading Volume', fontsize=12, fontweight='bold')
        ax.set_ylabel('Volume (M)', fontsize=10)
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3)
    
    def _plot_volatility_indicators(self, ax, market_data):
        """Plot volatility indicators"""
        # Simulate VIX-like data
        dates = pd.date_range(end=datetime.now(), periods=30, freq='D')
        vix = 20 + np.random.normal(0, 5, 30)
        vix = np.maximum(vix, 10)  # Keep realistic
        
        ax.plot(dates, vix, color=self.color_palettes['market'][3], linewidth=2)
        ax.fill_between(dates, vix, alpha=0.3, color=self.color_palettes['market'][3])
        ax.axhline(y=20, color='orange', linestyle='--', alpha=0.7, label='Normal Level')
        ax.axhline(y=30, color='red', linestyle='--', alpha=0.7, label='High Volatility')
        
        ax.set_title('Volatility Index', fontsize=12, fontweight='bold')
        ax.set_ylabel('VIX Level', fontsize=10)
        ax.legend(fontsize=8)
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3)
    
    def _plot_market_breadth(self, ax, market_data):
        """Plot market breadth indicators"""
        # Simulate advance/decline data
        categories = ['Advancing', 'Declining', 'Unchanged']
        values = [60, 35, 5]  # Percentages
        colors = ['green', 'red', 'gray']
        
        wedges, texts, autotexts = ax.pie(values, labels=categories, colors=colors, 
                                         autopct='%1.1f%%', startangle=90)
        
        ax.set_title('Market Breadth', fontsize=12, fontweight='bold')
        
        # Enhance text
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
    
    def create_data_quality_visualization(self, quality_data: Dict) -> plt.Figure:
        """Create comprehensive data quality visualization"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
        
        # Quality metrics overview
        self._plot_quality_metrics(ax1, quality_data)
        
        # Completeness timeline
        self._plot_completeness_timeline(ax2, quality_data)
        
        # Outlier distribution
        self._plot_outlier_analysis(ax3, quality_data)
        
        # Data accuracy trends
        self._plot_accuracy_trends(ax4, quality_data)
        
        plt.suptitle('Data Quality Assessment Dashboard', fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        return fig
    
    def _plot_quality_metrics(self, ax, quality_data):
        """Plot overall quality metrics"""
        metrics = ['Completeness', 'Accuracy', 'Consistency', 'Timeliness']
        scores = [
            quality_data.get('completeness', 95),
            quality_data.get('accuracy_score', 90),
            85,  # Simulated
            92   # Simulated
        ]
        
        colors = [self.color_palettes['quality'][i] for i in range(len(metrics))]
        bars = ax.bar(metrics, scores, color=colors, alpha=0.8, edgecolor='black', linewidth=1)
        
        # Add score labels
        for bar, score in zip(bars, scores):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                   f'{score:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        ax.set_ylim(0, 100)
        ax.set_title('Data Quality Metrics', fontsize=14, fontweight='bold')
        ax.set_ylabel('Quality Score (%)', fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    def _plot_completeness_timeline(self, ax, quality_data):
        """Plot data completeness over time"""
        # Simulate completeness timeline
        dates = pd.date_range(end=datetime.now(), periods=30, freq='D')
        completeness = 95 + np.random.normal(0, 3, 30)
        completeness = np.clip(completeness, 80, 100)
        
        ax.plot(dates, completeness, color=self.color_palettes['quality'][1], 
               linewidth=2, marker='o', markersize=4)
        ax.fill_between(dates, completeness, alpha=0.3, color=self.color_palettes['quality'][1])
        
        ax.axhline(y=95, color='green', linestyle='--', alpha=0.7, label='Target (95%)')
        ax.axhline(y=90, color='orange', linestyle='--', alpha=0.7, label='Warning (90%)')
        
        ax.set_title('Data Completeness Timeline', fontsize=14, fontweight='bold')
        ax.set_ylabel('Completeness (%)', fontsize=11)
        ax.legend()
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3)
    
    def _plot_outlier_analysis(self, ax, quality_data):
        """Plot outlier analysis"""
        outlier_count = quality_data.get('outliers', 5)
        total_records = quality_data.get('total_records', 1000)
        normal_count = total_records - outlier_count
        
        categories = ['Normal Data', 'Outliers']
        values = [normal_count, outlier_count]
        colors = ['lightblue', 'red']
        
        wedges, texts, autotexts = ax.pie(values, labels=categories, colors=colors, 
                                         autopct='%1.1f%%', startangle=90)
        
        ax.set_title(f'Outlier Detection\n({outlier_count} outliers found)', 
                    fontsize=14, fontweight='bold')
        
        # Enhance text
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
    
    def _plot_accuracy_trends(self, ax, quality_data):
        """Plot data accuracy trends"""
        # Simulate accuracy trends
        categories = ['Price Data', 'Volume Data', 'Technical Indicators', 'Market Data']
        accuracy_scores = [98, 95, 92, 96]
        
        bars = ax.barh(categories, accuracy_scores, 
                      color=self.color_palettes['quality'], alpha=0.8)
        
        # Add score labels
        for bar, score in zip(bars, accuracy_scores):
            width = bar.get_width()
            ax.text(width + 0.5, bar.get_y() + bar.get_height()/2,
                   f'{score}%', ha='left', va='center', fontweight='bold')
        
        ax.set_xlim(0, 100)
        ax.set_title('Data Accuracy by Category', fontsize=14, fontweight='bold')
        ax.set_xlabel('Accuracy Score (%)', fontsize=11)
        ax.grid(True, alpha=0.3, axis='x')
    
    def save_chart(self, fig: plt.Figure, filename: str, dpi: int = 300):
        """Save chart with high quality settings"""
        fig.savefig(filename, dpi=dpi, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
    
    def apply_interactive_features(self, fig: plt.Figure, ax: plt.Axes):
        """Add interactive features to charts"""
        # Add cursor for precise value reading
        cursor = Cursor(ax, useblit=True, color='red', linewidth=1)
        
        # Add zoom and pan capabilities (already available in matplotlib)
        # Users can use toolbar for zoom/pan
        
        return cursor

# Utility functions for enhanced visualizations
def create_custom_colormap(colors: List[str], name: str = 'custom'):
    """Create custom colormap from list of colors"""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, colors)

def add_watermark(ax: plt.Axes, text: str = 'Financial Analysis Suite'):
    """Add watermark to chart"""
    ax.text(0.99, 0.01, text, transform=ax.transAxes, 
           fontsize=8, alpha=0.3, ha='right', va='bottom',
           bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.5))

def format_currency_axis(ax: plt.Axes, axis: str = 'y'):
    """Format axis to display currency values"""
    if axis == 'y':
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    else:
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

def format_percentage_axis(ax: plt.Axes, axis: str = 'y'):
    """Format axis to display percentage values"""
    if axis == 'y':
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.1f}%'))
    else:
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.1f}%'))