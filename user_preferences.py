"""
User Preferences and Settings Management System
Provides persistent storage and management of user preferences for the financial analysis application.
"""

import json
import os
from pathlib import Path
from typing import Dict, Any, Optional, Union
from dataclasses import dataclass, asdict
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

@dataclass
class DisplayPreferences:
    """Display and UI preferences"""
    theme: str = "modern"  # modern, classic, dark
    chart_style: str = "seaborn"  # seaborn, ggplot, classic
    color_scheme: str = "default"  # default, colorblind, high_contrast
    font_size: int = 10
    window_width: int = 1200
    window_height: int = 800
    show_tooltips: bool = True
    auto_refresh: bool = True
    refresh_interval: int = 300  # seconds

@dataclass
class DataPreferences:
    """Data fetching and processing preferences"""
    default_stock_symbol: str = "AAPL"
    default_period: str = "1y"
    cache_enabled: bool = True
    cache_duration: int = 300  # seconds
    data_sources: Dict[str, bool] = None
    retry_attempts: int = 3
    timeout_seconds: int = 30
    
    def __post_init__(self):
        if self.data_sources is None:
            self.data_sources = {
                "yahoo_finance": True,
                "fred": True,
                "alpha_vantage": False,
                "quandl": False
            }

@dataclass
class AnalysisPreferences:
    """Analysis and modeling preferences"""
    yield_curve_model: str = "nelson_siegel"  # nelson_siegel, cubic_spline, both
    moving_average_periods: list = None
    bollinger_bands_period: int = 20
    bollinger_bands_std: float = 2.0
    risk_free_rate: float = 0.02
    confidence_level: float = 0.95
    monte_carlo_simulations: int = 10000
    
    def __post_init__(self):
        if self.moving_average_periods is None:
            self.moving_average_periods = [20, 50, 200]

@dataclass
class NotificationPreferences:
    """Notification and alert preferences"""
    enable_notifications: bool = True
    email_alerts: bool = False
    sound_alerts: bool = True
    popup_alerts: bool = True
    alert_thresholds: Dict[str, float] = None
    
    def __post_init__(self):
        if self.alert_thresholds is None:
            self.alert_thresholds = {
                "volatility_spike": 0.05,
                "yield_change": 0.01,
                "price_change": 0.10
            }

@dataclass
class UserPreferences:
    """Complete user preferences container"""
    display: DisplayPreferences = None
    data: DataPreferences = None
    analysis: AnalysisPreferences = None
    notifications: NotificationPreferences = None
    last_updated: str = None
    version: str = "1.0"
    
    def __post_init__(self):
        if self.display is None:
            self.display = DisplayPreferences()
        if self.data is None:
            self.data = DataPreferences()
        if self.analysis is None:
            self.analysis = AnalysisPreferences()
        if self.notifications is None:
            self.notifications = NotificationPreferences()
        if self.last_updated is None:
            self.last_updated = datetime.now().isoformat()

class PreferencesManager:
    """Manages user preferences with persistent storage"""
    
    def __init__(self, config_dir: Optional[str] = None):
        """Initialize preferences manager
        
        Args:
            config_dir: Directory to store preferences file. Defaults to user config directory.
        """
        if config_dir is None:
            # Use platform-appropriate config directory
            if os.name == 'nt':  # Windows
                config_dir = os.path.join(os.environ.get('APPDATA', ''), 'FinancialAnalysis')
            else:  # Unix-like
                config_dir = os.path.join(os.path.expanduser('~'), '.config', 'financial_analysis')
        
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.preferences_file = self.config_dir / 'preferences.json'
        self.backup_file = self.config_dir / 'preferences_backup.json'
        
        self._preferences = None
        self._load_preferences()
    
    def _load_preferences(self) -> None:
        """Load preferences from file"""
        try:
            if self.preferences_file.exists():
                with open(self.preferences_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # Convert nested dictionaries back to dataclasses
                display_data = data.get('display', {})
                data_data = data.get('data', {})
                analysis_data = data.get('analysis', {})
                notifications_data = data.get('notifications', {})
                
                self._preferences = UserPreferences(
                    display=DisplayPreferences(**display_data),
                    data=DataPreferences(**data_data),
                    analysis=AnalysisPreferences(**analysis_data),
                    notifications=NotificationPreferences(**notifications_data),
                    last_updated=data.get('last_updated'),
                    version=data.get('version', '1.0')
                )
                
                logger.info(f"Loaded preferences from {self.preferences_file}")
            else:
                # Create default preferences
                self._preferences = UserPreferences()
                self.save_preferences()
                logger.info("Created default preferences")
                
        except Exception as e:
            logger.error(f"Error loading preferences: {e}")
            # Try backup file
            if self.backup_file.exists():
                try:
                    with open(self.backup_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    logger.info("Loaded preferences from backup")
                except Exception as backup_error:
                    logger.error(f"Error loading backup preferences: {backup_error}")
            
            # Fall back to defaults
            if self._preferences is None:
                self._preferences = UserPreferences()
                logger.info("Using default preferences")
    
    def save_preferences(self) -> bool:
        """Save preferences to file
        
        Returns:
            bool: True if saved successfully, False otherwise
        """
        try:
            # Create backup of current preferences
            if self.preferences_file.exists():
                import shutil
                shutil.copy2(self.preferences_file, self.backup_file)
            
            # Update timestamp
            self._preferences.last_updated = datetime.now().isoformat()
            
            # Convert to dictionary
            data = asdict(self._preferences)
            
            # Save to file
            with open(self.preferences_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Saved preferences to {self.preferences_file}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving preferences: {e}")
            return False
    
    @property
    def preferences(self) -> UserPreferences:
        """Get current preferences"""
        return self._preferences
    
    def get_preference(self, category: str, key: str, default: Any = None) -> Any:
        """Get a specific preference value
        
        Args:
            category: Preference category (display, data, analysis, notifications)
            key: Preference key
            default: Default value if not found
            
        Returns:
            Preference value or default
        """
        try:
            category_prefs = getattr(self._preferences, category)
            return getattr(category_prefs, key, default)
        except (AttributeError, TypeError):
            return default
    
    def set_preference(self, category: str, key: str, value: Any) -> bool:
        """Set a specific preference value
        
        Args:
            category: Preference category
            key: Preference key
            value: New value
            
        Returns:
            bool: True if set successfully
        """
        try:
            category_prefs = getattr(self._preferences, category)
            setattr(category_prefs, key, value)
            return self.save_preferences()
        except (AttributeError, TypeError) as e:
            logger.error(f"Error setting preference {category}.{key}: {e}")
            return False
    
    def reset_to_defaults(self, category: Optional[str] = None) -> bool:
        """Reset preferences to defaults
        
        Args:
            category: Specific category to reset, or None for all
            
        Returns:
            bool: True if reset successfully
        """
        try:
            if category is None:
                # Reset all preferences
                self._preferences = UserPreferences()
            else:
                # Reset specific category
                if category == 'display':
                    self._preferences.display = DisplayPreferences()
                elif category == 'data':
                    self._preferences.data = DataPreferences()
                elif category == 'analysis':
                    self._preferences.analysis = AnalysisPreferences()
                elif category == 'notifications':
                    self._preferences.notifications = NotificationPreferences()
                else:
                    logger.error(f"Unknown preference category: {category}")
                    return False
            
            return self.save_preferences()
            
        except Exception as e:
            logger.error(f"Error resetting preferences: {e}")
            return False
    
    def export_preferences(self, file_path: Union[str, Path]) -> bool:
        """Export preferences to a file
        
        Args:
            file_path: Path to export file
            
        Returns:
            bool: True if exported successfully
        """
        try:
            data = asdict(self._preferences)
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Exported preferences to {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error exporting preferences: {e}")
            return False
    
    def import_preferences(self, file_path: Union[str, Path]) -> bool:
        """Import preferences from a file
        
        Args:
            file_path: Path to import file
            
        Returns:
            bool: True if imported successfully
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Validate and create preferences object
            display_data = data.get('display', {})
            data_data = data.get('data', {})
            analysis_data = data.get('analysis', {})
            notifications_data = data.get('notifications', {})
            
            self._preferences = UserPreferences(
                display=DisplayPreferences(**display_data),
                data=DataPreferences(**data_data),
                analysis=AnalysisPreferences(**analysis_data),
                notifications=NotificationPreferences(**notifications_data),
                version=data.get('version', '1.0')
            )
            
            success = self.save_preferences()
            if success:
                logger.info(f"Imported preferences from {file_path}")
            return success
            
        except Exception as e:
            logger.error(f"Error importing preferences: {e}")
            return False

# Global preferences manager instance
_preferences_manager = None

def get_preferences_manager() -> PreferencesManager:
    """Get global preferences manager instance"""
    global _preferences_manager
    if _preferences_manager is None:
        _preferences_manager = PreferencesManager()
    return _preferences_manager

def get_preference(category: str, key: str, default: Any = None) -> Any:
    """Convenience function to get a preference value"""
    return get_preferences_manager().get_preference(category, key, default)

def set_preference(category: str, key: str, value: Any) -> bool:
    """Convenience function to set a preference value"""
    return get_preferences_manager().set_preference(category, key, value)

# Example usage
if __name__ == "__main__":
    # Initialize preferences manager
    prefs = PreferencesManager()
    
    # Get some preferences
    theme = prefs.get_preference('display', 'theme', 'modern')
    print(f"Current theme: {theme}")
    
    # Set a preference
    prefs.set_preference('display', 'theme', 'dark')
    
    # Access full preferences object
    user_prefs = prefs.preferences
    print(f"Window size: {user_prefs.display.window_width}x{user_prefs.display.window_height}")
    
    # Export preferences
    prefs.export_preferences('my_preferences.json')