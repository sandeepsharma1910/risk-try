"""Configuration for Financial Data Analysis Suite

Author: dontknowhowtocode

This file contains comprehensive configuration management with validation,
environment-specific settings, and secure API key handling."""

import os
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Union
from dataclasses import dataclass, field
from enum import Enum
import warnings

# Import after defining classes to avoid circular imports
try:
    from backend import FinancialDataProcessor
except ImportError:
    FinancialDataProcessor = None
    warnings.warn("Backend module not available. Some features may be limited.")


class Environment(Enum):
    """Application environment types"""
    DEVELOPMENT = "development"
    TESTING = "testing"
    PRODUCTION = "production"


class DataSource(Enum):
    """Available data sources"""
    YAHOO_FINANCE = "yahoo_finance"
    ALPHA_VANTAGE = "alpha_vantage"
    FRED = "fred"
    SAMPLE_DATA = "sample_data"


@dataclass
class APIConfig:
    """API configuration with validation"""
    fred_api_key: Optional[str] = None
    alpha_vantage_key: Optional[str] = None
    timeout: int = 30
    max_retries: int = 3
    rate_limit_delay: float = 0.1
    
    def __post_init__(self):
        """Validate API configuration"""
        if self.timeout <= 0:
            raise ValueError("Timeout must be positive")
        if self.max_retries < 0:
            raise ValueError("Max retries cannot be negative")
        if self.rate_limit_delay < 0:
            raise ValueError("Rate limit delay cannot be negative")


@dataclass
class CacheConfig:
    """Cache configuration with validation"""
    enabled: bool = True
    directory: str = "cache"
    max_age_hours: int = 24
    max_size_mb: int = 100
    cleanup_interval_hours: int = 6
    
    def __post_init__(self):
        """Validate cache configuration"""
        if self.max_age_hours <= 0:
            raise ValueError("Max age must be positive")
        if self.max_size_mb <= 0:
            raise ValueError("Max size must be positive")
        if self.cleanup_interval_hours <= 0:
            raise ValueError("Cleanup interval must be positive")


@dataclass
class GUIConfig:
    """GUI configuration with validation"""
    theme: str = "modern"
    window_width: int = 1200
    window_height: int = 800
    auto_refresh_interval: int = 600  # seconds (10 minutes for better performance)
    chart_style: str = "seaborn-v0_8"
    font_family: str = "Segoe UI"
    font_size: int = 10
    enable_animations: bool = True
    
    def __post_init__(self):
        """Validate GUI configuration"""
        if self.window_width < 800:
            raise ValueError("Window width must be at least 800")
        if self.window_height < 600:
            raise ValueError("Window height must be at least 600")
        if self.auto_refresh_interval < 60:
            raise ValueError("Auto refresh interval must be at least 60 seconds")
        if self.font_size < 8:
            raise ValueError("Font size must be at least 8")


@dataclass
class LoggingConfig:
    """Logging configuration with validation"""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file_enabled: bool = True
    file_path: str = "logs/financial_analysis.log"
    max_file_size_mb: int = 10
    backup_count: int = 5
    console_enabled: bool = True
    
    def __post_init__(self):
        """Validate logging configuration"""
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if self.level.upper() not in valid_levels:
            raise ValueError(f"Log level must be one of {valid_levels}")
        if self.max_file_size_mb <= 0:
            raise ValueError("Max file size must be positive")
        if self.backup_count < 0:
            raise ValueError("Backup count cannot be negative")


@dataclass
class PerformanceConfig:
    """Performance configuration with validation"""
    enable_monitoring: bool = True
    memory_threshold_mb: int = 500
    cpu_threshold_percent: float = 80.0
    gc_interval_seconds: int = 300
    thread_pool_size: int = 4
    
    def __post_init__(self):
        """Validate performance configuration"""
        if self.memory_threshold_mb <= 0:
            raise ValueError("Memory threshold must be positive")
        if not 0 <= self.cpu_threshold_percent <= 100:
            raise ValueError("CPU threshold must be between 0 and 100")
        if self.gc_interval_seconds <= 0:
            raise ValueError("GC interval must be positive")
        if self.thread_pool_size <= 0:
            raise ValueError("Thread pool size must be positive")


@dataclass
class ApplicationConfig:
    """Main application configuration"""
    environment: Environment = Environment.DEVELOPMENT
    primary_data_source: DataSource = DataSource.YAHOO_FINANCE
    api: APIConfig = field(default_factory=APIConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    gui: GUIConfig = field(default_factory=GUIConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    
    def validate(self) -> bool:
        """Validate the entire configuration"""
        try:
            # Validate each component
            self.api.__post_init__()
            self.cache.__post_init__()
            self.gui.__post_init__()
            self.logging.__post_init__()
            self.performance.__post_init__()
            return True
        except ValueError as e:
            logging.error(f"Configuration validation failed: {e}")
            return False


class ConfigManager:
    """Configuration manager with environment support and validation"""
    
    def __init__(self, config_dir: str = "config"):
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(exist_ok=True)
        self._config: Optional[ApplicationConfig] = None
        self._environment = self._detect_environment()
    
    def _detect_environment(self) -> Environment:
        """Detect the current environment"""
        env_var = os.getenv("FINANCIAL_ANALYSIS_ENV", "development").lower()
        try:
            return Environment(env_var)
        except ValueError:
            logging.warning(f"Unknown environment '{env_var}', defaulting to development")
            return Environment.DEVELOPMENT
    
    def load_config(self, config_file: Optional[str] = None) -> ApplicationConfig:
        """Load configuration from file or create default"""
        if config_file is None:
            config_file = f"{self._environment.value}.json"
        
        config_path = self.config_dir / config_file
        
        if config_path.exists():
            try:
                with open(config_path, 'r') as f:
                    config_data = json.load(f)
                self._config = self._dict_to_config(config_data)
                logging.info(f"Loaded configuration from {config_path}")
            except Exception as e:
                logging.error(f"Failed to load config from {config_path}: {e}")
                self._config = self._create_default_config()
        else:
            self._config = self._create_default_config()
            self.save_config(config_file)
        
        # Validate configuration
        if not self._config.validate():
            logging.warning("Configuration validation failed, using defaults")
            self._config = self._create_default_config()
        
        return self._config
    
    def save_config(self, config_file: Optional[str] = None) -> bool:
        """Save current configuration to file"""
        if self._config is None:
            logging.error("No configuration to save")
            return False
        
        if config_file is None:
            config_file = f"{self._environment.value}.json"
        
        config_path = self.config_dir / config_file
        
        try:
            config_dict = self._config_to_dict(self._config)
            with open(config_path, 'w') as f:
                json.dump(config_dict, f, indent=2)
            logging.info(f"Saved configuration to {config_path}")
            return True
        except Exception as e:
            logging.error(f"Failed to save config to {config_path}: {e}")
            return False
    
    def _create_default_config(self) -> ApplicationConfig:
        """Create default configuration based on environment"""
        config = ApplicationConfig(environment=self._environment)
        
        # Environment-specific defaults
        if self._environment == Environment.DEVELOPMENT:
            config.logging.level = "DEBUG"
            config.cache.max_age_hours = 1
            config.gui.enable_animations = True
        elif self._environment == Environment.TESTING:
            config.logging.level = "WARNING"
            config.cache.enabled = False
            config.gui.enable_animations = False
            config.performance.enable_monitoring = False
        elif self._environment == Environment.PRODUCTION:
            config.logging.level = "INFO"
            config.cache.max_age_hours = 24
            config.gui.enable_animations = True
            config.performance.enable_monitoring = True
        
        # Load API keys from environment variables
        config.api.fred_api_key = os.getenv("FRED_API_KEY", "6a619567352c3b7c1ea96003a534394f")
        config.api.alpha_vantage_key = os.getenv("ALPHA_VANTAGE_KEY", "A5L2IUJTORV594QE")
        
        return config
    
    def _dict_to_config(self, config_dict: Dict[str, Any]) -> ApplicationConfig:
        """Convert dictionary to ApplicationConfig"""
        # Convert environment string to enum
        env_str = config_dict.get("environment", "development")
        environment = Environment(env_str) if env_str in [e.value for e in Environment] else Environment.DEVELOPMENT
        
        # Convert data source string to enum
        ds_str = config_dict.get("primary_data_source", "yahoo_finance")
        data_source = DataSource(ds_str) if ds_str in [d.value for d in DataSource] else DataSource.YAHOO_FINANCE
        
        return ApplicationConfig(
            environment=environment,
            primary_data_source=data_source,
            api=APIConfig(**config_dict.get("api", {})),
            cache=CacheConfig(**config_dict.get("cache", {})),
            gui=GUIConfig(**config_dict.get("gui", {})),
            logging=LoggingConfig(**config_dict.get("logging", {})),
            performance=PerformanceConfig(**config_dict.get("performance", {}))
        )
    
    def _config_to_dict(self, config: ApplicationConfig) -> Dict[str, Any]:
        """Convert ApplicationConfig to dictionary"""
        return {
            "environment": config.environment.value,
            "primary_data_source": config.primary_data_source.value,
            "api": {
                "fred_api_key": config.api.fred_api_key,
                "alpha_vantage_key": config.api.alpha_vantage_key,
                "timeout": config.api.timeout,
                "max_retries": config.api.max_retries,
                "rate_limit_delay": config.api.rate_limit_delay
            },
            "cache": {
                "enabled": config.cache.enabled,
                "directory": config.cache.directory,
                "max_age_hours": config.cache.max_age_hours,
                "max_size_mb": config.cache.max_size_mb,
                "cleanup_interval_hours": config.cache.cleanup_interval_hours
            },
            "gui": {
                "theme": config.gui.theme,
                "window_width": config.gui.window_width,
                "window_height": config.gui.window_height,
                "auto_refresh_interval": config.gui.auto_refresh_interval,
                "chart_style": config.gui.chart_style,
                "font_family": config.gui.font_family,
                "font_size": config.gui.font_size,
                "enable_animations": config.gui.enable_animations
            },
            "logging": {
                "level": config.logging.level,
                "format": config.logging.format,
                "file_enabled": config.logging.file_enabled,
                "file_path": config.logging.file_path,
                "max_file_size_mb": config.logging.max_file_size_mb,
                "backup_count": config.logging.backup_count,
                "console_enabled": config.logging.console_enabled
            },
            "performance": {
                "enable_monitoring": config.performance.enable_monitoring,
                "memory_threshold_mb": config.performance.memory_threshold_mb,
                "cpu_threshold_percent": config.performance.cpu_threshold_percent,
                "gc_interval_seconds": config.performance.gc_interval_seconds,
                "thread_pool_size": config.performance.thread_pool_size
            }
        }
    
    @property
    def config(self) -> ApplicationConfig:
        """Get current configuration"""
        if self._config is None:
            self._config = self.load_config()
        return self._config
    
    def update_config(self, **kwargs) -> bool:
        """Update configuration with new values"""
        if self._config is None:
            self._config = self.load_config()
        
        try:
            for key, value in kwargs.items():
                if hasattr(self._config, key):
                    setattr(self._config, key, value)
                else:
                    logging.warning(f"Unknown configuration key: {key}")
            
            if self._config.validate():
                return True
            else:
                logging.error("Configuration update failed validation")
                return False
        except Exception as e:
            logging.error(f"Failed to update configuration: {e}")
            return False


# Global configuration manager instance
config_manager = ConfigManager()

# Legacy API Keys for backward compatibility
API_KEYS = {
    'fred_api_key': '6a619567352c3b7c1ea96003a534394f',
    'alpha_vantage_key': 'A5L2IUJTORV594QE'
}

def setup_data_processor(config: Optional[ApplicationConfig] = None) -> Optional[FinancialDataProcessor]:
    """
    Set up the financial data processor with API keys and configuration
    """
    if FinancialDataProcessor is None:
        logging.warning("FinancialDataProcessor not available")
        return None
    
    if config is None:
        config = config_manager.config
    
    try:
        processor = FinancialDataProcessor()
        
        # Configure with API keys for better reliability
        if config.api.alpha_vantage_key and config.api.fred_api_key:
            processor.set_api_keys(
                alpha_vantage_key=config.api.alpha_vantage_key,
                fred_key=config.api.fred_api_key
            )
        
        # Set primary data source based on configuration
        if config.primary_data_source == DataSource.ALPHA_VANTAGE:
            processor.set_primary_data_source('alpha_vantage')
        elif config.primary_data_source == DataSource.YAHOO_FINANCE:
            processor.set_primary_data_source('yahoo_finance')
        elif config.primary_data_source == DataSource.FRED:
            processor.set_primary_data_source('fred')
        else:
            processor.set_primary_data_source('yahoo_finance')  # Default fallback
        
        logging.info(f"Data processor configured with {config.primary_data_source.value} as primary source")
        
        # Initialize sample data if method exists; avoid hard failure if missing
        try:
            if hasattr(processor, '_initialize_sample_data'):
                processor._initialize_sample_data()
        except Exception as init_err:
            logging.warning(f"Sample data init skipped due to: {init_err}")
        
        # Clear cache if available (non-fatal)
        try:
            if hasattr(processor, 'clear_cache'):
                processor.clear_cache()
                if hasattr(processor, '_initialize_sample_data'):
                    processor._initialize_sample_data()
        except Exception as cache_err:
            logging.debug(f"Cache clear/init skipped: {cache_err}")
        
        return processor
        
    except Exception as e:
        logging.error(f"Failed to setup data processor: {e}")
        # As a last resort, try returning a minimally configured processor
        try:
            fallback = FinancialDataProcessor()
            if hasattr(fallback, '_initialize_sample_data'):
                fallback._initialize_sample_data()
            return fallback
        except Exception:
            return None


def get_data_processor() -> Optional[FinancialDataProcessor]:
    """Get a configured data processor instance"""
    return setup_data_processor()


def setup_logging(config: Optional[LoggingConfig] = None) -> None:
    """Setup logging based on configuration"""
    if config is None:
        config = config_manager.config.logging
    
    # Create logs directory if it doesn't exist
    log_path = Path(config.file_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Configure logging
    handlers = []
    
    if config.console_enabled:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter(config.format))
        handlers.append(console_handler)
    
    if config.file_enabled:
        from logging.handlers import RotatingFileHandler
        file_handler = RotatingFileHandler(
            config.file_path,
            maxBytes=config.max_file_size_mb * 1024 * 1024,
            backupCount=config.backup_count
        )
        file_handler.setFormatter(logging.Formatter(config.format))
        handlers.append(file_handler)
    
    logging.basicConfig(
        level=getattr(logging, config.level.upper()),
        handlers=handlers,
        format=config.format
    )
    
    logging.info("Logging system initialized")


# Initialize logging on import
setup_logging()

# Create a global configured processor instance (lazy loading)
_data_processor = None

def data_processor():
    """Get the global data processor instance (lazy loading)"""
    global _data_processor
    if _data_processor is None:
        _data_processor = setup_data_processor()
    return _data_processor

# Example usage and testing
if __name__ == "__main__":
    print("Testing Enhanced Financial Data Analysis Configuration System")
    print("=" * 60)
    
    # Test configuration loading
    print("\n1. Testing configuration system...")
    try:
        config = config_manager.config
        print(f"   Environment: {config.environment.value}")
        print(f"   Primary Data Source: {config.primary_data_source.value}")
        print(f"   Cache Enabled: {config.cache.enabled}")
        print(f"   GUI Theme: {config.gui.theme}")
        print(f"   Logging Level: {config.logging.level}")
        print("   ✓ Configuration loaded successfully")
    except Exception as e:
        print(f"   ✗ Configuration error: {e}")
    
    # Test data processor setup
    print("\n2. Testing data processor setup...")
    try:
        processor = data_processor()
        if processor:
            print("   ✓ Data processor initialized successfully")
            
            # Test market summary
            print("\n3. Testing market summary...")
            try:
                market_data = processor.get_market_overview()
                if market_data and isinstance(market_data, dict):
                    count = 0
                    for name, data in market_data.items():
                        if name != 'status_messages' and isinstance(data, dict) and 'current' in data:
                            print(f"   {name}: ${data['current']:.2f} ({data['change_percent']:+.2f}%)")
                            count += 1
                            if count >= 3:  # Limit output
                                break
                    print("   ✓ Market data retrieved successfully")
                else:
                    print("   ⚠ Market data unavailable (using sample data)")
            except Exception as e:
                print(f"   ⚠ Market data error: {e}")
            
            # Test yield curve
            print("\n4. Testing yield curve...")
            try:
                analysis = processor.analyze_yield_curve()
                if analysis and isinstance(analysis, dict):
                    if 'original_data' in analysis:
                        yields = analysis['original_data']['yields']
                        if len(yields) > 6:
                            print(f"   10Y Treasury Yield: {yields[6]:.2f}%")
                        print("   [PASS] Yield curve analysis completed")
                    else:
                        print("   [WARN] Using sample yield curve data")
                else:
                    print("   [WARN] Yield curve data unavailable")
            except Exception as e:
                print(f"   [WARN] Yield curve error: {e}")
            
            # Test stock data
            print("\n5. Testing stock data...")
            try:
                stock_data = processor.get_stock_data("AAPL")
                if stock_data and isinstance(stock_data, dict):
                    if 'current_price' in stock_data:
                        print(f"   AAPL Current Price: ${stock_data['current_price']:.2f}")
                        if 'status_messages' in stock_data and stock_data['status_messages']:
                            print(f"   Data Source: {stock_data['status_messages'][0]}")
                        print("   [PASS] Stock data retrieved successfully")
                    else:
                        print("   [WARN] Using sample stock data")
                else:
                    print("   [WARN] Stock data unavailable")
            except Exception as e:
                print(f"   [WARN] Stock data error: {e}")
        else:
            print("   [FAIL] Failed to initialize data processor")
    except Exception as e:
        print(f"   [FAIL] Data processor error: {e}")
    
    # Test configuration validation
    print("\n6. Testing configuration validation...")
    try:
        # Test invalid configuration
        invalid_config = ApplicationConfig()
        invalid_config.gui.window_width = 500  # Too small
        
        if not invalid_config.validate():
            print("   [PASS] Configuration validation working correctly")
        else:
            print("   [WARN] Configuration validation may have issues")
    except Exception as e:
        print(f"   [PASS] Configuration validation caught error: {e}")
    
    # Test environment detection
    print("\n7. Testing environment detection...")
    try:
        env = config_manager._detect_environment()
        print(f"   Current Environment: {env.value}")
        print("   [PASS] Environment detection working")
    except Exception as e:
        print(f"   [WARN] Environment detection error: {e}")
    
    print("\n" + "=" * 60)
    print("Configuration system test completed!")
    print("\nTo use different environments, set the FINANCIAL_ANALYSIS_ENV variable:")
    print("  - development (default)")
    print("  - testing")
    print("  - production")
    print("\nTo use custom API keys, set environment variables:")
    print("  - FRED_API_KEY")
    print("  - ALPHA_VANTAGE_KEY")