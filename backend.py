"""
Financial Data Analysis Backend
Handles data fetching, processing, and yield curve modeling with enhanced performance and reliability
"""

import yfinance as yf
import pandas as pd
import numpy as np
from scipy.optimize import minimize
from scipy.interpolate import CubicSpline
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import requests
import json
import time
import warnings
import logging
import hashlib
import pickle
import os
from functools import wraps, lru_cache
from typing import Dict, List, Optional, Tuple, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from dataclasses import dataclass
from enum import Enum

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('financial_app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class DataSource(Enum):
    """Enumeration of available data sources"""
    YFINANCE = "yfinance"
    ALPHA_VANTAGE = "alpha_vantage"
    FRED = "fred"
    MOCK_DATA = "mock_data"

@dataclass
class CacheConfig:
    """Configuration for data caching"""
    enabled: bool = True
    cache_dir: str = "cache"
    max_age_minutes: int = 30
    max_size_mb: int = 100

@dataclass
class PerformanceMetrics:
    """Performance tracking metrics"""
    request_count: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    total_request_time: float = 0.0
    average_request_time: float = 0.0

class DataCache:
    """Enhanced caching system for financial data"""
    
    def __init__(self, config: CacheConfig):
        self.config = config
        self.cache_dir = config.cache_dir
        self.lock = threading.Lock()
        
        if config.enabled:
            os.makedirs(self.cache_dir, exist_ok=True)
            self._cleanup_old_cache()
    
    def _get_cache_key(self, *args, **kwargs) -> str:
        """Generate a unique cache key from arguments"""
        key_data = str(args) + str(sorted(kwargs.items()))
        return hashlib.md5(key_data.encode()).hexdigest()
    
    def _get_cache_path(self, cache_key: str) -> str:
        """Get the file path for a cache key"""
        return os.path.join(self.cache_dir, f"{cache_key}.pkl")
    
    def get(self, cache_key: str) -> Optional[Any]:
        """Retrieve data from cache"""
        if not self.config.enabled:
            return None
        
        cache_path = self._get_cache_path(cache_key)
        
        try:
            if os.path.exists(cache_path):
                # Check if cache is still valid
                cache_age = time.time() - os.path.getmtime(cache_path)
                if cache_age < self.config.max_age_minutes * 60:
                    with open(cache_path, 'rb') as f:
                        return pickle.load(f)
                else:
                    # Cache expired, remove it
                    os.remove(cache_path)
        except Exception as e:
            logger.warning(f"Error reading cache: {e}")
        
        return None
    
    def set(self, cache_key: str, data: Any) -> None:
        """Store data in cache"""
        if not self.config.enabled:
            return
        
        cache_path = self._get_cache_path(cache_key)
        
        try:
            with self.lock:
                with open(cache_path, 'wb') as f:
                    pickle.dump(data, f)
        except Exception as e:
            logger.warning(f"Error writing cache: {e}")
    
    def _cleanup_old_cache(self) -> None:
        """Remove old cache files"""
        try:
            current_time = time.time()
            max_age_seconds = self.config.max_age_minutes * 60
            
            for filename in os.listdir(self.cache_dir):
                if filename.endswith('.pkl'):
                    file_path = os.path.join(self.cache_dir, filename)
                    if current_time - os.path.getmtime(file_path) > max_age_seconds:
                        os.remove(file_path)
        except Exception as e:
            logger.warning(f"Error cleaning cache: {e}")

def performance_monitor(func):
    """Decorator to monitor function performance"""
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        start_time = time.time()
        try:
            result = func(self, *args, **kwargs)
            self.metrics.request_count += 1
            execution_time = time.time() - start_time
            self.metrics.total_request_time += execution_time
            self.metrics.average_request_time = self.metrics.total_request_time / self.metrics.request_count
            logger.debug(f"{func.__name__} executed in {execution_time:.3f}s")
            return result
        except Exception as e:
            logger.error(f"Error in {func.__name__}: {e}")
            raise
    return wrapper

def cached_method(cache_key_func=None):
    """Decorator for caching method results"""
    def decorator(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            if hasattr(self, 'cache') and self.cache.config.enabled:
                # Generate cache key
                if cache_key_func:
                    cache_key = cache_key_func(self, *args, **kwargs)
                else:
                    cache_key = self.cache._get_cache_key(func.__name__, *args, **kwargs)
                
                # Try to get from cache
                cached_result = self.cache.get(cache_key)
                if cached_result is not None:
                    self.metrics.cache_hits += 1
                    logger.debug(f"Cache hit for {func.__name__}")
                    return cached_result
                
                # Cache miss, execute function
                self.metrics.cache_misses += 1
                result = func(self, *args, **kwargs)
                
                # Store in cache
                self.cache.set(cache_key, result)
                logger.debug(f"Cache miss for {func.__name__}, result cached")
                return result
            else:
                return func(self, *args, **kwargs)
        return wrapper
    return decorator


def retry_with_backoff(max_retries=3, base_delay=1, max_delay=10, backoff_factor=2):
    """
    Decorator for retrying network requests with exponential backoff
    
    Args:
        max_retries: Maximum number of retry attempts
        base_delay: Initial delay between retries in seconds
        max_delay: Maximum delay between retries in seconds
        backoff_factor: Multiplier for delay after each retry
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except (requests.exceptions.RequestException, 
                        requests.exceptions.Timeout,
                        requests.exceptions.ConnectionError,
                        requests.exceptions.HTTPError) as e:
                    last_exception = e
                    
                    if attempt == max_retries:
                        # Last attempt failed, raise the exception
                        break
                    
                    # Calculate delay with exponential backoff
                    delay = min(base_delay * (backoff_factor ** attempt), max_delay)
                    print(f"Network request failed (attempt {attempt + 1}/{max_retries + 1}), retrying in {delay:.1f}s...")
                    time.sleep(delay)
                except Exception as e:
                    # Non-network exceptions should not be retried
                    last_exception = e
                    break
            
            # If we get here, all retries failed
            raise last_exception
        return wrapper
    return decorator


class FinancialDataProcessor:
    """Enhanced main class for financial data processing and analysis"""
    
    def __init__(self, cache_config: Optional[CacheConfig] = None):
        # Initialize caching system
        self.cache_config = cache_config or CacheConfig()
        self.cache = DataCache(self.cache_config)
        self.metrics = PerformanceMetrics()
        
        # Thread pool for concurrent data fetching
        self.executor = ThreadPoolExecutor(max_workers=4)
        
        # Treasury symbols for different maturities (actual Yahoo Finance symbols)
        self.treasury_symbols = {
            '1M': '^IRX',     # 1-month (using 3M as proxy)
            '3M': '^IRX',     # 3-month Treasury Bill
            '6M': '^IRX',     # 6-month (closest available)
            '1Y': '^TNX',     # 1-year (using 10Y as proxy)
            '2Y': '^TNX',     # 2-year (using 10Y as proxy)
            '3Y': '^TNX',     # 3-year (using 10Y as proxy)
            '5Y': '^FVX',     # 5-year Treasury Note
            '7Y': '^TNX',     # 7-year (using 10Y as proxy)
            '10Y': '^TNX',    # 10-year Treasury Note
            '20Y': '^TYX',    # 20-year (using 30Y as proxy)
            '30Y': '^TYX'     # 30-year Treasury Bond
        }
        
        # FRED symbols for more accurate treasury data (when FRED API is available)
        self.fred_treasury_symbols = {
            '1M': 'DGS1MO',   # 1-Month Treasury Constant Maturity Rate
            '3M': 'DGS3MO',   # 3-Month Treasury Constant Maturity Rate
            '6M': 'DGS6MO',   # 6-Month Treasury Constant Maturity Rate
            '1Y': 'DGS1',     # 1-Year Treasury Constant Maturity Rate
            '2Y': 'DGS2',     # 2-Year Treasury Constant Maturity Rate
            '3Y': 'DGS3',     # 3-Year Treasury Constant Maturity Rate
            '5Y': 'DGS5',     # 5-Year Treasury Constant Maturity Rate
            '7Y': 'DGS7',     # 7-Year Treasury Constant Maturity Rate
            '10Y': 'DGS10',   # 10-Year Treasury Constant Maturity Rate
            '20Y': 'DGS20',   # 20-Year Treasury Constant Maturity Rate
            '30Y': 'DGS30'    # 30-Year Treasury Constant Maturity Rate
        }
        
        # Initialize sample data placeholders (will be populated later)
        self.sample_yields = None
        self.sample_stock_data = None
        self.sample_market_data = None
        
        self.maturities = np.array([1/12, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])
        
        # Alternative data source configurations
        self.data_sources = {
            'primary': DataSource.YFINANCE.value,
            'fallback': DataSource.MOCK_DATA.value,
            'alpha_vantage_key': None,  # Users can set their API key
            'fred_api_key': None        # Users can set their FRED API key
        }
        
        logger.info("FinancialDataProcessor initialized with enhanced features")
    
    def _initialize_sample_data(self):
        """Initialize sample data after class methods are available"""
        try:
            self.sample_yields = self.generate_realistic_yield_data()
            self.sample_stock_data = self.generate_realistic_stock_data()
            self.sample_market_data = self.generate_realistic_market_data()
            logger.info("Sample data initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize sample data: {e}")
            # Set fallback empty data
            self.sample_yields = {}
            self.sample_stock_data = pd.DataFrame()
            self.sample_market_data = {}
    
    def __del__(self):
        """Cleanup resources"""
        if hasattr(self, 'executor'):
            self.executor.shutdown(wait=False)
    
    def get_performance_metrics(self) -> PerformanceMetrics:
        """Get current performance metrics"""
        return self.metrics
    
    def clear_cache(self) -> None:
        """Clear all cached data"""
        if self.cache.config.enabled:
            try:
                import shutil
                if os.path.exists(self.cache.cache_dir):
                    shutil.rmtree(self.cache.cache_dir)
                    os.makedirs(self.cache.cache_dir, exist_ok=True)
                logger.info("Cache cleared successfully")
            except Exception as e:
                logger.error(f"Error clearing cache: {e}")
    
    @performance_monitor
    @cached_method()  # Cache for default duration
    def get_treasury_yields(self, use_fred=False):
        """Get current treasury yields with enhanced error handling and caching"""
        try:
            if use_fred and self.data_sources.get('fred_api_key'):
                return self._fetch_fred_treasury_data()
            elif self.data_sources['primary'] == DataSource.YFINANCE.value:
                return self._fetch_yahoo_treasury_data()
            else:
                logger.info("Using mock treasury data")
                return self.sample_yields
        except Exception as e:
            logger.error(f"Error fetching treasury yields: {e}")
            return self.sample_yields
    
    @performance_monitor
    @cached_method()  # Cache for default duration
    def get_stock_data(self, symbol="AAPL", period="1y"):
        """Get stock data with enhanced error handling and multiple sources"""
        try:
            if self.data_sources['primary'] == DataSource.YFINANCE.value:
                return self._fetch_yahoo_stock_data(symbol, period)
            elif self.data_sources['primary'] == DataSource.ALPHA_VANTAGE.value:
                return self._fetch_alpha_vantage_stock_data(symbol)
            else:
                logger.info(f"Using mock stock data for {symbol}")
                return self.generate_realistic_stock_data(symbol)
        except Exception as e:
            logger.error(f"Error fetching stock data for {symbol}: {e}")
            return self.generate_realistic_stock_data(symbol)
    
    @performance_monitor
    @cached_method()  # Cache for default duration
    def get_market_overview(self):
        """Get market overview with enhanced data sources"""
        try:
            if self.data_sources['primary'] == DataSource.YFINANCE.value:
                return self._fetch_yahoo_market_data()
            else:
                logger.info("Using mock market data")
                return self.sample_market_data
        except Exception as e:
            logger.error(f"Error fetching market overview: {e}")
            return self.sample_market_data
    
    def _fetch_yahoo_treasury_data(self):
        """Fetch treasury data from Yahoo Finance with concurrent requests"""
        treasury_data = {}
        
        # Use ThreadPoolExecutor for concurrent requests
        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_maturity = {}
            
            for maturity, symbol in self.treasury_symbols.items():
                future = executor.submit(self._fetch_single_yahoo_treasury, symbol, maturity)
                future_to_maturity[future] = maturity
            
            for future in as_completed(future_to_maturity):
                maturity = future_to_maturity[future]
                try:
                    yield_value = future.result(timeout=10)
                    if yield_value is not None:
                        treasury_data[maturity] = yield_value
                except Exception as e:
                    logger.warning(f"Failed to fetch {maturity} treasury data: {e}")
                    # Use sample data as fallback
                    if hasattr(self, 'sample_yields') and self.sample_yields:
                        treasury_data[maturity] = self.sample_yields.get(maturity, 4.0)
                    else:
                        treasury_data[maturity] = 4.0  # Default fallback value
        
        # Fill in any missing data with sample data
        for maturity in self.treasury_symbols.keys():
            if maturity not in treasury_data:
                if hasattr(self, 'sample_yields') and self.sample_yields:
                    treasury_data[maturity] = self.sample_yields.get(maturity, 4.0)
                else:
                    treasury_data[maturity] = 4.0  # Default fallback value
        
        # If no data was successfully fetched, return sample data
        if not treasury_data or all(v is None for v in treasury_data.values()):
            logger.info("Yahoo Finance treasury data unavailable, using sample data")
            if hasattr(self, 'sample_yields') and self.sample_yields:
                return self.sample_yields
            else:
                # Generate basic fallback data
                return {maturity: 4.0 for maturity in self.treasury_symbols.keys()}
        
        return treasury_data
    
    def _fetch_single_yahoo_treasury(self, symbol, maturity):
        """Fetch a single treasury yield from Yahoo Finance"""
        try:
            import yfinance as yf
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period="1d")
            
            if not hist.empty:
                # For treasury symbols, use the close price as yield
                yield_value = hist['Close'].iloc[-1]
                return max(0.1, min(yield_value, 20.0))  # Reasonable bounds
            else:
                return None
        except Exception as e:
            logger.debug(f"Yahoo Finance fetch failed for {symbol}: {e}")
            return None
    
    def _fetch_fred_treasury_data(self):
        """Fetch treasury data from FRED API"""
        try:
            import pandas_datareader.data as web
            treasury_data = {}
            
            for maturity, fred_symbol in self.fred_treasury_symbols.items():
                try:
                    # Fetch last 5 days to ensure we get recent data
                    end_date = datetime.now()
                    start_date = end_date - timedelta(days=5)
                    
                    data = web.get_data_fred(fred_symbol, start_date, end_date)
                    if not data.empty:
                        latest_yield = data.iloc[-1, 0]
                        if pd.notna(latest_yield):
                            treasury_data[maturity] = latest_yield
                except Exception as e:
                    logger.warning(f"FRED fetch failed for {maturity}: {e}")
            
            return treasury_data if treasury_data else self.sample_yields
        except ImportError:
            logger.error("pandas_datareader not available for FRED data")
            return self.sample_yields
        except Exception as e:
            logger.error(f"FRED API error: {e}")
            return self.sample_yields
    
    def _fetch_yahoo_stock_data(self, symbol, period):
        """Fetch stock data from Yahoo Finance with performance optimization"""
        try:
            import yfinance as yf
            
            # Reduced retry logic for better performance
            max_retries = 2
            for attempt in range(max_retries):
                try:
                    # Add rate limiting to reduce CPU load
                    if attempt > 0:
                        time.sleep(1)
                    
                    ticker = yf.Ticker(symbol)
                    
                    # Single optimized fetch with timeout
                    hist = ticker.history(
                        period=period, 
                        interval="1d",
                        auto_adjust=True,
                        prepost=False,  # Disable pre/post market for performance
                        timeout=15  # 15 second timeout
                    )
                    
                    if hist is not None and not hist.empty and len(hist) > 0:
                        # Ensure we have the required columns
                        required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
                        available_columns = [col for col in required_columns if col in hist.columns]
                        
                        if len(available_columns) >= 4:  # At least OHLC
                            logger.debug(f"Successfully fetched {len(hist)} rows for {symbol}")
                            return hist[available_columns]
                        else:
                            logger.warning(f"Insufficient columns for {symbol}: {available_columns}")
                    else:
                        logger.warning(f"Empty data returned for {symbol}")
                        
                except Exception as retry_error:
                    error_msg = str(retry_error)[:100]  # Truncate long error messages
                    logger.warning(f"Attempt {attempt + 1} failed for {symbol}: {error_msg}")
                    
                    # Don't retry on certain errors
                    if "delisted" in error_msg.lower() or "not found" in error_msg.lower():
                        break
            
            logger.info(f"Falling back to sample data for {symbol}")
            return self.generate_realistic_stock_data(symbol)
            
        except Exception as e:
            error_msg = str(e)[:100]  # Truncate long error messages
            logger.error(f"Yahoo Finance error for {symbol}: {error_msg}")
            return self.generate_realistic_stock_data(symbol)
    
    def _fetch_alpha_vantage_stock_data(self, symbol):
        """Fetch stock data from Alpha Vantage API"""
        if not self.data_sources.get('alpha_vantage_key'):
            logger.error("Alpha Vantage API key not set")
            return self.generate_realistic_stock_data(symbol)
        
        try:
            url = "https://www.alphavantage.co/query"
            params = {
                'function': 'TIME_SERIES_DAILY',
                'symbol': symbol,
                'apikey': self.data_sources['alpha_vantage_key'],
                'outputsize': 'compact'
            }
            
            response = self._make_alpha_vantage_request(url, params)
            data = response.json()
            
            if 'Time Series (Daily)' not in data:
                logger.error(f"Invalid Alpha Vantage response for {symbol}")
                return self.generate_realistic_stock_data(symbol)
            
            # Convert to pandas DataFrame
            time_series = data['Time Series (Daily)']
            df_data = []
            
            for date_str, values in time_series.items():
                df_data.append({
                    'Date': pd.to_datetime(date_str),
                    'Open': float(values['1. open']),
                    'High': float(values['2. high']),
                    'Low': float(values['3. low']),
                    'Close': float(values['4. close']),
                    'Volume': int(values['5. volume'])
                })
            
            df = pd.DataFrame(df_data)
            df.set_index('Date', inplace=True)
            df.sort_index(inplace=True)
            
            return df[['Open', 'High', 'Low', 'Close', 'Volume']]
        except Exception as e:
            logger.error(f"Alpha Vantage error for {symbol}: {e}")
            return self.generate_realistic_stock_data(symbol)
    
    def _fetch_yahoo_market_data(self):
        """Fetch market overview data from Yahoo Finance with performance optimization"""
        try:
            import yfinance as yf
            
            # Major market indices - reduced set for better performance
            indices = {
                "S&P 500": "^GSPC",
                "Dow Jones": "^DJI", 
                "NASDAQ": "^IXIC"
            }
            
            market_data = {}
            
            for name, symbol in indices.items():
                try:
                    # Add rate limiting to reduce CPU load
                    time.sleep(0.5)  # 500ms delay between requests
                    
                    # Create ticker with timeout
                    ticker = yf.Ticker(symbol)
                    
                    # Fetch with shorter timeout and limited data
                    hist = ticker.history(period="2d", timeout=10)
                    
                    if len(hist) >= 2 and 'Close' in hist.columns:
                        current = float(hist['Close'].iloc[-1])
                        previous = float(hist['Close'].iloc[-2])
                        change = current - previous
                        change_percent = (change / previous) * 100
                        
                        market_data[name] = {
                            "current": round(current, 2),
                            "change": round(change, 2),
                            "change_percent": round(change_percent, 2)
                        }
                        logger.debug(f"Successfully fetched {name}: ${current:.2f}")
                    else:
                        # Fallback to sample data
                        self._add_fallback_market_data(market_data, name)
                        
                except Exception as e:
                    logger.warning(f"Failed to fetch {name} data: {str(e)[:100]}")
                    self._add_fallback_market_data(market_data, name)
            
            # Add Russell 2000 from sample data to reduce API calls
            if "Russell 2000" not in market_data:
                self._add_fallback_market_data(market_data, "Russell 2000")
            
            return market_data
            
        except Exception as e:
            logger.error(f"Market data fetch error: {str(e)[:100]}")
            return self.sample_market_data or self.generate_realistic_market_data()
    
    def _add_fallback_market_data(self, market_data, name):
        """Helper method to add fallback market data"""
        if self.sample_market_data and name in self.sample_market_data:
            sample_data = self.sample_market_data[name]
            market_data[name] = {
                "current": sample_data.get('value', sample_data.get('current', 0)),
                "change": sample_data.get('change', 0),
                "change_percent": sample_data.get('change_percent', 0)
            }
        else:
            # Generate realistic fallback data
            realistic_data = self.generate_realistic_market_data()
            if name in realistic_data:
                market_data[name] = realistic_data[name]
            else:
                market_data[name] = {
                    "current": 0,
                    "change": 0,
                    "change_percent": 0
                }

    def set_api_keys(self, alpha_vantage_key=None, fred_key=None):
        """Set API keys for external data sources"""
        if alpha_vantage_key:
            self.alpha_vantage_key = alpha_vantage_key
            logger.info("Alpha Vantage API key set successfully")
        
        if fred_key:
            self.fred_key = fred_key
            logger.info("FRED API key set successfully")

    def set_primary_data_source(self, source):
        """Set the primary data source (alpha_vantage, fred, yahoo_finance, or sample)"""
        valid_sources = ['alpha_vantage', 'fred', 'yahoo_finance', 'sample']
        if source in valid_sources:
            self.primary_data_source = source
            # Map yahoo_finance to yfinance for internal consistency
            if source == 'yahoo_finance':
                self.data_sources['primary'] = DataSource.YFINANCE.value
            elif source == 'alpha_vantage':
                self.data_sources['primary'] = DataSource.ALPHA_VANTAGE.value
            elif source == 'fred':
                self.data_sources['primary'] = DataSource.FRED.value
            else:  # sample
                self.data_sources['primary'] = DataSource.MOCK_DATA.value
            logger.info(f"Primary data source set to: {source}")
        else:
            logger.warning(f"Invalid data source: {source}. Valid options: {valid_sources}")

    def generate_realistic_yield_data(self):
        """Generate realistic sample yield curve data"""
        # Base yield curve with realistic shape
        base_yields = {
            '1M': 4.8 + np.random.normal(0, 0.1),
            '3M': 5.0 + np.random.normal(0, 0.1),
            '6M': 5.1 + np.random.normal(0, 0.1),
            '1Y': 4.9 + np.random.normal(0, 0.1),
            '2Y': 4.7 + np.random.normal(0, 0.1),
            '3Y': 4.6 + np.random.normal(0, 0.1),
            '5Y': 4.5 + np.random.normal(0, 0.1),
            '7Y': 4.6 + np.random.normal(0, 0.1),
            '10Y': 4.7 + np.random.normal(0, 0.1),
            '20Y': 4.9 + np.random.normal(0, 0.1),
            '30Y': 4.8 + np.random.normal(0, 0.1)
        }
        
        # Ensure no negative yields
        for key in base_yields:
            base_yields[key] = max(0.1, base_yields[key])
        
        return base_yields

    def generate_realistic_stock_data(self, symbol=None):
        """Generate realistic sample stock data"""
        stocks = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA', 'NVDA', 'META', 'NFLX']
        
        # If a specific symbol is requested, generate data for just that symbol
        if symbol:
            base_price = np.random.uniform(50, 300)
            price_change = np.random.normal(0, 2)
            volume = np.random.randint(1000000, 50000000)
            
            return {
                symbol: {
                    'price': round(base_price + price_change, 2),
                    'change': round(price_change, 2),
                    'change_percent': round((price_change / base_price) * 100, 2),
                    'volume': volume,
                    'market_cap': round(base_price * np.random.randint(1000000, 10000000), 0)
                }
            }
        
        # Generate data for all default stocks
        stock_data = {}
        for stock_symbol in stocks:
            # Generate realistic price and volume data
            base_price = np.random.uniform(50, 300)
            price_change = np.random.normal(0, 2)
            volume = np.random.randint(1000000, 50000000)
            
            stock_data[stock_symbol] = {
                'price': round(base_price + price_change, 2),
                'change': round(price_change, 2),
                'change_percent': round((price_change / base_price) * 100, 2),
                'volume': volume,
                'market_cap': round(base_price * np.random.randint(1000000, 10000000), 0)
            }
        
        return stock_data

    def generate_realistic_market_data(self):
        """Generate realistic sample market data"""
        return {
            'S&P 500': {
                'value': round(4200 + np.random.normal(0, 50), 2),
                'change': round(np.random.normal(0, 20), 2),
                'change_percent': round(np.random.normal(0, 0.5), 2)
            },
            'NASDAQ': {
                'value': round(13000 + np.random.normal(0, 200), 2),
                'change': round(np.random.normal(0, 50), 2),
                'change_percent': round(np.random.normal(0, 0.8), 2)
            },
            'Dow Jones': {
                'value': round(34000 + np.random.normal(0, 300), 2),
                'change': round(np.random.normal(0, 100), 2),
                'change_percent': round(np.random.normal(0, 0.3), 2)
            },
            'VIX': {
                'value': round(max(10, 20 + np.random.normal(0, 5)), 2),
                'change': round(np.random.normal(0, 2), 2),
                'change_percent': round(np.random.normal(0, 10), 2)
            }
        }

    def get_market_summary(self):
        """Get comprehensive market summary"""
        try:
            # Get stock data for multiple symbols
            symbols = ['AAPL', 'GOOGL', 'MSFT']
            stock_data = {}
            for symbol in symbols:
                stock_data[symbol] = self.get_stock_data(symbol)
            
            summary = {
                'treasury_yields': self.get_treasury_yields(),
                'stock_data': stock_data,
                'market_indices': self.get_market_overview(),
                'timestamp': datetime.now().isoformat()
            }
            return summary
        except Exception as e:
            logger.error(f"Error getting market summary: {e}")
            return {
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }

    def fetch_stock_data(self, symbol):
        """Fetch stock data from Alpha Vantage API"""
        if not self.alpha_vantage_key:
            logger.warning("No Alpha Vantage API key available")
            return None
        
        try:
            url = f"https://www.alphavantage.co/query"
            params = {
                'function': 'GLOBAL_QUOTE',
                'symbol': symbol,
                'apikey': self.alpha_vantage_key
            }
            
            response = self._make_alpha_vantage_request(url, params)
            if response and 'Global Quote' in response:
                quote = response['Global Quote']
                return {
                    'symbol': quote.get('01. symbol', symbol),
                    'price': float(quote.get('05. price', 0)),
                    'change': float(quote.get('09. change', 0)),
                    'change_percent': quote.get('10. change percent', '0%').replace('%', ''),
                    'volume': int(quote.get('06. volume', 0))
                }
        except Exception as e:
            logger.error(f"Error fetching stock data for {symbol}: {e}")
        
        return None

    def _make_alpha_vantage_request(self, url, params):
        """Make request to Alpha Vantage API with rate limiting"""
        try:
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            # Check for API limit message
            if 'Note' in data:
                logger.warning("Alpha Vantage API rate limit reached")
                return None
            
            return data
        except requests.exceptions.RequestException as e:
            logger.error(f"Alpha Vantage API request failed: {e}")
            return None

    @performance_monitor
    def nelson_siegel_curve(self, tau, beta0, beta1, beta2, lambda_param):
        """Nelson-Siegel yield curve model with proper division by zero handling"""
        term1 = beta0
        
        # Handle division by zero for tau = 0 or lambda_param = 0
        tau = np.asarray(tau)
        lambda_tau = lambda_param * tau
        
        # For very small lambda_tau values, use Taylor series approximation
        # lim (1 - exp(-x))/x as x->0 = 1
        small_values = np.abs(lambda_tau) < 1e-10
        
        if np.any(small_values):
            # Use Taylor series: (1 - exp(-x))/x ≈ 1 - x/2 + x²/6 for small x
            ratio = np.ones_like(lambda_tau)
            mask = ~small_values
            if np.any(mask):
                ratio[mask] = (1 - np.exp(-lambda_tau[mask])) / lambda_tau[mask]
            # For small values, use the limit
            ratio[small_values] = 1.0
        else:
            ratio = (1 - np.exp(-lambda_tau)) / lambda_tau
        
        term2 = beta1 * ratio
        term3 = beta2 * (ratio - np.exp(-lambda_tau))
        
        return term1 + term2 + term3

    @performance_monitor
    def fit_nelson_siegel(self, maturities, yields):
        """Fit Nelson-Siegel model to yield data"""
        def objective(params):
            beta0, beta1, beta2, lambda_param = params
            predicted = self.nelson_siegel_curve(maturities, beta0, beta1, beta2, lambda_param)
            return np.sum((yields - predicted) ** 2)
        
        # Initial guess
        initial_guess = [yields[-1], yields[0] - yields[-1], 0, 0.5]
        
        # Bounds for parameters
        bounds = [(-10, 15), (-15, 15), (-15, 15), (0.01, 5)]
        
        try:
            result = minimize(objective, initial_guess, bounds=bounds, method='L-BFGS-B')
            return result.x, result.fun
        except:
            return initial_guess, float('inf')

    @performance_monitor
    def fit_cubic_spline(self, maturities, yields):
        """Fit cubic spline to yield data"""
        try:
            spline = CubicSpline(maturities, yields, bc_type='natural')
            return spline
        except Exception as e:
            logger.error(f"Error fitting cubic spline: {e}")
            return None

    @performance_monitor
    def calculate_data_quality_metrics(self, data):
        """Calculate data quality metrics for financial data"""
        # Handle non-DataFrame inputs gracefully
        try:
            import pandas as pd  # Local import to avoid hard dependency in callers
            is_dataframe = isinstance(data, pd.DataFrame)
        except Exception:
            is_dataframe = False

        if data is None:
            return {"error": "No data available"}
        
        if not is_dataframe:
            # Non-tabular input (e.g., dict fallback). Provide minimal metrics.
            size_hint = 1
            try:
                size_hint = len(data)  # dict or list
            except Exception:
                pass
            return {
                "completeness": 100.0,
                "total_records": size_hint,
                "missing_values": 0,
                "date_range": {"start": "N/A", "end": "N/A"},
                "duplicates": 0,
                "outliers": 0,
                "accuracy_score": 100.0,
                "note": "Computed on non-tabular fallback data"
            }

        if data.empty:
            return {"error": "No data available"}
        
        metrics = {
            "completeness": (1 - data.isnull().sum().sum() / (data.shape[0] * data.shape[1])) * 100,
            "total_records": len(data),
            "missing_values": data.isnull().sum().sum(),
            "date_range": {
                "start": data.index.min().strftime("%Y-%m-%d") if not data.empty else "N/A",
                "end": data.index.max().strftime("%Y-%m-%d") if not data.empty else "N/A"
            }
        }
        
        # Check for duplicates
        metrics["duplicates"] = data.duplicated().sum()
        
        # Check for outliers in numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        outliers = 0
        for col in numeric_cols:
            Q1 = data[col].quantile(0.25)
            Q3 = data[col].quantile(0.75)
            IQR = Q3 - Q1
            outliers += ((data[col] < (Q1 - 1.5 * IQR)) | (data[col] > (Q3 + 1.5 * IQR))).sum()
        
        metrics["outliers"] = outliers
        metrics["accuracy_score"] = max(0, 100 - (outliers / len(data)) * 100) if len(data) > 0 else 0
        
        return metrics

    @performance_monitor
    @cached_method()  # Cache for default duration
    def analyze_yield_curve(self, yields=None):
        """Comprehensive yield curve analysis"""
        if yields is None:
            yields_dict = self.get_treasury_yields()
            yields = np.array(list(yields_dict.values()))
        
        # Fit Nelson-Siegel model
        ns_params, ns_error = self.fit_nelson_siegel(self.maturities, yields)
        
        # Fit Cubic Spline
        spline = self.fit_cubic_spline(self.maturities, yields)
        
        # Generate smooth curves for plotting
        smooth_maturities = np.linspace(self.maturities.min(), self.maturities.max(), 100)
        
        ns_curve = self.nelson_siegel_curve(smooth_maturities, *ns_params)
        spline_curve = spline(smooth_maturities) if spline else np.zeros_like(smooth_maturities)
        
        # Calculate fit quality
        ns_fitted = self.nelson_siegel_curve(self.maturities, *ns_params)
        spline_fitted = spline(self.maturities) if spline else np.zeros_like(self.maturities)
        
        ns_rmse = np.sqrt(np.mean((yields - ns_fitted) ** 2))
        spline_rmse = np.sqrt(np.mean((yields - spline_fitted) ** 2)) if spline else float('inf')
        
        return {
            "original_data": {
                "maturities": self.maturities.tolist(),
                "yields": yields.tolist()
            },
            "nelson_siegel": {
                "parameters": {
                    "beta0": ns_params[0],  # Level
                    "beta1": ns_params[1],  # Slope  
                    "beta2": ns_params[2],  # Curvature
                    "lambda": ns_params[3]  # Decay
                },
                "curve": {
                    "maturities": smooth_maturities.tolist(),
                    "yields": ns_curve.tolist()
                },
                "rmse": ns_rmse,
                "interpretation": {
                    "level": f"Long-term rate: {ns_params[0]:.2f}%",
                    "slope": f"Short-term slope: {ns_params[1]:.2f}%",
                    "curvature": f"Medium-term curvature: {ns_params[2]:.2f}%"
                }
            },
            "cubic_spline": {
                "curve": {
                    "maturities": smooth_maturities.tolist(),
                    "yields": spline_curve.tolist()
                },
                "rmse": spline_rmse
            },
            "comparison": {
                "better_fit": "Nelson-Siegel" if ns_rmse < spline_rmse else "Cubic Spline",
                "ns_rmse": ns_rmse,
                "spline_rmse": spline_rmse
            }
        }


# API-like functions for GUI interaction
def get_yield_curve_analysis():
    """Get yield curve analysis for GUI"""
    # Try to use configured processor, fallback to basic processor
    try:
        from config import setup_data_processor
        processor = setup_data_processor()
    except ImportError:
        processor = FinancialDataProcessor()
    except Exception:
        processor = FinancialDataProcessor()
    if processor is None:
        processor = FinancialDataProcessor()
    # Ensure sample data exists for offline/failure scenarios
    if hasattr(processor, '_initialize_sample_data'):
        try:
            processor._initialize_sample_data()
        except Exception:
            pass
    return processor.analyze_yield_curve()

def get_stock_analysis(symbol):
    """Get stock analysis for GUI"""
    # Try to use configured processor, fallback to basic processor
    try:
        from config import setup_data_processor
        processor = setup_data_processor()
    except ImportError:
        processor = FinancialDataProcessor()
    except Exception:
        processor = FinancialDataProcessor()
    if processor is None:
        processor = FinancialDataProcessor()
    if hasattr(processor, '_initialize_sample_data'):
        try:
            processor._initialize_sample_data()
        except Exception:
            pass
    stock_data_result = processor.fetch_stock_data(symbol)
    
    # Handle tuple return from fetch_stock_data
    if isinstance(stock_data_result, tuple):
        data, info = stock_data_result
        status_messages = info.get('status_messages', []) if info else []
    else:
        # Handle dictionary return (fallback case)
        data = stock_data_result.get('data') if isinstance(stock_data_result, dict) else None
        info = stock_data_result.get('info', {}) if isinstance(stock_data_result, dict) else {}
        status_messages = stock_data_result.get('status_messages', []) if isinstance(stock_data_result, dict) else []
    
    if data is None:
        # Fallback to using yfinance path for DataFrame to keep UI working
        try:
            data = processor.get_stock_data(symbol, period="1mo")
        except Exception:
            data = None
        if data is None or (hasattr(data, 'empty') and data.empty):
            return {
                "error": f"Could not fetch data for {symbol}",
                "status_messages": status_messages
            }

    # Normalize outputs depending on data type
    try:
        import pandas as pd
        is_df = isinstance(data, pd.DataFrame)
    except Exception:
        is_df = hasattr(data, 'empty')  # best-effort

    if is_df:
        quality_metrics = processor.calculate_data_quality_metrics(data)
        # Basic technical analysis
        if 'Close' in data.columns:
            data['SMA_20'] = data['Close'].rolling(window=20).mean()
            data['SMA_50'] = data['Close'].rolling(window=50).mean()
            data['RSI'] = calculate_rsi(data['Close'])
            current_price = float(data['Close'].iloc[-1]) if not data.empty else 0.0
            price_change = float(data['Close'].iloc[-1] - data['Close'].iloc[-2]) if len(data) > 1 else 0.0
        else:
            current_price = 0.0
            price_change = 0.0
    else:
        # Dict-like fallback from generate_realistic_stock_data(symbol)
        quality_metrics = processor.calculate_data_quality_metrics(data)
        # Extract price fields
        current_price = 0.0
        price_change = 0.0
        if isinstance(data, dict):
            # direct dict with price fields
            if symbol in data and isinstance(data[symbol], dict):
                entry = data[symbol]
                current_price = float(entry.get('price', 0.0))
                price_change = float(entry.get('change', 0.0))
            else:
                current_price = float(data.get('price', 0.0))
                price_change = float(data.get('change', 0.0))
        
        # Ensure plotting code doesn't break: provide empty DataFrame
        try:
            import pandas as pd
            data = pd.DataFrame()
        except Exception:
            pass

    return {
        "symbol": symbol,
        "data": data,
        "info": info,
        "quality_metrics": quality_metrics,
        "current_price": current_price,
        "price_change": price_change,
        "status_messages": status_messages
    }

def calculate_rsi(prices, window=14):
    """Calculate Relative Strength Index"""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def get_market_overview():
    """Get market overview for GUI"""
    # Try to use configured processor, fallback to basic processor
    try:
        from config import setup_data_processor
        processor = setup_data_processor()
    except ImportError:
        processor = FinancialDataProcessor()
    except Exception:
        processor = FinancialDataProcessor()
    if processor is None:
        processor = FinancialDataProcessor()
    if hasattr(processor, '_initialize_sample_data'):
        try:
            processor._initialize_sample_data()
        except Exception:
            pass
    return processor.get_market_summary()


if __name__ == "__main__":
    # Test the backend functionality
    processor = FinancialDataProcessor()
    
    print("Testing Financial Data Processor...")
    print("\n1. Yield Curve Analysis:")
    analysis = processor.analyze_yield_curve()
    print(f"Nelson-Siegel RMSE: {analysis['nelson_siegel']['rmse']:.4f}")
    print(f"Cubic Spline RMSE: {analysis['cubic_spline']['rmse']:.4f}")
    print(f"Better fit: {analysis['comparison']['better_fit']}")
    
    print("\n2. Market Summary:")
    summary = processor.get_market_summary()
    for index, data in summary.items():
        print(f"{index}: ${data['current']:.2f} ({data['change_percent']:+.2f}%)")
    
    print("\n3. Stock Analysis (AAPL):")
    stock_data = get_stock_analysis("AAPL")
    if "error" not in stock_data:
        print(f"Current Price: ${stock_data['current_price']:.2f}")
        print(f"Data Quality: {stock_data['quality_metrics']['completeness']:.1f}% complete")





# Example usage and testing
if __name__ == "__main__":
    # Initialize the enhanced financial data processor
    processor = FinancialDataProcessor()
    
    # Example: Set API keys (optional)
    # processor.set_api_keys(alpha_vantage_key="your_key_here")
    
    # Example: Get treasury yields
    yields = processor.get_treasury_yields()
    print("Treasury Yields:", yields)
    
    # Example: Get stock data
    stock_data = processor.get_stock_data("AAPL")
    print(f"Stock data shape: {stock_data.shape}")
    
    # Example: Get market overview
    market_data = processor.get_market_overview()
    print("Market Overview:", market_data)
    
    # Example: Analyze yield curve
    analysis = processor.analyze_yield_curve()
    print("Yield Curve Analysis completed")
    
    # Example: Get performance metrics
    metrics = processor.get_performance_metrics()
    print(f"Performance Metrics: {metrics}")
    
    # Example: Clear cache
    processor.clear_cache()
    print("Cache cleared")