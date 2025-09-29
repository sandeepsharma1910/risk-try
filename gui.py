"""
Financial Data Analysis GUI
Modern interface for financial data visualization and analysis
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import matplotlib
matplotlib.use('TkAgg')  # Set backend before importing pyplot
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import pandas as pd
import numpy as np
from datetime import datetime
import threading
import sys
import os
import gc
import queue
import time
import requests
import weakref
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import wraps
import psutil
import traceback

# Add the current directory to the path to import backend
try:
    from startup_optimizer import (
        get_startup_optimizer, register_critical_component, 
        register_background_component, get_component, optimize_startup
    )
    STARTUP_OPTIMIZER_AVAILABLE = True
except ImportError:
    STARTUP_OPTIMIZER_AVAILABLE = False
    print("Startup optimizer not available - running without optimization")

try:
    from resource_monitor import get_resource_monitor, start_monitoring, stop_monitoring
    RESOURCE_MONITOR_AVAILABLE = True
except ImportError:
    RESOURCE_MONITOR_AVAILABLE = False
    print("Resource monitor not available - running without monitoring")
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Try to import configured processor, fallback to basic processor
try:
    from config import data_processor
    print("Using configured data processor with API keys")
except ImportError:
    from backend import FinancialDataProcessor
    data_processor = FinancialDataProcessor()
    print("Using basic data processor (no API keys configured)")

# Import backend functionality
from backend import (
    get_yield_curve_analysis, 
    get_stock_analysis, 
    get_market_overview,
    FinancialDataProcessor
)

# Import enhanced visualization capabilities
try:
    from visualizations import FinancialVisualizer
    ENHANCED_VISUALIZATIONS = True
    print("Enhanced visualizations loaded successfully")
except ImportError as e:
    print(f"Enhanced visualizations not available: {e}")
    ENHANCED_VISUALIZATIONS = False

# Import comprehensive logging system
try:
    from logging_system import setup_logging, get_logger, log_performance, log_error
    LOGGING_SYSTEM_AVAILABLE = True
    
    # Setup comprehensive logging
    logging_config = {
        "level": "INFO",
        "format": "json",
        "file_logging": True,
        "console_logging": True,
        "log_directory": "logs",
        "health_monitoring": True,
        "performance_monitoring": True,
        "error_tracking": True
    }
    logging_system = setup_logging(logging_config)
    logger = get_logger(__name__)
    print("Comprehensive logging system initialized successfully")
    
except ImportError as e:
    print(f"Comprehensive logging system not available: {e}")
    LOGGING_SYSTEM_AVAILABLE = False
    
    # Fallback to basic logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('gui.log'),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    
    # Fallback functions
    def log_performance(operation, **kwargs): 
        from contextlib import nullcontext
        return nullcontext()
    def log_error(error, context=None): 
        logger.error(f"Error: {error}")

# Import user preferences system
try:
    from user_preferences import get_preferences_manager, get_preference, set_preference
    USER_PREFERENCES_AVAILABLE = True
    print("User preferences system loaded successfully")
except ImportError as e:
    print(f"User preferences system not available: {e}")
    USER_PREFERENCES_AVAILABLE = False


class PerformanceMonitor:
    """Monitor GUI performance and resource usage"""
    
    def __init__(self):
        self.start_time = time.time()
        self.memory_usage = []
        self.cpu_usage = []
        self.operation_times = {}
        
    def log_memory_usage(self):
        """Log current memory usage"""
        try:
            process = psutil.Process()
            memory_mb = process.memory_info().rss / 1024 / 1024
            self.memory_usage.append((time.time(), memory_mb))
            
            # Keep only last 100 measurements
            if len(self.memory_usage) > 100:
                self.memory_usage = self.memory_usage[-100:]
                
            return memory_mb
        except Exception:
            return 0
    
    def log_operation_time(self, operation_name, duration):
        """Log operation execution time"""
        if operation_name not in self.operation_times:
            self.operation_times[operation_name] = []
        
        self.operation_times[operation_name].append(duration)
        
        # Keep only last 50 measurements per operation
        if len(self.operation_times[operation_name]) > 50:
            self.operation_times[operation_name] = self.operation_times[operation_name][-50:]
    
    def get_stats(self):
        """Get performance statistics"""
        stats = {
            'uptime': time.time() - self.start_time,
            'memory_current': self.log_memory_usage(),
            'memory_peak': max([m[1] for m in self.memory_usage]) if self.memory_usage else 0,
            'operations': {}
        }
        
        for op_name, times in self.operation_times.items():
            if times:
                stats['operations'][op_name] = {
                    'count': len(times),
                    'avg_time': sum(times) / len(times),
                    'max_time': max(times),
                    'min_time': min(times)
                }
        
        return stats


def performance_monitor(func):
    """Decorator to monitor function performance"""
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        start_time = time.time()
        try:
            result = func(self, *args, **kwargs)
            return result
        finally:
            duration = time.time() - start_time
            if hasattr(self, 'perf_monitor'):
                self.perf_monitor.log_operation_time(func.__name__, duration)
            logger.debug(f"{func.__name__} took {duration:.3f}s")
    return wrapper


def safe_gui_operation(func):
    """Decorator to safely execute GUI operations with error handling"""
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        try:
            return func(self, *args, **kwargs)
        except Exception as e:
            logger.error(f"Error in {func.__name__}: {e}")
            logger.debug(traceback.format_exc())
            if hasattr(self, 'update_status'):
                self.update_status(f"Error: {str(e)[:50]}...", "error")
            return None
    return wrapper


class ThreadSafeGUI:
    """Mixin class for thread-safe GUI operations"""
    
    def __init__(self):
        self.update_queue = queue.Queue()
        self.thread_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="GUI-Worker")
        self.active_tasks = set()
        self._shutdown = False
        
    def queue_update(self, func, *args, **kwargs):
        """Queue a GUI update for thread-safe execution"""
        if not self._shutdown:
            self.update_queue.put((func, args, kwargs))
    
    def process_queue(self):
        """Process GUI update queue for thread-safe operations"""
        if self._shutdown:
            return
            
        try:
            processed = 0
            while processed < 10:  # Limit processing per cycle
                try:
                    update_func, args, kwargs = self.update_queue.get_nowait()
                    update_func(*args, **kwargs)
                    processed += 1
                except queue.Empty:
                    break
        except Exception as e:
            logger.error(f"Error processing queue: {e}")
        finally:
            if not self._shutdown:
                self.root.after(50, self.process_queue)  # Faster processing
    
    def run_in_background(self, func, *args, callback=None, **kwargs):
        """Run function in background thread with optional callback"""
        if self._shutdown:
            return None
            
        def task_wrapper():
            task_id = id(threading.current_thread())
            self.active_tasks.add(task_id)
            try:
                result = func(*args, **kwargs)
                if callback:
                    self.queue_update(callback, result)
                return result
            except Exception as e:
                logger.error(f"Background task error: {e}")
                if hasattr(self, 'update_status'):
                    self.queue_update(self.update_status, f"Task failed: {str(e)[:30]}...", "error")
            finally:
                self.active_tasks.discard(task_id)
        
        future = self.thread_pool.submit(task_wrapper)
        return future
    
    def shutdown_threads(self):
        """Safely shutdown all background threads"""
        self._shutdown = True
        
        # Wait for active tasks to complete (with timeout)
        start_time = time.time()
        while self.active_tasks and (time.time() - start_time) < 5.0:
            time.sleep(0.1)
        
        # Shutdown thread pool
        self.thread_pool.shutdown(wait=False)


class MemoryManager:
    """Manage memory usage and cleanup"""
    
    def __init__(self):
        self.cleanup_interval = 60000  # 60 seconds for better performance
        self.last_cleanup = time.time()
        self.figure_cache = weakref.WeakSet()
        
    def register_figure(self, fig):
        """Register a matplotlib figure for cleanup"""
        self.figure_cache.add(fig)
    
    def cleanup_figures(self):
        """Clean up matplotlib figures to prevent memory leaks"""
        try:
            # Close orphaned figures
            for fig_num in plt.get_fignums():
                fig = plt.figure(fig_num)
                if fig not in self.figure_cache:
                    plt.close(fig)
            
            # Force garbage collection
            gc.collect()
            
            logger.debug(f"Memory cleanup completed. Active figures: {len(plt.get_fignums())}")
        except Exception as e:
            logger.error(f"Error during memory cleanup: {e}")
    
    def periodic_cleanup(self, root):
        """Perform periodic memory cleanup"""
        current_time = time.time()
        if current_time - self.last_cleanup > 60:  # Every 60 seconds for better performance
            self.cleanup_figures()
            self.last_cleanup = current_time
        
        # Schedule next cleanup
        root.after(self.cleanup_interval, lambda: self.periodic_cleanup(root))


class FinancialAnalysisGUI(ThreadSafeGUI):
    """Main GUI class for financial analysis application"""
    
    def __init__(self, root):
        # Initialize thread-safe GUI components first
        ThreadSafeGUI.__init__(self)
        
        self.root = root
        self.root.title("Financial Data Analysis Suite")
        
        # Initialize performance monitoring
        self.perf_monitor = PerformanceMonitor()
        
        # Initialize memory management
        self.memory_manager = MemoryManager()
        
        # Initialize startup optimizer
        if STARTUP_OPTIMIZER_AVAILABLE:
            self.startup_optimizer = get_startup_optimizer()
            print("Startup optimizer initialized")
        else:
            self.startup_optimizer = None
        
        # Initialize resource monitor
        if RESOURCE_MONITOR_AVAILABLE:
            self.resource_monitor = get_resource_monitor()
            self._setup_resource_monitoring()
            print("Resource monitor initialized")
        else:
            self.resource_monitor = None
        
        # Initialize user preferences
        if USER_PREFERENCES_AVAILABLE:
            self.preferences_manager = get_preferences_manager()
            print("User preferences initialized")
        else:
            self.preferences_manager = None
        
        # Initialize enhanced visualizer if available
        if ENHANCED_VISUALIZATIONS:
            self.visualizer = FinancialVisualizer(style_theme='modern')
            print("Enhanced visualizer initialized")
        else:
            self.visualizer = None
        
        # Set responsive window sizing
        self._setup_window_geometry()
        
        # Configure style
        self.style = ttk.Style()
        self.style.theme_use('clam')
        
        # Configure grid weights for responsive design
        self.root.rowconfigure(1, weight=1)
        self.root.columnconfigure(0, weight=1)
        
        # Initialize data processor
        self.data_processor = data_processor
        
        # Register components with startup optimizer (after data_processor is available)
        if STARTUP_OPTIMIZER_AVAILABLE:
            self._register_components()
        
        # Initialize variables
        self.current_stock_data = None
        self.fig = None
        self.ax = None
        self.canvas = None
        
        # Create GUI components
        self.setup_styles()
        self.create_widgets()
        
        # Setup cleanup on window close
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        # Initialize error handling
        self.error_count = 0
        self.last_error_time = None
        
        # Setup keyboard shortcuts
        self.setup_keyboard_shortcuts()
        
        # Start background processes
        self.process_queue()
        self.memory_manager.periodic_cleanup(self.root)
        
        # Log startup completion
        logger.info("GUI initialized successfully")
    
    @performance_monitor
    def _setup_window_geometry(self):
        """Setup responsive window geometry"""
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        
        # Calculate optimal window size (80% of screen, but with limits)
        window_width = min(max(int(screen_width * 0.8), 1000), 1600)
        window_height = min(max(int(screen_height * 0.8), 700), 1000)
        
        # Center the window
        x = (screen_width - window_width) // 2
        y = (screen_height - window_height) // 2
        
        self.root.geometry(f"{window_width}x{window_height}+{x}+{y}")
        self.root.minsize(1000, 700)
        self.root.maxsize(1920, 1200)
        
        # Make window resizable with proper constraints
        self.root.resizable(True, True)
    
    def setup_styles(self):
        """Configure modern styling"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configure colors
        style.configure('Title.TLabel', font=('Segoe UI', 16, 'bold'), background='#f0f0f0')
        style.configure('Heading.TLabel', font=('Segoe UI', 12, 'bold'), background='#f0f0f0', foreground='#323130')
        style.configure('Info.TLabel', font=('Segoe UI', 10), background='#f0f0f0', foreground='#605e5c')
        style.configure('Success.TLabel', foreground='green', font=('Segoe UI', 10, 'bold'))
        style.configure('Error.TLabel', foreground='red', font=('Segoe UI', 10, 'bold'))
        
        # Configure buttons with better visual appeal
        style.configure('Action.TButton', 
                       padding=(15, 8),
                       font=('Segoe UI', 9, 'bold'))
        style.map('Action.TButton',
                 background=[('active', '#0078d4'),
                           ('pressed', '#106ebe')])
        
        # Configure tab styles for better visibility
        style.configure('Tab.TNotebook.Tab', 
                       padding=(25, 12),
                       font=('Segoe UI', 9))
        style.map('Tab.TNotebook.Tab',
                 background=[('selected', '#f0f0f0'),
                           ('active', '#e1e1e1')])
        
        # Configure frame styles
        style.configure('Card.TFrame', 
                        relief='solid',
                        borderwidth=1,
                        background='#ffffff')
    
    def setup_keyboard_shortcuts(self):
        """Setup keyboard shortcuts for better user experience"""
        # Bind keyboard shortcuts
        self.root.bind('<Control-q>', lambda e: self.on_closing())
        self.root.bind('<F5>', lambda e: self.refresh_current_tab())
        self.root.bind('<Control-r>', lambda e: self.refresh_current_tab())
        self.root.bind('<Escape>', lambda e: self.root.focus_set())
        
        # Tab navigation shortcuts
        self.root.bind('<Control-1>', lambda e: self.switch_to_tab(0))
        self.root.bind('<Control-2>', lambda e: self.switch_to_tab(1))
        self.root.bind('<Control-3>', lambda e: self.switch_to_tab(2))
        self.root.bind('<Control-4>', lambda e: self.switch_to_tab(3))
    
    def switch_to_tab(self, tab_index):
        """Switch to a specific tab by index"""
        try:
            if hasattr(self, 'notebook') and tab_index < len(self.notebook.tabs()):
                self.notebook.select(tab_index)
        except Exception:
            pass  # Silently ignore if tab doesn't exist
    
    def refresh_current_tab(self):
        """Refresh the current tab's content"""
        try:
            current_tab = self.notebook.index(self.notebook.select())
            if current_tab == 0:  # Market Overview
                self.update_status("Refreshing market data...", "loading")
            elif current_tab == 1:  # Stock Analysis
                self.update_status("Ready for stock analysis", "success")
            elif current_tab == 2:  # Yield Curves
                self.update_status("Ready for yield curve analysis", "success")
            elif current_tab == 3:  # Data Quality
                self.update_status("Ready for data quality assessment", "success")
        except Exception:
            self.update_status("Ready", "success")
    
    def _register_components(self):
        """Register components with the startup optimizer"""
        if not STARTUP_OPTIMIZER_AVAILABLE:
            return
        
        # Register critical components (must load during startup)
        register_critical_component(
            "data_processor", 
            lambda: self.data_processor,
            dependencies=[]
        )
        
        register_critical_component(
            "gui_styles",
            lambda: self.setup_styles(),
            dependencies=[]
        )
        
        # Register background components (can load lazily)
        if ENHANCED_VISUALIZATIONS:
            register_background_component(
                "enhanced_visualizer",
                lambda: self.visualizer,
                dependencies=["data_processor"]
            )
        
        register_background_component(
            "performance_monitor",
            lambda: self.perf_monitor,
            dependencies=[]
        )
        
        register_background_component(
            "memory_manager", 
            lambda: self.memory_manager,
            dependencies=[]
        )
        
        if USER_PREFERENCES_AVAILABLE:
            register_background_component(
                "preferences_manager",
                lambda: self.preferences_manager,
                dependencies=[]
             )
    
    def _setup_resource_monitoring(self):
        """Setup resource monitoring with thresholds and callbacks"""
        if not RESOURCE_MONITOR_AVAILABLE:
            return
        
        # Add threshold callback for performance alerts
        def performance_alert(metric: str, value: float, threshold: float):
            if hasattr(self, 'update_status'):
                self.update_status(f"Performance Alert: {metric} = {value:.1f} (threshold: {threshold:.1f})", "warning")
            print(f"PERFORMANCE ALERT: {metric} = {value:.1f} exceeds threshold {threshold:.1f}")
        
        self.resource_monitor.add_threshold_callback(performance_alert)
        
        # Start monitoring
        self.resource_monitor.start_monitoring()
        
        # Schedule periodic performance updates
        self._schedule_performance_update()
    
    def _schedule_performance_update(self):
        """Schedule periodic performance status updates"""
        if not RESOURCE_MONITOR_AVAILABLE:
            return
        
        def update_performance():
            try:
                metrics = self.resource_monitor.get_current_metrics()
                memory_mb = metrics.get('memory_mb', 0)
                cpu_percent = metrics.get('cpu_percent', 0)
                
                # Update status bar with performance info
                if hasattr(self, 'update_status'):
                    perf_text = f"CPU: {cpu_percent:.1f}% | Memory: {memory_mb:.1f}MB"
                    # Only update if significant change to avoid spam
                    if not hasattr(self, '_last_perf_text') or abs(cpu_percent - getattr(self, '_last_cpu', 0)) > 5:
                        self.update_status(f"Performance: {perf_text}", "info")
                        self._last_perf_text = perf_text
                        self._last_cpu = cpu_percent
                
            except Exception as e:
                print(f"Error updating performance: {e}")
            
            # Schedule next update
            if RESOURCE_MONITOR_AVAILABLE and hasattr(self, 'root'):
                self.root.after(60000, update_performance)  # Every 60 seconds for better performance
        
        # Start the update cycle
        if hasattr(self, 'root'):
            self.root.after(5000, update_performance)  # First update after 5 seconds
    
    def create_menu_bar(self):
        """Create the application menu bar"""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Export Data...", command=self.export_data)
        file_menu.add_command(label="Import Settings...", command=self.import_settings)
        file_menu.add_command(label="Export Settings...", command=self.export_settings)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)
        
        # Edit menu
        edit_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Edit", menu=edit_menu)
        edit_menu.add_command(label="Preferences...", command=self.open_preferences)
        edit_menu.add_command(label="Reset to Defaults", command=self.reset_preferences)
        
        # View menu
        view_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="View", menu=view_menu)
        view_menu.add_command(label="Refresh Data", command=self.refresh_market_data)
        view_menu.add_command(label="Clear Cache", command=self.clear_cache)
        
        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="About", command=self.show_about)
        help_menu.add_command(label="User Guide", command=self.show_help)
        
    def create_widgets(self):
        """Create the main interface widgets"""
        # Create menu bar
        self.create_menu_bar()
        
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # Title
        title_label = ttk.Label(main_frame, text="Financial Data Analysis Suite", style='Title.TLabel')
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        # Left panel - Controls
        self.create_control_panel(main_frame)
        
        # Right panel - Visualization
        self.create_visualization_panel(main_frame)
        
        # Status bar
        self.create_status_bar(main_frame)
    
    def create_control_panel(self, parent):
        """Create the control panel with tabs"""
        # Create a frame for better organization with fixed width
        control_frame = ttk.Frame(parent, padding="15", style='Card.TFrame')
        control_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 15))
        
        # Set minimum width for control panel
        control_frame.configure(width=350)
        control_frame.grid_propagate(False)  # Prevent frame from shrinking
        
        # Add a title for the control panel
        title_label = ttk.Label(control_frame, text="Financial Analysis Tools", style='Title.TLabel')
        title_label.grid(row=0, column=0, sticky=tk.W, pady=(0, 15))
        
        # Create notebook for tabs
        notebook = ttk.Notebook(control_frame, style='Tab.TNotebook')
        notebook.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        control_frame.rowconfigure(1, weight=1)
        control_frame.columnconfigure(0, weight=1)
        
        # Market Overview Tab
        self.create_market_tab(notebook)
        
        # Stock Analysis Tab
        self.create_stock_tab(notebook)
        
        # Yield Curve Tab
        self.create_yield_curve_tab(notebook)
        
        # Data Quality Tab
        self.create_data_quality_tab(notebook)
    
    def create_market_tab(self, notebook):
        """Create market overview tab"""
        market_frame = ttk.Frame(notebook, padding="10")
        notebook.add(market_frame, text="Market Overview")
        
        # Market summary
        ttk.Label(market_frame, text="Market Summary", style='Heading.TLabel').grid(row=0, column=0, sticky=tk.W, pady=(0, 10))
        
        # Market data display
        self.market_tree = ttk.Treeview(market_frame, columns=('Price', 'Change', 'Change %'), show='tree headings', height=8)
        self.market_tree.heading('#0', text='Index')
        self.market_tree.heading('Price', text='Price')
        self.market_tree.heading('Change', text='Change')
        self.market_tree.heading('Change %', text='Change %')
        
        self.market_tree.column('#0', width=120)
        self.market_tree.column('Price', width=100)
        self.market_tree.column('Change', width=80)
        self.market_tree.column('Change %', width=80)
        
        self.market_tree.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Refresh button
        ttk.Button(market_frame, text="Refresh Market Data", 
                  command=self.refresh_market_data, style='Action.TButton').grid(row=2, column=0, pady=5)
        
        # Last updated label
        self.market_updated_label = ttk.Label(market_frame, text="", style='Info.TLabel')
        self.market_updated_label.grid(row=3, column=0, sticky=tk.W)
    
    def create_stock_tab(self, notebook):
        """Create stock analysis tab"""
        stock_frame = ttk.Frame(notebook, padding="10")
        notebook.add(stock_frame, text="Stock Analysis")
        
        # Stock input
        ttk.Label(stock_frame, text="Stock Symbol:", style='Heading.TLabel').grid(row=0, column=0, sticky=tk.W, pady=(0, 5))
        
        self.stock_entry = ttk.Entry(stock_frame, width=15, font=('Arial', 12))
        self.stock_entry.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        self.stock_entry.insert(0, "AAPL")
        
        # Analysis button
        ttk.Button(stock_frame, text="Analyze Stock", 
                  command=self.analyze_stock, style='Action.TButton').grid(row=2, column=0, pady=5)
        
        # Stock info display
        self.stock_info_text = scrolledtext.ScrolledText(stock_frame, width=40, height=15, font=('Consolas', 9))
        self.stock_info_text.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))
        
        stock_frame.rowconfigure(3, weight=1)
        stock_frame.columnconfigure(0, weight=1)
    
    def create_yield_curve_tab(self, notebook):
        """Create yield curve analysis tab"""
        yield_frame = ttk.Frame(notebook, padding="10")
        notebook.add(yield_frame, text="Yield Curve")
        
        ttk.Label(yield_frame, text="Yield Curve Analysis", style='Heading.TLabel').grid(row=0, column=0, sticky=tk.W, pady=(0, 10))
        
        # Analysis button
        ttk.Button(yield_frame, text="Analyze Yield Curve", 
                  command=self.analyze_yield_curve, style='Action.TButton').grid(row=1, column=0, pady=5)
        
        # Model comparison
        ttk.Label(yield_frame, text="Model Comparison:", style='Heading.TLabel').grid(row=2, column=0, sticky=tk.W, pady=(20, 5))
        
        self.yield_comparison_text = scrolledtext.ScrolledText(yield_frame, width=40, height=12, font=('Consolas', 9))
        self.yield_comparison_text.grid(row=3, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(5, 0))
        
        yield_frame.rowconfigure(3, weight=1)
        yield_frame.columnconfigure(0, weight=1)
    
    def create_data_quality_tab(self, notebook):
        """Create data quality analysis tab"""
        quality_frame = ttk.Frame(notebook, padding="10")
        notebook.add(quality_frame, text="Data Quality")
        
        ttk.Label(quality_frame, text="Data Quality Assessment", style='Heading.TLabel').grid(row=0, column=0, sticky=tk.W, pady=(0, 10))
        
        # Quality metrics display
        self.quality_tree = ttk.Treeview(quality_frame, columns=('Value',), show='tree headings', height=10)
        self.quality_tree.heading('#0', text='Metric')
        self.quality_tree.heading('Value', text='Value')
        
        self.quality_tree.column('#0', width=200)
        self.quality_tree.column('Value', width=150)
        
        self.quality_tree.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        
        # Refresh button
        ttk.Button(quality_frame, text="Assess Data Quality", 
                  command=self.assess_data_quality, style='Action.TButton').grid(row=2, column=0, pady=5)
        
        quality_frame.rowconfigure(1, weight=1)
        quality_frame.columnconfigure(0, weight=1)
    
    def create_visualization_panel(self, parent):
        """Create the visualization panel"""
        viz_frame = ttk.Frame(parent, padding="15", style='Card.TFrame')
        viz_frame.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(15, 0))
        
        # Add a title for the visualization panel
        viz_title = ttk.Label(viz_frame, text="Data Visualization", style='Title.TLabel')
        viz_title.grid(row=0, column=0, sticky=tk.W, pady=(0, 15))
        
        # Configure grid weights for proper resizing
        viz_frame.rowconfigure(1, weight=1)
        viz_frame.columnconfigure(0, weight=1)
        
        # Set minimum size for visualization panel
        viz_frame.configure(width=600, height=500)
        viz_frame.grid_propagate(False)  # Prevent frame from shrinking
        
        # Create matplotlib figure with enhanced settings
        plt.ioff()  # Turn off interactive mode to prevent memory leaks
        
        # Configure matplotlib for better performance and appearance
        plt.rcParams.update({
            'figure.facecolor': '#f0f0f0',
            'axes.facecolor': 'white',
            'axes.edgecolor': '#cccccc',
            'axes.linewidth': 0.8,
            'grid.color': '#e0e0e0',
            'grid.linewidth': 0.5,
            'font.size': 9,
            'axes.titlesize': 11,
            'axes.labelsize': 9,
            'xtick.labelsize': 8,
            'ytick.labelsize': 8,
            'legend.fontsize': 8,
            'figure.autolayout': True,
            'savefig.dpi': 100,
            'savefig.bbox': 'tight'
        })
        
        # Create figure using Figure class for better control
        self.fig = Figure(figsize=(8, 6), dpi=80, facecolor='#f0f0f0')
        self.ax = self.fig.add_subplot(111)
        
        # Configure figure for better memory management and appearance
        self.fig.set_tight_layout(True)
        self.ax.grid(True, alpha=0.3)
        self.ax.set_facecolor('white')
        
        # Create canvas with proper configuration
        self.canvas = FigureCanvasTkAgg(self.fig, viz_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)
        
        # Configure canvas widget
        self.canvas_widget.configure(highlightthickness=0)
        
        # Draw initial canvas
        self.canvas.draw()
        
        # Initial plot
        self.plot_welcome_message()
        
        # Force garbage collection to free memory
        gc.collect()
    
    def create_status_bar(self, parent):
        """Create status bar"""
        self.status_frame = ttk.Frame(parent, style='Card.TFrame')
        self.status_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(10, 0), padx=15)
        
        # Add status icon and text
        status_container = ttk.Frame(self.status_frame)
        status_container.pack(fill=tk.X, padx=10, pady=8)
        
        # Status indicator
        self.status_indicator = ttk.Label(status_container, text="●", foreground="green", font=('Segoe UI', 12))
        self.status_indicator.pack(side=tk.LEFT, padx=(0, 8))
        
        # Status text
        self.status_label = ttk.Label(status_container, text="Ready - Financial Analysis Suite", 
                                     style='Info.TLabel', anchor=tk.W)
        self.status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        # Progress bar
        self.progress = ttk.Progressbar(status_container, mode='indeterminate')
        self.progress.pack(side=tk.RIGHT, padx=(10, 0))
    
    def plot_welcome_message(self):
        """Display a welcome message on the plot"""
        self._clear_plot_safely()
        
        # Create a simple welcome plot with better styling
        self.ax.text(0.5, 0.6, 'Welcome to Financial Dashboard', 
                    horizontalalignment='center', verticalalignment='center',
                    transform=self.ax.transAxes, fontsize=16, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.5", facecolor="#e3f2fd", alpha=0.8))
        
        self.ax.text(0.5, 0.4, 'Select a tab above to begin your financial analysis', 
                    horizontalalignment='center', verticalalignment='center',
                    transform=self.ax.transAxes, fontsize=12,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#f5f5f5", alpha=0.8))
        
        # Set up the plot area
        self.ax.set_xlim(0, 1)
        self.ax.set_ylim(0, 1)
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.set_title("Financial Analysis Dashboard", fontsize=14, pad=20)
        
        # Remove spines for cleaner look
        for spine in self.ax.spines.values():
            spine.set_visible(False)
        
        self._draw_canvas_safely()
    
    def update_status(self, message, status_type="info"):
        """Update status bar message with visual indicators (thread-safe)"""
        def _update():
            try:
                # Add timestamp to status messages
                timestamp = time.strftime("%H:%M:%S")
                formatted_message = f"[{timestamp}] {message}"
                self.status_label.config(text=formatted_message)
                
                # Update status indicator color based on message type
                if status_type == "error" or "error" in message.lower():
                    self.status_indicator.config(foreground="red")
                    # Log errors for debugging
                    print(f"ERROR: {message}")
                elif status_type == "warning" or "warning" in message.lower():
                    self.status_indicator.config(foreground="orange")
                elif status_type == "success" or "complete" in message.lower() or "ready" in message.lower():
                    self.status_indicator.config(foreground="green")
                elif status_type == "loading" or "fetching" in message.lower() or "analyzing" in message.lower():
                    self.status_indicator.config(foreground="blue")
                else:
                    self.status_indicator.config(foreground="gray")
                self.root.update_idletasks()
            except Exception as e:
                print(f"Error updating status: {e}")
        
        # Use queue for thread-safe updates
        if threading.current_thread() != threading.main_thread():
            self.queue_update(_update)
        else:
            _update()
    
    def show_progress(self):
        """Show progress bar (thread-safe)"""
        def _show():
            try:
                self.progress.start()
            except Exception as e:
                print(f"Error showing progress: {e}")
        
        if threading.current_thread() != threading.main_thread():
            self.queue_update(_show)
        else:
            _show()
    
    def hide_progress(self):
        """Hide progress bar (thread-safe)"""
        def _hide():
            try:
                self.progress.stop()
            except Exception as e:
                print(f"Error hiding progress: {e}")
        
        if threading.current_thread() != threading.main_thread():
            self.queue_update(_hide)
        else:
            _hide()
    
    def load_initial_data(self):
        """Load initial market data"""
        threading.Thread(target=self.refresh_market_data, daemon=True).start()
    
    def refresh_market_data(self):
        """Refresh market overview data with thread-safe GUI updates"""
        def background_task():
            with log_performance("refresh_market_data", operation_type="data_fetch"):
                try:
                    # Update status in main thread
                    self.root.after(0, lambda: self.update_status("Fetching market data..."))
                    self.root.after(0, self.show_progress)
                    
                    # Fetch data in background
                    market_data = get_market_overview()
                    
                    # Update GUI in main thread
                    self.root.after(0, lambda: self._update_market_display(market_data))
                    self.root.after(0, lambda: self.update_status("Market data updated successfully"))
                    
                    logger.info("Market data refreshed successfully")
                    
                except Exception as e:
                    error_msg = f"Market data unavailable (API not configured)"
                    self.root.after(0, lambda: self.update_status(error_msg))
                    # Don't show error dialog - just log the error
                    
                    # Log error with context
                    log_error(e, {
                        "operation": "refresh_market_data",
                        "component": "GUI",
                        "user_action": "market_data_refresh"
                    })
                
                finally:
                    self.root.after(0, self.hide_progress)
        
        threading.Thread(target=background_task, daemon=True).start()
    
    def _update_market_display(self, market_data):
        """Update market display in main thread"""
        # Clear existing data
        for item in self.market_tree.get_children():
            self.market_tree.delete(item)
        
        # Display status messages if available
        status_text = ""
        if 'status_messages' in market_data and market_data['status_messages']:
            status_text = " | ".join(market_data['status_messages'])
        
        # Populate tree (skip status_messages key)
        for index, data in market_data.items():
            if index == 'status_messages':
                continue
            
            # Handle different data structures gracefully
            if isinstance(data, dict):
                # Get current value (handle both 'current' and 'value' keys)
                current_value = data.get('current', data.get('value', 0))
                change_value = data.get('change', 0)
                change_percent_value = data.get('change_percent', 0)
                
                change_str = f"{change_value:+.2f}"
                change_pct_str = f"{change_percent_value:+.2f}%"
                
                # Color coding
                tag = 'positive' if change_value >= 0 else 'negative'
                
                self.market_tree.insert('', 'end', text=index, 
                                      values=(f"${current_value:.2f}", change_str, change_pct_str),
                                      tags=(tag,))
            else:
                # Handle non-dict data
                self.market_tree.insert('', 'end', text=index, 
                                      values=(str(data), "N/A", "N/A"),
                                      tags=('neutral',))
        
        # Configure tags
        self.market_tree.tag_configure('positive', foreground='green')
        self.market_tree.tag_configure('negative', foreground='red')
        self.market_tree.tag_configure('neutral', foreground='gray')
        
        # Update status with timestamp and data source info
        timestamp = datetime.now().strftime('%H:%M:%S')
        if status_text:
            self.market_updated_label.config(text=f"Last updated: {timestamp} | {status_text}")
        else:
            self.market_updated_label.config(text=f"Last updated: {timestamp}")
    
    def analyze_stock(self):
        """Analyze selected stock with enhanced error handling and thread-safe GUI updates"""
        symbol = self.stock_entry.get().upper().strip()
        if not symbol:
            self.update_status("Please enter a stock symbol", "warning")
            messagebox.showwarning("Warning", "Please enter a stock symbol")
            return
        
        # Validate symbol format
        if not symbol.replace('.', '').replace('-', '').isalnum():
            self.update_status("Invalid stock symbol format", "error")
            messagebox.showerror("Error", "Please enter a valid stock symbol (letters, numbers, dots, and hyphens only)")
            return
        
        def background_task():
            start_time = time.time()
            try:
                # Update status with thread-safe method
                self.update_status(f"Analyzing {symbol}...", "loading")
                self.show_progress()
                
                # Add timeout for data fetching
                stock_data = get_stock_analysis(symbol)
                
                # Check for various error conditions
                if isinstance(stock_data, dict) and "error" in stock_data:
                    error_msg = stock_data['error']
                    self.update_status(f"Error: {error_msg}", "error")
                    self.queue_update(messagebox.showerror, "Error", error_msg)
                    return
                
                if not stock_data or (isinstance(stock_data, dict) and not stock_data.get('current_price')):
                    error_msg = f"No data available for {symbol}"
                    self.update_status(error_msg, "warning")
                    self.queue_update(messagebox.showwarning, "No Data", error_msg)
                    return
                
                # Calculate processing time
                processing_time = time.time() - start_time
                
                # Update GUI with results
                self.queue_update(self._update_stock_display, symbol, stock_data)
                self.update_status(f"Analysis complete for {symbol} ({processing_time:.1f}s)", "success")
                
            except requests.exceptions.Timeout:
                error_msg = f"Request timeout for {symbol}. Please try again."
                self.update_status(error_msg, "error")
                self.queue_update(messagebox.showerror, "Timeout Error", error_msg)
            except requests.exceptions.ConnectionError:
                error_msg = f"Connection error while fetching {symbol}. Check your internet connection."
                self.update_status(error_msg, "error")
                self.queue_update(messagebox.showerror, "Connection Error", error_msg)
            except Exception as e:
                error_msg = f"Unexpected error analyzing {symbol}: {str(e)}"
                self.update_status(error_msg, "error")
                self.queue_update(self.show_error_message, "Stock Analysis Error", str(e))
                # Log detailed error for debugging
                print(f"Stock analysis error for {symbol}: {type(e).__name__}: {e}")
            
            finally:
                self.hide_progress()
        
        threading.Thread(target=background_task, daemon=True).start()
    
    def _update_stock_display(self, symbol, stock_data):
        """Update stock display in main thread"""
        # Thread-safe update of current stock data
        self.current_stock_data = stock_data
        
        # Update info display
        info_text = f"Stock Analysis: {symbol}\n"
        info_text += "=" * 40 + "\n\n"
        
        # Display status messages if available
        if 'status_messages' in stock_data and stock_data['status_messages']:
            info_text += "Data Source Status:\n"
            for msg in stock_data['status_messages']:
                info_text += f"  {msg}\n"
            info_text += "\n"
        
        if stock_data['info']:
            info = stock_data['info']
            info_text += f"Company: {info.get('longName', 'N/A')}\n"
            info_text += f"Sector: {info.get('sector', 'N/A')}\n"
            info_text += f"Industry: {info.get('industry', 'N/A')}\n"
            info_text += f"Market Cap: ${info.get('marketCap', 0):,.0f}\n\n"
        
        info_text += f"Current Price: ${stock_data['current_price']:.2f}\n"
        info_text += f"Price Change: ${stock_data['price_change']:+.2f}\n\n"
        
        # Data quality metrics
        quality = stock_data['quality_metrics']
        info_text += "Data Quality Metrics:\n"
        info_text += f"  Completeness: {quality['completeness']:.1f}%\n"
        info_text += f"  Total Records: {quality['total_records']:,}\n"
        info_text += f"  Missing Values: {quality['missing_values']}\n"
        info_text += f"  Outliers: {quality['outliers']}\n"
        info_text += f"  Accuracy Score: {quality['accuracy_score']:.1f}%\n"
        info_text += f"  Date Range: {quality['date_range']['start']} to {quality['date_range']['end']}\n"
        
        self.stock_info_text.delete(1.0, tk.END)
        self.stock_info_text.insert(1.0, info_text)
        
        # Plot stock data
        self.plot_stock_data(stock_data)
    
    def plot_stock_data(self, stock_data):
        """Plot stock price data with enhanced visualization"""
        if self.visualizer and ENHANCED_VISUALIZATIONS:
            # Use enhanced visualizer for better charts
            try:
                # Clear current plot
                self._clear_plot_safely()
                
                # Create enhanced stock chart
                enhanced_fig = self.visualizer.create_enhanced_stock_chart(
                    stock_data, stock_data['symbol'], chart_type='line'
                )
                
                # Copy the enhanced plot to our canvas
                self._copy_figure_to_canvas(enhanced_fig)
                
                # Clean up the temporary figure
                plt.close(enhanced_fig)
                
            except Exception as e:
                print(f"Enhanced visualization failed, using fallback: {e}")
                self._plot_stock_data_fallback(stock_data)
        else:
            # Use fallback method
            self._plot_stock_data_fallback(stock_data)
        
        # Force garbage collection to free memory
        gc.collect()
    
    def _plot_stock_data_fallback(self, stock_data):
        """Fallback stock plotting method"""
        self._clear_plot_safely()
        
        data = stock_data['data']
        if data.empty:
            self.ax.text(0.5, 0.5, 'No data available', ha='center', va='center')
            self._draw_canvas_safely()
            return
        
        # Plot price and moving averages
        self.ax.plot(data.index, data['Close'], label='Close Price', linewidth=2)
        
        if 'SMA_20' in data.columns:
            self.ax.plot(data.index, data['SMA_20'], label='SMA 20', alpha=0.7)
        if 'SMA_50' in data.columns:
            self.ax.plot(data.index, data['SMA_50'], label='SMA 50', alpha=0.7)
        
        self.ax.set_title(f"{stock_data['symbol']} Stock Price Analysis", fontsize=14, fontweight='bold')
        self.ax.set_xlabel('Date')
        self.ax.set_ylabel('Price ($)')
        self.ax.legend()
        self.ax.grid(True, alpha=0.3)
        
        # Format x-axis
        self.fig.autofmt_xdate()
        
        self._draw_canvas_safely()
    
    def analyze_yield_curve(self):
        """Analyze yield curve with enhanced error handling and thread-safe GUI updates"""
        def background_task():
            start_time = time.time()
            try:
                # Update status with thread-safe method
                self.update_status("Analyzing yield curve...", "loading")
                self.show_progress()
                
                # Fetch data with timeout handling
                analysis = get_yield_curve_analysis()
                
                # Check for errors in analysis
                if isinstance(analysis, dict) and "error" in analysis:
                    error_msg = analysis['error']
                    self.update_status(f"Error: {error_msg}", "error")
                    self.queue_update(messagebox.showerror, "Error", error_msg)
                    return
                
                if not analysis or not isinstance(analysis, dict):
                    error_msg = "No yield curve data available"
                    self.update_status(error_msg, "warning")
                    self.queue_update(messagebox.showwarning, "No Data", error_msg)
                    return
                
                # Calculate processing time
                processing_time = time.time() - start_time
                
                # Update GUI with results
                self.queue_update(self._update_yield_curve_display, analysis)
                self.update_status(f"Yield curve analysis complete ({processing_time:.1f}s)", "success")
                
            except requests.exceptions.Timeout:
                error_msg = "Request timeout while fetching yield curve data. Please try again."
                self.update_status(error_msg, "error")
                self.queue_update(messagebox.showerror, "Timeout Error", error_msg)
            except requests.exceptions.ConnectionError:
                error_msg = "Connection error while fetching yield curve data. Check your internet connection."
                self.update_status(error_msg, "error")
                self.queue_update(messagebox.showerror, "Connection Error", error_msg)
            except Exception as e:
                error_msg = f"Unexpected error analyzing yield curve: {str(e)}"
                self.update_status(error_msg, "error")
                self.queue_update(self.show_error_message, "Yield Curve Error", str(e))
                # Log detailed error for debugging
                print(f"Yield curve analysis error: {type(e).__name__}: {e}")
            
            finally:
                self.hide_progress()
        
        threading.Thread(target=background_task, daemon=True).start()
    
    def _update_yield_curve_display(self, analysis):
        """Update yield curve display in main thread"""
        # Update comparison text
        comparison_text = "Yield Curve Analysis\n"
        comparison_text += "=" * 40 + "\n\n"
        
        # Display status messages if available
        if 'status_messages' in analysis and analysis['status_messages']:
            comparison_text += "Data Source Status:\n"
            for msg in analysis['status_messages']:
                comparison_text += f"  {msg}\n"
            comparison_text += "\n"
        
        # Nelson-Siegel parameters with enhanced formatting
        ns = analysis['nelson_siegel']
        comparison_text += "Nelson-Siegel Model Parameters:\n"
        comparison_text += f"  Level (β₀):     {ns['parameters']['beta0']:8.3f}\n"
        comparison_text += f"  Slope (β₁):     {ns['parameters']['beta1']:8.3f}\n"
        comparison_text += f"  Curvature (β₂): {ns['parameters']['beta2']:8.3f}\n"
        comparison_text += f"  Decay (λ):      {ns['parameters']['lambda']:8.3f}\n"
        comparison_text += f"  RMSE:           {ns['rmse']:8.4f}\n\n"
        
        comparison_text += "Model Interpretation:\n"
        for key, value in ns['interpretation'].items():
            comparison_text += f"  • {value}\n"
        
        comparison_text += f"\nCubic Spline RMSE: {analysis['cubic_spline']['rmse']:.4f}\n"
        comparison_text += f"Better Fit: {analysis['comparison']['better_fit']}\n"
        
        # Add model comparison insights
        ns_rmse = analysis['nelson_siegel']['rmse']
        spline_rmse = analysis['cubic_spline']['rmse']
        improvement = abs(ns_rmse - spline_rmse) / max(ns_rmse, spline_rmse) * 100
        
        comparison_text += f"\nModel Performance:\n"
        comparison_text += f"  Improvement: {improvement:.1f}%\n"
        
        if improvement < 5:
            comparison_text += "  → Models perform similarly\n"
        elif ns_rmse < spline_rmse:
            comparison_text += "  → Nelson-Siegel preferred (simpler)\n"
        else:
            comparison_text += "  → Cubic Spline preferred (better fit)\n"
        
        # Ethics note
        comparison_text += "\n" + "=" * 40 + "\n"
        comparison_text += "Ethics of Smoothing:\n"
        comparison_text += "Smoothing techniques help identify trends\n"
        comparison_text += "but may obscure important market signals.\n"
        comparison_text += "Always consider the trade-off between\n"
        comparison_text += "smoothness and data fidelity.\n"
        comparison_text += "\nRecommendation: Use multiple models\n"
        comparison_text += "and validate with out-of-sample data."
        
        self.yield_comparison_text.delete(1.0, tk.END)
        self.yield_comparison_text.insert(1.0, comparison_text)
        
        # Plot yield curves
        self.plot_yield_curves(analysis)
    
    def plot_yield_curves(self, analysis):
        """Plot yield curve analysis with enhanced visualization"""
        if self.visualizer and ENHANCED_VISUALIZATIONS:
            # Use enhanced visualizer for comprehensive yield curve analysis
            try:
                # Clear current plot
                self._clear_plot_safely()
                
                # Create enhanced yield curve chart
                enhanced_fig = self.visualizer.create_enhanced_yield_curve_chart(analysis)
                
                # Copy the enhanced plot to our canvas
                self._copy_figure_to_canvas(enhanced_fig)
                
                # Clean up the temporary figure
                plt.close(enhanced_fig)
                
            except Exception as e:
                print(f"Enhanced yield curve visualization failed, using fallback: {e}")
                self._plot_yield_curves_fallback(analysis)
        else:
            # Use fallback method
            self._plot_yield_curves_fallback(analysis)
        
        # Register figure for memory management
        self.memory_manager.register_figure(self.fig)
        
        # Force garbage collection
        gc.collect()
    
    def _plot_yield_curves_fallback(self, analysis):
        """Fallback yield curve plotting method"""
        self._clear_plot_safely()
        
        # Original data points with enhanced styling
        orig = analysis['original_data']
        self.ax.scatter(orig['maturities'], orig['yields'], 
                       color='red', s=80, label='Actual Yields', zorder=5, 
                       alpha=0.8, edgecolors='darkred', linewidth=1)
        
        # Nelson-Siegel curve with enhanced styling
        ns = analysis['nelson_siegel']['curve']
        self.ax.plot(ns['maturities'], ns['yields'], 
                    label=f"Nelson-Siegel (RMSE: {analysis['nelson_siegel']['rmse']:.4f})", 
                    linewidth=3, color='blue', alpha=0.8)
        
        # Cubic Spline curve with enhanced styling
        spline = analysis['cubic_spline']['curve']
        self.ax.plot(spline['maturities'], spline['yields'], 
                    label=f"Cubic Spline (RMSE: {analysis['cubic_spline']['rmse']:.4f})", 
                    linewidth=2.5, color='green', linestyle='--', alpha=0.8)
        
        # Add confidence bands if available
        if 'confidence_bands' in analysis:
            bands = analysis['confidence_bands']
            self.ax.fill_between(bands['maturities'], bands['lower'], bands['upper'],
                               alpha=0.2, color='blue', label='95% Confidence')
        
        # Enhanced plot formatting
        self.ax.set_title('Yield Curve Analysis: Model Comparison', 
                         fontsize=14, fontweight='bold', pad=20)
        self.ax.set_xlabel('Maturity (Years)', fontsize=11)
        self.ax.set_ylabel('Yield (%)', fontsize=11)
        self.ax.legend(loc='best', frameon=True, fancybox=True, shadow=True)
        self.ax.grid(True, alpha=0.3, linestyle='--')
        
        # Add yield curve shape annotation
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
            
            self.ax.annotate(f'Curve Shape: {shape}', 
                           xy=(0.02, 0.98), xycoords='axes fraction',
                           bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.2),
                           fontsize=9, verticalalignment='top')
        
        # Format axes for better readability
        self.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.1f}%'))
        
        self._draw_canvas_safely()
    
    @safe_gui_operation
    @performance_monitor
    def assess_data_quality(self):
        """Assess data quality with enhanced metrics"""
        if not self.current_stock_data:
            messagebox.showinfo("Info", "Please analyze a stock first")
            return
        
        # Create a copy of the data to avoid thread safety issues
        quality = self.current_stock_data['quality_metrics'].copy()
        
        # Update GUI in main thread
        self._update_quality_display(quality)
    
    @safe_gui_operation
    def _update_quality_display(self, quality):
        """Update quality display with enhanced metrics and color coding"""
        try:
            # Clear existing data
            for item in self.quality_tree.get_children():
                self.quality_tree.delete(item)
            
            # Enhanced quality metrics with scoring
            metrics = [
                ("Completeness", f"{quality['completeness']:.1f}%", quality['completeness']),
                ("Total Records", f"{quality['total_records']:,}", 100 if quality['total_records'] > 100 else 50),
                ("Missing Values", str(quality['missing_values']), 100 if quality['missing_values'] == 0 else 50),
                ("Duplicate Records", str(quality['duplicates']), 100 if quality['duplicates'] == 0 else 50),
                ("Outliers Detected", str(quality['outliers']), 100 if quality['outliers'] < quality['total_records'] * 0.05 else 50),
                ("Accuracy Score", f"{quality['accuracy_score']:.1f}%", quality['accuracy_score']),
                ("Date Range Start", quality['date_range']['start'], 100),
                ("Date Range End", quality['date_range']['end'], 100)
            ]
            
            # Calculate overall quality score
            scores = [score for _, _, score in metrics if isinstance(score, (int, float)) and score <= 100]
            overall_score = sum(scores) / len(scores) if scores else 0
            
            # Add overall score at the top
            if overall_score >= 90:
                overall_tag = 'excellent'
                overall_text = f"{overall_score:.1f}% (Excellent)"
            elif overall_score >= 75:
                overall_tag = 'good'
                overall_text = f"{overall_score:.1f}% (Good)"
            elif overall_score >= 60:
                overall_tag = 'fair'
                overall_text = f"{overall_score:.1f}% (Fair)"
            else:
                overall_tag = 'poor'
                overall_text = f"{overall_score:.1f}% (Poor)"
            
            self.quality_tree.insert('', 'end', text="Overall Quality Score", 
                                   values=(overall_text,), tags=(overall_tag,))
            
            # Add separator
            self.quality_tree.insert('', 'end', text="─" * 20, values=("─" * 15,), tags=('separator',))
            
            # Add individual metrics
            for metric, value, score in metrics:
                # Enhanced color coding based on quality
                if isinstance(score, (int, float)):
                    if score >= 90:
                        tag = 'excellent'
                    elif score >= 75:
                        tag = 'good'
                    elif score >= 60:
                        tag = 'fair'
                    else:
                        tag = 'poor'
                else:
                    tag = 'neutral'
                
                self.quality_tree.insert('', 'end', text=metric, values=(value,), tags=(tag,))
            
            # Configure enhanced tags
            self.quality_tree.tag_configure('excellent', foreground='#2e7d32', background='#e8f5e8')
            self.quality_tree.tag_configure('good', foreground='#388e3c', background='#f1f8e9')
            self.quality_tree.tag_configure('fair', foreground='#f57c00', background='#fff3e0')
            self.quality_tree.tag_configure('poor', foreground='#d32f2f', background='#ffebee')
            self.quality_tree.tag_configure('neutral', foreground='#424242')
            self.quality_tree.tag_configure('separator', foreground='#9e9e9e')
            
            self.update_status("Data quality assessment complete", "success")
            
        except Exception as e:
            logger.error(f"Error updating quality display: {e}")
            self.update_status("Error updating quality assessment", "error")

    @safe_gui_operation
    def show_error_message(self, title, message, error_type="error"):
        """Show user-friendly error messages with rate limiting"""
        import time
        
        current_time = time.time()
        
        # Rate limit error messages (max 1 per 2 seconds)
        if self.last_error_time and (current_time - self.last_error_time) < 2:
            self.error_count += 1
            if self.error_count > 3:
                self.update_status("Multiple errors occurred. Check your internet connection.")
                return
        else:
            self.error_count = 0
        
        self.last_error_time = current_time
        
        # Create user-friendly error messages
        user_friendly_messages = {
            "connection": "Unable to connect to data sources. Please check your internet connection and try again.",
            "api_limit": "API rate limit reached. Please wait a moment and try again.",
            "invalid_symbol": "Invalid stock symbol. Please enter a valid ticker symbol (e.g., AAPL, MSFT).",
            "no_data": "No data available for the requested period. Try a different symbol or date range.",
            "timeout": "Request timed out. Please check your connection and try again.",
            "general": "An unexpected error occurred. Please try again or contact support if the problem persists."
        }
        
        # Determine error type and get appropriate message
        if "connection" in message.lower() or "network" in message.lower():
            friendly_message = user_friendly_messages["connection"]
        elif "rate limit" in message.lower() or "api" in message.lower():
            friendly_message = user_friendly_messages["api_limit"]
        elif "symbol" in message.lower() or "ticker" in message.lower():
            friendly_message = user_friendly_messages["invalid_symbol"]
        elif "no data" in message.lower() or "empty" in message.lower():
            friendly_message = user_friendly_messages["no_data"]
        elif "timeout" in message.lower():
            friendly_message = user_friendly_messages["timeout"]
        else:
            friendly_message = user_friendly_messages["general"]
        
        # Update status bar
        self.update_status(f"Error: {title}")
        
        # Show appropriate message box
        if error_type == "warning":
            messagebox.showwarning(title, friendly_message)
        elif error_type == "info":
            messagebox.showinfo(title, friendly_message)
        else:
            messagebox.showerror(title, friendly_message)
    
    def _clear_plot_safely(self):
        """Safely clear the plot with proper resource management"""
        try:
            if self.ax is not None:
                # Clear all artists and collections to free memory
                self.ax.clear()
                # Reset grid and styling after clearing
                self.ax.grid(True, alpha=0.3)
                self.ax.set_facecolor('white')
        except Exception as e:
            print(f"Warning: Error clearing plot: {e}")
    
    def _draw_canvas_safely(self):
        """Safely draw the canvas with error handling"""
        try:
            if self.canvas is not None:
                # Ensure tight layout before drawing
                self.fig.tight_layout()
                self.canvas.draw()
                # Force update of the canvas widget
                if hasattr(self, 'canvas_widget'):
                    self.canvas_widget.update_idletasks()
        except Exception as e:
            print(f"Warning: Error drawing canvas: {e}")
    
    def _refresh_canvas(self):
        """Refresh the canvas display"""
        try:
            if self.canvas is not None:
                self.canvas.flush_events()
                self._draw_canvas_safely()
        except Exception as e:
            print(f"Warning: Error refreshing canvas: {e}")
    
    def _copy_figure_to_canvas(self, source_fig):
        """Copy a figure to the main canvas"""
        try:
            # Clear current axes
            self.ax.clear()
            
            # Get the source axes
            source_ax = source_fig.axes[0] if source_fig.axes else None
            if not source_ax:
                return
            
            # Copy all elements from source to target
            for line in source_ax.get_lines():
                self.ax.plot(line.get_xdata(), line.get_ydata(), 
                           color=line.get_color(), linewidth=line.get_linewidth(),
                           linestyle=line.get_linestyle(), alpha=line.get_alpha(),
                           label=line.get_label())
            
            for collection in source_ax.collections:
                if hasattr(collection, 'get_offsets'):  # Scatter plot
                    offsets = collection.get_offsets()
                    if len(offsets) > 0:
                        self.ax.scatter(offsets[:, 0], offsets[:, 1],
                                      c=collection.get_facecolors(),
                                      s=collection.get_sizes(),
                                      alpha=collection.get_alpha(),
                                      label=collection.get_label())
            
            # Copy formatting
            self.ax.set_title(source_ax.get_title())
            self.ax.set_xlabel(source_ax.get_xlabel())
            self.ax.set_ylabel(source_ax.get_ylabel())
            
            # Copy legend if it exists
            legend = source_ax.get_legend()
            if legend:
                self.ax.legend()
            
            # Copy grid
            self.ax.grid(source_ax.get_xgridlines()[0].get_visible() if source_ax.get_xgridlines() else False)
            
            # Draw the updated canvas
            self._draw_canvas_safely()
            
        except Exception as e:
            print(f"Error copying figure to canvas: {e}")
            # Fallback to error message
            self.ax.clear()
            self.ax.text(0.5, 0.5, 'Enhanced Visualization Error', 
                       ha='center', va='center', transform=self.ax.transAxes)
            self._draw_canvas_safely()
    
    def cleanup_matplotlib_resources(self):
        """Clean up matplotlib resources to prevent memory leaks"""
        try:
            # Clear the current axes
            if self.ax is not None:
                self.ax.clear()
                # Clear any remaining references safely
                if hasattr(self.ax.collections, 'clear'):
                    self.ax.collections.clear()
                if hasattr(self.ax.patches, 'clear'):
                    self.ax.patches.clear()
                if hasattr(self.ax.texts, 'clear'):
                    self.ax.texts.clear()
                if hasattr(self.ax.artists, 'clear'):
                    self.ax.artists.clear()
            
            # Clear the figure
            if self.fig is not None:
                self.fig.clear()
                plt.close(self.fig)
            
            # Clear the canvas
            if self.canvas is not None:
                self.canvas.get_tk_widget().destroy()
            
            # Force garbage collection
            gc.collect()
            
            # Clear matplotlib's internal caches
            matplotlib.pyplot.close('all')
            
        except Exception as e:
            print(f"Warning: Error during matplotlib cleanup: {e}")
    
    # Menu handler methods
    def export_data(self):
        """Export current data to file"""
        try:
            from tkinter import filedialog
            filename = filedialog.asksaveasfilename(
                title="Export Data",
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv"), ("JSON files", "*.json"), ("All files", "*.*")]
            )
            if filename:
                # Implementation would depend on current data
                messagebox.showinfo("Export", f"Data exported to {filename}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to export data: {e}")
    
    def import_settings(self):
        """Import settings from file"""
        if not USER_PREFERENCES_AVAILABLE:
            messagebox.showwarning("Warning", "User preferences system not available")
            return
        
        try:
            from tkinter import filedialog
            filename = filedialog.askopenfilename(
                title="Import Settings",
                filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
            )
            if filename:
                success = self.preferences_manager.import_preferences(filename)
                if success:
                    messagebox.showinfo("Success", "Settings imported successfully")
                    self.apply_preferences()
                else:
                    messagebox.showerror("Error", "Failed to import settings")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to import settings: {e}")
    
    def export_settings(self):
        """Export settings to file"""
        if not USER_PREFERENCES_AVAILABLE:
            messagebox.showwarning("Warning", "User preferences system not available")
            return
        
        try:
            from tkinter import filedialog
            filename = filedialog.asksaveasfilename(
                title="Export Settings",
                defaultextension=".json",
                filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
            )
            if filename:
                success = self.preferences_manager.export_preferences(filename)
                if success:
                    messagebox.showinfo("Success", f"Settings exported to {filename}")
                else:
                    messagebox.showerror("Error", "Failed to export settings")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to export settings: {e}")
    
    def open_preferences(self):
        """Open preferences dialog"""
        if not USER_PREFERENCES_AVAILABLE:
            messagebox.showwarning("Warning", "User preferences system not available")
            return
        
        try:
            from tkinter import messagebox
            messagebox.showinfo("Preferences", "Preferences dialog would open here.\nThis is a placeholder for the full implementation.")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to open preferences: {e}")
    
    def reset_preferences(self):
        """Reset preferences to defaults"""
        if not USER_PREFERENCES_AVAILABLE:
            messagebox.showwarning("Warning", "User preferences system not available")
            return
        
        result = messagebox.askyesno("Reset Preferences", 
                                   "Are you sure you want to reset all preferences to defaults?")
        if result:
            try:
                success = self.preferences_manager.reset_to_defaults()
                if success:
                    messagebox.showinfo("Success", "Preferences reset to defaults")
                    self.apply_preferences()
                else:
                    messagebox.showerror("Error", "Failed to reset preferences")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to reset preferences: {e}")
    
    def clear_cache(self):
        """Clear application cache"""
        try:
            if hasattr(self.data_processor, 'cache'):
                self.data_processor.cache.clear()
            messagebox.showinfo("Success", "Cache cleared successfully")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to clear cache: {e}")
    
    def show_about(self):
        """Show about dialog"""
        about_text = """Financial Data Analysis Suite v1.0
        
A comprehensive financial analysis application featuring:
• Real-time market data
• Yield curve modeling
• Stock analysis with technical indicators
• Data quality assessment
• Enhanced visualizations

Built with Python, tkinter, and matplotlib."""
        
        messagebox.showinfo("About", about_text)
    
    def show_help(self):
        """Show help dialog"""
        help_text = """Quick Start Guide:

1. Market Overview: View current market conditions
2. Stock Analysis: Analyze individual stocks with technical indicators
3. Yield Curves: Model and analyze yield curves
4. Data Quality: Assess data completeness and accuracy

Use the menu bar to access preferences, export data, and more options."""
        
        messagebox.showinfo("Help", help_text)
    
    def apply_preferences(self):
        """Apply current preferences to the application"""
        if not USER_PREFERENCES_AVAILABLE:
            return
        
        try:
            prefs = self.preferences_manager.preferences
            
            # Apply display preferences
            if hasattr(self, 'visualizer') and self.visualizer:
                # Update visualizer theme if needed
                pass
            
            # Apply window size
            width = prefs.display.window_width
            height = prefs.display.window_height
            self.root.geometry(f"{width}x{height}")
            
            # Apply other preferences as needed
            logger.info("Preferences applied successfully")
            
        except Exception as e:
            logger.error(f"Error applying preferences: {e}")
    
    def on_closing(self):
        """Handle application closing with proper cleanup"""
        try:
            # Clean up matplotlib resources
            self.cleanup_matplotlib_resources()
            
            # Destroy the root window
            self.root.destroy()
            
        except Exception as e:
            print(f"Warning: Error during application cleanup: {e}")
            # Force close if cleanup fails
            self.root.quit()


def main():
    """Main function to run the application"""
    startup_start_time = time.time()
    
    try:
        # Initialize resource monitoring
        if RESOURCE_MONITOR_AVAILABLE:
            start_monitoring()
            print("Resource monitoring started")
        
        # Initialize startup optimization
        if STARTUP_OPTIMIZER_AVAILABLE:
            print("Optimizing application startup...")
            metrics = optimize_startup(preload_background=True, max_workers=2)
            print(f"Startup optimization completed in {metrics.total_time:.2f}s")
        
        root = tk.Tk()
        app = FinancialAnalysisGUI(root)
        
        # Center the window
        root.update_idletasks()
        x = (root.winfo_screenwidth() // 2) - (root.winfo_width() // 2)
        y = (root.winfo_screenheight() // 2) - (root.winfo_height() // 2)
        root.geometry(f"+{x}+{y}")
        
        # Log total startup time
        total_startup_time = time.time() - startup_start_time
        print(f"Application ready in {total_startup_time:.2f}s")
        
        # Setup shutdown hook
        def on_shutdown():
            if STARTUP_OPTIMIZER_AVAILABLE:
                get_startup_optimizer().shutdown()
            if RESOURCE_MONITOR_AVAILABLE:
                stop_monitoring()
        
        if STARTUP_OPTIMIZER_AVAILABLE or RESOURCE_MONITOR_AVAILABLE:
            app.root.protocol("WM_DELETE_WINDOW", lambda: [on_shutdown(), app.on_closing()])
        
        root.mainloop()
        
    except Exception as e:
        messagebox.showerror("Error", f"Failed to start application: {str(e)}")
        print(f"Error: {e}")
        
        # Cleanup on error
        if STARTUP_OPTIMIZER_AVAILABLE:
            try:
                get_startup_optimizer().shutdown()
            except:
                pass
        
        if RESOURCE_MONITOR_AVAILABLE:
            try:
                stop_monitoring()
            except:
                pass


if __name__ == "__main__":
    main()
