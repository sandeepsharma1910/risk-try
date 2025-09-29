"""
Startup Optimization Module
Provides lazy loading, resource management, and performance optimization for application startup.
"""

import time
import threading
import weakref
from typing import Dict, Any, Callable, Optional, List
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging

logger = logging.getLogger(__name__)

@dataclass
class StartupMetrics:
    """Tracks startup performance metrics"""
    start_time: float = 0.0
    end_time: float = 0.0
    component_times: Dict[str, float] = None
    memory_usage: Dict[str, float] = None
    thread_count: int = 0
    
    def __post_init__(self):
        if self.component_times is None:
            self.component_times = {}
        if self.memory_usage is None:
            self.memory_usage = {}
    
    @property
    def total_time(self) -> float:
        """Total startup time in seconds"""
        return self.end_time - self.start_time if self.end_time > 0 else 0.0
    
    def add_component_time(self, component: str, duration: float):
        """Add timing for a component"""
        self.component_times[component] = duration
    
    def get_summary(self) -> str:
        """Get a summary of startup metrics"""
        summary = f"Startup completed in {self.total_time:.2f}s\n"
        summary += f"Components loaded: {len(self.component_times)}\n"
        summary += f"Thread count: {self.thread_count}\n"
        
        if self.component_times:
            summary += "\nComponent timings:\n"
            for component, duration in sorted(self.component_times.items(), 
                                            key=lambda x: x[1], reverse=True):
                summary += f"  {component}: {duration:.3f}s\n"
        
        return summary

class LazyLoader:
    """Lazy loading utility for expensive resources"""
    
    def __init__(self, loader_func: Callable, *args, **kwargs):
        """Initialize lazy loader
        
        Args:
            loader_func: Function to call when resource is needed
            *args, **kwargs: Arguments to pass to loader function
        """
        self._loader_func = loader_func
        self._args = args
        self._kwargs = kwargs
        self._loaded = False
        self._resource = None
        self._lock = threading.Lock()
    
    def __call__(self):
        """Load and return the resource"""
        if not self._loaded:
            with self._lock:
                if not self._loaded:  # Double-check locking
                    try:
                        start_time = time.time()
                        self._resource = self._loader_func(*self._args, **self._kwargs)
                        load_time = time.time() - start_time
                        logger.debug(f"Lazy loaded {self._loader_func.__name__} in {load_time:.3f}s")
                        self._loaded = True
                    except Exception as e:
                        logger.error(f"Failed to lazy load {self._loader_func.__name__}: {e}")
                        raise
        
        return self._resource
    
    @property
    def is_loaded(self) -> bool:
        """Check if resource is loaded"""
        return self._loaded
    
    def unload(self):
        """Unload the resource to free memory"""
        with self._lock:
            self._resource = None
            self._loaded = False

class ComponentManager:
    """Manages application components with lazy loading and dependency resolution"""
    
    def __init__(self):
        self._components: Dict[str, Any] = {}
        self._lazy_loaders: Dict[str, LazyLoader] = {}
        self._dependencies: Dict[str, List[str]] = {}
        self._loading_order: List[str] = []
        self._loaded_components: set = set()
        self._lock = threading.Lock()
    
    def register_component(self, name: str, loader_func: Callable, 
                         dependencies: Optional[List[str]] = None, 
                         lazy: bool = True, *args, **kwargs):
        """Register a component for loading
        
        Args:
            name: Component name
            loader_func: Function to create the component
            dependencies: List of component names this depends on
            lazy: Whether to load lazily
            *args, **kwargs: Arguments for loader function
        """
        if dependencies is None:
            dependencies = []
        
        self._dependencies[name] = dependencies
        
        if lazy:
            self._lazy_loaders[name] = LazyLoader(loader_func, *args, **kwargs)
        else:
            # Load immediately during registration
            self._components[name] = loader_func(*args, **kwargs)
            self._loaded_components.add(name)
        
        # Update loading order based on dependencies
        self._update_loading_order()
    
    def _update_loading_order(self):
        """Update the loading order based on dependencies"""
        # Topological sort to determine loading order
        visited = set()
        temp_visited = set()
        order = []
        
        def visit(node):
            if node in temp_visited:
                raise ValueError(f"Circular dependency detected involving {node}")
            if node in visited:
                return
            
            temp_visited.add(node)
            for dependency in self._dependencies.get(node, []):
                visit(dependency)
            temp_visited.remove(node)
            visited.add(node)
            order.append(node)
        
        for component in self._dependencies:
            if component not in visited:
                visit(component)
        
        self._loading_order = order
    
    def get_component(self, name: str) -> Any:
        """Get a component, loading it if necessary"""
        # Check if already loaded
        if name in self._components:
            return self._components[name]
        
        # Check if it's a lazy loader
        if name in self._lazy_loaders:
            with self._lock:
                if name not in self._components:
                    # Load dependencies first
                    for dep in self._dependencies.get(name, []):
                        self.get_component(dep)
                    
                    # Load the component
                    self._components[name] = self._lazy_loaders[name]()
                    self._loaded_components.add(name)
                
                return self._components[name]
        
        raise KeyError(f"Component '{name}' not registered")
    
    def preload_components(self, component_names: Optional[List[str]] = None, 
                          max_workers: int = 3) -> Dict[str, float]:
        """Preload components in parallel
        
        Args:
            component_names: Specific components to load, or None for all
            max_workers: Maximum number of worker threads
            
        Returns:
            Dictionary of component names to load times
        """
        if component_names is None:
            component_names = [name for name in self._loading_order 
                             if name in self._lazy_loaders and name not in self._loaded_components]
        
        load_times = {}
        
        # Load components with dependencies resolved
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            
            for name in component_names:
                if name in self._loaded_components:
                    continue
                
                # Check if dependencies are loaded
                deps_loaded = all(dep in self._loaded_components 
                                for dep in self._dependencies.get(name, []))
                
                if deps_loaded and name in self._lazy_loaders:
                    future = executor.submit(self._load_component_timed, name)
                    futures[future] = name
            
            # Collect results
            for future in as_completed(futures):
                name = futures[future]
                try:
                    load_time = future.result()
                    load_times[name] = load_time
                    logger.info(f"Preloaded {name} in {load_time:.3f}s")
                except Exception as e:
                    logger.error(f"Failed to preload {name}: {e}")
                    load_times[name] = -1
        
        return load_times
    
    def _load_component_timed(self, name: str) -> float:
        """Load a component and return the time taken"""
        start_time = time.time()
        self.get_component(name)
        return time.time() - start_time
    
    def get_loaded_components(self) -> List[str]:
        """Get list of loaded component names"""
        return list(self._loaded_components)
    
    def unload_component(self, name: str):
        """Unload a component to free memory"""
        with self._lock:
            if name in self._components:
                del self._components[name]
                self._loaded_components.discard(name)
            
            if name in self._lazy_loaders:
                self._lazy_loaders[name].unload()

class StartupOptimizer:
    """Main startup optimization coordinator"""
    
    def __init__(self):
        self.component_manager = ComponentManager()
        self.metrics = StartupMetrics()
        self._startup_hooks: List[Callable] = []
        self._shutdown_hooks: List[Callable] = []
        self._critical_components: List[str] = []
        self._background_components: List[str] = []
    
    def register_startup_hook(self, hook: Callable):
        """Register a function to run during startup"""
        self._startup_hooks.append(hook)
    
    def register_shutdown_hook(self, hook: Callable):
        """Register a function to run during shutdown"""
        self._shutdown_hooks.append(hook)
    
    def register_critical_component(self, name: str, loader_func: Callable, 
                                  dependencies: Optional[List[str]] = None, 
                                  *args, **kwargs):
        """Register a critical component that must load during startup"""
        self.component_manager.register_component(
            name, loader_func, dependencies, lazy=False, *args, **kwargs
        )
        self._critical_components.append(name)
    
    def register_background_component(self, name: str, loader_func: Callable, 
                                    dependencies: Optional[List[str]] = None, 
                                    *args, **kwargs):
        """Register a background component that can load lazily"""
        self.component_manager.register_component(
            name, loader_func, dependencies, lazy=True, *args, **kwargs
        )
        self._background_components.append(name)
    
    def optimize_startup(self, preload_background: bool = True, 
                        max_workers: int = 3) -> StartupMetrics:
        """Optimize application startup
        
        Args:
            preload_background: Whether to preload background components
            max_workers: Maximum worker threads for parallel loading
            
        Returns:
            StartupMetrics object with timing information
        """
        self.metrics.start_time = time.time()
        
        try:
            # Run startup hooks
            for hook in self._startup_hooks:
                start_time = time.time()
                try:
                    hook()
                    duration = time.time() - start_time
                    self.metrics.add_component_time(f"hook_{hook.__name__}", duration)
                except Exception as e:
                    logger.error(f"Startup hook {hook.__name__} failed: {e}")
            
            # Critical components are already loaded during registration
            logger.info(f"Critical components loaded: {self._critical_components}")
            
            # Optionally preload background components
            if preload_background:
                load_times = self.component_manager.preload_components(
                    self._background_components, max_workers
                )
                for name, duration in load_times.items():
                    if duration > 0:
                        self.metrics.add_component_time(name, duration)
            
            # Record final metrics
            self.metrics.end_time = time.time()
            self.metrics.thread_count = threading.active_count()
            
            # Log startup summary
            logger.info(f"Startup optimization completed:\n{self.metrics.get_summary()}")
            
        except Exception as e:
            logger.error(f"Startup optimization failed: {e}")
            self.metrics.end_time = time.time()
        
        return self.metrics
    
    def get_component(self, name: str) -> Any:
        """Get a component (delegates to component manager)"""
        return self.component_manager.get_component(name)
    
    def shutdown(self):
        """Clean shutdown with resource cleanup"""
        try:
            # Run shutdown hooks
            for hook in self._shutdown_hooks:
                try:
                    hook()
                except Exception as e:
                    logger.error(f"Shutdown hook {hook.__name__} failed: {e}")
            
            # Unload all components
            for name in self.component_manager.get_loaded_components():
                try:
                    self.component_manager.unload_component(name)
                except Exception as e:
                    logger.error(f"Failed to unload component {name}: {e}")
            
            logger.info("Shutdown completed successfully")
            
        except Exception as e:
            logger.error(f"Shutdown failed: {e}")

# Global startup optimizer instance
_startup_optimizer = None

def get_startup_optimizer() -> StartupOptimizer:
    """Get global startup optimizer instance"""
    global _startup_optimizer
    if _startup_optimizer is None:
        _startup_optimizer = StartupOptimizer()
    return _startup_optimizer

def register_critical_component(name: str, loader_func: Callable, 
                               dependencies: Optional[List[str]] = None, 
                               *args, **kwargs):
    """Convenience function to register critical component"""
    return get_startup_optimizer().register_critical_component(
        name, loader_func, dependencies, *args, **kwargs
    )

def register_background_component(name: str, loader_func: Callable, 
                                dependencies: Optional[List[str]] = None, 
                                *args, **kwargs):
    """Convenience function to register background component"""
    return get_startup_optimizer().register_background_component(
        name, loader_func, dependencies, *args, **kwargs
    )

def get_component(name: str) -> Any:
    """Convenience function to get component"""
    return get_startup_optimizer().get_component(name)

def optimize_startup(**kwargs) -> StartupMetrics:
    """Convenience function to optimize startup"""
    return get_startup_optimizer().optimize_startup(**kwargs)

# Example usage
if __name__ == "__main__":
    import psutil
    
    # Example component loaders
    def load_data_processor():
        time.sleep(0.1)  # Simulate loading time
        return "DataProcessor loaded"
    
    def load_visualizer():
        time.sleep(0.2)  # Simulate loading time
        return "Visualizer loaded"
    
    def load_cache():
        time.sleep(0.05)  # Simulate loading time
        return "Cache loaded"
    
    # Setup optimizer
    optimizer = StartupOptimizer()
    
    # Register components
    optimizer.register_critical_component("cache", load_cache)
    optimizer.register_critical_component("data_processor", load_data_processor, ["cache"])
    optimizer.register_background_component("visualizer", load_visualizer, ["data_processor"])
    
    # Optimize startup
    metrics = optimizer.optimize_startup()
    print(metrics.get_summary())
    
    # Test component access
    print(f"Cache: {optimizer.get_component('cache')}")
    print(f"Data Processor: {optimizer.get_component('data_processor')}")
    print(f"Visualizer: {optimizer.get_component('visualizer')}")
    
    # Shutdown
    optimizer.shutdown()