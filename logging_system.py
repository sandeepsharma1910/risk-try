"""
Comprehensive Logging and Monitoring System for Financial Analysis Application

This module provides structured logging, performance monitoring, error tracking,
and system health monitoring capabilities.
"""

import logging
import logging.handlers
import json
import time
import traceback
import threading
import queue
import os
import sys
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, asdict
from contextlib import contextmanager
import psutil
import gc


@dataclass
class LogEntry:
    """Structured log entry"""
    timestamp: str
    level: str
    logger_name: str
    message: str
    module: str
    function: str
    line_number: int
    thread_id: int
    process_id: int
    extra_data: Dict[str, Any] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return asdict(self)


@dataclass
class PerformanceMetric:
    """Performance measurement data"""
    operation: str
    start_time: float
    end_time: float
    duration: float
    memory_before: float
    memory_after: float
    memory_delta: float
    cpu_percent: float
    thread_count: int
    success: bool
    error_message: Optional[str] = None
    extra_data: Dict[str, Any] = None


class JSONFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging"""
    
    def format(self, record):
        """Format log record as JSON"""
        log_entry = LogEntry(
            timestamp=datetime.fromtimestamp(record.created).isoformat(),
            level=record.levelname,
            logger_name=record.name,
            message=record.getMessage(),
            module=record.module,
            function=record.funcName,
            line_number=record.lineno,
            thread_id=threading.get_ident(),
            process_id=os.getpid(),
            extra_data=getattr(record, 'extra_data', {})
        )
        
        # Add exception info if present
        if record.exc_info:
            log_entry.extra_data['exception'] = {
                'type': record.exc_info[0].__name__,
                'message': str(record.exc_info[1]),
                'traceback': traceback.format_exception(*record.exc_info)
            }
        
        return json.dumps(log_entry.to_dict(), default=str)


class PerformanceMonitor:
    """Performance monitoring and metrics collection"""
    
    def __init__(self, max_metrics: int = 1000):
        self.metrics: List[PerformanceMetric] = []
        self.max_metrics = max_metrics
        self._lock = threading.Lock()
        self.logger = logging.getLogger(f"{__name__}.PerformanceMonitor")
    
    @contextmanager
    def measure_operation(self, operation: str, **extra_data):
        """Context manager for measuring operation performance"""
        start_time = time.time()
        memory_before = self._get_memory_usage()
        cpu_before = psutil.cpu_percent()
        thread_count = threading.active_count()
        
        success = True
        error_message = None
        
        try:
            yield
        except Exception as e:
            success = False
            error_message = str(e)
            raise
        finally:
            end_time = time.time()
            memory_after = self._get_memory_usage()
            cpu_after = psutil.cpu_percent()
            
            metric = PerformanceMetric(
                operation=operation,
                start_time=start_time,
                end_time=end_time,
                duration=end_time - start_time,
                memory_before=memory_before,
                memory_after=memory_after,
                memory_delta=memory_after - memory_before,
                cpu_percent=(cpu_before + cpu_after) / 2,
                thread_count=thread_count,
                success=success,
                error_message=error_message,
                extra_data=extra_data
            )
            
            self._record_metric(metric)
    
    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB"""
        try:
            process = psutil.Process()
            return process.memory_info().rss / 1024 / 1024
        except Exception:
            return 0.0
    
    def _record_metric(self, metric: PerformanceMetric):
        """Record a performance metric"""
        with self._lock:
            self.metrics.append(metric)
            
            # Keep only the most recent metrics
            if len(self.metrics) > self.max_metrics:
                self.metrics = self.metrics[-self.max_metrics:]
            
            # Log performance issues
            if metric.duration > 5.0:  # Operations taking more than 5 seconds
                self.logger.warning(
                    f"Slow operation detected: {metric.operation} took {metric.duration:.2f}s",
                    extra={'extra_data': {'metric': asdict(metric)}}
                )
            
            if metric.memory_delta > 50:  # Memory increase > 50MB
                self.logger.warning(
                    f"High memory usage: {metric.operation} used {metric.memory_delta:.2f}MB",
                    extra={'extra_data': {'metric': asdict(metric)}}
                )
    
    def get_metrics_summary(self, hours: int = 1) -> Dict[str, Any]:
        """Get performance metrics summary for the last N hours"""
        cutoff_time = time.time() - (hours * 3600)
        
        with self._lock:
            recent_metrics = [m for m in self.metrics if m.start_time >= cutoff_time]
        
        if not recent_metrics:
            return {"message": "No metrics available"}
        
        # Calculate statistics
        durations = [m.duration for m in recent_metrics]
        memory_deltas = [m.memory_delta for m in recent_metrics]
        success_rate = sum(1 for m in recent_metrics if m.success) / len(recent_metrics)
        
        return {
            "total_operations": len(recent_metrics),
            "success_rate": success_rate,
            "avg_duration": sum(durations) / len(durations),
            "max_duration": max(durations),
            "avg_memory_delta": sum(memory_deltas) / len(memory_deltas),
            "max_memory_delta": max(memory_deltas),
            "operations_by_type": self._group_by_operation(recent_metrics),
            "slow_operations": [
                {"operation": m.operation, "duration": m.duration}
                for m in recent_metrics if m.duration > 2.0
            ]
        }
    
    def _group_by_operation(self, metrics: List[PerformanceMetric]) -> Dict[str, int]:
        """Group metrics by operation type"""
        groups = {}
        for metric in metrics:
            groups[metric.operation] = groups.get(metric.operation, 0) + 1
        return groups


class ErrorTracker:
    """Error tracking and analysis"""
    
    def __init__(self, max_errors: int = 500):
        self.errors: List[Dict[str, Any]] = []
        self.max_errors = max_errors
        self._lock = threading.Lock()
        self.logger = logging.getLogger(f"{__name__}.ErrorTracker")
    
    def record_error(self, error: Exception, context: Dict[str, Any] = None):
        """Record an error with context"""
        error_data = {
            "timestamp": datetime.now().isoformat(),
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
            "context": context or {},
            "thread_id": threading.get_ident(),
            "process_id": os.getpid()
        }
        
        with self._lock:
            self.errors.append(error_data)
            
            # Keep only the most recent errors
            if len(self.errors) > self.max_errors:
                self.errors = self.errors[-self.max_errors:]
        
        # Log the error
        self.logger.error(
            f"Error recorded: {error_data['type']}: {error_data['message']}",
            extra={'extra_data': error_data}
        )
    
    def get_error_summary(self, hours: int = 24) -> Dict[str, Any]:
        """Get error summary for the last N hours"""
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        with self._lock:
            recent_errors = [
                e for e in self.errors 
                if datetime.fromisoformat(e["timestamp"]) >= cutoff_time
            ]
        
        if not recent_errors:
            return {"message": "No errors in the specified time period"}
        
        # Group by error type
        error_types = {}
        for error in recent_errors:
            error_type = error["type"]
            if error_type not in error_types:
                error_types[error_type] = {
                    "count": 0,
                    "latest": None,
                    "messages": set()
                }
            
            error_types[error_type]["count"] += 1
            error_types[error_type]["latest"] = error["timestamp"]
            error_types[error_type]["messages"].add(error["message"])
        
        # Convert sets to lists for JSON serialization
        for error_type in error_types:
            error_types[error_type]["messages"] = list(error_types[error_type]["messages"])
        
        return {
            "total_errors": len(recent_errors),
            "unique_error_types": len(error_types),
            "error_types": error_types,
            "recent_errors": recent_errors[-10:]  # Last 10 errors
        }


class SystemHealthMonitor:
    """System health monitoring"""
    
    def __init__(self, check_interval: int = 60):
        self.check_interval = check_interval
        self.running = False
        self.thread = None
        self.logger = logging.getLogger(f"{__name__}.SystemHealthMonitor")
        self.health_data = queue.Queue(maxsize=100)
    
    def start(self):
        """Start health monitoring"""
        if not self.running:
            self.running = True
            self.thread = threading.Thread(target=self._monitor_loop, daemon=True)
            self.thread.start()
            self.logger.info("System health monitoring started")
    
    def stop(self):
        """Stop health monitoring"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=5)
        self.logger.info("System health monitoring stopped")
    
    def _monitor_loop(self):
        """Main monitoring loop"""
        while self.running:
            try:
                health_data = self._collect_health_data()
                
                # Store health data
                try:
                    self.health_data.put_nowait(health_data)
                except queue.Full:
                    # Remove oldest entry and add new one
                    try:
                        self.health_data.get_nowait()
                        self.health_data.put_nowait(health_data)
                    except queue.Empty:
                        pass
                
                # Check for health issues
                self._check_health_thresholds(health_data)
                
                time.sleep(self.check_interval)
                
            except Exception as e:
                self.logger.error(f"Error in health monitoring: {e}")
                time.sleep(self.check_interval)
    
    def _collect_health_data(self) -> Dict[str, Any]:
        """Collect current system health data"""
        try:
            process = psutil.Process()
            
            return {
                "timestamp": datetime.now().isoformat(),
                "cpu_percent": psutil.cpu_percent(interval=1),
                "memory_percent": psutil.virtual_memory().percent,
                "memory_available_gb": psutil.virtual_memory().available / (1024**3),
                "disk_usage_percent": psutil.disk_usage('/').percent if os.name != 'nt' else psutil.disk_usage('C:').percent,
                "process_memory_mb": process.memory_info().rss / (1024**2),
                "process_cpu_percent": process.cpu_percent(),
                "thread_count": threading.active_count(),
                "open_files": len(process.open_files()) if hasattr(process, 'open_files') else 0,
                "gc_stats": {
                    "collections": gc.get_stats(),
                    "objects": len(gc.get_objects())
                }
            }
        except Exception as e:
            self.logger.error(f"Error collecting health data: {e}")
            return {"error": str(e), "timestamp": datetime.now().isoformat()}
    
    def _check_health_thresholds(self, health_data: Dict[str, Any]):
        """Check health data against thresholds and log warnings"""
        if "error" in health_data:
            return
        
        # CPU usage threshold
        if health_data["cpu_percent"] > 80:
            self.logger.warning(
                f"High CPU usage: {health_data['cpu_percent']:.1f}%",
                extra={'extra_data': health_data}
            )
        
        # Memory usage threshold
        if health_data["memory_percent"] > 85:
            self.logger.warning(
                f"High memory usage: {health_data['memory_percent']:.1f}%",
                extra={'extra_data': health_data}
            )
        
        # Process memory threshold (500MB)
        if health_data["process_memory_mb"] > 500:
            self.logger.warning(
                f"High process memory usage: {health_data['process_memory_mb']:.1f}MB",
                extra={'extra_data': health_data}
            )
        
        # Thread count threshold
        if health_data["thread_count"] > 20:
            self.logger.warning(
                f"High thread count: {health_data['thread_count']}",
                extra={'extra_data': health_data}
            )
    
    def get_current_health(self) -> Dict[str, Any]:
        """Get current system health status"""
        return self._collect_health_data()
    
    def get_health_history(self) -> List[Dict[str, Any]]:
        """Get health history"""
        history = []
        temp_queue = queue.Queue()
        
        # Extract all items from queue
        while not self.health_data.empty():
            try:
                item = self.health_data.get_nowait()
                history.append(item)
                temp_queue.put(item)
            except queue.Empty:
                break
        
        # Put items back
        while not temp_queue.empty():
            try:
                self.health_data.put_nowait(temp_queue.get_nowait())
            except queue.Full:
                break
        
        return sorted(history, key=lambda x: x.get("timestamp", ""))


class LoggingSystem:
    """Main logging system coordinator"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or self._get_default_config()
        self.performance_monitor = PerformanceMonitor()
        self.error_tracker = ErrorTracker()
        self.health_monitor = SystemHealthMonitor()
        self.loggers = {}
        
        self._setup_logging()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default logging configuration"""
        return {
            "level": "INFO",
            "format": "json",  # or "standard"
            "file_logging": True,
            "console_logging": True,
            "log_directory": "logs",
            "max_file_size": 10 * 1024 * 1024,  # 10MB
            "backup_count": 5,
            "health_monitoring": True,
            "performance_monitoring": True,
            "error_tracking": True
        }
    
    def _setup_logging(self):
        """Setup logging configuration"""
        # Create logs directory
        if self.config["file_logging"]:
            os.makedirs(self.config["log_directory"], exist_ok=True)
        
        # Configure root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(getattr(logging, self.config["level"]))
        
        # Clear existing handlers
        root_logger.handlers.clear()
        
        # Setup formatters
        if self.config["format"] == "json":
            formatter = JSONFormatter()
        else:
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
        
        # Console handler
        if self.config["console_logging"]:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(formatter)
            root_logger.addHandler(console_handler)
        
        # File handler
        if self.config.get("file_enabled", self.config.get("file_logging", False)):
            log_file = self.config.get("file_path", os.path.join(self.config.get("log_directory", "logs"), "application.log"))
            # Ensure log directory exists
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            
            max_bytes = self.config.get("max_file_size_mb", self.config.get("max_file_size", 10)) * 1024 * 1024
            backup_count = self.config.get("backup_count", 5)
            
            file_handler = logging.handlers.RotatingFileHandler(
                log_file,
                maxBytes=max_bytes,
                backupCount=backup_count
            )
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)
        
        # Start monitoring services
        if self.config["health_monitoring"]:
            self.health_monitor.start()
        
        logging.info("Logging system initialized")
    
    def get_logger(self, name: str) -> logging.Logger:
        """Get a logger instance"""
        if name not in self.loggers:
            logger = logging.getLogger(name)
            self.loggers[name] = logger
        return self.loggers[name]
    
    def log_performance(self, operation: str, **extra_data):
        """Get performance monitoring context manager"""
        return self.performance_monitor.measure_operation(operation, **extra_data)
    
    def log_error(self, error: Exception, context: Dict[str, Any] = None):
        """Log an error"""
        self.error_tracker.record_error(error, context)
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status"""
        return {
            "health": self.health_monitor.get_current_health(),
            "performance": self.performance_monitor.get_metrics_summary(),
            "errors": self.error_tracker.get_error_summary(),
            "logging_config": self.config
        }
    
    def shutdown(self):
        """Shutdown logging system"""
        self.health_monitor.stop()
        logging.info("Logging system shutdown")


# Global logging system instance
_logging_system = None


def get_logging_system(config: Dict[str, Any] = None) -> LoggingSystem:
    """Get or create the global logging system"""
    global _logging_system
    if _logging_system is None:
        _logging_system = LoggingSystem(config)
    return _logging_system


def setup_logging(config: Dict[str, Any] = None) -> LoggingSystem:
    """Setup and return the logging system"""
    return get_logging_system(config)


# Convenience functions
def get_logger(name: str) -> logging.Logger:
    """Get a logger instance"""
    return get_logging_system().get_logger(name)


def log_performance(operation: str, **extra_data):
    """Get performance monitoring context manager"""
    return get_logging_system().log_performance(operation, **extra_data)


def log_error(error: Exception, context: Dict[str, Any] = None):
    """Log an error"""
    get_logging_system().log_error(error, context)


if __name__ == "__main__":
    # Example usage
    logging_system = setup_logging({
        "level": "DEBUG",
        "format": "json",
        "log_directory": "test_logs"
    })
    
    logger = get_logger("test")
    
    # Test logging
    logger.info("Test message", extra={'extra_data': {'test': True}})
    
    # Test performance monitoring
    with log_performance("test_operation", user_id=123):
        time.sleep(1)
        logger.info("Operation completed")
    
    # Test error tracking
    try:
        raise ValueError("Test error")
    except Exception as e:
        log_error(e, {"context": "testing"})
    
    # Get system status
    status = logging_system.get_system_status()
    print(json.dumps(status, indent=2, default=str))
    
    # Cleanup
    time.sleep(2)
    logging_system.shutdown()