"""
Resource Monitoring System
Tracks application performance, memory usage, and system resources.
"""

import time
import threading
import psutil
import gc
import sys
import logging
from typing import Dict, List, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import weakref
from collections import deque

logger = logging.getLogger(__name__)

@dataclass
class ResourceSnapshot:
    """Snapshot of system resources at a point in time"""
    timestamp: datetime
    cpu_percent: float
    memory_mb: float
    memory_percent: float
    disk_io_read: int = 0
    disk_io_write: int = 0
    network_sent: int = 0
    network_recv: int = 0
    thread_count: int = 0
    gc_collections: Dict[int, int] = field(default_factory=dict)
    
    def __post_init__(self):
        if not self.gc_collections:
            self.gc_collections = {i: gc.get_count()[i] for i in range(3)}

@dataclass
class PerformanceMetrics:
    """Performance metrics over a time period"""
    start_time: datetime
    end_time: datetime
    avg_cpu: float = 0.0
    max_cpu: float = 0.0
    avg_memory_mb: float = 0.0
    max_memory_mb: float = 0.0
    peak_memory_percent: float = 0.0
    total_gc_collections: int = 0
    avg_thread_count: float = 0.0
    
    @property
    def duration_seconds(self) -> float:
        """Duration of the monitoring period in seconds"""
        return (self.end_time - self.start_time).total_seconds()

class ResourceMonitor:
    """Monitors system resources and application performance"""
    
    def __init__(self, max_snapshots: int = 1000, snapshot_interval: float = 1.0):
        """Initialize resource monitor
        
        Args:
            max_snapshots: Maximum number of snapshots to keep in memory
            snapshot_interval: Interval between snapshots in seconds
        """
        self.max_snapshots = max_snapshots
        self.snapshot_interval = snapshot_interval
        self.snapshots: deque = deque(maxlen=max_snapshots)
        self.is_monitoring = False
        self.monitor_thread: Optional[threading.Thread] = None
        self.process = psutil.Process()
        self.start_time = datetime.now()
        
        # Performance thresholds
        self.cpu_threshold = 80.0  # CPU usage warning threshold
        self.memory_threshold = 85.0  # Memory usage warning threshold
        self.memory_leak_threshold = 50.0  # MB increase to consider potential leak
        
        # Callbacks for threshold violations
        self.threshold_callbacks: List[Callable] = []
        
        # Initial baseline
        self._baseline_memory = self.get_memory_usage()
        
        logger.info(f"Resource monitor initialized (PID: {self.process.pid})")
    
    def add_threshold_callback(self, callback: Callable[[str, float, float], None]):
        """Add callback for threshold violations
        
        Args:
            callback: Function called with (metric_name, current_value, threshold)
        """
        self.threshold_callbacks.append(callback)
    
    def get_memory_usage(self) -> float:
        """Get current memory usage in MB"""
        try:
            return self.process.memory_info().rss / 1024 / 1024
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return 0.0
    
    def get_cpu_usage(self) -> float:
        """Get current CPU usage percentage"""
        try:
            return self.process.cpu_percent()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return 0.0
    
    def take_snapshot(self) -> ResourceSnapshot:
        """Take a snapshot of current resource usage"""
        try:
            # Get process info
            memory_info = self.process.memory_info()
            memory_mb = memory_info.rss / 1024 / 1024
            memory_percent = self.process.memory_percent()
            cpu_percent = self.process.cpu_percent()
            thread_count = self.process.num_threads()
            
            # Get I/O info if available
            try:
                io_counters = self.process.io_counters()
                disk_read = io_counters.read_bytes
                disk_write = io_counters.write_bytes
            except (AttributeError, psutil.AccessDenied):
                disk_read = disk_write = 0
            
            # Get network info (system-wide)
            try:
                net_io = psutil.net_io_counters()
                net_sent = net_io.bytes_sent if net_io else 0
                net_recv = net_io.bytes_recv if net_io else 0
            except:
                net_sent = net_recv = 0
            
            # Get garbage collection info
            gc_counts = {i: gc.get_count()[i] for i in range(3)}
            
            snapshot = ResourceSnapshot(
                timestamp=datetime.now(),
                cpu_percent=cpu_percent,
                memory_mb=memory_mb,
                memory_percent=memory_percent,
                disk_io_read=disk_read,
                disk_io_write=disk_write,
                network_sent=net_sent,
                network_recv=net_recv,
                thread_count=thread_count,
                gc_collections=gc_counts
            )
            
            return snapshot
            
        except Exception as e:
            logger.error(f"Error taking resource snapshot: {e}")
            # Return minimal snapshot
            return ResourceSnapshot(
                timestamp=datetime.now(),
                cpu_percent=0.0,
                memory_mb=0.0,
                memory_percent=0.0
            )
    
    def _check_thresholds(self, snapshot: ResourceSnapshot):
        """Check if any thresholds are violated"""
        # Check CPU threshold
        if snapshot.cpu_percent > self.cpu_threshold:
            self._notify_threshold_violation("CPU", snapshot.cpu_percent, self.cpu_threshold)
        
        # Check memory threshold
        if snapshot.memory_percent > self.memory_threshold:
            self._notify_threshold_violation("Memory", snapshot.memory_percent, self.memory_threshold)
        
        # Check for potential memory leak
        memory_increase = snapshot.memory_mb - self._baseline_memory
        if memory_increase > self.memory_leak_threshold:
            self._notify_threshold_violation("Memory Leak", memory_increase, self.memory_leak_threshold)
    
    def _notify_threshold_violation(self, metric: str, value: float, threshold: float):
        """Notify callbacks of threshold violation"""
        for callback in self.threshold_callbacks:
            try:
                callback(metric, value, threshold)
            except Exception as e:
                logger.error(f"Error in threshold callback: {e}")
    
    def _monitor_loop(self):
        """Main monitoring loop"""
        logger.info("Resource monitoring started")
        
        while self.is_monitoring:
            try:
                snapshot = self.take_snapshot()
                self.snapshots.append(snapshot)
                
                # Check thresholds
                self._check_thresholds(snapshot)
                
                # Log periodic summary
                if len(self.snapshots) % 60 == 0:  # Every minute
                    self._log_summary()
                
                time.sleep(self.snapshot_interval)
                
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")
                time.sleep(self.snapshot_interval)
        
        logger.info("Resource monitoring stopped")
    
    def _log_summary(self):
        """Log a summary of recent performance"""
        if len(self.snapshots) < 10:
            return
        
        recent_snapshots = list(self.snapshots)[-60:]  # Last minute
        
        avg_cpu = sum(s.cpu_percent for s in recent_snapshots) / len(recent_snapshots)
        avg_memory = sum(s.memory_mb for s in recent_snapshots) / len(recent_snapshots)
        max_memory = max(s.memory_mb for s in recent_snapshots)
        
        logger.info(f"Performance summary - CPU: {avg_cpu:.1f}%, "
                   f"Memory: {avg_memory:.1f}MB (peak: {max_memory:.1f}MB)")
    
    def start_monitoring(self):
        """Start resource monitoring in background thread"""
        if self.is_monitoring:
            logger.warning("Resource monitoring already running")
            return
        
        self.is_monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
        logger.info("Resource monitoring thread started")
    
    def stop_monitoring(self):
        """Stop resource monitoring"""
        if not self.is_monitoring:
            return
        
        self.is_monitoring = False
        if self.monitor_thread and self.monitor_thread.is_alive():
            self.monitor_thread.join(timeout=2.0)
        
        logger.info("Resource monitoring stopped")
    
    def get_current_metrics(self) -> Dict[str, float]:
        """Get current resource metrics"""
        snapshot = self.take_snapshot()
        return {
            'cpu_percent': snapshot.cpu_percent,
            'memory_mb': snapshot.memory_mb,
            'memory_percent': snapshot.memory_percent,
            'thread_count': snapshot.thread_count,
            'uptime_seconds': (datetime.now() - self.start_time).total_seconds()
        }
    
    def get_performance_summary(self, minutes: int = 5) -> Optional[PerformanceMetrics]:
        """Get performance summary for the last N minutes"""
        if not self.snapshots:
            return None
        
        cutoff_time = datetime.now() - timedelta(minutes=minutes)
        recent_snapshots = [s for s in self.snapshots if s.timestamp >= cutoff_time]
        
        if not recent_snapshots:
            return None
        
        start_time = recent_snapshots[0].timestamp
        end_time = recent_snapshots[-1].timestamp
        
        # Calculate metrics
        cpu_values = [s.cpu_percent for s in recent_snapshots]
        memory_values = [s.memory_mb for s in recent_snapshots]
        memory_percent_values = [s.memory_percent for s in recent_snapshots]
        thread_values = [s.thread_count for s in recent_snapshots]
        
        # Calculate GC collections
        if len(recent_snapshots) >= 2:
            start_gc = recent_snapshots[0].gc_collections
            end_gc = recent_snapshots[-1].gc_collections
            total_gc = sum(end_gc.get(i, 0) - start_gc.get(i, 0) for i in range(3))
        else:
            total_gc = 0
        
        return PerformanceMetrics(
            start_time=start_time,
            end_time=end_time,
            avg_cpu=sum(cpu_values) / len(cpu_values),
            max_cpu=max(cpu_values),
            avg_memory_mb=sum(memory_values) / len(memory_values),
            max_memory_mb=max(memory_values),
            peak_memory_percent=max(memory_percent_values),
            total_gc_collections=total_gc,
            avg_thread_count=sum(thread_values) / len(thread_values)
        )
    
    def force_garbage_collection(self) -> Dict[str, int]:
        """Force garbage collection and return collection counts"""
        before_counts = gc.get_count()
        
        # Force collection of all generations
        collected = {}
        for generation in range(3):
            collected[generation] = gc.collect(generation)
        
        after_counts = gc.get_count()
        
        logger.info(f"Forced GC: collected {sum(collected.values())} objects, "
                   f"counts: {before_counts} -> {after_counts}")
        
        return collected
    
    def get_memory_info(self) -> Dict[str, float]:
        """Get detailed memory information"""
        try:
            memory_info = self.process.memory_info()
            memory_full_info = self.process.memory_full_info()
            
            return {
                'rss_mb': memory_info.rss / 1024 / 1024,  # Resident Set Size
                'vms_mb': memory_info.vms / 1024 / 1024,  # Virtual Memory Size
                'percent': self.process.memory_percent(),
                'uss_mb': memory_full_info.uss / 1024 / 1024,  # Unique Set Size
                'pss_mb': memory_full_info.pss / 1024 / 1024,  # Proportional Set Size
                'baseline_mb': self._baseline_memory,
                'increase_mb': (memory_info.rss / 1024 / 1024) - self._baseline_memory
            }
        except Exception as e:
            logger.error(f"Error getting memory info: {e}")
            return {}
    
    def export_metrics(self, filename: str):
        """Export collected metrics to a file"""
        try:
            import json
            
            data = {
                'monitoring_period': {
                    'start': self.start_time.isoformat(),
                    'end': datetime.now().isoformat(),
                    'duration_seconds': (datetime.now() - self.start_time).total_seconds()
                },
                'snapshots': [
                    {
                        'timestamp': s.timestamp.isoformat(),
                        'cpu_percent': s.cpu_percent,
                        'memory_mb': s.memory_mb,
                        'memory_percent': s.memory_percent,
                        'thread_count': s.thread_count,
                        'gc_collections': s.gc_collections
                    }
                    for s in self.snapshots
                ],
                'summary': self.get_performance_summary().__dict__ if self.get_performance_summary() else None
            }
            
            with open(filename, 'w') as f:
                json.dump(data, f, indent=2, default=str)
            
            logger.info(f"Metrics exported to {filename}")
            
        except Exception as e:
            logger.error(f"Error exporting metrics: {e}")

# Global resource monitor instance
_resource_monitor = None

def get_resource_monitor() -> ResourceMonitor:
    """Get global resource monitor instance"""
    global _resource_monitor
    if _resource_monitor is None:
        _resource_monitor = ResourceMonitor()
    return _resource_monitor

def start_monitoring():
    """Start global resource monitoring"""
    get_resource_monitor().start_monitoring()

def stop_monitoring():
    """Stop global resource monitoring"""
    if _resource_monitor:
        _resource_monitor.stop_monitoring()

def get_current_metrics() -> Dict[str, float]:
    """Get current resource metrics"""
    return get_resource_monitor().get_current_metrics()

# Example usage
if __name__ == "__main__":
    import time
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Create monitor
    monitor = ResourceMonitor(snapshot_interval=0.5)
    
    # Add threshold callback
    def threshold_alert(metric: str, value: float, threshold: float):
        print(f"ALERT: {metric} = {value:.1f} exceeds threshold {threshold:.1f}")
    
    monitor.add_threshold_callback(threshold_alert)
    
    # Start monitoring
    monitor.start_monitoring()
    
    try:
        # Simulate some work
        for i in range(10):
            # Create some memory pressure
            data = [list(range(1000)) for _ in range(100)]
            time.sleep(1)
            
            # Show current metrics
            metrics = monitor.get_current_metrics()
            print(f"Step {i+1}: CPU={metrics['cpu_percent']:.1f}%, "
                  f"Memory={metrics['memory_mb']:.1f}MB")
            
            del data
        
        # Get performance summary
        summary = monitor.get_performance_summary(minutes=1)
        if summary:
            print(f"\nPerformance Summary:")
            print(f"Duration: {summary.duration_seconds:.1f}s")
            print(f"Avg CPU: {summary.avg_cpu:.1f}%")
            print(f"Avg Memory: {summary.avg_memory_mb:.1f}MB")
            print(f"Peak Memory: {summary.max_memory_mb:.1f}MB")
        
        # Export metrics
        monitor.export_metrics("resource_metrics.json")
        
    finally:
        monitor.stop_monitoring()