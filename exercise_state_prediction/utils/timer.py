import time
import numpy as np
import torch
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any, Optional, List
import pandas as pd


class BaseTimer(ABC):
    """Base class for timing operations."""
    
    def __init__(self):
        self._times: List[float] = []
    
    @abstractmethod
    def start(self) -> None:
        """Start the timer."""
        pass
    
    @abstractmethod
    def stop(self) -> float:
        """Stop the timer and return the elapsed time in seconds."""
        pass
    
    def _record_time(self, elapsed_time: float) -> None:
        """Record a time measurement."""
        self._times.append(elapsed_time)
    
    def get_statistics(self) -> Optional[pd.Series]:
        """Calculate timing statistics."""
        if not self._times:
            return None
            
        times_np = np.array(self._times)
        return pd.Series({
            'mean': float(np.mean(times_np)),
            'median': float(np.median(times_np)),
            'min': float(np.min(times_np)),
            'max': float(np.max(times_np)),
            'p5': float(np.percentile(times_np, 5)),
            'p95': float(np.percentile(times_np, 95)),
            'samples': len(self._times)
        })
    




class CPUTimer(BaseTimer):
    """Timer for CPU operations."""
    
    def __init__(self):
        super().__init__()
        self._start_time: Optional[float] = None
    
    def start(self) -> None:
        """Start the timer."""
        self._start_time = time.perf_counter()
    
    def stop(self) -> float:
        """Stop the timer and return the elapsed time in seconds."""
        if self._start_time is None:
            raise RuntimeError("Timer was not started")

        # we measure in ms
        elapsed = (time.perf_counter() - self._start_time) * 1000
        self._record_time(elapsed)
        return elapsed


class GPUTimer(BaseTimer):
    """Timer for GPU operations using CUDA events."""
    
    def __init__(self):
        super().__init__()
        self._start_event: Optional[torch.cuda.Event] = None
        self._end_event: Optional[torch.cuda.Event] = None
        self._initialized = False
    
    def _initialize_events(self) -> None:
        """Initialize CUDA events if not already done."""
        if not self._initialized:
            self._start_event = torch.cuda.Event(enable_timing=True)
            self._end_event = torch.cuda.Event(enable_timing=True)
            self._initialized = True
    
    def start(self) -> None:
        """Start the timer."""
        self._initialize_events()
        torch.cuda.synchronize()
        self._start_event.record()
    
    def stop(self) -> float:
        """Stop the timer and return the elapsed time in seconds."""
        if not self._initialized or self._start_event is None:
            raise RuntimeError("Timer was not started")
            
        self._end_event.record()
        torch.cuda.synchronize()
        elapsed_ms = self._start_event.elapsed_time(self._end_event)
        elapsed_sec = elapsed_ms / 1000.0  # Convert to seconds
        self._record_time(elapsed_sec)
        return elapsed_sec


def create_timer(device: torch.device) -> BaseTimer:
    """Create an appropriate timer based on the device type."""
    if device.type == 'cuda':
        return GPUTimer()
    return CPUTimer()
