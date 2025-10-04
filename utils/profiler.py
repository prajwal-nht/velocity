"""Profiling utilities for the pose analysis project.

This module defines a :class:`Profiler` context manager used to measure
execution times and aggregate statistics.  It replaces the stub
implementation with the more complete version provided by the user,
including per-block call counts and average times.
"""

import time
from collections import Counter
from typing import Any


class Profiler:
    """Context manager for profiling blocks of code.

    The profiler records how many times each named block has been
    entered and the total time spent across all executions.  It offers
    class methods to retrieve average durations and to reset the
    statistics.

    Parameters
    ----------
    name : str
        A descriptive name for the profiled block.
    aggregate : bool, optional
        Whether to aggregate counts (default is ``False``).  If
        ``True``, the call count for this block will not be
        incremented on each entry.
    """

    __call_count = Counter()
    __time_elapsed = Counter()

    def __init__(self, name: str, aggregate: bool = False) -> None:
        self.name = name
        self.aggregate = aggregate
        self.start: float | None = None

    def __enter__(self) -> "Profiler":
        self.start = time.perf_counter()
        if not self.aggregate:
            Profiler.__call_count[self.name] += 1
        return self

    def __exit__(self, exc_type: type | None, exc_value: BaseException | None, traceback: Any | None) -> None:
        duration = time.perf_counter() - (self.start or 0)
        Profiler.__time_elapsed[self.name] += duration

    @classmethod
    def reset(cls) -> None:
        """Reset all profiling statistics."""
        cls.__call_count.clear()
        cls.__time_elapsed.clear()

    @classmethod
    def get_avg_millis(cls, name: str) -> float:
        """Return the average time in milliseconds for the given block.

        Parameters
        ----------
        name : str
            The name of the profiled block.

        Returns
        -------
        float
            The average duration in milliseconds, or 0.0 if there
            have been no recorded calls.
        """
        call_count = cls.__call_count[name]
        if call_count == 0:
            return 0.0
        return (cls.__time_elapsed[name] * 1000) / call_count

    @classmethod
    def print(cls) -> None:
        """Print all profiling statistics."""
        print("Profiling Statistics:")
        for name, total_time in cls.__time_elapsed.items():
            avg_time = cls.get_avg_millis(name)
            call_count = cls.__call_count[name]
            print(f"{name}: {call_count} calls, {avg_time:.2f} ms avg")