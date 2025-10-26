import time
from collections import Counter


class Profiler:
    __call_count = Counter()
    __time_elapsed = Counter()

    def __init__(self, name, aggregate=False):
        """
        Initialize the Profiler for a given block of code.
        Args:
            name (str): Name of the profiling block.
            aggregate (bool): Whether to aggregate counts (default: False).
        """
        self.name = name
        self.aggregate = aggregate

    def __enter__(self):
        """
        Called when entering the runtime context. Starts the timer.
        """
        self.start = time.perf_counter()
        if not self.aggregate:
            Profiler.__call_count[self.name] += 1
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """
        Called when exiting the runtime context. Stops the timer and records the elapsed time.
        """
        duration = time.perf_counter() - self.start
        Profiler.__time_elapsed[self.name] += duration

    @classmethod
    def reset(cls):
        """
        Reset all profiling statistics.
        """
        cls.__call_count.clear()
        cls.__time_elapsed.clear()

    @classmethod
    def get_avg_millis(cls, name):
        """
        Get the average time in milliseconds for a given block.
        Args:
            name (str): Name of the profiling block.
        Returns:
            float: Average time in milliseconds.
        """
        call_count = cls.__call_count[name]
        if call_count == 0:
            return 0.0
        return (cls.__time_elapsed[name] * 1000) / call_count

    @classmethod
    def print(cls, logger=None) -> None:
        """Print all profiling statistics."""
        printing = logger.info if logger is not None else print
        printing("Profiling Statistics:")
        for name, total_time in cls.__time_elapsed.items():
            avg_time = cls.get_avg_millis(name)
            call_count = cls.__call_count[name]
            printing(f"{name}: {call_count} calls, {avg_time:.2f} ms avg")
