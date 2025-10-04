"""Logging utilities for the pose analysis project.

This module defines a :func:`get_logger` function that returns a
configured Python logger with both a rotating file handler and a
console handler.  It mirrors the interface and behaviour expected by
the rest of the pose analysis code.  The implementation is based on
the utility provided by the user in the attachments, and replaces the
previous stub implementation.
"""

import logging
import os
from logging.handlers import RotatingFileHandler

def get_logger(name: str, log_dir: str = "logs", max_bytes: int = 5_000_000,
               backup_count: int = 5, level: int = logging.DEBUG) -> logging.Logger:
    """Return a logger configured with a rotating file and console handler.

    Parameters
    ----------
    name : str
        Name of the logger (used for the log file name as well).
    log_dir : str, optional
        Directory where log files will be stored.  Defaults to ``"logs"``.
    max_bytes : int, optional
        Maximum size of the log file before rotation occurs.  Defaults to
        5,000,000 bytes (5 MB).
    backup_count : int, optional
        Number of backup log files to keep.  Defaults to 5.
    level : int, optional
        Logging level.  Defaults to :data:`logging.DEBUG`.

    Returns
    -------
    logging.Logger
        A configured logger instance.
    """
    if not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid adding multiple handlers if this logger was already configured
    if not any(isinstance(h, RotatingFileHandler) for h in logger.handlers):
        # Rotating file handler
        log_file = os.path.join(log_dir, f"{name}.log")
        file_handler = RotatingFileHandler(log_file, maxBytes=max_bytes, backupCount=backup_count)
        file_format = logging.Formatter("%(asctime)s %(name)s %(levelname)s: %(message)s")
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)

        # Console handler
        console_handler = logging.StreamHandler()
        console_format = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        console_handler.setFormatter(console_format)
        logger.addHandler(console_handler)

    return logger