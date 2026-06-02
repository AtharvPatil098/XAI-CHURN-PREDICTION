"""
core/logging.py
---------------
Centralized logging configuration using loguru.
Provides structured logging with console and file output.
"""

import sys
from loguru import logger
from backend.core.config import get_settings

settings = get_settings()


def setup_logging() -> None:
    """
    Configure application-wide logging.

    - DEBUG level when DEBUG=True
    - INFO level in production
    - Logs to console + rotating file
    """
    logger.remove()  # Remove default handler

    log_level = "DEBUG" if settings.DEBUG else "INFO"

    # Console handler with color
    logger.add(
        sys.stdout,
        level=log_level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        ),
        colorize=True,
    )

    # File handler with rotation
    logger.add(
        "logs/app.log",
        level="INFO",
        rotation="10 MB",
        retention="7 days",
        compression="zip",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
    )

    logger.info(f"Logging initialized at level: {log_level}")


# Re-export logger for easy import across modules
__all__ = ["logger", "setup_logging"]
