"""
Centralized Logging System for LLM Hallucination Firewall.
Uses loguru for structured, colored, and production-grade logging.
"""

import sys
import time
from func_timeout import func_timeout, FunctionTimedOut
from loguru import logger

# ──────────────────────────────────────────────
# Configure Logger
# ──────────────────────────────────────────────
# Remove default handler
logger.remove()

# Add a professional colorized handler to stdout
logger.add(
    sys.stdout,
    format=(
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
        "<level>{message}</level>"
    ),
    level="INFO",
)

# Optional: Add a log file for production auditing
logger.add(
    "logs/firewall.log",
    rotation="10 MB",
    retention="10 days",
    level="DEBUG",
    compression="zip",
)


def log_performance(func):
    """Decorator to log function execution time."""
    def wrapper(*args, **kwargs):
        start_time = time.time()
        logger.debug(f"Entering {func.__name__}...")
        try:
            result = func(*args, **kwargs)
            duration = time.time() - start_time
            logger.info(f"Executed {func.__name__} in {duration:.2f}s")
            return result
        except Exception as e:
            logger.error(f"Error in {func.__name__}: {str(e)}")
            raise e
    return wrapper


def timeout_check(seconds):
    """Decorator to enforce timeouts on functions."""
    def decorator(func):
        def wrapper(*args, **kwargs):
            try:
                return func_timeout(seconds, func, args, kwargs)
            except FunctionTimedOut:
                logger.warning(f"Function {func.__name__} timed out after {seconds}s")
                raise TimeoutError(f"Operation timed out after {seconds} seconds")
        return wrapper
    return decorator
