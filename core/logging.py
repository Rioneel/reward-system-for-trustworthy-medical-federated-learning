"""
Structured logging setup using loguru.
"""

import sys
from pathlib import Path

from loguru import logger

from core.config import get_config, resolve_path


def setup_logging() -> None:
    """Configure loguru logger based on app config."""
    cfg = get_config().logging

    # Remove default handler
    logger.remove()

    # Console handler
    logger.add(
        sys.stderr,
        level=cfg.level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
               "<level>{level: <8}</level> | "
               "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
               "<level>{message}</level>",
    )

    # File handler
    log_path = resolve_path(cfg.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.add(
        str(log_path),
        level=cfg.level,
        rotation="10 MB",
        retention="7 days",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
    )

    logger.info("Logging initialised (level={})", cfg.level)
