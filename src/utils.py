import json
import logging
import os
import time
from contextlib import contextmanager
from typing import Any, Dict

import yaml
import torch


def setup_logging(level: int = logging.INFO) -> None:
    """
    Configure application-wide logging.
    Only logs metadata (no essay content should be logged).
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(data: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@contextmanager
def timed(operation_name: str):
    """
    Context manager that logs elapsed time for an operation.
    """
    logger = logging.getLogger("timed")
    start = time.time()
    try:
        yield
    finally:
        elapsed = time.time() - start
        logger.info("Operation '%s' completed in %.3f seconds", operation_name, elapsed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)
