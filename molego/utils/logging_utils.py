"""日志和性能分析工具。"""

from __future__ import annotations
import logging
import time
from contextlib import contextmanager
from typing import Optional


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """获取配置好的 logger。

    Args:
        name: logger 名称
        level: 日志级别

    Returns:
        配置好的 logger
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s][%(name)s][%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


class Timer:
    """性能计时器。"""

    def __init__(self, name: str = ""):
        self.name = name
        self.start_time: Optional[float] = None
        self.elapsed: Optional[float] = None

    def start(self) -> "Timer":
        self.start_time = time.perf_counter()
        return self

    def stop(self) -> float:
        if self.start_time is None:
            return 0.0
        self.elapsed = time.perf_counter() - self.start_time
        self.start_time = None
        return self.elapsed

    @contextmanager
    def measure(self):
        """上下文管理器计时。

        Usage:
            with timer.measure():
                do_something()
            print(f"Elapsed: {timer.elapsed:.3f}s")
        """
        self.start()
        yield self
        self.stop()

    def __repr__(self) -> str:
        if self.elapsed is not None:
            return f"Timer({self.name}: {self.elapsed:.4f}s)"
        return f"Timer({self.name}: running={self.start_time is not None})"


def log_model_summary(model, logger: Optional[logging.Logger] = None) -> None:
    """打印模型参数统计。

    Args:
        model: nn.Module
        logger: logger 实例，None 则使用默认 logger
    """
    import torch.nn as nn

    if logger is None:
        logger = get_logger("model_summary")

    total_params = 0
    trainable_params = 0
    module_counts: dict[str, int] = {}

    for name, module in model.named_modules():
        module_type = type(module).__name__
        module_counts[module_type] = module_counts.get(module_type, 0) + 1

    for name, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    logger.info(f"Model: {model.__class__.__name__}")
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    logger.info(f"Non-trainable parameters: {total_params - trainable_params:,}")
    logger.info(f"Module counts: {module_counts}")

    # Per-layer breakdown
    for name, param in model.named_parameters():
        logger.debug(f"  {name}: {list(param.shape)} ({param.numel():,} params)")
