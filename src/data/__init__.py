"""Утилиты загрузки данных для обучения и инференса."""

from .datasets import TrainDataset, TestDataset

__all__ = ["TrainDataset", "TestDataset"]