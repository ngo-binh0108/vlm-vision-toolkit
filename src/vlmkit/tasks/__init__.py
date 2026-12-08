"""Inference tasks. Each takes a ready pipeline and returns plain result types."""

from .classify import classify
from .detect import detect

__all__ = ["classify", "detect"]
