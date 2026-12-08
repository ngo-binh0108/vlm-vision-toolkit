"""Inference tasks. Each takes a ready pipeline and returns plain result types."""

from .caption import caption
from .classify import classify
from .detect import detect
from .segment import segment
from .vqa import answer

__all__ = ["answer", "caption", "classify", "detect", "segment"]
