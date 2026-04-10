"""
Urdu Poetry Generation - Deep Learning Models
A professional package for training and evaluating deep learning models on Urdu poetry text generation.
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__description__ = "Deep Learning models for Urdu poetry generation using RNN, LSTM, and Transformers"

from . import config
from . import preprocessing
from . import logging_utils
from . import models
from . import training
from . import evaluation

__all__ = [
    "config",
    "preprocessing", 
    "logging_utils",
    "models",
    "training",
    "evaluation"
]
