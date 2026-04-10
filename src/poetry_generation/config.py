"""
Configuration constants for Urdu Poetry Generation project.
Centralized settings for models, training, and data processing.
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
DATA_DIR = PROJECT_ROOT / "results"
CHECKPOINT_DIR = DATA_DIR / "model_checkpoints"
GENERATED_SAMPLES_DIR = DATA_DIR / "generated_samples"
VISUALIZATIONS_DIR = DATA_DIR / "visualizations"

# Ensure directories exist
for directory in [CHECKPOINT_DIR, GENERATED_SAMPLES_DIR, VISUALIZATIONS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Data configuration
VOCAB_SIZE = 4000  # Limited vocabulary size
SEQUENCE_LENGTH = 20  # Input sequence length (tokens)
EMBEDDING_DIM = 128  # Embedding dimension

# RNN/LSTM configuration
RNN_UNITS = 256
RNN_DROPOUT = 0.2
RNN_LAYERS_BASELINE = 2
RNN_LAYERS_SHALLOW = 1

# Transformer configuration
TRANSFORMER_EMBEDDING_DIM = 64
TRANSFORMER_NUM_HEADS = 4
TRANSFORMER_FFN_DIM = 512
TRANSFORMER_NUM_BLOCKS = 2
TRANSFORMER_DROPOUT = 0.2
TRANSFORMER_SEQUENCE_LENGTH = 49

# Training configuration
BATCH_SIZE = 128
EARLY_STOPPING_PATIENCE = 5
MAX_EPOCHS = 25
VALIDATION_SPLIT = 0.2

# Optimizer configurations
OPTIMIZERS = {
    "Adam": {"learning_rate": 0.001},
    "RMSprop": {"learning_rate": 0.001},
    "SGD": {"learning_rate": 0.01},
}

# Random seed for reproducibility
RANDOM_SEED = 40

# Hyperparameter variations for experiments
HYPERPARAMETER_CONFIGS = {
    "baseline": {
        "layers": 2,
        "sequence_length": 20,
        "description": "Baseline configuration",
    },
    "shallow": {
        "layers": 1,
        "sequence_length": 20,
        "description": "Reduced layers (1 instead of 2)",
    },
    "short_seq": {
        "layers": 2,
        "sequence_length": 15,
        "description": "Shorter sequence length (15 instead of 20)",
    },
}

# Model paths for saving/loading
MODEL_SAVE_FORMAT = "h5"  # or "tf" for SavedModel format

# Logging configuration
LOG_DIR = DATA_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# GPU configuration
ENABLE_GPU = True
GPU_MEMORY_GROWTH = True  # Prevent GPU OOM errors

# Reproducibility settings
TF_CPP_MIN_LOG_LEVEL = "2"  # Suppress TensorFlow info/warnings
SUPRESS_WARNINGS = True
