# Urdu Poetry Generation

Deep learning models for generating Urdu poetry. This project implements and compares three neural network architectures—Simple RNN, LSTM, and Transformer—for learning poetic patterns and generating new poetry in Urdu.

## Overview

The project demonstrates a complete pipeline for sequence-to-sequence text generation:
- **Data Preparation**: Loading, cleaning, and tokenizing poetry from the Urdu Poetry Dataset
- **Model Training**: Multiple architectures with detailed experiment tracking
- **Performance Analysis**: Cross-model comparison with comprehensive metrics
- **Production Code**: Modular, reusable Python package for easy extension

## Dataset

- **Source**: [Urdu Poetry Dataset](https://huggingface.co/datasets/ReySajju742/Urdu-Poetry-Dataset) on Hugging Face
- **Content**: Thousands of Urdu poems with titles and text
- **Preprocessing**: Text cleaning, word tokenization, vocabulary capped at 4,000 words
- **Splits**: 70% train, 15% validation, 15% test

## Installation

**Prerequisites**: Python 3.8+

1. Clone and setup:
```bash
git clone https://github.com/yourusername/urdu-poetry-generation.git
cd urdu-poetry-generation
```

2. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Data Preprocessing
```bash
jupyter notebook notebooks/01_data_preprocessing.ipynb
```
Loads dataset, explores statistics, creates train/val/test splits, and saves preprocessed data.

### 2. Train Models
Run training notebooks in sequence:

```bash
jupyter notebook notebooks/02_rnn_training.ipynb     # Train RNN
jupyter notebook notebooks/03_lstm_training.ipynb    # Train LSTM  
jupyter notebook notebooks/04_transformer_training.ipynb  # Train Transformer
```

### 3. Analyze Results
```bash
jupyter notebook notebooks/05_results_analysis.ipynb
```
Generates comparison visualizations and performance metrics.

## Project Structure

```
urdu-poetry-generation/
├── README.md                        # Project overview
├── requirements.txt                 # Python dependencies
├── pyproject.toml                   # Project configuration
├── .gitignore                       # Git ignore rules
│
├── src/poetry_generation/           # Main package
│   ├── __init__.py                 # Package initialization
│   ├── config.py                   # Configuration & constants
│   ├── preprocessing.py            # Data loading & preprocessing
│   ├── models.py                   # Model architectures
│   ├── training.py                 # Training utilities
│   ├── evaluation.py               # Evaluation metrics
│   └── logging_utils.py            # Experiment logging
│
├── notebooks/                       # Jupyter notebooks
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_rnn_training.ipynb
│   ├── 03_lstm_training.ipynb
│   ├── 04_transformer_training.ipynb
│   └── 05_results_analysis.ipynb
│
└── results/                         # Outputs (git-ignored)
    ├── model_checkpoints/          # Saved models
    ├── generated_samples/          # Generated poems
    └── visualizations/             # Training plots
```

## Models

This project evaluates three architectures on the poetry generation task:

| Architecture | Type | Key Characteristic |
|---|---|---|
| **Simple RNN** | Recurrent | Basic sequential memory |
| **LSTM** | Recurrent | Advanced gating mechanism, learns long-term dependencies |
| **Transformer** | Attention-based | Parallel processing, multi-head attention |

### Results Summary

Through systematic experimentation across multiple configurations:

- **Best Accuracy**: Transformer models
- **Fastest Inference**: Transformer (0.17ms per sample)
- **Most Stable Training**: LSTM with RMSprop optimizer
- **Test Perplexity**: Ranges 15-18 across architectures

Detailed results and analysis available in [05_results_analysis.ipynb](notebooks/05_results_analysis.ipynb).

## Usage

### Training

Each training notebook (`02_rnn_training.ipynb`, `03_lstm_training.ipynb`, `04_transformer_training.ipynb`) follows a consistent structure:

1. **Setup**: Configure experiment ID, hypothesis, and hyperparameters
2. **Build**: Create model with specified architecture
3. **Train**: Run training with callbacks (early stopping, checkpointing)
4. **Evaluate**: Compute test metrics (loss, accuracy, perplexity, inference time)
5. **Log**: Save results as JSON for comparison

### Using the Package

```python
from poetry_generation.models import build_lstm_model
from poetry_generation.training import train_model
from poetry_generation.evaluation import evaluate_model, calculate_perplexity

# Build model
model = build_lstm_model(
    vocab_size=4001,
    embedding_dim=128,
    sequence_length=20,
    units=256,
    num_layers=2
)

# Train
history = train_model(model, X_train, y_train, X_val, y_val)

# Evaluate
loss, accuracy = model.evaluate(X_test, y_test)
perplexity = calculate_perplexity(loss)
```

## Requirements

- Python 3.8+
- TensorFlow 2.13.0
- NumPy, Pandas
- Matplotlib, Seaborn (visualization)
- Hugging Face Datasets
- Jupyter (for notebooks)

See [requirements.txt](requirements.txt) for full dependencies and versions.


## Acknowledgments

- [Hugging Face Datasets](https://huggingface.co/datasets/) for the Urdu Poetry Dataset
- [TensorFlow](https://www.tensorflow.org/) for deep learning framework
- [Jupyter](https://jupyter.org/) for interactive computing environment

---

