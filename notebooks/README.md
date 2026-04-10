# Notebooks

This directory contains Jupyter notebooks for training and analyzing deep learning models for Urdu poetry generation.

## Execution Order

Run the notebooks in the following sequence:

### 1. Data Preprocessing
**Notebook:** `01_data_preprocessing.ipynb`

Loads the Urdu Poetry Dataset from HuggingFace, performs exploratory data analysis (EDA), and creates train/val/test splits. Generates:
- `results/data/X_train.npy`, `X_val.npy`, `X_test.npy`
- `results/data/y_train.npy`, `y_val.npy`, `y_test.npy`
- `results/data/tokenizer.pkl`

### 2. RNN Training
**Notebook:** `02_rnn_training.ipynb`

Trains and evaluates Simple RNN models with different hyperparameter configurations. Creates experiment logs and metrics.

### 3. LSTM Training
**Notebook:** `03_lstm_training.ipynb`

Trains and evaluates LSTM models with different hyperparameter configurations. Creates experiment logs and metrics.

### 4. Transformer Training
**Notebook:** `04_transformer_training.ipynb`

Trains and evaluates Transformer models with different hyperparameter configurations. Creates experiment logs and metrics.

### 5. Results Analysis
**Notebook:** `05_results_analysis.ipynb`

Loads all experiment results and performs comprehensive cross-architecture comparison. Generates:
- Summary statistics
- Comparison visualizations
- Best model analysis

## Experiment Configuration

Each training notebook uses the same experiment template:

```python
exp_config = {
    'exp_id': 'EXP-001',
    'exp_name': 'Adam Baseline',
    'optimizer': 'adam',
    'learning_rate': 0.001,
    'batch_size': 128,
    'epochs': 25,
    'hypothesis': 'Test hypothesis here'
}
```

## Output Structure

```
results/
├── data/
│   ├── X_train.npy, X_val.npy, X_test.npy
│   ├── y_train.npy, y_val.npy, y_test.npy
│   └── tokenizer.pkl
├── models/
│   ├── rnn/        # Saved RNN models (.h5)
│   ├── lstm/       # Saved LSTM models (.h5)
│   └── transformer/# Saved Transformer models (.h5)
├── metrics/
│   ├── rnn/        # RNN experiment logs and plots
│   ├── lstm/       # LSTM experiment logs and plots
│   └── transformer/# Transformer experiment logs and plots
└── generated_samples/  # Generated poetry samples
```

## Customizing Experiments

To run different experiments:

1. Modify the `exp_config` dictionary with new hyperparameters
2. Run the training section
3. Results are automatically saved with the experiment ID

Common hyperparameters to vary:
- **Optimizer**: adam, rmsprop, sgd
- **Learning rate**: 0.001, 0.0005, 0.0001
- **Layers/Blocks**: 1, 2, 3, 4
- **Hidden units/heads**: 128, 256, 512
- **Dropout**: 0.1, 0.2, 0.3
