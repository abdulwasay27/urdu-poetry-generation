"""
Training utilities and callbacks for deep learning models.
Includes custom callbacks, training loops, and utilities for managing training.
"""

import time
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import Callback, ModelCheckpoint, EarlyStopping, ReduceLROnPlateau


class TimeCallback(Callback):
    """Callback to track per-epoch training time."""
    
    def __init__(self):
        super().__init__()
        self.epoch_times = []
    
    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start_time = time.time()
    
    def on_epoch_end(self, epoch, logs=None):
        epoch_time = time.time() - self.epoch_start_time
        self.epoch_times.append(epoch_time)
        if logs:
            logs['epoch_time_sec'] = epoch_time


def get_default_callbacks(checkpoint_path, patience=5, reduce_lr_patience=3):
    """
    Get default callbacks for training.
    
    Args:
        checkpoint_path (str): Path to save model checkpoints
        patience (int): Patience for early stopping
        reduce_lr_patience (int): Patience for learning rate reduction
        
    Returns:
        list: List of configured callbacks
    """
    return [
        ModelCheckpoint(
            checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=patience,
            verbose=1,
            restore_best_weights=True
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=reduce_lr_patience,
            verbose=1,
            min_lr=1e-7
        ),
        TimeCallback()
    ]


def train_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    optimizer_name="Adam",
    learning_rate=0.001,
    batch_size=128,
    epochs=25,
    checkpoint_path=None,
    verbose=1,
    experiment_logger=None
):
    """
    Train a model with optional logging.
    
    Args:
        model: Keras model to train
        X_train: Training input data
        y_train: Training target data
        X_val: Validation input data
        y_val: Validation target data
        optimizer_name (str): Optimizer name
        learning_rate (float): Learning rate
        batch_size (int): Batch size
        epochs (int): Number of epochs
        checkpoint_path (str): Path to save checkpoints
        verbose (int): Verbosity level
        experiment_logger: ExperimentLogger instance for tracking
        
    Returns:
        dict: Training history
    """
    # Compile model
    optimizer = tf.keras.optimizers.get({
        "class_name": optimizer_name,
        "config": {"learning_rate": learning_rate}
    })
    
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    # Setup callbacks
    callbacks = []
    if checkpoint_path:
        callbacks = get_default_callbacks(checkpoint_path)
    
    time_callback = None
    for cb in callbacks:
        if isinstance(cb, TimeCallback):
            time_callback = cb
            break
    
    # Training
    start_time = time.time()
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=batch_size,
        epochs=epochs,
        callbacks=callbacks,
        verbose=verbose
    )
    
    end_time = time.time()
    
    # Log to experiment logger if provided
    if experiment_logger is not None:
        for epoch in range(len(history.history["loss"])):
            epoch_time = (
                time_callback.epoch_times[epoch]
                if time_callback and epoch < len(time_callback.epoch_times)
                else 0
            )
            experiment_logger.log_epoch(
                epoch=epoch,
                loss=history.history["loss"][epoch],
                accuracy=history.history["accuracy"][epoch],
                val_loss=history.history["val_loss"][epoch],
                val_accuracy=history.history["val_accuracy"][epoch],
                epoch_time_sec=epoch_time
            )
        
        # Find best epoch
        best_epoch = np.argmin(history.history["val_loss"])
        experiment_logger.set_best_metrics(
            best_epoch=best_epoch,
            best_val_loss=history.history["val_loss"][best_epoch],
            best_val_accuracy=history.history["val_accuracy"][best_epoch]
        )
        experiment_logger.set_training_time(start_time, end_time)
    
    return history


def evaluate_model(model, X_test, y_test, experiment_logger=None):
    """
    Evaluate model on test set.
    
    Args:
        model: Trained Keras model
        X_test: Test input data
        y_test: Test target data
        experiment_logger: ExperimentLogger instance for tracking
        
    Returns:
        dict: Test metrics
    """
    # Test evaluation
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    
    # Inference time
    start_time = time.time()
    predictions = model.predict(X_test, verbose=0)
    end_time = time.time()
    
    total_time_ms = (end_time - start_time) * 1000
    inference_time_per_sample = total_time_ms / len(X_test)
    
    test_metrics = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "test_perplexity": float(np.exp(test_loss)),
        "inference_time_ms_per_sample": float(inference_time_per_sample),
        "num_test_samples": len(X_test)
    }
    
    if experiment_logger is not None:
        experiment_logger.set_test_metrics(
            test_loss=test_loss,
            test_accuracy=test_accuracy,
            inference_time_ms=inference_time_per_sample,
            num_samples=len(X_test)
        )
    
    return test_metrics


def generate_text(
    model,
    seed_text,
    tokenizer,
    num_words=20,
    temperature=1.0
):
    """
    Generate text using a trained model.
    
    Args:
        model: Trained Keras model
        seed_text (str): Initial text to seed generation
        tokenizer: Keras tokenizer
        num_words (int): Number of words to generate
        temperature (float): Softmax temperature for sampling
        
    Returns:
        str: Generated text
    """
    generated_text = seed_text
    
    for _ in range(num_words):
        # Tokenize and pad
        token_list = tokenizer.texts_to_sequences([generated_text])[0]
        token_list = tf.keras.preprocessing.sequence.pad_sequences(
            [token_list],
            maxlen=model.input_shape[1],
            padding='pre'
        )
        
        # Predict next word
        predictions = model.predict(token_list, verbose=0)[0]
        
        # Apply temperature
        predictions = np.log(predictions + 1e-10) / temperature
        predictions = np.exp(predictions) / np.sum(np.exp(predictions))
        
        # Sample
        predicted_id = np.random.choice(len(predictions), p=predictions)
        
        # Get word
        for word, idx in tokenizer.word_index.items():
            if idx == predicted_id:
                generated_text += " " + word
                break
    
    return generated_text
