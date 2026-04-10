"""
Experiment logging and tracking utilities.
Comprehensive logging for tracking training metrics, hyperparameters, and results.
"""

import json
import os
from datetime import datetime
from pathlib import Path


class ExperimentLogger:
    """
    Comprehensive experiment logging for deep learning model training.
    
    Tracks:
    - Experiment metadata (ID, name, timestamp, hyperparameters)
    - Per-epoch training history
    - Best validation metrics
    - Test metrics and performance
    - Generated samples
    - Training duration and computational metrics
    """
    
    def __init__(self, exp_id, exp_name, hypothesis=None, model_type="rnn"):
        """
        Initialize experiment logger.
        
        Args:
            exp_id (str): Unique experiment identifier (e.g., 'EXP-001')
            exp_name (str): Human-readable experiment name
            hypothesis (str): Testable hypothesis for this experiment
            model_type (str): Type of model ('rnn', 'lstm', 'transformer')
        """
        self.experiment_metadata = {
            "exp_id": exp_id,
            "exp_name": exp_name,
            "model_type": model_type,
            "timestamp": datetime.now().isoformat(),
            "optimizer": None,
            "learning_rate": None,
            "batch_size": None,
            "dropout": None,
            "layers": None,
            "sequence_length": None,
            "embedding_dim": None,
            "vocab_size": None,
        }
        self.hypothesis = hypothesis
        self.epoch_history = []
        self.best_metrics = {}
        self.test_metrics = {}
        self.generated_samples = []
        self.training_duration_sec = None
        self.training_start_time = None
        self.training_end_time = None
        self.observation = None
        self.conclusion = None
    
    def update_metadata(
        self,
        optimizer,
        learning_rate,
        batch_size,
        dropout,
        layers=None,
        sequence_length=None,
        embedding_dim=None,
        vocab_size=None,
        **kwargs
    ):
        """
        Update experiment metadata with hyperparameters.
        
        Args:
            optimizer (str): Optimizer name
            learning_rate (float): Learning rate
            batch_size (int): Batch size
            dropout (float): Dropout rate
            layers (int): Number of layers
            sequence_length (int): Input sequence length
            embedding_dim (int): Embedding dimension
            vocab_size (int): Vocabulary size
            **kwargs: Additional metadata
        """
        self.experiment_metadata.update(
            {
                "optimizer": optimizer,
                "learning_rate": float(learning_rate),
                "batch_size": int(batch_size),
                "dropout": float(dropout),
                "layers": layers,
                "sequence_length": sequence_length,
                "embedding_dim": embedding_dim,
                "vocab_size": vocab_size,
            }
        )
        self.experiment_metadata.update(kwargs)
    
    def log_epoch(self, epoch, loss, accuracy, val_loss, val_accuracy, epoch_time_sec):
        """
        Log metrics for a training epoch.
        
        Args:
            epoch (int): Epoch number
            loss (float): Training loss
            accuracy (float): Training accuracy
            val_loss (float): Validation loss
            val_accuracy (float): Validation accuracy
            epoch_time_sec (float): Time taken for epoch
        """
        self.epoch_history.append(
            {
                "epoch": int(epoch),
                "loss": float(loss),
                "accuracy": float(accuracy),
                "val_loss": float(val_loss),
                "val_accuracy": float(val_accuracy),
                "epoch_time_sec": float(epoch_time_sec),
            }
        )
    
    def set_best_metrics(self, best_epoch, best_val_loss, best_val_accuracy):
        """
        Set best validation metrics.
        
        Args:
            best_epoch (int): Epoch with best validation loss
            best_val_loss (float): Best validation loss
            best_val_accuracy (float): Best validation accuracy
        """
        self.best_metrics = {
            "best_epoch": int(best_epoch),
            "best_val_loss": float(best_val_loss),
            "best_val_accuracy": float(best_val_accuracy),
        }
    
    def set_training_time(self, start_time, end_time):
        """
        Set training duration.
        
        Args:
            start_time (float): Training start timestamp
            end_time (float): Training end timestamp
        """
        self.training_start_time = start_time
        self.training_end_time = end_time
        self.training_duration_sec = float(end_time - start_time)
    
    def set_test_metrics(
        self, test_loss, test_accuracy, inference_time_ms, num_samples=None
    ):
        """
        Set test performance metrics.
        
        Args:
            test_loss (float): Test loss
            test_accuracy (float): Test accuracy
            inference_time_ms (float): Inference time per sample in milliseconds
            num_samples (int): Number of test samples
        """
        import numpy as np
        
        best_val_loss = self.best_metrics.get("best_val_loss", test_loss)
        generalization_gap = float(test_loss - best_val_loss)
        test_perplexity = float(np.exp(test_loss))
        
        self.test_metrics = {
            "test_loss": float(test_loss),
            "test_perplexity": test_perplexity,
            "test_accuracy": float(test_accuracy),
            "inference_time_ms_per_sample": float(inference_time_ms),
            "generalization_gap": generalization_gap,
            "num_test_samples": int(num_samples) if num_samples else None,
        }
    
    def store_generated_sample(self, seed_word, generated_text, quality_ratings=None):
        """
        Store a generated text sample.
        
        Args:
            seed_word (str): Input seed word
            generated_text (str): Generated text
            quality_ratings (dict): Optional quality ratings
        """
        self.generated_samples.append(
            {
                "seed_word": seed_word,
                "generated_text": generated_text,
                "quality_ratings": quality_ratings or {},
            }
        )
    
    def set_observation(self, observation):
        """
        Set experimental observation/findings.
        
        Args:
            observation (str): Description of observed phenomena
        """
        self.observation = observation
    
    def set_conclusion(self, conclusion):
        """
        Set experimental conclusion.
        
        Args:
            conclusion (str): Summary conclusion about hypothesis
        """
        self.conclusion = conclusion
    
    def to_dict(self):
        """
        Convert logger to dictionary format.
        
        Returns:
            dict: Complete experiment log as dictionary
        """
        return {
            "metadata": self.experiment_metadata,
            "hypothesis": self.hypothesis,
            "epoch_history": self.epoch_history,
            "best_metrics": self.best_metrics,
            "test_metrics": self.test_metrics,
            "training_duration_sec": self.training_duration_sec,
            "generated_samples": self.generated_samples,
            "observation": self.observation,
            "conclusion": self.conclusion,
        }
    
    def save(self, filepath):
        """
        Save experiment log to JSON file.
        
        Args:
            filepath (str or Path): Path to save JSON file
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        
        print(f"✓ Experiment log saved: {filepath}")
    
    def load(self, filepath):
        """
        Load experiment log from JSON file.
        
        Args:
            filepath (str or Path): Path to JSON file
        """
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        self.experiment_metadata = data.get("metadata", {})
        self.hypothesis = data.get("hypothesis", None)
        self.epoch_history = data.get("epoch_history", [])
        self.best_metrics = data.get("best_metrics", {})
        self.test_metrics = data.get("test_metrics", {})
        self.training_duration_sec = data.get("training_duration_sec", None)
        self.generated_samples = data.get("generated_samples", [])
        self.observation = data.get("observation", None)
        self.conclusion = data.get("conclusion", None)
        
        print(f"✓ Experiment log loaded: {filepath}")
