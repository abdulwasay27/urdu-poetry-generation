"""
Evaluation metrics and utilities for model comparison.
Functions for calculating and visualizing performance metrics across models.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def calculate_perplexity(loss):
    """
    Calculate perplexity from loss.
    
    Perplexity = exp(loss)
    
    Args:
        loss (float or array): Cross-entropy loss
        
    Returns:
        float or array: Perplexity value(s)
    """
    return np.exp(loss)


def calculate_generalization_gap(train_loss, val_loss):
    """
    Calculate generalization gap between training and validation loss.
    
    Args:
        train_loss (float): Training loss
        val_loss (float): Validation loss
        
    Returns:
        float: Generalization gap
    """
    return val_loss - train_loss


def create_comparison_metrics(experiment_logs):
    """
    Create comparison metrics DataFrame from multiple experiments.
    
    Args:
        experiment_logs (list): List of experiment log dictionaries
        
    Returns:
        pd.DataFrame: Comparison metrics
    """
    metrics_list = []
    
    for log in experiment_logs:
        metadata = log.get("metadata", {})
        test_metrics = log.get("test_metrics", {})
        best_metrics = log.get("best_metrics", {})
        
        metrics_list.append({
            "exp_id": metadata.get("exp_id", ""),
            "exp_name": metadata.get("exp_name", ""),
            "model_type": metadata.get("model_type", ""),
            "optimizer": metadata.get("optimizer", ""),
            "learning_rate": metadata.get("learning_rate", 0),
            "batch_size": metadata.get("batch_size", 0),
            "best_val_loss": best_metrics.get("best_val_loss", 0),
            "best_val_accuracy": best_metrics.get("best_val_accuracy", 0),
            "test_loss": test_metrics.get("test_loss", 0),
            "test_accuracy": test_metrics.get("test_accuracy", 0),
            "test_perplexity": test_metrics.get("test_perplexity", 0),
            "inference_time_ms": test_metrics.get("inference_time_ms_per_sample", 0),
            "generalization_gap": test_metrics.get("generalization_gap", 0),
        })
    
    return pd.DataFrame(metrics_list)


def plot_training_curves(histories, exp_names=None, metric="loss"):
    """
    Plot training curves for multiple experiments.
    
    Args:
        histories (list): List of training history objects
        exp_names (list): List of experiment names
        metric (str): Metric to plot ('loss' or 'accuracy')
    """
    plt.figure(figsize=(12, 4))
    
    for idx, history in enumerate(histories):
        name = exp_names[idx] if exp_names else f"Exp {idx+1}"
        
        plt.subplot(1, 2, 1)
        plt.plot(history.history[metric], label=f"{name} (train)")
        plt.plot(history.history[f"val_{metric}"], label=f"{name} (val)", linestyle="--")
        
        plt.xlabel("Epoch")
        plt.ylabel(metric.capitalize())
        plt.title(f"Training {metric.capitalize()}")
        plt.legend()
        
    plt.tight_layout()
    plt.show()


def plot_metrics_comparison(metrics_df, metrics_to_plot=None):
    """
    Create comparison plots for key metrics.
    
    Args:
        metrics_df (pd.DataFrame): Comparison metrics DataFrame
        metrics_to_plot (list): List of metric names to plot
    """
    if metrics_to_plot is None:
        metrics_to_plot = [
            "test_loss",
            "test_accuracy",
            "test_perplexity",
            "inference_time_ms"
        ]
    
    n_metrics = len(metrics_to_plot)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    
    for idx, metric in enumerate(metrics_to_plot):
        if metric in metrics_df.columns:
            axes[idx].barh(
                metrics_df["exp_name"],
                metrics_df[metric]
            )
            axes[idx].set_xlabel(metric)
            axes[idx].set_title(f"{metric} Comparison")
    
    plt.tight_layout()
    plt.show()


def create_results_summary(metrics_df):
    """
    Create a summary of results ranked by performance.
    
    Args:
        metrics_df (pd.DataFrame): Comparison metrics DataFrame
        
    Returns:
        pd.DataFrame: Sorted summary
    """
    # Rank by test accuracy (higher is better)
    summary = metrics_df.sort_values("test_accuracy", ascending=False)
    
    print("\n" + "="*80)
    print("EXPERIMENT RESULTS SUMMARY")
    print("="*80)
    
    for rank, (_, row) in enumerate(summary.iterrows(), 1):
        print(f"\nRank {rank}: {row['exp_name']}")
        print(f"  Model: {row['model_type'].upper()}")
        print(f"  Optimizer: {row['optimizer']} (LR: {row['learning_rate']})")
        print(f"  Test Accuracy: {row['test_accuracy']:.4f}")
        print(f"  Test Loss: {row['test_loss']:.4f}")
        print(f"  Test Perplexity: {row['test_perplexity']:.2f}")
        print(f"  Inference Time: {row['inference_time_ms']:.3f} ms/sample")
        print(f"  Generalization Gap: {row['generalization_gap']:.4f}")
    
    print("\n" + "="*80)
    
    return summary


def save_results_to_csv(metrics_df, output_path):
    """
    Save metrics comparison to CSV.
    
    Args:
        metrics_df (pd.DataFrame): Comparison metrics DataFrame
        output_path (str): Path to save CSV file
    """
    metrics_df.to_csv(output_path, index=False)
    print(f"✓ Results saved to {output_path}")
