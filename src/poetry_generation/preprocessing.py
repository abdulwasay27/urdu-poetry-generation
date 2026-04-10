"""
Data preprocessing utilities for Urdu poetry dataset.
Handles loading, exploration, and preprocessing of the Urdu Poetry Dataset from Hugging Face.
"""

import numpy as np
import pandas as pd
from datasets import load_dataset
from collections import Counter
import re


def load_urdu_poetry_dataset(split="train"):
    """
    Load Urdu Poetry Dataset from Hugging Face.
    
    Args:
        split (str): Dataset split to load ("train", "validation", "test")
        
    Returns:
        dataset: Hugging Face dataset object
        df: Pandas DataFrame containing the data
    """
    dataset = load_dataset("ReySajju742/Urdu-Poetry-Dataset")
    df = dataset[split].to_pandas()
    df["content"] = df["content"].astype(str)
    return dataset, df


def explore_dataset(df):
    """
    Perform exploratory data analysis on the poetry dataset.
    
    Args:
        df (pd.DataFrame): Poetry dataframe
        
    Returns:
        dict: Dictionary containing dataset statistics
    """
    stats = {
        "total_poems": len(df),
        "missing_title": df["title"].isna().sum(),
        "missing_content": df["content"].isna().sum(),
        "duplicate_content": df["content"].duplicated().sum(),
    }
    
    # Poem-level metrics
    df["lines"] = df["content"].str.split("\n").apply(
        lambda ls: [l.strip() for l in ls if l.strip()]
    )
    df["num_lines"] = df["lines"].apply(len)
    df["words"] = df["content"].str.split().apply(
        lambda ws: [w for w in ws if w.strip()]
    )
    df["num_words"] = df["words"].apply(len)
    
    stats.update({
        "mean_words": float(df["num_words"].mean()),
        "median_words": float(df["num_words"].median()),
        "std_words": float(df["num_words"].std()),
        "mean_lines": float(df["num_lines"].mean()),
        "median_lines": float(df["num_lines"].median()),
        "std_lines": float(df["num_lines"].std()),
    })
    
    # Quality checks
    short_poems = df[df["num_words"] <= 2]
    ascii_mask = df["content"].str.contains(r"[A-Za-z0-9]", regex=True)
    
    stats.update({
        "very_short_poems": len(short_poems),
        "poems_with_ascii": int(ascii_mask.sum()),
        "ascii_percentage": float(100 * ascii_mask.mean()),
    })
    
    return stats


def clean_poetry_text(text, remove_ascii=True):
    """
    Clean individual poem text.
    
    Args:
        text (str): Raw poem text
        remove_ascii (bool): Whether to remove ASCII characters
        
    Returns:
        str: Cleaned text
    """
    # Remove extra whitespace
    text = " ".join(text.split())
    
    # Optionally remove ASCII characters
    if remove_ascii:
        text = re.sub(r"[A-Za-z0-9]", "", text)
    
    # Remove special characters except basic punctuation
    text = re.sub(r"[^\u0600-\u06FF\s\.\,\!\؟]", "", text)
    
    return text.strip()


def get_word_frequency(df, top_n=100):
    """
    Get word frequency distribution from poetry corpus.
    
    Args:
        df (pd.DataFrame): Poetry dataframe
        top_n (int): Number of top words to return
        
    Returns:
        list: List of (word, count) tuples
    """
    all_words = []
    for words_list in df["words"]:
        all_words.extend(words_list)
    
    word_counts = Counter(all_words)
    return word_counts.most_common(top_n)


def create_sequences(texts, tokenizer, sequence_length):
    """
    Create input-target sequences for training.
    
    Args:
        texts (list): List of tokenized sequences
        tokenizer: Keras tokenizer
        sequence_length (int): Length of input sequences
        
    Returns:
        tuple: (X, y) arrays for training
    """
    X, y = [], []
    
    for tokens in texts:
        for i in range(len(tokens) - sequence_length):
            X.append(tokens[i : i + sequence_length])
            y.append(tokens[i + sequence_length])
    
    return np.array(X), np.array(y)


def load_preprocessed_data(data_dir):
    """
    Load preprocessed data from disk.
    
    Args:
        data_dir (str or Path): Directory containing preprocessed data
        
    Returns:
        dict: Dictionary with train/val/test splits and tokenizer
    """
    import pickle
    
    data = {
        "X_train": np.load(f"{data_dir}/X_train.npy"),
        "y_train": np.load(f"{data_dir}/y_train.npy"),
        "X_val": np.load(f"{data_dir}/X_val.npy"),
        "y_val": np.load(f"{data_dir}/y_val.npy"),
        "X_test": np.load(f"{data_dir}/X_test.npy"),
        "y_test": np.load(f"{data_dir}/y_test.npy"),
    }
    
    with open(f"{data_dir}/tokenizer_cleaned.pkl", "rb") as f:
        data["tokenizer"] = pickle.load(f)
    
    return data
