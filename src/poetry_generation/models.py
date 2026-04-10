"""
Deep learning model architectures for poetry generation.
Implements RNN, LSTM, and Transformer models with configurable hyperparameters.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Embedding, SimpleRNN, LSTM, Dense, Dropout,
    LayerNormalization, MultiHeadAttention, Input, Add, Layer
)


class PositionalEncoding(Layer):
    """
    Positional encoding layer for Transformers.
    Adds positional information to embedding vectors.
    """
    
    def __init__(self, sequence_length, embedding_dim, **kwargs):
        super().__init__(**kwargs)
        self.sequence_length = sequence_length
        self.embedding_dim = embedding_dim
        
        # Compute positional encoding
        position = np.arange(sequence_length)[:, np.newaxis]
        div_term = np.exp(
            np.arange(0, embedding_dim, 2) * -(np.log(10000.0) / embedding_dim)
        )
        
        pe = np.zeros((sequence_length, embedding_dim))
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        
        self.pe = tf.constant(pe[np.newaxis, :, :], dtype=tf.float32)
    
    def call(self, x):
        """Add positional encoding to input embeddings."""
        seq_len = tf.shape(x)[1]
        return x + self.pe[:, :seq_len, :]


class TransformerBlock(Layer):
    """
    Transformer block with multi-head attention and feed-forward network.
    """
    
    def __init__(self, embedding_dim, num_heads, ffn_dim, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.attention = MultiHeadAttention(num_heads=num_heads, key_dim=embedding_dim // num_heads)
        self.ffn = tf.keras.Sequential([
            Dense(ffn_dim, activation="relu"),
            Dense(embedding_dim)
        ])
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(dropout_rate)
        self.dropout2 = Dropout(dropout_rate)
    
    def call(self, x, training=False):
        """
        Forward pass with residual connections.
        
        Args:
            x: Input tensor (batch_size, seq_len, embedding_dim)
            training: Boolean flag for dropout
            
        Returns:
            Processed tensor with same shape as input
        """
        # Multi-head attention with residual connection
        attn_output = self.attention(x, x)
        attn_output = self.dropout1(attn_output, training=training)
        x1 = self.layernorm1(x + attn_output)
        
        # Feed-forward with residual connection
        ffn_output = self.ffn(x1)
        ffn_output = self.dropout2(ffn_output, training=training)
        x2 = self.layernorm2(x1 + ffn_output)
        
        return x2


def create_simple_rnn(
    vocab_size,
    sequence_length,
    embedding_dim=128,
    rnn_units=256,
    num_layers=2,
    dropout=0.2,
    name="SimpleRNN"
):
    """
    Create a Simple RNN model for sequence-to-sequence learning.
    
    Args:
        vocab_size (int): Vocabulary size
        sequence_length (int): Input sequence length
        embedding_dim (int): Embedding dimension
        rnn_units (int): Number of RNN units
        num_layers (int): Number of RNN layers
        dropout (float): Dropout rate
        name (str): Model name
        
    Returns:
        tf.keras.Model: Compiled RNN model
    """
    model = Sequential(name=name)
    model.add(Embedding(vocab_size, embedding_dim, input_length=sequence_length))
    
    for i in range(num_layers):
        return_sequences = i < num_layers - 1
        model.add(SimpleRNN(rnn_units, return_sequences=return_sequences))
        model.add(Dropout(dropout))
    
    model.add(Dense(vocab_size, activation="softmax"))
    
    return model


def create_lstm_model(
    vocab_size,
    sequence_length,
    embedding_dim=128,
    lstm_units=256,
    num_layers=2,
    dropout=0.2,
    name="LSTM"
):
    """
    Create an LSTM model for sequence-to-sequence learning.
    
    Args:
        vocab_size (int): Vocabulary size
        sequence_length (int): Input sequence length
        embedding_dim (int): Embedding dimension
        lstm_units (int): Number of LSTM units
        num_layers (int): Number of LSTM layers
        dropout (float): Dropout rate
        name (str): Model name
        
    Returns:
        tf.keras.Model: Compiled LSTM model
    """
    model = Sequential(name=name)
    model.add(Embedding(vocab_size, embedding_dim, input_length=sequence_length))
    
    for i in range(num_layers):
        return_sequences = i < num_layers - 1
        model.add(LSTM(lstm_units, return_sequences=return_sequences))
        model.add(Dropout(dropout))
    
    model.add(Dense(vocab_size, activation="softmax"))
    
    return model


def create_transformer_model(
    vocab_size,
    sequence_length,
    embedding_dim=64,
    num_heads=4,
    ffn_dim=512,
    num_blocks=2,
    dropout=0.2,
    name="Transformer"
):
    """
    Create a Transformer model for sequence-to-sequence learning.
    
    Args:
        vocab_size (int): Vocabulary size
        sequence_length (int): Maximum sequence length
        embedding_dim (int): Embedding dimension
        num_heads (int): Number of attention heads
        ffn_dim (int): Feed-forward network dimension
        num_blocks (int): Number of transformer blocks
        dropout (float): Dropout rate
        name (str): Model name
        
    Returns:
        tf.keras.Model: Compiled Transformer model
    """
    inputs = Input(shape=(sequence_length,))
    
    # Embedding + Positional Encoding
    x = Embedding(vocab_size, embedding_dim)(inputs)
    x = PositionalEncoding(sequence_length, embedding_dim)(x)
    
    # Transformer blocks
    for _ in range(num_blocks):
        x = TransformerBlock(embedding_dim, num_heads, ffn_dim, dropout)(x)
    
    # Output layer (predict next token)
    x = x[:, -1, :]  # Use last token
    outputs = Dense(vocab_size, activation="softmax")(x)
    
    model = Model(inputs=inputs, outputs=outputs, name=name)
    
    return model


def summary_models(models_dict):
    """
    Print summaries of multiple models.
    
    Args:
        models_dict (dict): Dictionary of {name: model} pairs
    """
    for name, model in models_dict.items():
        print(f"\n{'='*60}")
        print(f"Model: {name}")
        print(f"{'='*60}")
        model.summary()
