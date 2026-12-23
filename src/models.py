"""Keras 3 / TensorFlow 2 LSTM and Transformer architectures for time-series forecasting."""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from config import LSTMConfig, TransformerConfig


class PositionalEncoding(layers.Layer):
    """Fixed sinusoidal positional encoding for Transformer inputs."""

    def __init__(self, max_len: int, d_model: int, **kwargs):
        super().__init__(**kwargs)
        self.max_len = max_len
        self.d_model = d_model

        positions = np.arange(max_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
        pe = np.zeros((max_len, d_model), dtype=np.float32)
        pe[:, 0::2] = np.sin(positions * div_term)
        pe[:, 1::2] = np.cos(positions * div_term[: pe[:, 1::2].shape[1]])
        self.pe = tf.constant(pe[np.newaxis, :, :], dtype=tf.float32)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        seq_len = tf.shape(inputs)[1]
        return inputs + self.pe[:, :seq_len, :]

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"max_len": self.max_len, "d_model": self.d_model})
        return cfg


def build_lstm_model(
    input_shape: tuple[int, int],
    horizon: int,
    cfg: LSTMConfig,
) -> keras.Model:
    """Build a stacked LSTM forecasting model."""
    inputs = keras.Input(shape=input_shape, name="sequence_input")
    x = inputs

    num_layers = len(cfg.units)
    for i, units in enumerate(cfg.units):
        return_seq = i < num_layers - 1
        x = layers.LSTM(
            units,
            return_sequences=return_seq,
            dropout=cfg.dropout,
            recurrent_dropout=cfg.recurrent_dropout,
            name=f"lstm_{i + 1}",
        )(x)
        x = layers.LayerNormalization(name=f"lstm_ln_{i + 1}")(x)

    x = layers.Dense(cfg.dense_units, activation="gelu", name="head_dense")(x)
    x = layers.Dropout(cfg.dropout, name="head_dropout")(x)
    outputs = layers.Dense(horizon, name="forecast_mw")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="hydropower_lstm")
    optimizer = keras.optimizers.AdamW(
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    model.compile(
        optimizer=optimizer,
        loss=keras.losses.Huber(delta=1.0),
        metrics=[
            keras.metrics.MeanAbsoluteError(name="mae"),
            keras.metrics.RootMeanSquaredError(name="rmse"),
        ],
    )
    return model


def _transformer_encoder_block(
    x: tf.Tensor,
    d_model: int,
    num_heads: int,
    ff_dim: int,
    dropout: float,
    idx: int,
) -> tf.Tensor:
    """Pre-LayerNorm Transformer encoder block."""
    key_dim = d_model // num_heads
    if key_dim == 0:
        raise ValueError(f"d_model ({d_model}) must be >= num_heads ({num_heads})")

    # Multi-head self-attention with residual connection
    attn_in = layers.LayerNormalization(epsilon=1e-6, name=f"enc_{idx}_ln1")(x)
    attn_out = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=key_dim,
        dropout=dropout,
        name=f"enc_{idx}_mha",
    )(attn_in, attn_in)
    attn_out = layers.Dropout(dropout, name=f"enc_{idx}_attn_drop")(attn_out)
    x = layers.Add(name=f"enc_{idx}_res1")([x, attn_out])

    # Feed-forward network with residual connection
    ff_in = layers.LayerNormalization(epsilon=1e-6, name=f"enc_{idx}_ln2")(x)
    ff_out = layers.Dense(ff_dim, activation="gelu", name=f"enc_{idx}_ff1")(ff_in)
    ff_out = layers.Dropout(dropout, name=f"enc_{idx}_ff_drop1")(ff_out)
    ff_out = layers.Dense(d_model, name=f"enc_{idx}_ff2")(ff_out)
    ff_out = layers.Dropout(dropout, name=f"enc_{idx}_ff_drop2")(ff_out)
    x = layers.Add(name=f"enc_{idx}_res2")([x, ff_out])
    return x


class LastTokenPool(layers.Layer):
    """Serializable layer that extracts the final time step from a sequence tensor."""

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        return inputs[:, -1, :]


def build_transformer_model(
    input_shape: tuple[int, int],
    horizon: int,
    cfg: TransformerConfig,
) -> keras.Model:
    """Build a Pre-LN Transformer Encoder forecasting model."""
    seq_len, _ = input_shape
    inputs = keras.Input(shape=input_shape, name="sequence_input")

    # Project raw features to d_model and add positional encoding
    x = layers.Dense(cfg.d_model, name="input_proj")(inputs)
    x = PositionalEncoding(max_len=max(seq_len, 512), d_model=cfg.d_model, name="pos_enc")(x)
    x = layers.Dropout(cfg.dropout, name="embed_drop")(x)

    for i in range(cfg.num_layers):
        x = _transformer_encoder_block(
            x,
            d_model=cfg.d_model,
            num_heads=cfg.num_heads,
            ff_dim=cfg.ff_dim,
            dropout=cfg.dropout,
            idx=i + 1,
        )

    x = layers.LayerNormalization(epsilon=1e-6, name="encoder_final_ln")(x)

    if cfg.pooling == "last":
        x = LastTokenPool(name="last_token_pool")(x)
    elif cfg.pooling == "avg":
        x = layers.GlobalAveragePooling1D(name="global_avg_pool")(x)
    else:
        raise ValueError(f"Unsupported pooling='{cfg.pooling}'. Use 'last' or 'avg'.")

    x = layers.Dense(cfg.dense_units, activation="gelu", name="head_dense")(x)
    x = layers.Dropout(cfg.dropout, name="head_dropout")(x)
    outputs = layers.Dense(horizon, name="forecast_mw")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="hydropower_transformer")
    optimizer = keras.optimizers.AdamW(
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    model.compile(
        optimizer=optimizer,
        loss=keras.losses.Huber(delta=1.0),
        metrics=[
            keras.metrics.MeanAbsoluteError(name="mae"),
            keras.metrics.RootMeanSquaredError(name="rmse"),
        ],
    )
    return model
