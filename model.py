"""
Scaling Laws for Neural Language Models from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - count_params
def count_params(n_layer, d_model, n_ctx, n_vocab, d_attn=None, d_ff=None):
    """
    Calculate the parameter count and computational cost of a decoder-only
    Transformer using the scaling-law conventions from Kaplan et al. (2020).

    Parameters
    ----------
    n_layer : int
        Number of Transformer layers.
    d_model : int
        Model hidden dimension.
    n_ctx : int
        Context length (maximum sequence length).
    n_vocab : int
        Vocabulary size.
    d_attn : int, optional
        Attention dimension. Defaults to d_model.
    d_ff : int, optional
        Feed-forward dimension. Defaults to 4 * d_model.

    Returns
    -------
    dict
        Dictionary containing:
        - N: Non-embedding parameters.
        - embedding: Token and position embedding parameters.
        - forward_flops: Forward-pass operations per token.
        - train_flops: Training compute per token.
    """

    # Apply default dimensions when optional arguments are not provided.
    if d_attn is None:
        d_attn = d_model

    if d_ff is None:
        d_ff = 4 * d_model

    # Calculate non-embedding parameters.
    # N = 2 * d_model * n_layer * (2 * d_attn + d_ff)
    N = 2 * d_model * n_layer * (2 * d_attn + d_ff)

    # Calculate token and positional embedding parameters.
    # embedding = (n_vocab + n_ctx) * d_model
    embedding = (n_vocab + n_ctx) * d_model

    # Calculate forward-pass FLOPs per token.
    # C_forward = 2N + 2 * n_layer * n_ctx * d_attn
    forward_flops = 2 * N + 2 * n_layer * n_ctx * d_attn

    # Calculate training FLOPs per token.
    # C_train = 6N
    train_flops = 6 * N

    return {
        "N": int(N),
        "embedding": int(embedding),
        "forward_flops": int(forward_flops),
        "train_flops": int(train_flops)
    }

# Step 2 - Block
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    """
    One decoder-only Transformer block consisting of causal multi-head
    self-attention and a feed-forward network.

    Both sublayers use pre-layer normalization and residual connections.
    """

    def __init__(self, d_model, n_heads, n_ctx, dropout=0.0):
        super().__init__()

        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

        self.n_heads = n_heads
        self.dropout = dropout

        # First pre-layer normalization and attention projections.
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

        # Second pre-layer normalization and feed-forward network.
        self.ln2 = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, 4 * d_model)
        self.out = nn.Linear(4 * d_model, d_model)

        # Upper-triangular causal mask.
        # True indicates future positions that must be masked.
        self.register_buffer(
            "mask",
            torch.triu(
                torch.ones(n_ctx, n_ctx, dtype=torch.bool),
                diagonal=1
            )
        )

    def attention(self, x):
        """
        Apply masked multi-head self-attention.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, T, d_model).

        Returns
        -------
        torch.Tensor
            Attention output of shape (B, T, d_model).
        """

        B, T, C = x.shape

        if T > self.mask.size(0):
            raise ValueError(
                "Sequence length exceeds the configured context length."
            )

        head_dim = C // self.n_heads

        # Project input into queries, keys, and values.
        q, k, v = self.qkv(x).split(C, dim=-1)

        # Split the projections into multiple attention heads.
        q = q.view(B, T, self.n_heads, head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, head_dim).transpose(1, 2)

        # Calculate scaled dot-product attention scores.
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)

        # Mask future positions to enforce causal attention.
        scores = scores.masked_fill(
            self.mask[:T, :T],
            float("-inf")
        )

        # Calculate attention probabilities.
        attn_weights = F.softmax(scores, dim=-1)

        # Apply attention weights to the value vectors.
        y = attn_weights @ v

        # Concatenate attention heads.
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # Apply the output projection.
        return self.proj(y)

    def forward(self, x):
        """
        Apply attention and feed-forward sublayers with residual connections.
        """

        # Multi-head attention sublayer.
        x = x + F.dropout(
            self.attention(self.ln1(x)),
            p=self.dropout,
            training=self.training
        )

        # Feed-forward sublayer with GELU activation.
        x = x + F.dropout(
            self.out(F.gelu(self.fc(self.ln2(x)))),
            p=self.dropout,
            training=self.training
        )

        return x

