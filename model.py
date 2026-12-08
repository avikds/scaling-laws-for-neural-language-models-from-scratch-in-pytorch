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

