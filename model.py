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

# Step 3 - DecoderLM
class DecoderLM(nn.Module):
    """
    Decoder-only Transformer language model with learned token and
    positional embeddings, Transformer blocks, and a final LayerNorm.

    The output projection shares its weights with the token embedding.
    """

    def __init__(self, n_vocab, n_ctx, n_layer, d_model, n_heads, dropout=0.0):
        super().__init__()

        # Store model configuration.
        self.n_vocab = n_vocab
        self.n_ctx = n_ctx
        self.n_layer = n_layer
        self.d_model = d_model
        self.dropout = dropout

        # Token embeddings and learned positional embeddings.
        self.tok = nn.Embedding(n_vocab, d_model)
        self.pos = nn.Embedding(n_ctx, d_model)

        # Stack of decoder-only Transformer blocks.
        self.blocks = nn.ModuleList([
            Block(d_model, n_heads, n_ctx, dropout)
            for _ in range(n_layer)
        ])

        # Final layer normalization.
        self.ln_f = nn.LayerNorm(d_model)

        # Initialize Linear and Embedding layers.
        # LayerNorm parameters retain their default initialization.
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)

        # Store the paper's non-embedding parameter count.
        self.N = count_params(
            n_layer, d_model, n_ctx, n_vocab
        )["N"]

    def non_embedding_count(self):
        """
        Calculate the exact number of trainable parameters outside
        the token and positional embedding layers.

        Includes attention parameters, feed-forward parameters,
        biases, and all LayerNorm parameters.
        """

        return sum(
            p.numel()
            for name, p in self.named_parameters()
            if not name.startswith(("tok.", "pos."))
        )

    def forward(self, idx):
        """
        Generate vocabulary logits for an input sequence.

        Parameters
        ----------
        idx : torch.Tensor
            Integer token indices of shape (B, T), where T <= n_ctx.

        Returns
        -------
        torch.Tensor
            Logits of shape (B, T, n_vocab).
        """

        B, T = idx.shape

        if T > self.n_ctx:
            raise ValueError(
                "Sequence length exceeds the configured context length."
            )

        # Generate positional indices on the same device as the input.
        positions = torch.arange(T, device=idx.device)

        # Combine token and positional embeddings.
        h = self.tok(idx) + self.pos(positions)

        # Apply embedding dropout.
        h = F.dropout(
            h,
            p=self.dropout,
            training=self.training
        )

        # Pass the representations through all Transformer blocks.
        for block in self.blocks:
            h = block(h)

        # Apply final layer normalization.
        h = self.ln_f(h)

        # Project hidden states into vocabulary logits.
        # The token embedding weights are reused for weight tying.
        logits = h @ self.tok.weight.T

        return logits

# Step 4 - lm_loss
def sample_windows(data, n, n_ctx, generator=None):
    """
    Sample random consecutive token windows from a one-dimensional dataset.

    Parameters
    ----------
    data : torch.Tensor
        One-dimensional int64 tensor containing token IDs.
    n : int
        Number of windows to sample.
    n_ctx : int
        Context length of each window.
    generator : torch.Generator, optional
        Random number generator for reproducible sampling.

    Returns
    -------
    torch.Tensor
        Tensor of shape (n, n_ctx + 1), containing consecutive tokens.
    """

    # Randomly select starting positions for each window.
    # The upper bound is exclusive, ensuring every window fits in the data.
    starts = torch.randint(
        0,
        len(data) - n_ctx,
        (n,),
        generator=generator
    )

    # Generate offsets for consecutive token positions.
    offsets = torch.arange(n_ctx + 1)

    # Gather all windows using advanced indexing (without a Python loop).
    windows = data[starts[:, None] + offsets]

    return windows


def lm_loss(model, windows):
    """
    Calculate the mean next-token prediction cross-entropy loss.

    Parameters
    ----------
    model : torch.nn.Module
        Decoder language model that produces vocabulary logits.
    windows : torch.Tensor
        Token windows of shape (B, T + 1).

    Returns
    -------
    torch.Tensor
        Scalar mean cross-entropy loss in nats per token.
    """

    # Inputs contain all tokens except the final token.
    inputs = windows[:, :-1]

    # Targets contain the next token at every position.
    targets = windows[:, 1:]

    # Obtain vocabulary logits from the language model.
    logits = model(inputs)

    # Flatten logits and targets for next-token cross-entropy.
    B, T, V = logits.shape

    loss = F.cross_entropy(
        logits.reshape(B * T, V),
        targets.reshape(B * T),
        reduction="mean"
    )

    return loss

# Step 5 - evaluate
def evaluate(model, data, n_batches=8, batch_size=128, seed=1234):
    """
    Evaluate a language model on a fixed set of randomly sampled batches.

    Parameters
    ----------
    model : torch.nn.Module
        Decoder language model to evaluate.
    data : torch.Tensor
        One-dimensional tensor containing token IDs.
    n_batches : int, optional
        Number of evaluation batches (default: 8).
    batch_size : int, optional
        Number of sequences in each batch (default: 128).
    seed : int, optional
        Random seed for reproducible batch sampling (default: 1234).

    Returns
    -------
    float
        Mean next-token cross-entropy loss across all evaluation batches,
        measured in nats per token.
    """

    # Create a seeded generator for reproducible evaluation batches.
    generator = torch.Generator().manual_seed(seed)

    # Store the model's original training/evaluation mode.
    was_training = model.training

    # Collect the loss from each evaluation batch.
    losses = []

    try:
        # Switch the model to evaluation mode.
        model.eval()

        # Disable gradient computation during evaluation.
        with torch.no_grad():

            for _ in range(n_batches):

                # Sample a fixed batch of consecutive token windows.
                windows = sample_windows(
                    data,
                    batch_size,
                    model.n_ctx,
                    generator=generator
                )

                # Calculate the next-token prediction loss.
                loss = lm_loss(model, windows)

                # Store the loss as a Python float.
                losses.append(loss.item())

        # Return the mean evaluation loss.
        return float(sum(losses) / len(losses))

    finally:
        # Restore the model's original mode, even if evaluation fails.
        model.train(was_training)

# Step 6 - lr_schedule
def paper_lr(N):
    """
    Calculate the learning rate using the scaling rule from
    Kaplan et al. (2020).

    Parameters
    ----------
    N : int or float
        Number of non-embedding Transformer parameters.

    Returns
    -------
    float
        Recommended peak learning rate.
    """

    # Apply the paper's learning-rate rule using the natural logarithm.
    return 0.003239 - 0.0001395 * math.log(N)


def lr_schedule(step, total_steps, warmup, peak):
    """
    Calculate the learning rate for a given training step.

    The schedule consists of linear warmup followed by
    cosine decay to zero.

    Parameters
    ----------
    step : int
        Current training step (0-based).
    total_steps : int
        Total number of training steps.
    warmup : int
        Number of linear warmup steps.
    peak : float
        Maximum learning rate.

    Returns
    -------
    float
        Learning rate for the current training step.
    """

    # Linear learning-rate warmup.
    if step < warmup:
        return peak * (step + 1) / warmup

    # Calculate progress during cosine decay.
    progress = (step - warmup) / max(1, total_steps - warmup)

    # Apply cosine decay from the peak learning rate to zero.
    return peak * 0.5 * (1 + math.cos(math.pi * progress))

# Step 7 - train_lm
def train_lm(
    model,
    data,
    steps,
    batch_size,
    peak_lr,
    eval_data=None,
    eval_at=(),
    warmup=None,
    seed=0,
    callback=None
):
    """
    Train a decoder-only language model using Adam and a warmup +
    cosine learning-rate schedule.

    Records evaluation loss against training steps, processed tokens,
    and cumulative training compute.

    Parameters
    ----------
    model : torch.nn.Module
        Decoder language model to train.
    data : torch.Tensor
        One-dimensional tensor containing training token IDs.
    steps : int
        Maximum number of training steps.
    batch_size : int
        Number of training sequences per batch.
    peak_lr : float
        Peak learning rate.
    eval_data : torch.Tensor, optional
        Validation dataset used to evaluate the model.
    eval_at : iterable, optional
        Training steps at which evaluation should be recorded.
    warmup : int, optional
        Number of learning-rate warmup steps.
        Defaults to max(1, steps // 20).
    seed : int, optional
        Random seed for reproducible training-window sampling.
    callback : callable, optional
        Callback invoked after each training step with the
        number of completed steps. Training stops if it returns True.

    Returns
    -------
    list
        Training curve containing dictionaries with:
        - step: Number of completed training steps.
        - tokens: Cumulative number of training tokens processed.
        - compute: Cumulative training FLOPs.
        - loss: Evaluation loss in nats per token.
    """

    # Set the default number of warmup steps.
    if warmup is None:
        warmup = max(1, steps // 20)

    # Create a seeded generator for reproducible sampling.
    g = torch.Generator().manual_seed(seed)

    # Initialize the Adam optimizer.
    opt = torch.optim.Adam(
        model.parameters(),
        lr=peak_lr
    )

    # Put the model into training mode.
    model.train()

    # Calculate the number of tokens processed per training step.
    tokens_per_step = batch_size * model.n_ctx

    # Store evaluation results.
    curve = []

    # Main training loop.
    for s in range(steps):

        # Update the learning rate for every parameter group.
        current_lr = lr_schedule(
            s,
            steps,
            warmup,
            peak_lr
        )

        for group in opt.param_groups:
            group["lr"] = current_lr

        # Sample a batch of consecutive token windows.
        windows = sample_windows(
            data,
            batch_size,
            model.n_ctx,
            generator=g
        )

        # Clear gradients from the previous optimization step.
        opt.zero_grad()

        # Calculate next-token prediction loss.
        loss = lm_loss(model, windows)

        # Backpropagate the loss.
        loss.backward()

        # Update model parameters using Adam.
        opt.step()

        # Number of completed training steps.
        S = s + 1

        # Record evaluation results at the requested steps.
        if eval_data is not None and S in eval_at:

            # Calculate cumulative training tokens and compute.
            total_tokens = tokens_per_step * S
            total_compute = 6 * model.N * batch_size * model.n_ctx * S

            # Evaluate the model and record its learning curve.
            curve.append({
                "step": S,
                "tokens": total_tokens,
                "compute": total_compute,
                "loss": evaluate(model, eval_data)
            })

        # Invoke the callback after each completed training step.
        if callback is not None and callback(S):
            break

    return curve

# Step 8 - train_early_stopped
import copy


def train_early_stopped(
    model,
    data,
    valid,
    max_steps,
    batch_size,
    peak_lr,
    eval_every=25,
    patience=4,
    seed=0
):
    """
    Train a language model with validation-based early stopping.

    Validation loss is evaluated every eval_every training steps.
    The model's best-performing weights are saved and restored
    after training terminates.

    Parameters
    ----------
    model : torch.nn.Module
        Decoder language model to train.
    data : torch.Tensor
        One-dimensional tensor containing training token IDs.
    valid : torch.Tensor
        One-dimensional tensor containing validation token IDs.
    max_steps : int
        Maximum number of training steps.
    batch_size : int
        Number of training sequences per batch.
    peak_lr : float
        Peak learning rate.
    eval_every : int, optional
        Number of training steps between validation evaluations.
    patience : int, optional
        Number of consecutive evaluations without improvement
        before stopping training.
    seed : int, optional
        Random seed for reproducible training.

    Returns
    -------
    dict
        Dictionary containing:
        - best_valid: Best validation loss (Python float).
        - stop_step: Step at which the best validation loss occurred.
        - steps_run: Total number of training steps actually completed.
    """

    # Track the best validation loss and corresponding training step.
    best_valid = float("inf")
    stop_step = 0

    # Store the model weights corresponding to the best validation loss.
    best_state = None

    # Count consecutive evaluations without improvement.
    evaluations_without_improvement = 0

    # Track the actual number of training steps completed.
    steps_run = 0

    def early_stopping_callback(S):
        """
        Evaluate validation loss at specified intervals.

        Save the best model weights and stop training when
        the patience limit is reached.
        """

        nonlocal best_valid
        nonlocal stop_step
        nonlocal best_state
        nonlocal evaluations_without_improvement
        nonlocal steps_run

        # Record the number of completed training steps.
        steps_run = S

        # Evaluate only at the specified intervals.
        if S % eval_every != 0:
            return False

        # Calculate validation loss without gradient computation.
        current_valid = evaluate(
            model,
            valid,
            n_batches=4
        )

        # Check whether validation loss has improved.
        if current_valid < best_valid:

            # Save the new best validation loss and its training step.
            best_valid = current_valid
            stop_step = S

            # Deep-copy the model weights to preserve the best checkpoint.
            best_state = copy.deepcopy(model.state_dict())

            # Reset the counter after an improvement.
            evaluations_without_improvement = 0

        else:
            # Increment the counter when validation loss does not improve.
            evaluations_without_improvement += 1

        # Stop training when the patience limit is reached.
        return evaluations_without_improvement >= patience

    # Train the model using the existing training implementation.
    # The default warmup schedule is retained.
    train_lm(
        model,
        data,
        max_steps,
        batch_size,
        peak_lr,
        seed=seed,
        callback=early_stopping_callback
    )

    # Restore the weights corresponding to the best validation loss.
    if best_state is not None:
        model.load_state_dict(best_state)

    # Return the early-stopping results.
    return {
        "best_valid": float(best_valid),
        "stop_step": stop_step,
        "steps_run": steps_run
    }

# Step 9 - fit_power_law
import numpy as np


def fit_power_law(x, L):
    """
    Fit the power-law relationship L(x) = (x_c / x) ** alpha
    using least-squares linear regression in logarithmic space.

    Parameters
    ----------
    x : array-like
        Positive independent-variable values.
    L : array-like
        Corresponding positive loss values.

    Returns
    -------
    tuple
        (alpha, x_c), both returned as Python floats.
    """

    # Convert inputs into NumPy arrays of floating-point values.
    x = np.asarray(x, dtype=float)
    L = np.asarray(L, dtype=float)

    # Validate input dimensions.
    if x.ndim != 1 or L.ndim != 1:
        raise ValueError("x and L must be one-dimensional arrays.")

    # Ensure both arrays have the same length and sufficient observations.
    if len(x) != len(L) or len(x) < 2:
        raise ValueError("x and L must have the same length of at least 2.")

    # Power-law fitting requires strictly positive values.
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(L)):
        raise ValueError("x and L must contain only finite values.")

    if np.any(x <= 0) or np.any(L <= 0):
        raise ValueError("All values of x and L must be positive.")

    # Transform the data into logarithmic space.
    log_x = np.log(x)
    log_L = np.log(L)

    # Fit a straight line: log(L) = slope * log(x) + intercept.
    slope, intercept = np.polyfit(log_x, log_L, 1)

    # Extract the scaling exponent.
    alpha = -slope

    # Recover the characteristic scale from the intercept.
    if np.isclose(alpha, 0.0):
        raise ValueError(
            "Cannot determine x_c when the fitted scaling exponent is zero."
        )

    x_c = np.exp(intercept / alpha)

    # Return ordinary Python floats.
    return float(alpha), float(x_c)

# Step 10 - fit_L_ND
def L_ND(N, D, alpha_N, alpha_D, N_c, D_c):
    """
    Calculate the loss of a model with N non-embedding parameters
    trained on D tokens using the four-parameter scaling law.

    Parameters
    ----------
    N : float
        Number of non-embedding model parameters.
    D : float
        Number of training tokens. Can be math.inf.
    alpha_N : float
        Model-size scaling exponent.
    alpha_D : float
        Dataset-size scaling exponent.
    N_c : float
        Critical model size.
    D_c : float
        Critical dataset size.

    Returns
    -------
    float
        Predicted loss L(N, D).
    """

    # Calculate the combined model-size and dataset-size terms.
    model_term = (N_c / N) ** (alpha_N / alpha_D)
    data_term = D_c / D

    # Calculate the predicted loss.
    return float((model_term + data_term) ** alpha_D)


def delta_L(N, D, alpha_N, alpha_D, N_c, D_c):
    """
    Calculate the relative overfitting penalty caused by
    training on a limited number of tokens.

    Parameters
    ----------
    N : float
        Number of non-embedding model parameters.
    D : float
        Number of training tokens. Can be math.inf.
    alpha_N : float
        Model-size scaling exponent.
    alpha_D : float
        Dataset-size scaling exponent.
    N_c : float
        Critical model size.
    D_c : float
        Critical dataset size.

    Returns
    -------
    float
        Relative overfitting penalty.
    """

    # Calculate the relative data-limitation penalty.
    penalty = (
        1.0
        + (N / N_c) ** (alpha_N / alpha_D) * (D_c / D)
    )

    # Return the relative increase in loss.
    return float(penalty ** alpha_D - 1.0)


def fit_L_ND(N, D, L, init=(0.1, 0.1, 1e6, 1e6)):
    """
    Fit the four-parameter scaling law using PyTorch LBFGS.

    The optimization minimizes the mean squared error between
    the logarithms of the observed and predicted losses.

    Parameters
    ----------
    N : array-like
        Non-embedding parameter counts from different runs.
    D : array-like
        Training token counts. May contain math.inf for
        unlimited-data runs.
    L : array-like
        Corresponding observed losses.
    init : tuple, optional
        Initial estimates of (alpha_N, alpha_D, N_c, D_c).

    Returns
    -------
    dict
        Fitted parameters:
        alpha_N, alpha_D, N_c, and D_c, all as Python floats.
    """

    # Convert the experimental data into float64 tensors.
    N = torch.as_tensor(N, dtype=torch.float64)
    D = torch.as_tensor(D, dtype=torch.float64)
    L = torch.as_tensor(L, dtype=torch.float64)

    # Validate that all inputs are one-dimensional.
    if N.ndim != 1 or D.ndim != 1 or L.ndim != 1:
        raise ValueError("N, D, and L must be one-dimensional.")

    # Ensure all experimental arrays have matching lengths.
    if not (len(N) == len(D) == len(L)) or len(N) < 2:
        raise ValueError(
            "N, D, and L must have the same length of at least 2."
        )

    # Validate positive finite model sizes and observed losses.
    if (
        not torch.all(torch.isfinite(N))
        or not torch.all(torch.isfinite(L))
        or torch.any(N <= 0)
        or torch.any(L <= 0)
    ):
        raise ValueError("N and L must contain positive finite values.")

    # Dataset sizes must be positive; positive infinity is allowed.
    if torch.any(torch.isnan(D)) or torch.any(D <= 0):
        raise ValueError("D must contain positive values or math.inf.")

    # Convert the initial parameter estimates into float64.
    init_tensor = torch.as_tensor(init, dtype=torch.float64)

    if init_tensor.shape != (4,) or not torch.all(
        torch.isfinite(init_tensor)
    ) or torch.any(init_tensor <= 0):
        raise ValueError("init must contain four positive finite values.")

    # Optimize the logarithms of all four parameters to ensure
    # that the fitted parameters remain strictly positive.
    theta = torch.nn.Parameter(torch.log(init_tensor))

    # Precompute logarithms of the experimental observations.
    log_N = torch.log(N)
    log_D = torch.log(D)
    log_L = torch.log(L)

    # Initialize the LBFGS optimizer.
    opt = torch.optim.LBFGS(
        [theta],
        max_iter=200,
        tolerance_grad=1e-12,
        tolerance_change=1e-15,
        line_search_fn="strong_wolfe"
    )

    def closure():
        """
        Compute the mean squared logarithmic loss error
        and its gradients for LBFGS optimization.
        """

        # Reset parameter gradients.
        opt.zero_grad()

        # Recover positive scaling-law parameters.
        alpha_N, alpha_D, N_c, D_c = torch.exp(theta).unbind()

        # Calculate the model-size contribution in log space.
        model_term = (
            alpha_N / alpha_D
        ) * (torch.log(N_c) - log_N)

        # Calculate the dataset-size contribution in log space.
        data_term = torch.log(D_c) - log_D

        # Use logsumexp for numerically stable addition
        # of the model-size and dataset-size contributions.
        log_L_model = alpha_D * torch.logsumexp(
            torch.stack((model_term, data_term), dim=0),
            dim=0
        )

        # Minimize the mean squared error in logarithmic space.
        loss = torch.mean((log_L_model - log_L) ** 2)

        # Calculate gradients.
        loss.backward()

        return loss

    # Perform five LBFGS optimization steps as specified.
    for _ in range(5):
        opt.step(closure)

    # Recover the optimized parameters.
    alpha_N, alpha_D, N_c, D_c = torch.exp(
        theta.detach()
    ).tolist()

    # Return the fitted parameters as Python floats.
    return {
        "alpha_N": float(alpha_N),
        "alpha_D": float(alpha_D),
        "N_c": float(N_c),
        "D_c": float(D_c)
    }

# Step 11 - compute_frontier
def compute_frontier(curves, n_points=12):
    """
    Compute the best achievable loss at different compute budgets
    across all models in the scaling-law experiments.

    Loss is interpolated linearly in logarithmic space.

    Parameters
    ----------
    curves : dict
        Dictionary mapping model parameter counts (N) to learning
        curves. Each learning curve is a list of (compute, loss) pairs
        in increasing compute order.

    n_points : int, optional
        Number of logarithmically spaced compute budgets (default: 12).

    Returns
    -------
    list
        A list of (compute, loss, N) tuples, where:
        - compute is the compute budget as a Python float.
        - loss is the lowest interpolated loss as a Python float.
        - N is the parameter count of the best-performing model.
    """

    # Exclude empty learning curves.
    valid_curves = {
        N: curve
        for N, curve in curves.items()
        if len(curve) > 0
    }

    if not valid_curves:
        return []

    if n_points < 1:
        raise ValueError("n_points must be at least 1.")

    # Find the smallest starting compute and largest ending compute.
    lo = min(curve[0][0] for curve in valid_curves.values())
    hi = max(curve[-1][0] for curve in valid_curves.values())

    # Generate logarithmically spaced compute budgets.
    budgets = np.geomspace(lo, hi, n_points)

    frontier = []

    # Consider each compute budget independently.
    for C in budgets:

        log_C = np.log(C)

        best_loss = float("inf")
        best_N = None

        # Evaluate every model whose learning curve covers this budget.
        for N, curve in valid_curves.items():

            # Extract compute and loss values.
            computes = np.asarray(
                [point[0] for point in curve],
                dtype=float
            )

            losses = np.asarray(
                [point[1] for point in curve],
                dtype=float
            )

            # Convert compute and loss values into logarithmic space.
            log_computes = np.log(computes)
            log_losses = np.log(losses)

            # Check whether the current curve covers the compute budget.
            # Allow a tolerance of 1e-9 in logarithmic compute.
            if (
                log_C < log_computes[0] - 1e-9
                or log_C > log_computes[-1] + 1e-9
            ):
                continue

            # Interpolate log-loss at the current log-compute budget.
            interpolated_log_loss = np.interp(
                log_C,
                log_computes,
                log_losses
            )

            # Convert the interpolated loss back to its original scale.
            interpolated_loss = float(np.exp(interpolated_log_loss))

            # Update the best model if a lower loss is achieved.
            # Using strict inequality preserves the first model on ties.
            if interpolated_loss < best_loss:
                best_loss = interpolated_loss
                best_N = N

        # Record the budget only when at least one model covers it.
        if best_N is not None:
            frontier.append((
                float(C),
                float(best_loss),
                best_N
            ))

    return frontier

# Step 12 - tokens_to_reach
def tokens_to_reach(curve, target):
    """
    Find the number of training tokens required to reach a target loss.

    Uses linear interpolation in loss and logarithmic interpolation
    in the number of training tokens.

    Parameters
    ----------
    curve : list
        Learning curve containing (tokens, loss) pairs in increasing
        order of training tokens.
    target : float
        Target loss to reach.

    Returns
    -------
    float or None
        Estimated number of training tokens required to reach the
        target loss, or None if the target is never reached.
    """

    # Return None if the learning curve is empty.
    if not curve:
        return None

    # Find the first point whose loss reaches or falls below the target.
    for i, (tokens, loss) in enumerate(curve):

        if loss <= target:

            # If the first point already satisfies the target,
            # return its token count directly.
            if i == 0:
                return float(tokens)

            # Retrieve the previous point.
            t0, L0 = curve[i - 1]

            # Retrieve the current point.
            t1, L1 = tokens, loss

            # Calculate the interpolation fraction in loss space.
            f = (L0 - target) / (L0 - L1)

            # Interpolate geometrically in token space.
            log_tokens = (
                math.log(t0)
                + f * (math.log(t1) - math.log(t0))
            )

            return float(math.exp(log_tokens))

    # Return None if no point reaches the target loss.
    return None

# Step 13 - fit_critical_batch
def fit_critical_batch(S, E):
    """
    Estimate the minimum training steps, minimum training tokens,
    and critical batch size using least-squares regression.

    Parameters
    ----------
    S : array-like
        Number of training steps required to reach a particular loss
        at different batch sizes.
    E : array-like
        Number of training tokens required to reach the same loss
        for the corresponding runs.

    Returns
    -------
    tuple
        (S_min, E_min, B_crit), all returned as Python floats.

        S_min : Minimum number of training steps.
        E_min : Minimum number of training tokens.
        B_crit : Critical batch size, calculated as E_min / S_min.
    """

    # Convert the input observations into NumPy arrays.
    S = np.asarray(S, dtype=float)
    E = np.asarray(E, dtype=float)

    # Construct the least-squares regression matrix.
    # The columns correspond to 1/S and 1/E.
    A = np.column_stack((
        1.0 / S,
        1.0 / E
    ))

    # The right-hand side consists entirely of ones.
    y = np.ones(len(S), dtype=float)

    # Solve S_min / S + E_min / E = 1 using least squares.
    params, _, _, _ = np.linalg.lstsq(A, y, rcond=None)

    # Extract the minimum steps and minimum training tokens.
    S_min, E_min = params

    # Calculate the critical batch size.
    B_crit = E_min / S_min

    return float(S_min), float(E_min), float(B_crit)


def adjust_steps(S, B, B_crit):
    """
    Calculate the minimum training steps after accounting
    for the critical batch size.

    Parameters
    ----------
    S : float
        Actual training steps.
    B : float
        Actual batch size measured in tokens.
    B_crit : float
        Critical batch size.

    Returns
    -------
    float
        Adjusted minimum training steps (S_min).
    """

    # Adjust training steps using the critical batch size.
    S_min = S / (1.0 + B_crit / B)

    return float(S_min)


def adjust_compute(C, B, B_crit):
    """
    Calculate the minimum training compute after accounting
    for the critical batch size.

    Parameters
    ----------
    C : float
        Actual training compute.
    B : float
        Actual batch size measured in tokens.
    B_crit : float
        Critical batch size.

    Returns
    -------
    float
        Adjusted minimum compute (C_min).
    """

    # Adjust compute using the ratio of batch size to critical batch size.
    C_min = C / (1.0 + B / B_crit)

    return float(C_min)

