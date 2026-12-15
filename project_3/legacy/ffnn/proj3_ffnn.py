# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Assisted with development, adaptation and debugging of preliminary FFNN experiments.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# Status  : Historical script; not part of the final pipeline.
# ===========================================================================


"""
proj3_ffnn.py
=============
Fully connected neural network for Project 3.

Compatible with proj3_run.run_job and the CNN training interface.

NumPy implementation with:
- Arbitrary-depth fully connected networks
- ReLU, leaky ReLU and tanh
- Adam optimisation
- Dropout
- L2 regularisation
- Gradient clipping
- Early stopping
- Fresh measurement noise during training
- Fixed noisy validation data
- Masked multi-output regression
"""

import time
import numpy as np
import proj3_data as D


# ------------------------------------------------------------
# 1. ACTIVATION FUNCTIONS
# ------------------------------------------------------------

def _activation(z, name):
    if name == "relu":
        return np.maximum(z, 0.0)

    if name == "leaky_relu":
        return np.where(z > 0.0, z, 0.01 * z)

    if name == "tanh":
        return np.tanh(z)

    raise ValueError(f"Unknown activation: {name}")


def _activation_derivative(z, name):
    if name == "relu":
        return (z > 0.0).astype(z.dtype)

    if name == "leaky_relu":
        return np.where(z > 0.0, 1.0, 0.01).astype(z.dtype)

    if name == "tanh":
        a = np.tanh(z)
        return 1.0 - a * a

    raise ValueError(f"Unknown activation: {name}")


# ------------------------------------------------------------
# 2. WEIGHT INITIALISATION
# ------------------------------------------------------------

def _initialise(sizes, rng, activation):
    """
    Activation-appropriate initialisation.

    ReLU/leaky ReLU: He initialisation.
    Tanh: Xavier initialisation.
    Output layer: Xavier initialisation.
    """

    layers = []

    for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):

        W = rng.standard_normal((n_in, n_out)).astype(np.float32)

        is_output = (i == len(sizes) - 2)

        if is_output or activation == "tanh":
            scale = np.sqrt(1.0 / n_in)
        else:
            scale = np.sqrt(2.0 / n_in)

        W *= scale

        b = np.zeros(n_out, dtype=np.float32)

        layers.append((W, b))

    return layers


# ------------------------------------------------------------
# 3. FORWARD PASS
# ------------------------------------------------------------

def _forward(X, layers, activation, dropout, rng=None, training=False):

    a = X
    cache = []
    last = len(layers) - 1

    for i, (W, b) in enumerate(layers):

        z = a @ W + b

        if i == last:
            # Linear output layer for regression.
            cache.append((a, z, None))
            return z, cache

        h = _activation(z, activation)

        mask = None

        if training and dropout > 0:

            mask = (
                rng.random(h.shape) >= dropout
            ).astype(h.dtype) / (1.0 - dropout)

            h *= mask

        cache.append((a, z, mask))

        a = h

    raise RuntimeError("Network has no output layer.")


# ------------------------------------------------------------
# 4. LOSS AND BACKPROPAGATION
# ------------------------------------------------------------

def _loss_and_gradients(X, Z, M, layers, cfg, rng):

    pred, cache = _forward(
        X,
        layers,
        cfg["activation"],
        cfg["dropout"],
        rng=rng,
        training=True
    )

    counts = np.maximum(M.sum(axis=0), 1.0)

    errors = (pred - Z) * M

    n_targets = Z.shape[1]

    data_loss = np.mean(
        np.sum(errors * errors, axis=0) / counts
    )

    l2 = float(cfg["l2"])

    weights_sq = sum(
        float(np.sum(W * W))
        for W, _ in layers
    )

    loss = data_loss + l2 * weights_sq

    delta = (
        (2.0 / n_targets)
        * errors
        / counts[None, :]
    )

    grads = [None] * len(layers)

    for i in reversed(range(len(layers))):

        a_prev, z, dropout_mask = cache[i]

        W, b = layers[i]

        dW = a_prev.T @ delta + 2.0 * l2 * W
        db = delta.sum(axis=0)

        grads[i] = (
            dW.astype(np.float32),
            db.astype(np.float32)
        )

        if i > 0:

            delta = delta @ W.T

            delta *= _activation_derivative(
                cache[i - 1][1],
                cfg["activation"]
            )

            previous_mask = cache[i - 1][2]

            if previous_mask is not None:
                delta *= previous_mask

    # Global gradient clipping.
    # This helps prevent unusually large updates in deep networks.

    clip_norm = float(cfg.get("grad_clip", 5.0))

    if clip_norm > 0:

        total_norm = np.sqrt(
            sum(
                np.sum(gW * gW) + np.sum(gb * gb)
                for gW, gb in grads
            )
        )

        if total_norm > clip_norm:

            scale = clip_norm / (total_norm + 1e-12)

            grads = [
                (gW * scale, gb * scale)
                for gW, gb in grads
            ]

    return float(loss), grads


# ------------------------------------------------------------
# 5. ADAM OPTIMISER
# ------------------------------------------------------------

def _adam_step(
    layers,
    grads,
    m,
    v,
    step,
    lr,
    beta1=0.9,
    beta2=0.999,
    eps=1e-8
):

    new_layers = []
    new_m = []
    new_v = []

    for (W, b), (gW, gb), (mW, mb), (vW, vb) in zip(
        layers, grads, m, v
    ):

        mW = beta1 * mW + (1.0 - beta1) * gW
        mb = beta1 * mb + (1.0 - beta1) * gb

        vW = beta2 * vW + (1.0 - beta2) * (gW * gW)
        vb = beta2 * vb + (1.0 - beta2) * (gb * gb)

        mW_hat = mW / (1.0 - beta1 ** step)
        mb_hat = mb / (1.0 - beta1 ** step)

        vW_hat = vW / (1.0 - beta2 ** step)
        vb_hat = vb / (1.0 - beta2 ** step)

        W = W - lr * mW_hat / (np.sqrt(vW_hat) + eps)
        b = b - lr * mb_hat / (np.sqrt(vb_hat) + eps)

        new_layers.append((W, b))
        new_m.append((mW, mb))
        new_v.append((vW, vb))

    return new_layers, new_m, new_v


# ------------------------------------------------------------
# 6. VALIDATION LOSS
# ------------------------------------------------------------

def _validation_loss(X, Z, M, layers, cfg):

    pred, _ = _forward(
        X,
        layers,
        cfg["activation"],
        dropout=0.0,
        training=False
    )

    counts = np.maximum(M.sum(axis=0), 1.0)

    errors = (pred - Z) * M

    return float(
        np.mean(
            np.sum(errors * errors, axis=0) / counts
        )
    )


# ------------------------------------------------------------
# 7. MAIN TRAINING FUNCTION
# ------------------------------------------------------------

def train_ffnn(
    T_tr,
    Y_tr,
    M_tr,
    T_va,
    Y_va,
    M_va,
    sigma,
    cfg,
    verbose=0
):

    t0 = time.time()

    rng = np.random.default_rng(int(cfg["seed"]))

    # Target scaling is fitted using training data only.
    scaling = D.fit_target_scaling(Y_tr, M_tr)

    Z_tr = D.standardize(
        Y_tr, M_tr, scaling
    ).astype(np.float32)

    Z_va = D.standardize(
        Y_va, M_va, scaling
    ).astype(np.float32)

    M_tr = M_tr.astype(np.float32)
    M_va = M_va.astype(np.float32)

    # Global input standardisation, consistent with the CNN.
    X_clean = D.log_input(T_tr).astype(np.float32)

    x_mean = float(X_clean.mean())
    x_std = max(float(X_clean.std()), 1e-8)

    def transform(T):

        X = D.log_input(T).astype(np.float32)

        return ((X - x_mean) / x_std).astype(np.float32)

    # Fixed validation noise for reproducible early stopping.
    X_va = transform(
        D.noisy(T_va, sigma, int(cfg["seed"]) + 1)
    )

    # Network architecture.
    n_inputs = T_tr.shape[1]
    n_outputs = len(D.TARGETS)

    n_hidden = int(cfg["hidden_layers"])
    units = int(cfg["units"])

    if n_hidden < 1 or units < 1:
        raise ValueError("The network needs at least one hidden layer.")

    sizes = (
        [n_inputs]
        + [units] * n_hidden
        + [n_outputs]
    )

    layers = _initialise(
        sizes,
        rng,
        cfg["activation"]
    )

    # Adam state.
    m = [
        (np.zeros_like(W), np.zeros_like(b))
        for W, b in layers
    ]

    v = [
        (np.zeros_like(W), np.zeros_like(b))
        for W, b in layers
    ]

    batch_size = int(cfg["batch"])
    epochs = int(cfg["epochs"])
    patience = int(cfg["patience"])

    if not 0 <= float(cfg["dropout"]) < 1:
        raise ValueError("Dropout must be between 0 and 1.")

    if batch_size < 1 or epochs < 1 or patience < 1:
        raise ValueError("Invalid batch, epoch or patience setting.")

    best_val = np.inf
    best_layers = None
    best_epoch = 0

    stale_epochs = 0
    step = 0
    history = []

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    for epoch in range(epochs):

        order = rng.permutation(len(T_tr))

        for start in range(0, len(order), batch_size):

            ids = order[start:start + batch_size]

            Tb = T_tr[ids]

            # Fresh independent measurement noise.
            z_abs = rng.standard_normal(
                Tb.shape
            ).astype(np.float32)

            z_gain = rng.standard_normal(
                (len(ids), 1)
            ).astype(np.float32)

            T_noisy = (
                (Tb + sigma[None, :] * z_abs)
                * (1.0 + D.GAIN * z_gain)
            ).astype(np.float32)

            Xb = transform(T_noisy)

            _, grads = _loss_and_gradients(
                Xb,
                Z_tr[ids],
                M_tr[ids],
                layers,
                cfg,
                rng
            )

            step += 1

            layers, m, v = _adam_step(
                layers,
                grads,
                m,
                v,
                step,
                float(cfg["lr"])
            )

        val_loss = _validation_loss(
            X_va,
            Z_va,
            M_va,
            layers,
            cfg
        )

        if not np.isfinite(val_loss):
            raise FloatingPointError(
                f"Non-finite validation loss at epoch {epoch + 1}"
            )

        history.append(val_loss)

        if val_loss < best_val:

            best_val = val_loss

            best_layers = [
                (W.copy(), b.copy())
                for W, b in layers
            ]

            best_epoch = epoch + 1
            stale_epochs = 0

        else:
            stale_epochs += 1

        if verbose:
            print(
                f"Epoch {epoch + 1}/{epochs}: "
                f"validation loss = {val_loss:.6f}"
            )

        if stale_epochs >= patience:
            break

    if best_layers is None:
        raise RuntimeError("Training did not produce a valid model.")

    # Restore the best validation model.
    layers = best_layers

    n_params = int(
        sum(W.size + b.size for W, b in layers)
    )

    # Prediction function expected by the shared runner.
    def predict(T):

        X = transform(T)

        Z_pred, _ = _forward(
            X,
            layers,
            cfg["activation"],
            dropout=0.0,
            training=False
        )

        return D.to_physical(Z_pred, scaling)

    info = dict(
        n_params=n_params,
        epochs_trained=len(history),
        best_epoch=best_epoch,
        best_val_loss=float(best_val),
        train_time_s=round(time.time() - t0, 1)
    )

    return predict, info
