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

Uses the same train_fn interface as proj3_cnn.train_cnn:
    predict, info = train_ffnn(T_tr, Y_tr, M_tr, T_va, Y_va, M_va, sigma, cfg)

Inputs are transmittance spectra. Outputs are the four continuous cloud targets
defined in proj3_data.py. Undefined targets are excluded using the mask M.
This implementation uses NumPy and manual backpropagation/Adam.
"""
import time
import numpy as np
import proj3_data as D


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


def _initialise(sizes, rng):
    """He initialisation for ReLU-family networks; biases start at zero."""
    layers = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        W = rng.standard_normal((n_in, n_out)).astype(np.float32)
        W *= np.sqrt(2.0 / n_in)
        b = np.zeros(n_out, dtype=np.float32)
        layers.append((W, b))
    return layers


def _forward(X, layers, activation, dropout, rng=None, training=False):
    """Forward pass. Cache values needed for backpropagation."""
    a = X
    cache = []
    last = len(layers) - 1

    for i, (W, b) in enumerate(layers):
        z = a @ W + b
        if i == last:
            # Regression output: linear activation, no dropout.
            out = z
            cache.append((a, z, None))
            return out, cache

        h = _activation(z, activation)
        mask = None
        if training and dropout > 0:
            # Inverted dropout: retained activations are scaled by 1/(1-dropout).
            mask = (rng.random(h.shape) >= dropout).astype(h.dtype) / (1.0 - dropout)
            h = h * mask
        cache.append((a, z, mask))
        a = h

    raise RuntimeError("Network must contain at least an output layer.")


def _loss_and_gradients(X, Z, M, layers, cfg, rng):
    """Masked standardised-target MSE plus L2 penalty, and its gradients."""
    pred, cache = _forward(
        X, layers, cfg["activation"], cfg["dropout"], rng=rng, training=True
    )

    # Each target contributes its own mean squared error over defined rows.
    counts = np.maximum(M.sum(axis=0), 1.0)
    errors = (pred - Z) * M
    n_targets = Z.shape[1]
    data_loss = np.mean(np.sum(errors * errors, axis=0) / counts)

    l2 = float(cfg["l2"])
    weights_sq = sum(float(np.sum(W * W)) for W, _ in layers)
    loss = data_loss + l2 * weights_sq

    # Derivative of the masked loss with respect to the network output.
    delta = (2.0 / n_targets) * errors / counts[None, :]
    grads = [None] * len(layers)

    for i in reversed(range(len(layers))):
        a_prev, z, dropout_mask = cache[i]
        W, b = layers[i]
        dW = a_prev.T @ delta + 2.0 * l2 * W
        db = delta.sum(axis=0)
        grads[i] = (dW.astype(np.float32), db.astype(np.float32))

        if i > 0:
            delta = delta @ W.T
            delta *= _activation_derivative(cache[i - 1][1], cfg["activation"])
            if cache[i - 1][2] is not None:
                delta *= cache[i - 1][2]

    return float(loss), grads


def _adam_step(layers, grads, m, v, step, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    """One Adam update with bias-corrected first and second moments."""
    new_layers, new_m, new_v = [], [], []
    for (W, b), (gW, gb), (mW, mb), (vW, vb) in zip(layers, grads, m, v):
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


def _validation_loss(X, Z, M, layers, cfg):
    pred, _ = _forward(X, layers, cfg["activation"], dropout=0.0, training=False)
    counts = np.maximum(M.sum(axis=0), 1.0)
    errors = (pred - Z) * M
    return float(np.mean(np.sum(errors * errors, axis=0) / counts))


def train_ffnn(T_tr, Y_tr, M_tr, T_va, Y_va, M_va, sigma, cfg, verbose=0):
    """
    Train an FFNN on clean training spectra, adding fresh measurement noise to
    each mini-batch. Validation spectra use one fixed noise realisation.

    Required cfg keys:
      hidden_layers, units, activation, dropout, l2, lr, batch, epochs,
      patience, seed
    """
    t0 = time.time()
    rng = np.random.default_rng(int(cfg["seed"]))

    # Fit target scaling using only this fold's training data.
    scaling = D.fit_target_scaling(Y_tr, M_tr)
    Z_tr = D.standardize(Y_tr, M_tr, scaling).astype(np.float32)
    Z_va = D.standardize(Y_va, M_va, scaling).astype(np.float32)
    M_tr = M_tr.astype(np.float32)
    M_va = M_va.astype(np.float32)

    # Use one global input mean and standard deviation, as in the CNN.
    X_clean = D.log_input(T_tr).astype(np.float32)
    x_mean = float(X_clean.mean())
    x_std = max(float(X_clean.std()), 1e-8)

    def transform(T):
        return ((D.log_input(T).astype(np.float32) - x_mean) / x_std).astype(np.float32)

    X_va = transform(D.noisy(T_va, sigma, int(cfg["seed"]) + 1))

    n_inputs = T_tr.shape[1]
    n_outputs = len(D.TARGETS)
    n_hidden = int(cfg["hidden_layers"])
    units = int(cfg["units"])
    sizes = [n_inputs] + [units] * n_hidden + [n_outputs]
    layers = _initialise(sizes, rng)

    # Adam state has one first- and second-moment array for every parameter.
    m = [(np.zeros_like(W), np.zeros_like(b)) for W, b in layers]
    v = [(np.zeros_like(W), np.zeros_like(b)) for W, b in layers]

    batch_size = int(cfg["batch"])
    epochs = int(cfg["epochs"])
    patience = int(cfg["patience"])
    best_val = np.inf
    best_layers = None
    best_epoch = 0
    stale_epochs = 0
    step = 0
    history = []

    for epoch in range(epochs):
        order = rng.permutation(len(T_tr))
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size]
            Tb = T_tr[ids]

            # Fresh independent noise on every mini-batch, using the shared noise model.
            z_abs = rng.standard_normal(Tb.shape).astype(np.float32)
            z_gain = rng.standard_normal((len(ids), 1)).astype(np.float32)
            T_noisy = ((Tb + sigma[None, :] * z_abs) *
                       (1.0 + D.GAIN * z_gain)).astype(np.float32)
            Xb = transform(T_noisy)

            _, grads = _loss_and_gradients(
                Xb, Z_tr[ids], M_tr[ids], layers, cfg, rng
            )
            step += 1
            layers, m, v = _adam_step(
                layers, grads, m, v, step, float(cfg["lr"])
            )

        val_loss = _validation_loss(X_va, Z_va, M_va, layers, cfg)
        history.append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_layers = [(W.copy(), b.copy()) for W, b in layers]
            best_epoch = epoch + 1
            stale_epochs = 0
        else:
            stale_epochs += 1

        if verbose:
            print(f"Epoch {epoch + 1}/{epochs}: val_loss={val_loss:.6f}")

        if stale_epochs >= patience:
            break

    layers = best_layers
    n_params = int(sum(W.size + b.size for W, b in layers))

    def predict(T):
        X = transform(T)
        Z_pred, _ = _forward(X, layers, cfg["activation"], dropout=0.0, training=False)
        return D.to_physical(Z_pred, scaling)

    info = dict(
        n_params=n_params,
        epochs_trained=len(history),
        best_epoch=best_epoch,
        best_val_loss=float(best_val),
        train_time_s=round(time.time() - t0, 1),
    )
    return predict, info
