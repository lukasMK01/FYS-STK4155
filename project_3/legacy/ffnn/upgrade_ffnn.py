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

from pathlib import Path

source = Path("proj3_ffnn.py")
destination = Path("proj3_ffnn_v2.py")

code = source.read_text()

def replace(old, new):

    global code

    if code.count(old) != 1:
        raise RuntimeError(
            "Expected exactly one match for:\n"
            + old
        )

    code = code.replace(old, new, 1)


# 1. Add SiLU activation.

replace(
    '    if name == "tanh":\n'
    '        return np.tanh(z)',

    '    if name == "silu":\n'
    '        s = 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))\n'
    '        return z * s\n\n'
    '    if name == "tanh":\n'
    '        return np.tanh(z)'
)


# 2. Add its analytical derivative.

replace(
    '    if name == "tanh":\n'
    '        a = np.tanh(z)',

    '    if name == "silu":\n'
    '        s = 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))\n'
    '        return s + z * s * (1.0 - s)\n\n'
    '    if name == "tanh":\n'
    '        a = np.tanh(z)'
)


# 3. Independent random-number generators.

replace(
    '    rng = np.random.default_rng(int(cfg["seed"]))',

    '''    seed_sequence = np.random.SeedSequence(
        int(cfg["seed"])
    )

    init_seed, batch_seed, noise_seed, dropout_seed = (
        seed_sequence.spawn(4)
    )

    init_rng = np.random.default_rng(init_seed)
    batch_rng = np.random.default_rng(batch_seed)
    noise_rng = np.random.default_rng(noise_seed)
    dropout_rng = np.random.default_rng(dropout_seed)'''
)


# 4. Flexible input normalisation.

replace(
    '''    x_mean = float(X_clean.mean())
    x_std = max(float(X_clean.std()), 1e-8)''',

    '''    scaling_mode = cfg.get("input_scaling", "global")

    global_std = max(float(X_clean.std()), 1e-8)

    if scaling_mode == "global":

        x_mean = float(X_clean.mean())
        x_std = global_std

    elif scaling_mode == "channel":

        x_mean = X_clean.mean(axis=0)

        x_std = np.maximum(
            X_clean.std(axis=0),
            0.1 * global_std,
        )

    else:

        raise ValueError("Unknown input scaling mode")'''
)


# 5. Fix validation noise independently.

replace(
    'D.noisy(T_va, sigma, int(cfg["seed"]) + 1)',

    'D.noisy(T_va, sigma, int(cfg.get("val_seed", 12345)))'
)


# 6. Flexible hidden-layer widths.

replace(
    '''    sizes = (
        [n_inputs]
        + [units] * n_hidden
        + [n_outputs]
    )''',

    '''    architecture = cfg.get("architecture", "uniform")

    if architecture == "uniform":

        hidden = [units] * n_hidden

    elif architecture == "tapered":

        hidden = [
            max(32, units // (2 ** i))
            for i in range(n_hidden)
        ]

    else:

        raise ValueError("Unknown architecture")

    sizes = [n_inputs] + hidden + [n_outputs]'''
)


# 7. Independent weight initialisation.

replace(
    '''        sizes,
        rng,
        cfg["activation"]''',

    '''        sizes,
        init_rng,
        cfg["activation"]'''
)


# 8. Weighted training loss.

replace(
    '''    n_targets = Z.shape[1]

    data_loss = np.mean(
        np.sum(errors * errors, axis=0) / counts
    )''',

    '''    target_weights = np.asarray(
        [1.0, cfg.get("ice_weight", 1.0), 1.0, 1.0],
        dtype=np.float32,
    )

    target_weights /= target_weights.sum()

    data_loss = np.sum(
        target_weights
        * np.sum(errors * errors, axis=0)
        / counts
    )'''
)


# 9. Correct derivative of weighted loss.

replace(
    '''        (2.0 / n_targets)
        * errors
        / counts[None, :]''',

    '''        2.0
        * target_weights[None, :]
        * errors
        / counts[None, :]'''
)


# 10. Learning-rate scheduler state.

replace(
    '    history = []',

    '''    history = []
    lr_history = []

    current_lr = float(cfg["lr"])

    schedule = cfg.get("lr_schedule", "constant")

    if schedule not in ("constant", "adaptive"):
        raise ValueError("Unknown learning-rate schedule")

    lr_patience = int(cfg.get("lr_patience", 30))
    lr_factor = float(cfg.get("lr_factor", 0.5))
    min_lr = float(cfg.get("min_lr", 1e-6))

    lr_stale = 0'''
)


# 11. Independent batch shuffling.

replace(
    'order = rng.permutation(len(T_tr))',

    'order = batch_rng.permutation(len(T_tr))'
)


# 12. Independent measurement noise.

replace(
    'z_abs = rng.standard_normal(',

    'z_abs = noise_rng.standard_normal('
)

replace(
    'z_gain = rng.standard_normal(',

    'z_gain = noise_rng.standard_normal('
)


# 13. Independent dropout.

replace(
    '''                cfg,
                rng
            )''',

    '''                cfg,
                dropout_rng
            )'''
)


# 14. Use the scheduled learning rate.

replace(
    '                float(cfg["lr"])',

    '                current_lr'
)


# 15. Record learning rate and validation loss.

replace(
    '        history.append(val_loss)',

    '''        history.append(val_loss)
        lr_history.append(current_lr)'''
)


# 16. Reset scheduler after improvement.

replace(
    '''            best_epoch = epoch + 1
            stale_epochs = 0''',

    '''            best_epoch = epoch + 1
            stale_epochs = 0
            lr_stale = 0'''
)


# 17. Reduce learning rate on a plateau.

replace(
    "            stale_epochs += 1",

    """            stale_epochs += 1
            lr_stale += 1

            if (
                schedule == "adaptive"
                and lr_stale >= lr_patience
            ):

                current_lr = max(
                    min_lr,
                    current_lr * lr_factor,
                )

                lr_stale = 0"""
)


# 18. Save additional training diagnostics.

replace(
    '        n_params=n_params,',

    '''        n_params=n_params,
        hidden_widths=hidden,
        final_lr=float(current_lr),
        validation_history=[
            float(x) for x in history
        ],
        lr_history=[
            float(x) for x in lr_history
        ],'''
)


# Verify syntax before writing.

compile(code, str(destination), "exec")

destination.write_text(code)

print("Created:", destination)
print("Original FFNN preserved.")
print("All 18 modifications applied.")
print("Syntax verification passed.")
