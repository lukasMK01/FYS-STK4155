# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Implemented consistent evaluation, target scaling, repeated noise realisations, experiment identifiers and result storage.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

"""
Common evaluation framework for Project 3.

Supports:
- Random and grouped cross-validation
- Final held-out evaluation
- Extrapolation stress tests
- Independent training and evaluation seeds
- Saving individual predictions
- Reproducible, resumable experiments
"""

import hashlib
import json
import os
import numpy as np

import ffnn_data as D


# ---------------------------------------------------------
# 1. IDENTIFY THE EXACT DATA PARTITION
# ---------------------------------------------------------

def split_id(part):

    h = hashlib.sha256()

    for name in ("train", "val", "held"):

        ids = np.asarray(
            part[name], dtype=np.int64
        )

        h.update(name.encode())
        h.update(ids.tobytes())

    return h.hexdigest()[:16]


# ---------------------------------------------------------
# 2. UNIQUE EXPERIMENT IDENTIFIER
# ---------------------------------------------------------

def experiment_name(
    family, cfg, protocol, part, ds
):

    identity = dict(
        family=family,
        cfg=D.normalise_cfg(cfg),
        protocol=protocol,
        split=split_id(part),
        dataset=ds["id"],
        evaluation_version=2,
    )

    encoded = json.dumps(
        identity, sort_keys=True
    ).encode()

    digest = hashlib.sha256(
        encoded
    ).hexdigest()[:16]

    return f"{family}_{protocol}_{digest}"


# ---------------------------------------------------------
# 3. TRAIN AND EVALUATE ONE MODEL
# ---------------------------------------------------------

def evaluate(
    cfg,
    kind,
    fold,
    ds,
    splits,
    train_fn,
    model_seed=42,
    n_noise=5,
):

    if kind == "cv":

        part = splits["cv"][fold]
        eval_seed = D.EVAL_SEED + fold

    elif kind == "classic":

        part = splits["classic"]
        eval_seed = D.EVAL_SEED + 100

    else:

        raise ValueError("Unknown evaluation kind")

    if n_noise < 1:

        raise ValueError(
            "n_noise must be at least one"
        )

    tr = part["train"]
    va = part["val"]
    held = part["held"]

    # Verify that no samples overlap.

    assert not np.intersect1d(tr, va).size
    assert not np.intersect1d(tr, held).size
    assert not np.intersect1d(va, held).size

    # Apply the chosen spectral preprocessing.

    T_v, wl_v, sig_v = D.spectral_view(
        ds["T"],
        ds["wl"],
        ds["sigma"],
        cfg["lo"],
        cfg["hi"],
        cfg["bin"],
    )

    # Keep validation randomness independent
    # of the model training seed.

    run_cfg = dict(
        cfg,
        seed=int(model_seed),
        val_seed=int(eval_seed + 10000),
    )

    predict, info = train_fn(
        T_v[tr],
        ds["Y"][tr],
        ds["M"][tr],
        T_v[va],
        ds["Y"][va],
        ds["M"][va],
        sig_v,
        run_cfg,
    )

    # Fit the scoring scale on training data only.

    scaling = D.fit_target_scaling(
        ds["Y"][tr],
        ds["M"][tr],
    )

    # Evaluate several independent realisations
    # of measurement noise.

    predictions = []
    noise_scores = []

    for r in range(n_noise):

        noise_seed = eval_seed + 1000 * r

        T_noisy = D.noisy(
            T_v[held],
            sig_v,
            noise_seed,
        )

        Y_pred = predict(T_noisy)

        if not np.isfinite(Y_pred).all():

            raise FloatingPointError(
                "Non-finite model predictions"
            )

        predictions.append(Y_pred)

        noise_scores.append(
            D.scores(
                ds["Y"][held],
                ds["M"][held],
                Y_pred,
                scaling,
            )
        )

    # Average the scores, not the predictions.

    scores = {
        key: float(np.mean([
            s[key] for s in noise_scores
        ]))
        for key in noise_scores[0]
    }

    scores["n"] = int(len(held))

    info = dict(info)

    info.update(
        model_seed=int(model_seed),
        eval_seed=int(eval_seed),
        n_noise=int(n_noise),
        n_train=int(len(tr)),
        n_val=int(len(va)),
        n_held=int(len(held)),
        noise_rmse_sd=float(np.std([
            s["mean_std_rmse"]
            for s in noise_scores
        ], ddof=1)) if n_noise > 1 else 0.0,
    )

    view = dict(
        n_channels=int(T_v.shape[1]),
        wl_min=float(wl_v.min()),
        wl_max=float(wl_v.max()),
    )

    details = dict(
        indices=held,
        Y_true=ds["Y"][held],
        M=ds["M"][held],
        cls=ds["cls"][held],
        Y_pred=np.stack(predictions),
        score_mean=np.asarray(scaling["mean"]),
        score_std=np.asarray(scaling["std"]),
        train_indices=tr,
        val_indices=va,
        wavelength=wl_v,
        noise_seeds=np.asarray([
            eval_seed + 1000 * r
            for r in range(n_noise)
        ]),
    )

    return info, scores, view, details


# ---------------------------------------------------------
# 4. SAVE PREDICTIONS AND SUMMARY RESULTS
# ---------------------------------------------------------

def save_evaluation(
    results_dir,
    record,
    details,
):

    pred_dir = os.path.join(
        results_dir, "predictions"
    )

    os.makedirs(pred_dir, exist_ok=True)

    filename = (
        f"{record['name']}__"
        f"{record['kind']}"
        f"{record['fold']}.npz"
    )

    path = os.path.join(
        pred_dir, filename
    )

    tmp = path + ".tmp"

    # Save atomically so interrupted jobs
    # do not leave incomplete prediction files.

    with open(tmp, "wb") as f:

        np.savez_compressed(f, **details)

    os.replace(tmp, path)

    # Save the job record last.

    D.save_job(results_dir, record)
