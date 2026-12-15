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
Project 3: FFNN joint hyperparameter search

Screens 60 randomly selected configurations plus the existing
baseline on CV fold 0.

Ranks configurations by held-out fold mean standardised RMSE.
The strongest configurations will subsequently be tested across
all five CV folds.
"""

import os
import time
import json
import itertools
import numpy as np
import pandas as pd

import proj3_data as D
from proj3_ffnn import train_ffnn


# ------------------------------------------------------------
# 1. Experiment settings
# ------------------------------------------------------------

FOLD = 0
N_RANDOM_CONFIGS = 60
SEARCH_SEED = 2026

EPOCHS = 300
PATIENCE = 40

BASELINE = {
    "hidden_layers": 1,
    "units": 32,
    "activation": "relu",
    "dropout": 0.0,
    "l2": 0.0,
    "lr": 0.001,
    "batch": 64,
    "epochs": EPOCHS,
    "patience": PATIENCE,
    "seed": 42,
}

SEARCH_SPACE = {
    "hidden_layers": [1, 2, 3],
    "units": [64, 128, 256],
    "activation": ["relu", "tanh"],
    "dropout": [0.0, 0.2, 0.4],
    "l2": [0.0, 1e-5, 1e-4],
    "lr": [0.0003, 0.001, 0.003],
}


def make_configs():

    keys = list(SEARCH_SPACE.keys())

    combinations = list(itertools.product(
        *[SEARCH_SPACE[k] for k in keys]
    ))

    rng = np.random.default_rng(SEARCH_SEED)

    selected = rng.choice(
        len(combinations),
        size=N_RANDOM_CONFIGS,
        replace=False
    )

    configs = [BASELINE.copy()]

    for index in selected:
        cfg = dict(zip(keys, combinations[index]))

        cfg.update({
            "batch": 64,
            "epochs": EPOCHS,
            "patience": PATIENCE,
            "seed": 42,
        })

        configs.append(cfg)

    return configs


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"Cannot serialize {type(value)}")


# ------------------------------------------------------------
# 2. Main experiment
# ------------------------------------------------------------

def main():

    total_start = time.time()

    print("\n" + "=" * 70)
    print("PROJECT 3 — FFNN JOINT HYPERPARAMETER SEARCH")
    print("=" * 70)

    print("\nPreparing dataset...")
    ds = D.prepare(verbose=True)
    splits = D.make_splits(ds)

    print(f"\nDataset: {ds['id']}")
    print(f"Observations: {ds['n']}")
    print(f"Wavelengths: {ds['T'].shape[1]}")

    sp = splits["cv"][FOLD]

    train_idx = sp["train"]
    val_idx = sp["val"]
    held_idx = sp["held"]

    print("\nFold information:")
    print("Training:", len(train_idx))
    print("Validation:", len(val_idx))
    print("Held-out:", len(held_idx))

    T = ds["T"]
    Y = ds["Y"]
    M = ds["M"]
    sigma = ds["sigma"]

    # Fixed evaluation noise across all configurations.
    T_held_noisy = D.noisy(
        T[held_idx],
        sigma,
        D.EVAL_SEED + FOLD
    )

    configs = make_configs()

    print(f"\nNumber of configurations: {len(configs)}")
    print("Maximum epochs:", EPOCHS)
    print("Early stopping patience:", PATIENCE)

    results = []
    best_score = np.inf
    best_predictions = None
    best_config = None

    output_dir = "ffnn_results"
    os.makedirs(output_dir, exist_ok=True)

    # --------------------------------------------------------
    # 3. Train and evaluate each configuration
    # --------------------------------------------------------

    for i, cfg in enumerate(configs, start=1):

        start = time.time()

        try:

            predict, info = train_ffnn(
                T[train_idx],
                Y[train_idx],
                M[train_idx],
                T[val_idx],
                Y[val_idx],
                M[val_idx],
                sigma,
                cfg,
                verbose=0,
            )

            predictions = predict(T_held_noisy)

            scores = D.scores(
                Y[held_idx],
                M[held_idx],
                predictions,
                splits["score_scaling"],
            )

            elapsed = time.time() - start

            result = {
                **cfg,
                **scores,
                "best_epoch": info["best_epoch"],
                "epochs_trained": info["epochs_trained"],
                "best_val_loss": info["best_val_loss"],
                "n_params": info["n_params"],
                "train_time_s": elapsed,
                "status": "success",
            }

            results.append(result)

            current_score = scores["mean_std_rmse"]

            if current_score < best_score:

                best_score = current_score
                best_config = cfg.copy()
                best_predictions = predictions.copy()

            print(
                f"[{i:02d}/{len(configs)}] "
                f"RMSE={current_score:.4f} | "
                f"val={info['best_val_loss']:.4f} | "
                f"epoch={info['best_epoch']} | "
                f"time={elapsed:.2f}s"
            )

        except Exception as error:

            print(f"\nFAILED configuration {i}: {error}")

            results.append({
                **cfg,
                "status": "failed",
                "error": str(error),
            })

    # --------------------------------------------------------
    # 4. Save and rank all results
    # --------------------------------------------------------

    results_df = pd.DataFrame(results)

    successful = results_df[
        results_df["status"] == "success"
    ].copy()

    successful = successful.sort_values(
        "mean_std_rmse",
        ascending=True
    )

    results_path = os.path.join(
        output_dir,
        "ffnn_joint_search_results.csv"
    )

    successful.to_csv(results_path, index=False)

    if best_config is not None:

        prediction_data = {
            "original_dataset_index": held_idx,
            "cloud_class": ds["cls"][held_idx],
        }

        for j, name in enumerate(D.TARGETS):
            prediction_data[f"{name}_true"] = Y[held_idx, j]
            prediction_data[f"{name}_predicted"] = best_predictions[:, j]
            prediction_data[f"{name}_defined"] = M[held_idx, j]

        pd.DataFrame(prediction_data).to_csv(
            os.path.join(
                output_dir,
                "ffnn_joint_search_best_predictions.csv"
            ),
            index=False
        )

    summary = {
        "dataset_id": ds["id"],
        "fold": FOLD,
        "search_seed": SEARCH_SEED,
        "number_attempted": len(configs),
        "number_successful": len(successful),
        "best_configuration": best_config,
        "best_mean_std_rmse": (
            float(best_score) if np.isfinite(best_score) else None
        ),
        "total_time_s": time.time() - total_start,
    }

    with open(
        os.path.join(
            output_dir,
            "ffnn_joint_search_summary.json"
        ),
        "w"
    ) as f:
        json.dump(summary, f, indent=4, default=json_default)

    print("\n" + "=" * 70)
    print("TOP 10 FFNN CONFIGURATIONS")
    print("=" * 70)

    columns = [
        "hidden_layers",
        "units",
        "activation",
        "dropout",
        "l2",
        "lr",
        "mean_std_rmse",
        "joint_success_pct",
        "best_epoch",
        "n_params",
    ]

    print(successful[columns].head(10).to_string(index=False))

    print("\nBest configuration:")
    print(best_config)
    print(f"Best mean standardised RMSE: {best_score:.5f}")

    print("\nResults saved to:", results_path)
    print(f"Total time: {time.time() - total_start:.2f} seconds")


if __name__ == "__main__":
    main()
