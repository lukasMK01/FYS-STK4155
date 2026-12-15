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
Project 3: FFNN shortlist validation

Takes the five best configurations from the fold-0 search
and validates them on folds 1-4.

Also includes the original small FFNN as a baseline.

Fold 0 is excluded because it was used for hyperparameter
screening. The final 20% test set remains untouched.
"""

import os
import time
import numpy as np
import pandas as pd

import proj3_data as D
from proj3_ffnn import train_ffnn


# ------------------------------------------------------------
# 1. Settings
# ------------------------------------------------------------

RESULTS_FILE = "ffnn_results/ffnn_joint_search_results.csv"

FOLDS = [1, 2, 3, 4]

EPOCHS = 1000
PATIENCE = 60

TOP_N = 5

BASELINE = {
    "hidden_layers": 1,
    "units": 32,
    "activation": "relu",
    "dropout": 0.0,
    "l2": 0.0,
    "lr": 0.001,
    "batch": 64,
    "seed": 42,
}


# ------------------------------------------------------------
# 2. Load the best configurations
# ------------------------------------------------------------

def load_candidates():

    results = pd.read_csv(RESULTS_FILE)

    results = results[
        results["status"] == "success"
    ].sort_values("mean_std_rmse")

    parameter_columns = [
        "hidden_layers",
        "units",
        "activation",
        "dropout",
        "l2",
        "lr",
    ]

    candidates = []

    # Add the five strongest configurations.
    top = results.drop_duplicates(
        subset=parameter_columns
    ).head(TOP_N)

    for i, (_, row) in enumerate(top.iterrows(), start=1):

        cfg = {
            "hidden_layers": int(row["hidden_layers"]),
            "units": int(row["units"]),
            "activation": str(row["activation"]),
            "dropout": float(row["dropout"]),
            "l2": float(row["l2"]),
            "lr": float(row["lr"]),
            "batch": 64,
            "epochs": EPOCHS,
            "patience": PATIENCE,
            "seed": 42,
        }

        candidates.append({
            "candidate": f"top_{i}",
            "config": cfg,
        })

    # Add original baseline.
    baseline_cfg = BASELINE.copy()
    baseline_cfg.update({
        "epochs": EPOCHS,
        "patience": PATIENCE,
    })

    candidates.append({
        "candidate": "baseline",
        "config": baseline_cfg,
    })

    return candidates


# ------------------------------------------------------------
# 3. Main experiment
# ------------------------------------------------------------

def main():

    total_start = time.time()

    print("\n" + "=" * 70)
    print("PROJECT 3 — FFNN SHORTLIST VALIDATION")
    print("=" * 70)

    print("\nPreparing dataset...")

    ds = D.prepare(verbose=True)
    splits = D.make_splits(ds)

    print(f"\nDataset: {ds['id']}")
    print(f"Observations: {ds['n']}")

    candidates = load_candidates()

    print("\nConfigurations to validate:")

    for candidate in candidates:
        print(
            candidate["candidate"],
            candidate["config"]
        )

    T = ds["T"]
    Y = ds["Y"]
    M = ds["M"]
    sigma = ds["sigma"]

    results = []

    # --------------------------------------------------------
    # 4. Train each candidate on folds 1-4
    # --------------------------------------------------------

    total_runs = len(candidates) * len(FOLDS)
    run_number = 0

    for candidate in candidates:

        candidate_name = candidate["candidate"]
        cfg = candidate["config"]

        print("\n" + "-" * 70)
        print("CONFIGURATION:", candidate_name)
        print("-" * 70)

        for fold in FOLDS:

            run_number += 1
            start = time.time()

            sp = splits["cv"][fold]

            train_idx = sp["train"]
            val_idx = sp["val"]
            held_idx = sp["held"]

            print(
                f"\nRun {run_number}/{total_runs} | "
                f"{candidate_name} | Fold {fold}"
            )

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

            # Same evaluation noise for all models on this fold.
            T_held_noisy = D.noisy(
                T[held_idx],
                sigma,
                D.EVAL_SEED + fold,
            )

            predictions = predict(T_held_noisy)

            scores = D.scores(
                Y[held_idx],
                M[held_idx],
                predictions,
                splits["score_scaling"],
            )

            elapsed = time.time() - start

            row = {
                "candidate": candidate_name,
                "fold": fold,
                **cfg,
                **scores,
                "best_epoch": info["best_epoch"],
                "epochs_trained": info["epochs_trained"],
                "best_val_loss": info["best_val_loss"],
                "n_params": info["n_params"],
                "train_time_s": elapsed,
            }

            results.append(row)

            print(
                f"Mean standardised RMSE: "
                f"{scores['mean_std_rmse']:.4f}"
            )

            print(
                f"Joint success: "
                f"{scores['joint_success_pct']:.2f}%"
            )

            print(
                f"Best epoch: {info['best_epoch']} | "
                f"Time: {elapsed:.2f}s"
            )

    # --------------------------------------------------------
    # 5. Save fold-level results
    # --------------------------------------------------------

    output_dir = "ffnn_results"
    os.makedirs(output_dir, exist_ok=True)

    fold_results = pd.DataFrame(results)

    fold_path = os.path.join(
        output_dir,
        "ffnn_shortlist_fold_results.csv"
    )

    fold_results.to_csv(fold_path, index=False)

    # --------------------------------------------------------
    # 6. Calculate average performance across folds
    # --------------------------------------------------------

    metrics = [
        "mean_std_rmse",
        "std_rmse_reff_liq",
        "std_rmse_reff_ice",
        "std_rmse_tau_total",
        "std_rmse_f_ice",
        "joint_success_pct",
        "best_val_loss",
        "best_epoch",
    ]

    summary_rows = []

    for candidate_name, group in fold_results.groupby("candidate"):

        row = {"candidate": candidate_name}

        for metric in metrics:

            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_sd"] = group[metric].std(ddof=1)

        row["n_params"] = group["n_params"].iloc[0]
        row["mean_train_time_s"] = group["train_time_s"].mean()

        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)

    summary = summary.sort_values(
        "mean_std_rmse_mean"
    )

    summary_path = os.path.join(
        output_dir,
        "ffnn_shortlist_summary.csv"
    )

    summary.to_csv(summary_path, index=False)

    # --------------------------------------------------------
    # 7. Display final comparison
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("SHORTLIST VALIDATION — RESULTS")
    print("=" * 70)

    display_columns = [
        "candidate",
        "mean_std_rmse_mean",
        "mean_std_rmse_sd",
        "std_rmse_reff_liq_mean",
        "std_rmse_reff_ice_mean",
        "std_rmse_tau_total_mean",
        "std_rmse_f_ice_mean",
        "joint_success_pct_mean",
        "best_epoch_mean",
        "n_params",
    ]

    print(
        summary[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nFold results saved:", fold_path)
    print("Summary saved:", summary_path)

    print(
        f"\nTotal runtime: "
        f"{time.time() - total_start:.1f} seconds"
    )


if __name__ == "__main__":
    main()
