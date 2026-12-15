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
proj3_ffnn_analyse.py
=====================
Analyses FFNN experiment stages.

Uses a one-standard-error selection rule:
choose the simplest model within one standard error
of the best mean cross-validation score.

Usage:
    python proj3_ffnn_analyse.py A
    python proj3_ffnn_analyse.py B
    python proj3_ffnn_analyse.py C

    python proj3_ffnn_analyse.py A --quick
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

import proj3_data as D


CONFIG_KEYS = [
    "hidden_layers",
    "units",
    "activation",
    "dropout",
    "l2",
    "lr",
    "batch",
    "epochs",
    "patience",
    "seed",
    "grad_clip",
    "lo",
    "hi",
    "bin",
]


METRICS = [
    "mean_std_rmse",
    "joint_success_pct",
    "std_rmse_reff_liq",
    "std_rmse_reff_ice",
    "std_rmse_tau_total",
    "std_rmse_f_ice",
    "best_val_loss",
    "n_params",
    "epochs_trained",
    "best_epoch",
]


def main(argv=None):

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "stage",
        choices=["A", "B", "C"]
    )

    parser.add_argument(
        "--quick",
        action="store_true"
    )

    args = parser.parse_args(argv)

    results_dir = D.results_dir(args.quick)

    path = os.path.join(
        results_dir,
        f"stage_{args.stage}_results.csv"
    )

    if not os.path.exists(path):
        raise SystemExit(f"Results file not found: {path}")

    df = pd.read_csv(path)

    # Only CV results are used for model selection.
    df = df[df["kind"] == "cv"].copy()

    if df.empty:
        raise SystemExit("No cross-validation results found.")

    # Keep only configurations with successful finite scores.
    df["mean_std_rmse"] = pd.to_numeric(
        df["mean_std_rmse"],
        errors="coerce"
    )

    df = df[
        np.isfinite(df["mean_std_rmse"])
    ].copy()

    if df.empty:
        raise SystemExit("No valid configurations found.")

    # --------------------------------------------------------
    # Group fold results by configuration.
    # --------------------------------------------------------

    grouped = df.groupby("name")

    rows = []

    for name, group in grouped:

        row = {
            "name": name,
            "folds": len(group)
        }

        for metric in METRICS:

            if metric not in group.columns:
                continue

            values = pd.to_numeric(
                group[metric],
                errors="coerce"
            ).dropna()

            row[f"{metric}_mean"] = values.mean()

            row[f"{metric}_sd"] = (
                values.std(ddof=1)
                if len(values) > 1
                else 0.0
            )

        # Configuration is identical across folds.
        for key in CONFIG_KEYS:

            if key in group.columns:
                row[key] = group.iloc[0][key]

        rows.append(row)

    summary = pd.DataFrame(rows)

    # Do not select a model based on an incomplete CV run.
    expected_folds = 2 if args.quick else D.N_FOLDS

    summary = summary[
        summary["folds"] == expected_folds
    ].copy()

    if summary.empty:
        raise SystemExit(
            "No configurations have completed all expected folds. "
            "Finish the stage before analysing it."
        )

    summary = summary.sort_values(
        "mean_std_rmse_mean"
    )

    # --------------------------------------------------------
    # One-standard-error rule.
    # --------------------------------------------------------

    best = summary.iloc[0]

    best_mean = float(
        best["mean_std_rmse_mean"]
    )

    best_sd = float(
        best["mean_std_rmse_sd"]
    )

    standard_error = (
        best_sd / np.sqrt(expected_folds)
    )

    threshold = best_mean + standard_error

    eligible = summary[
        summary["mean_std_rmse_mean"] <= threshold
    ].copy()

    # Simplest eligible model first.
    # If complexity is identical, choose the lower error.
    eligible = eligible.sort_values(
        ["n_params_mean", "mean_std_rmse_mean"],
        ascending=[True, True]
    )

    selected = eligible.iloc[0]

    # --------------------------------------------------------
    # Reconstruct selected configuration.
    # --------------------------------------------------------

    selected_cfg = {}

    for key in CONFIG_KEYS:

        if key not in selected.index:
            continue

        value = selected[key]

        if pd.isna(value):
            continue

        if key in [
            "hidden_layers",
            "units",
            "batch",
            "epochs",
            "patience",
            "seed",
            "bin"
        ]:
            value = int(value)

        elif key in [
            "dropout",
            "l2",
            "lr",
            "grad_clip",
            "lo",
            "hi"
        ]:
            value = float(value)

        elif key == "activation":
            value = str(value)

        selected_cfg[key] = value

    # --------------------------------------------------------
    # Save the winner for the next stage.
    # --------------------------------------------------------

    winner_path = os.path.join(
        results_dir,
        f"best_{args.stage}.json"
    )

    with open(winner_path, "w") as f:

        json.dump(
            selected_cfg,
            f,
            indent=4
        )

    # Save a readable summary.
    summary_path = os.path.join(
        results_dir,
        f"stage_{args.stage}_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    # --------------------------------------------------------
    # Display results.
    # --------------------------------------------------------

    display_columns = [
        "mean_std_rmse_mean",
        "mean_std_rmse_sd",
        "joint_success_pct_mean",
        "n_params_mean",
        "best_epoch_mean",
        "epochs_trained_mean",
    ]

    print("\n" + "=" * 75)
    print(f"FFNN STAGE {args.stage} — RESULTS")
    print("=" * 75)

    print("\nTop 10 configurations:")

    print(
        summary[
            ["name"] + display_columns
        ].head(10).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nOne-standard-error selection:")
    print(f"Best mean RMSE: {best_mean:.5f}")
    print(f"Standard error: {standard_error:.5f}")
    print(f"Selection threshold: {threshold:.5f}")
    print(f"Eligible configurations: {len(eligible)}")

    print("\nSelected configuration:")
    print(selected_cfg)

    print(
        "\nSelected mean CV RMSE:",
        round(float(selected["mean_std_rmse_mean"]), 5)
    )

    print(
        "Selected parameter count:",
        int(selected["n_params_mean"])
    )

    print("\nSaved winner:", winner_path)
    print("Saved summary:", summary_path)


if __name__ == "__main__":
    main()
