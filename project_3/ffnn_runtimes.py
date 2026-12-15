# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Implemented extraction of training times, parameter counts and convergence diagnostics.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

"""
Summarise saved runtimes and CV uncertainty.
No models are retrained.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

RESULT_DIRS = [
    "ffnn_results_v2",
    "baseline_results_v2",
    "final_results_v2",
]


def find_value(obj, keys):
    if isinstance(obj, dict):
        for key in keys:
            if key in obj and obj[key] is not None:
                return obj[key]

        for value in obj.values():
            result = find_value(value, keys)
            if result is not None:
                return result

    return None


rows = []

for folder in RESULT_DIRS:
    directory = ROOT / folder

    for path in sorted(directory.rglob("*.json")):

        if "analysis" in path.parts:
            continue

        try:
            data = json.loads(path.read_text())
        except (ValueError, OSError):
            continue

        if not isinstance(data, dict):
            continue

        runtime = find_value(
            data,
            ["train_time_s", "training_time_s"]
        )

        if not isinstance(runtime, (int, float)):
            continue

        family = find_value(
            data,
            ["family", "model_family", "model"]
        )

        if folder == "ffnn_results_v2":
            family = "ffnn"

        if not isinstance(family, str):
            family = "unknown"

        rows.append({
            "directory": folder,
            "file": str(path.relative_to(ROOT)),
            "family": family,
            "stage": find_value(data, ["stage"]),
            "protocol": find_value(data, ["protocol"]),
            "config_id": find_value(data, ["config_id"]),
            "seed": find_value(data, ["seed"]),
            "fold": find_value(data, ["fold"]),
            "train_time_s": runtime,
            "epochs_trained": find_value(
                data, ["epochs_trained"]
            ),
            "best_epoch": find_value(
                data, ["best_epoch"]
            ),
            "parameters": find_value(
                data,
                ["n_params", "params", "n_parameters",
                 "parameters", "parameter_count"]
            ),
            "rmse": find_value(
                data, ["mean_std_rmse"]
            ),
        })


df = pd.DataFrame(rows)

if df.empty:
    raise RuntimeError("No recorded jobs found.")

numeric_columns = [
    "train_time_s",
    "epochs_trained",
    "best_epoch",
    "parameters",
    "rmse",
]

for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col], errors="coerce"
    )

df["s_per_epoch"] = (
    df["train_time_s"] / df["epochs_trained"]
).replace([np.inf, -np.inf], np.nan)


def summarise(frame, groups):

    summary = frame.groupby(
        groups, dropna=False
    ).agg(
        jobs=("train_time_s", "count"),
        total_s=("train_time_s", "sum"),
        mean_s=("train_time_s", "mean"),
        sd_s=("train_time_s", "std"),
        min_s=("train_time_s", "min"),
        max_s=("train_time_s", "max"),
        mean_epochs=("epochs_trained", "mean"),
        best_epoch=("best_epoch", "mean"),
        s_per_epoch=("s_per_epoch", "mean"),
        parameters=("parameters", "mean"),
    )

    summary["total_h"] = summary["total_s"] / 3600

    return summary[[
        "jobs", "total_h", "mean_s", "sd_s",
        "min_s", "max_s", "mean_epochs",
        "best_epoch", "s_per_epoch", "parameters"
    ]].round(3)


print("\n1. ALL GROUPED EXPERIMENTS")
print("=" * 80)

print(summarise(
    df, ["directory", "family"]
).to_string())

print("\nTotal recorded jobs:", len(df))

print(
    "Total training hours:",
    round(df["train_time_s"].sum() / 3600, 3)
)


ffnn = df[
    df["directory"] == "ffnn_results_v2"
]

print("\n2. FFNN EXPERIMENTAL STAGES")
print("=" * 80)

print(summarise(
    ffnn, ["stage"]
).to_string())


# Read the selected configuration from the final holdout
reference = None

for path in sorted(
    (ROOT / "final_results_v2" / "jobs").glob("*.json")
):
    data = json.loads(path.read_text())

    if data.get("family") == "ffnn_v2":
        reference = data["cfg"].copy()
        reference.pop("seed", None)
        break

if reference is None:
    raise RuntimeError("Final FFNN configuration not found.")

# Match all CV jobs with the same hyperparameters
matched_files = []

for path in sorted(
    (ROOT / "ffnn_results_v2" / "jobs").glob("*.json")
):
    data = json.loads(path.read_text())

    if data.get("kind") != "cv":
        continue

    cfg = data.get("cfg", {}).copy()
    cfg.pop("seed", None)

    if cfg == reference:
        matched_files.append(str(path.relative_to(ROOT)))

final_cv = ffnn[
    ffnn["file"].isin(matched_files)
].copy()

print("\nMatched CV jobs:", len(final_cv))

if len(final_cv) != 25:
    raise RuntimeError("Expected exactly 25 matching CV jobs.")

if final_cv[["seed", "fold"]].drop_duplicates().shape[0] != 25:
    raise RuntimeError("Duplicate seed/fold combinations.")

if final_cv["rmse"].isna().any():
    raise RuntimeError("Missing CV RMSE values.")

if final_cv["seed"].nunique() != 5 or final_cv["fold"].nunique() != 5:
    raise RuntimeError("Expected five seeds and five folds.")


print("\n3. SELECTED FFNN: CROSS-VALIDATION")
print("=" * 80)

if len(final_cv):

    print(summarise(
        final_cv, ["family"]
    ).to_string())

    print("\nIndividual CV runs:")

    print(final_cv[[
        "seed", "fold", "rmse",
        "train_time_s", "epochs_trained",
        "best_epoch"
    ]].to_string(index=False))

    valid_cv = final_cv.dropna(
        subset=["fold", "rmse"]
    )

    if not valid_cv.empty:

        fold_means = valid_cv.groupby(
            "fold"
        )["rmse"].mean()

        print("\nCV RMSE by fold:")
        print(fold_means.to_string())

        print("\nCV mean:", fold_means.mean())
        print("CV fold SD:", fold_means.std())
        print("CV fold minimum:", fold_means.min())
        print("CV fold maximum:", fold_means.max())

        print(
            "Individual run minimum:",
            valid_cv["rmse"].min()
        )

        print(
            "Individual run maximum:",
            valid_cv["rmse"].max()
        )

else:
    print("Final configuration ID not found.")


holdout = df[
    df["directory"] == "final_results_v2"
]

print("\n4. FINAL HOLDOUT MODELS")
print("=" * 80)

print(summarise(
    holdout, ["family"]
).to_string())


final_ffnn = holdout[
    holdout["family"].isin(["ffnn", "ffnn_v2"])
]

if len(final_ffnn):

    print("\nIndividual FFNN holdout runs:")

    print(final_ffnn[[
        "seed", "rmse", "train_time_s",
        "epochs_trained", "best_epoch",
        "parameters", "s_per_epoch"
    ]].to_string(index=False))

    print("\nHoldout mean RMSE:",
          final_ffnn["rmse"].mean())

    print("Holdout seed SD:",
          final_ffnn["rmse"].std())

    print("Holdout minimum:",
          final_ffnn["rmse"].min())

    print("Holdout maximum:",
          final_ffnn["rmse"].max())


output = ROOT / "runtime_summary"
output.mkdir(exist_ok=True)

df.to_csv(
    output / "individual_runtimes.csv",
    index=False
)

summarise(
    df, ["directory", "family"]
).to_csv(
    output / "runtime_summary.csv"
)

print("\nResults saved to:", output)
