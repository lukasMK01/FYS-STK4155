# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Implemented hyperparameter summaries, convergence diagnostics and performance visualisations.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

"""
Scientific analysis of the FFNN hyperparameter search.

Reads saved results without retraining any models.
Uses complete five-fold repetitions only.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ffnn_run import config_id


RESULTS = Path("ffnn_results_v2")
OUTPUT = RESULTS / "analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)

TARGETS = [
    "reff_liq",
    "reff_ice",
    "tau_total",
    "f_ice",
]

BLUE = "#004488"
RED = "#BB5566"
GREEN = "#228833"
GREY = "#777777"


# --------------------------------------------------
# 1. Read individual training runs
# --------------------------------------------------

rows = []
records = []

for path in sorted((RESULTS / "jobs").glob("*.json")):

    with open(path) as f:
        record = json.load(f)

    if record.get("family") != "ffnn_v2":
        continue

    if record["kind"] != "cv":
        continue

    cfg = record["cfg"]
    info = record["info"]

    row = dict(cfg)

    row.update(
        config_id=config_id(cfg),
        fold=int(record["fold"]),
        stage=record.get("stage", "unknown"),
    )

    row.update(record["scores"])

    for key in [
        "n_params",
        "epochs_trained",
        "best_epoch",
        "train_time_s",
        "noise_rmse_sd",
    ]:
        row[key] = info.get(key, np.nan)

    row["cap_hit"] = (
        info["epochs_trained"] >= cfg["epochs"]
    )

    rows.append(row)
    records.append(record)


if not rows:
    raise SystemExit("No FFNN results found yet.")

raw = pd.DataFrame(rows)

raw.to_csv(
    OUTPUT / "individual_fits.csv",
    index=False,
)


# --------------------------------------------------
# 2. Exclude incomplete CV repetitions
# --------------------------------------------------

complete_parts = []

for (cid, seed), group in raw.groupby(
    ["config_id", "seed"]
):

    if (
        len(group) == 5
        and set(group["fold"]) == set(range(5))
    ):
        complete_parts.append(group)


if not complete_parts:
    raise SystemExit(
        "No complete five-fold configurations yet."
    )

complete = pd.concat(
    complete_parts,
    ignore_index=True,
)

# Use seed 42 for initial hyperparameter comparisons.
# Additional confirmation seeds are analysed separately.

initial = complete[
    complete["seed"] == 42
].copy()

if initial.empty:
    raise SystemExit("No complete seed-42 results yet.")


# --------------------------------------------------
# 3. Configuration-level summary
# --------------------------------------------------

summary_rows = []

for cid, group in initial.groupby("config_id"):

    first = group.iloc[0]

    row = dict(
        config_id=cid,
        mean_std_rmse=group["mean_std_rmse"].mean(),
        fold_rmse_sd=group["mean_std_rmse"].std(),
        joint_success_pct=group["joint_success_pct"].mean(),
        n_params=first["n_params"],
        mean_train_time_s=group["train_time_s"].mean(),
        mean_best_epoch=group["best_epoch"].mean(),
        cap_hits=int(group["cap_hit"].sum()),
    )

    for target in TARGETS:

        key = f"std_rmse_{target}"

        row[key] = group[key].mean()

    for key in [
        "hidden_layers",
        "units",
        "architecture",
        "activation",
        "lr",
        "l2",
        "dropout",
        "batch",
        "lr_schedule",
        "input_scaling",
        "ice_weight",
        "epochs",
    ]:
        row[key] = first[key]

    summary_rows.append(row)


summary = pd.DataFrame(
    summary_rows
).sort_values("mean_std_rmse")

summary.to_csv(
    OUTPUT / "configuration_analysis.csv",
    index=False,
)

print("\nCOMPLETE CONFIGURATIONS:", len(summary))
print("COMPLETE INITIAL FITS:", len(initial))

print("\nTOP CONFIGURATIONS")

print(
    summary[
        [
            "config_id",
            "mean_std_rmse",
            "fold_rmse_sd",
            "joint_success_pct",
            "n_params",
            "mean_best_epoch",
            "cap_hits",
        ]
    ].head(10).to_string(index=False)
)

best = summary.iloc[0]

print("\nLEADING CONFIGURATION")
print(best.to_string())


# --------------------------------------------------
# 4. Convergence diagnostics
# --------------------------------------------------

print("\nCONVERGENCE DIAGNOSTICS")

print(
    f"Fits reaching epoch cap: "
    f"{initial['cap_hit'].sum()}/{len(initial)}"
)

late = initial["best_epoch"] >= (
    0.9 * initial["epochs"]
)

print(
    f"Best epoch in final 10% of budget: "
    f"{late.sum()}/{len(initial)}"
)

top_ids = summary.head(5)["config_id"]

top_fits = initial[
    initial["config_id"].isin(top_ids)
]

print(
    f"Top-five cap hits: "
    f"{top_fits['cap_hit'].sum()}/{len(top_fits)}"
)

print("\nTOP-FIVE BEST EPOCHS BY FOLD")

print(
    top_fits.pivot(
        index="config_id",
        columns="fold",
        values="best_epoch",
    ).to_string()
)


# --------------------------------------------------
# 5. Paired comparisons
# --------------------------------------------------

best_id = best["config_id"]

best_folds = initial[
    initial["config_id"] == best_id
].set_index("fold")["mean_std_rmse"]

paired_rows = []

for cid in summary.head(10)["config_id"]:

    other = initial[
        initial["config_id"] == cid
    ].set_index("fold")["mean_std_rmse"]

    differences = other - best_folds

    paired_rows.append(
        dict(
            config_id=cid,
            mean_difference=differences.mean(),
            paired_difference_sd=differences.std(),
            folds_worse=int((differences > 0).sum()),
            folds_better=int((differences < 0).sum()),
            folds_equal=int((differences == 0).sum()),
        )
    )

paired = pd.DataFrame(paired_rows)

paired.to_csv(
    OUTPUT / "paired_comparisons.csv",
    index=False,
)

print("\nPAIRED COMPARISONS AGAINST LEADER")
print(paired.to_string(index=False))


# --------------------------------------------------
# 6. Descriptive hyperparameter analysis
# --------------------------------------------------

hyperparameters = [
    "hidden_layers",
    "units",
    "architecture",
    "activation",
    "lr",
    "l2",
    "dropout",
    "batch",
    "lr_schedule",
    "input_scaling",
    "ice_weight",
]

effect_rows = []

for key in hyperparameters:

    table = summary.groupby(key).agg(
        n_configs=("mean_std_rmse", "size"),
        mean_rmse=("mean_std_rmse", "mean"),
        median_rmse=("mean_std_rmse", "median"),
        best_rmse=("mean_std_rmse", "min"),
        rmse_sd=("mean_std_rmse", "std"),
    )

    print(f"\nDESCRIPTIVE RESULTS: {key}")
    print(table.to_string())

    for value, row in table.iterrows():

        effect_rows.append(
            dict(
                hyperparameter=key,
                value=value,
                **row.to_dict(),
            )
        )

pd.DataFrame(effect_rows).to_csv(
    OUTPUT / "hyperparameter_descriptives.csv",
    index=False,
)


# --------------------------------------------------
# 7. Figure: performance against parameter count
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 4.5))

ax.scatter(
    summary["n_params"],
    summary["mean_std_rmse"],
    color=BLUE,
    alpha=0.75,
)

ax.scatter(
    best["n_params"],
    best["mean_std_rmse"],
    color=RED,
    marker="*",
    s=160,
    label="Leading configuration",
)

ax.set_xscale("log")
ax.set_xlabel("Number of trainable parameters")
ax.set_ylabel("Mean standardised RMSE")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUTPUT / "accuracy_vs_parameters.pdf",
    bbox_inches="tight",
)

plt.close(fig)


# --------------------------------------------------
# 8. Figure: retrieval-specific errors
# --------------------------------------------------

top = summary.head(5)

fig, ax = plt.subplots(figsize=(8, 4.5))

x = np.arange(len(TARGETS))
width = 0.8 / len(top)

for i, (_, row) in enumerate(top.iterrows()):

    values = [
        row[f"std_rmse_{target}"]
        for target in TARGETS
    ]

    ax.bar(
        x - 0.4 + width / 2 + i * width,
        values,
        width=width,
        label=f"Rank {i + 1}",
    )

ax.set_xticks(
    x,
    [
        "Liquid radius",
        "Ice radius",
        "Optical depth",
        "Ice fraction",
    ],
)

ax.set_ylabel("Standardised RMSE")
ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUTPUT / "target_errors_top5.pdf",
    bbox_inches="tight",
)

plt.close(fig)


# --------------------------------------------------
# 9. Figure: validation convergence
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 4.5))

plotted = 0

for record in records:

    cfg = record["cfg"]

    if config_id(cfg) != best_id:
        continue

    if cfg["seed"] != 42:
        continue

    history = record["info"].get(
        "validation_history", []
    )

    if not history:
        continue

    epochs = np.arange(1, len(history) + 1)

    ax.plot(
        epochs,
        history,
        label=f"Fold {record['fold'] + 1}",
        alpha=0.85,
    )

    plotted += 1

ax.set_xlabel("Epoch")
ax.set_ylabel("Validation loss")
ax.set_yscale("log")
ax.grid(alpha=0.2)

if plotted:
    ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT / "leading_validation_curves.pdf",
    bbox_inches="tight",
)

plt.close(fig)


# --------------------------------------------------
# 10. Figure: accuracy versus training cost
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 4.5))

ax.scatter(
    summary["mean_train_time_s"],
    summary["mean_std_rmse"],
    color=BLUE,
    alpha=0.75,
)

# Identify Pareto-efficient configurations.

ordered = summary.sort_values(
    ["mean_train_time_s", "mean_std_rmse"]
)

frontier = []
lowest_error = np.inf

for _, row in ordered.iterrows():

    if row["mean_std_rmse"] < lowest_error:

        frontier.append(row)
        lowest_error = row["mean_std_rmse"]

frontier = pd.DataFrame(frontier)

ax.plot(
    frontier["mean_train_time_s"],
    frontier["mean_std_rmse"],
    color=RED,
    marker="o",
    linestyle="--",
    label="Empirical Pareto frontier",
)

ax.set_xlabel("Mean training time per fold (s)")
ax.set_ylabel("Mean standardised RMSE")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUTPUT / "accuracy_vs_runtime.pdf",
    bbox_inches="tight",
)

plt.close(fig)

frontier.to_csv(
    OUTPUT / "pareto_frontier.csv",
    index=False,
)


# --------------------------------------------------
# 11. Repeated-seed stability
# --------------------------------------------------

seed_means = complete.groupby(
    ["config_id", "seed"]
)["mean_std_rmse"].mean().reset_index()

seed_means.to_csv(
    OUTPUT / "seed_means.csv",
    index=False,
)

confirmed = seed_means.groupby(
    "config_id"
).agg(
    n_seeds=("seed", "size"),
    mean_rmse=("mean_std_rmse", "mean"),
    seed_mean_sd=("mean_std_rmse", "std"),
)

confirmed = confirmed[
    confirmed["n_seeds"] > 1
]

if not confirmed.empty:

    print("\nREPEATED-SEED RESULTS")

    print(
        confirmed.sort_values(
            "mean_rmse"
        ).to_string()
    )

print("\nAnalysis saved to:", OUTPUT)
