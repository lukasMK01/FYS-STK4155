# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Implemented analysis and visualisation of regularisation experiments.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

"""
Analyse the controlled regularisation factorial.

Produces heatmaps and target-specific comparisons.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ffnn_run import config_id


RESULTS = Path("ffnn_results_v2")
OUTPUT = RESULTS / "analysis"

OUTPUT.mkdir(
    parents=True,
    exist_ok=True,
)

with open(
    RESULTS / "regularisation_design.json"
) as f:

    configs = json.load(f)

ids = {
    config_id(cfg)
    for cfg in configs
}

rows = []

for path in (RESULTS / "jobs").glob("*.json"):

    with open(path) as f:

        record = json.load(f)

    if record.get("family") != "ffnn_v2":
        continue

    if record["kind"] != "cv":
        continue

    cfg = record["cfg"]

    if int(cfg["seed"]) != 42:
        continue

    cid = config_id(cfg)

    if cid not in ids:
        continue

    rows.append(
        dict(
            config_id=cid,
            fold=record["fold"],
            l2=cfg["l2"],
            dropout=cfg["dropout"],
            best_epoch=record["info"]["best_epoch"],
            train_time_s=record["info"]["train_time_s"],
            **record["scores"],
        )
    )

if not rows:

    raise SystemExit("No factorial results yet.")

raw = pd.DataFrame(rows)

complete = []

for cid, group in raw.groupby("config_id"):

    if (
        len(group) == 5
        and set(group["fold"]) == set(range(5))
    ):

        complete.append(group)

if not complete:

    raise SystemExit("No complete configurations yet.")

raw = pd.concat(
    complete,
    ignore_index=True,
)

metrics = [
    "mean_std_rmse",
    "joint_success_pct",
    "std_rmse_reff_liq",
    "std_rmse_reff_ice",
    "std_rmse_tau_total",
    "std_rmse_f_ice",
    "best_epoch",
    "train_time_s",
]

summary = raw.groupby(
    ["config_id", "l2", "dropout"]
)[metrics].mean().reset_index()

fold_sd = raw.groupby(
    "config_id"
)["mean_std_rmse"].std()

summary["fold_rmse_sd"] = (
    summary["config_id"].map(fold_sd)
)

summary = summary.sort_values(
    "mean_std_rmse"
)

summary.to_csv(
    OUTPUT / "regularisation_summary.csv",
    index=False,
)

print(
    "\nComplete factorial configurations:",
    len(summary),
    "/ 16",
)

print("\nFACTORIAL RESULTS")

print(
    summary.to_string(index=False)
)

# --------------------------------------------------
# Heatmap function
# --------------------------------------------------

def heatmap(metric, title, filename, cmap):

    table = summary.pivot(
        index="l2",
        columns="dropout",
        values=metric,
    )

    table = table.reindex(
        index=[0, 1e-4, 1e-3, 1e-2],
        columns=[0, 0.05, 0.1, 0.2],
    )

    fig, ax = plt.subplots(
        figsize=(6, 4.8)
    )

    values = table.to_numpy()

    image = ax.imshow(
        values,
        cmap=cmap,
        aspect="auto",
    )

    ax.set_xticks(
        range(4),
        ["0", "0.05", "0.10", "0.20"],
    )

    ax.set_yticks(
        range(4),
        ["0", "1e-4", "1e-3", "1e-2"],
    )

    ax.set_xlabel("Dropout probability")
    ax.set_ylabel("L2 coefficient")
    ax.set_title(title)

    for i in range(4):

        for j in range(4):

            value = values[i, j]

            if np.isfinite(value):

                norm = image.norm(value)

                colour = (
                    "white"
                    if norm < 0.35 or norm > 0.85
                    else "black"
                )

                ax.text(
                    j,
                    i,
                    f"{value:.4f}",
                    ha="center",
                    va="center",
                    color=colour,
                )

    fig.colorbar(image, ax=ax)

    fig.tight_layout()

    fig.savefig(
        OUTPUT / filename,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("\n", title)
    print(table.to_string())


heatmap(
    "mean_std_rmse",
    "Mean standardised RMSE",
    "regularisation_rmse.pdf",
    "viridis_r",
)

heatmap(
    "joint_success_pct",
    "Joint retrieval success (%)",
    "regularisation_joint_success.pdf",
    "viridis",
)

heatmap(
    "std_rmse_reff_ice",
    "Ice-radius standardised RMSE",
    "regularisation_ice_radius.pdf",
    "viridis_r",
)

# --------------------------------------------------
# Paired comparisons against the original centre
# --------------------------------------------------

reference_id = "bd9b3b9e113d"

reference = raw[
    raw["config_id"] == reference_id
].set_index("fold")["mean_std_rmse"]

paired = []

if len(reference) == 5:

    for cid, group in raw.groupby("config_id"):

        values = group.set_index(
            "fold"
        )["mean_std_rmse"]

        differences = values - reference

        paired.append(
            dict(
                config_id=cid,
                mean_difference=differences.mean(),
                paired_sd=differences.std(),
                folds_improved=int(
                    (differences < 0).sum()
                ),
            )
        )

    paired = pd.DataFrame(
        paired
    ).sort_values("mean_difference")

    paired.to_csv(
        OUTPUT / "regularisation_paired.csv",
        index=False,
    )

    print("\nPAIRED DIFFERENCES AGAINST CENTRE")
    print(paired.to_string(index=False))

print("\nSaved analysis to:", OUTPUT)
