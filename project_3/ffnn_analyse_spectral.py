# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Implemented analysis of wavelength selection and spectral resolution.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

"""
Analysis of the controlled spectral factorial experiment.

Reads completed CV results without retraining models.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ffnn_run import config_id

RESULTS = Path("ffnn_results_v2")
OUTPUT = RESULTS / "analysis" / "spectral"
OUTPUT.mkdir(parents=True, exist_ok=True)

with open(RESULTS / "spectral_design.json") as f:
    configs = json.load(f)

ids = {config_id(cfg) for cfg in configs}

RANGES = {
    (0, 10000): "Full spectrum",
    (0, 970): "Below 970",
    (970, 10000): "Above 970",
    (0, 1700): "Below 1700",
    (970, 1700): "970-1700",
    (1500, 10000): "Above 1500",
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

    rows.append(dict(
        config_id=cid,
        fold=record["fold"],
        spectral_range=RANGES[(cfg["lo"], cfg["hi"])],
        bin=cfg["bin"],
        n_channels=record["view"]["n_channels"],
        n_params=record["info"]["n_params"],
        best_epoch=record["info"]["best_epoch"],
        train_time_s=record["info"]["train_time_s"],
        cap_hit=int(
            record["info"]["epochs_trained"] >= cfg["epochs"]
        ),
        **record["scores"],
    ))

if not rows:
    raise SystemExit("No spectral results available yet.")

raw = pd.DataFrame(rows)

# Only include configurations with all five folds.

complete = [
    group
    for _, group in raw.groupby("config_id")
    if len(group) == 5
    and set(group["fold"]) == set(range(5))
]

if not complete:
    raise SystemExit("No complete configurations yet.")

raw = pd.concat(complete, ignore_index=True)

metrics = [
    "mean_std_rmse",
    "joint_success_pct",
    "std_rmse_reff_liq",
    "std_rmse_reff_ice",
    "std_rmse_tau_total",
    "std_rmse_f_ice",
    "best_epoch",
    "train_time_s",
    "n_channels",
    "n_params",
]

summary = raw.groupby(
    ["config_id", "spectral_range", "bin"]
)[metrics].mean().reset_index()

summary["fold_rmse_sd"] = summary["config_id"].map(
    raw.groupby("config_id")["mean_std_rmse"].std()
)

summary["cap_hits"] = summary["config_id"].map(
    raw.groupby("config_id")["cap_hit"].sum()
)

summary = summary.sort_values("mean_std_rmse")

summary.to_csv(
    OUTPUT / "spectral_summary.csv", index=False
)

raw.to_csv(
    OUTPUT / "spectral_fold_results.csv", index=False
)

print("\nCOMPLETE CONFIGURATIONS:", len(summary), "/ 24")
print("\nSPECTRAL RESULTS")
print(summary.to_string(index=False))


# --------------------------------------------------
# Heatmaps
# --------------------------------------------------

def heatmap(metric, title, filename, cmap):

    table = summary.pivot(
        index="spectral_range",
        columns="bin",
        values=metric,
    ).reindex(
        index=list(RANGES.values()),
        columns=[1, 2, 4, 8],
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    values = table.to_numpy()

    im = ax.imshow(
        values, cmap=cmap, aspect="auto"
    )

    ax.set_xticks(range(4), [1, 2, 4, 8])
    ax.set_yticks(
        range(6), list(RANGES.values())
    )

    ax.set_xlabel("Spectral binning factor")
    ax.set_ylabel("Wavelength range (nm)")
    ax.set_title(title)

    for i in range(6):
        for j in range(4):

            v = values[i, j]

            if np.isfinite(v):

                colour = (
                    "white"
                    if im.norm(v) < 0.35
                    else "black"
                )

                ax.text(
                    j, i, f"{v:.3f}",
                    ha="center",
                    va="center",
                    color=colour,
                )

    fig.colorbar(im, ax=ax)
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
    "spectral_rmse.pdf",
    "viridis_r",
)

heatmap(
    "joint_success_pct",
    "Joint retrieval success (%)",
    "spectral_joint.pdf",
    "viridis",
)

for target, label in [
    ("reff_liq", "Liquid effective radius"),
    ("reff_ice", "Ice effective radius"),
    ("tau_total", "Total optical depth"),
    ("f_ice", "Ice fraction"),
]:

    heatmap(
        f"std_rmse_{target}",
        f"{label}: standardised RMSE",
        f"spectral_{target}.pdf",
        "viridis_r",
    )


# --------------------------------------------------
# Dimensionality and computational complexity
# --------------------------------------------------

for x, xlabel, filename in [
    (
        "n_channels",
        "Number of spectral input channels",
        "channels_vs_rmse.pdf",
    ),
    (
        "n_params",
        "Number of trainable parameters",
        "parameters_vs_rmse.pdf",
    ),
]:

    fig, ax = plt.subplots(figsize=(7, 5))

    for name, group in summary.groupby("spectral_range"):

        ax.errorbar(
            group[x],
            group["mean_std_rmse"],
            yerr=group["fold_rmse_sd"],
            fmt="o",
            capsize=3,
            label=name,
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Mean standardised RMSE")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(OUTPUT / filename)
    plt.close(fig)


# --------------------------------------------------
# Paired comparisons against full spectrum
# --------------------------------------------------

reference = raw[
    (raw["spectral_range"] == "Full spectrum")
    & (raw["bin"] == 1)
].set_index("fold")["mean_std_rmse"]

paired = []

if len(reference) == 5:

    for cid, group in raw.groupby("config_id"):

        differences = (
            group.set_index("fold")["mean_std_rmse"]
            - reference
        )

        paired.append(dict(
            config_id=cid,
            spectral_range=group["spectral_range"].iloc[0],
            bin=group["bin"].iloc[0],
            mean_difference=differences.mean(),
            paired_sd=differences.std(),
            folds_improved=int((differences < 0).sum()),
        ))

    paired = pd.DataFrame(paired).sort_values(
        "mean_difference"
    )

    paired.to_csv(
        OUTPUT / "spectral_paired.csv",
        index=False,
    )

    print("\nPAIRED COMPARISONS")
    print(paired.to_string(index=False))

print("\nAnalysis saved to:", OUTPUT)
