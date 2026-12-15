# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Implemented analysis of alternative target loss weights.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

"""
Controlled ice-loss weighting analysis.
No model retraining.
"""

import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from ffnn_run import config_id

RESULTS = Path("ffnn_results_v2")
OUTPUT = RESULTS / "analysis" / "weighting"
OUTPUT.mkdir(parents=True, exist_ok=True)

with open(RESULTS / "weighting_design.json") as f:
    configs = json.load(f)

ids = {config_id(cfg) for cfg in configs}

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
        ice_weight=cfg["ice_weight"],
        best_epoch=record["info"]["best_epoch"],
        train_time_s=record["info"]["train_time_s"],
        cap_hit=int(
            record["info"]["epochs_trained"]
            >= cfg["epochs"]
        ),
        **record["scores"],
    ))

if not rows:
    raise SystemExit("No weighting results yet.")

raw = pd.DataFrame(rows)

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
]

summary = raw.groupby(
    ["config_id", "ice_weight"]
)[metrics].mean().reset_index()

summary["fold_rmse_sd"] = summary["config_id"].map(
    raw.groupby("config_id")["mean_std_rmse"].std()
)

summary["cap_hits"] = summary["config_id"].map(
    raw.groupby("config_id")["cap_hit"].sum()
)

summary = summary.sort_values("ice_weight")

summary.to_csv(
    OUTPUT / "weighting_summary.csv",
    index=False,
)

print("\nCOMPLETE CONFIGURATIONS:", len(summary), "/ 4")
print("\nWEIGHTING RESULTS")
print(summary.to_string(index=False))

# Target-specific performance

targets = {
    "std_rmse_reff_liq": "Liquid radius",
    "std_rmse_reff_ice": "Ice radius",
    "std_rmse_tau_total": "Optical depth",
    "std_rmse_f_ice": "Ice fraction",
}

fig, ax = plt.subplots(figsize=(7, 5))

for metric, label in targets.items():

    ax.plot(
        summary["ice_weight"],
        summary[metric],
        marker="o",
        label=label,
    )

ax.set_xlabel("Ice-radius loss weight")
ax.set_ylabel("Standardised RMSE")
ax.set_xticks([1, 2, 3, 4])
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(OUTPUT / "weighting_target_errors.pdf")
plt.close(fig)

# Aggregate performance

fig, ax = plt.subplots(figsize=(6, 4.5))

ax.errorbar(
    summary["ice_weight"],
    summary["mean_std_rmse"],
    yerr=summary["fold_rmse_sd"],
    marker="o",
    capsize=4,
)

ax.set_xlabel("Ice-radius loss weight")
ax.set_ylabel("Mean standardised RMSE")
ax.set_xticks([1, 2, 3, 4])
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(OUTPUT / "weighting_rmse.pdf")
plt.close(fig)

# Joint retrieval success

fig, ax = plt.subplots(figsize=(6, 4.5))

ax.plot(
    summary["ice_weight"],
    summary["joint_success_pct"],
    marker="o",
)

ax.set_xlabel("Ice-radius loss weight")
ax.set_ylabel("Joint retrieval success (%)")
ax.set_xticks([1, 2, 3, 4])
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(OUTPUT / "weighting_joint_success.pdf")
plt.close(fig)

# Paired comparisons against weight 2

reference = raw[
    raw["ice_weight"] == 2
].set_index("fold")

paired = []

if len(reference) == 5:

    for weight, group in raw.groupby("ice_weight"):

        group = group.set_index("fold")

        d_all = (
            group["mean_std_rmse"]
            - reference["mean_std_rmse"]
        )

        d_ice = (
            group["std_rmse_reff_ice"]
            - reference["std_rmse_reff_ice"]
        )

        paired.append(dict(
            ice_weight=weight,
            mean_difference=d_all.mean(),
            paired_sd=d_all.std(),
            folds_improved=int((d_all < 0).sum()),
            ice_difference=d_ice.mean(),
            ice_paired_sd=d_ice.std(),
            ice_folds_improved=int((d_ice < 0).sum()),
        ))

    paired = pd.DataFrame(paired)

    paired.to_csv(
        OUTPUT / "weighting_paired.csv",
        index=False,
    )

    print("\nPAIRED DIFFERENCES AGAINST WEIGHT 2")
    print(paired.to_string(index=False))

print("\nAnalysis saved to:", OUTPUT)
