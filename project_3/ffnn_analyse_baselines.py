# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Implemented classical baseline comparisons and visualisations.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

"""
Analyse grouped classical baseline CV results.

Only complete five-fold configurations
are included in model selection.
"""

import json
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


RESULTS = Path("baseline_results_v2")
OUTPUT = RESULTS / "analysis"

OUTPUT.mkdir(
    parents=True, exist_ok=True
)

TARGETS = [
    "reff_liq",
    "reff_ice",
    "tau_total",
    "f_ice",
]

METRICS = [
    "mean_std_rmse",
    "joint_success_pct",
] + [
    f"std_rmse_{target}"
    for target in TARGETS
]


def config_id(family, cfg):

    identity = json.dumps(
        dict(family=family, cfg=cfg),
        sort_keys=True,
    )

    return hashlib.sha256(
        identity.encode()
    ).hexdigest()[:12]


# --------------------------------------------------
# 1. Read saved evaluations
# --------------------------------------------------

rows = []
configurations = {}

for path in (RESULTS / "jobs").glob("*.json"):

    with open(path) as f:
        record = json.load(f)

    if record["kind"] != "cv":
        continue

    if record.get("protocol") != "grouped":
        continue

    family = record["family"]
    cfg = record["cfg"]

    cid = config_id(family, cfg)

    configurations[cid] = dict(
        family=family,
        cfg=cfg,
    )

    view = (
        "Full spectrum"
        if cfg["lo"] == 0
        else "970-1700"
    )

    if family == "mean":
        view = "No spectrum"

    rows.append(dict(
        config_id=cid,
        family=family,
        spectral_view=view,
        fold=record["fold"],
        dataset_id=record["dataset_id"],
        train_time_s=record["info"][
            "train_time_s"
        ],
        **record["scores"],
    ))

raw = pd.DataFrame(rows)

if raw.empty:
    raise SystemExit(
        "No baseline results found."
    )

assert raw["dataset_id"].nunique() == 1

raw.to_csv(
    OUTPUT / "individual_fits.csv",
    index=False,
)


# --------------------------------------------------
# 2. Summarise complete configurations
# --------------------------------------------------

summary_rows = []

for cid, group in raw.groupby("config_id"):

    if (
        len(group) != 5
        or set(group["fold"]) != set(range(5))
    ):
        continue

    row = dict(
        config_id=cid,
        family=group["family"].iloc[0],
        spectral_view=group[
            "spectral_view"
        ].iloc[0],
        fold_rmse_sd=group[
            "mean_std_rmse"
        ].std(ddof=1),
        mean_train_time_s=group[
            "train_time_s"
        ].mean(),
    )

    for metric in METRICS:

        row[metric] = group[metric].mean()

    summary_rows.append(row)

summary = pd.DataFrame(summary_rows)

if summary.empty:
    raise SystemExit(
        "No complete five-fold configurations."
    )

summary = summary.sort_values(
    "mean_std_rmse"
)

summary.to_csv(
    OUTPUT / "configuration_summary.csv",
    index=False,
)

print(
    "\nCOMPLETE CONFIGURATIONS:",
    len(summary),
    "/ 39",
)

print("\nALL CONFIGURATIONS")

print(
    summary.to_string(index=False)
)


# --------------------------------------------------
# 3. Best configuration within each family/view
# --------------------------------------------------

best_by_view = summary.drop_duplicates(
    subset=["family", "spectral_view"]
)

best_by_view.to_csv(
    OUTPUT / "best_by_view.csv",
    index=False,
)

print("\nBEST CONFIGURATION PER FAMILY AND VIEW")

print(
    best_by_view.to_string(index=False)
)


# --------------------------------------------------
# 4. Overall best configuration per family
# --------------------------------------------------

best = summary.drop_duplicates(
    subset=["family"]
).copy()

best.to_csv(
    OUTPUT / "best_by_family.csv",
    index=False,
)

print("\nBEST CONFIGURATION PER FAMILY")

print(
    best.to_string(index=False)
)

selected = []

for cid in best["config_id"]:

    selected.append(dict(
        config_id=cid,
        **configurations[cid],
    ))

with open(
    OUTPUT / "candidate_baselines.json", "w"
) as f:

    json.dump(selected, f, indent=2)

print("\nLEADING BASELINE SETTINGS")

print(json.dumps(selected, indent=2))


# --------------------------------------------------
# 5. Overall accuracy comparison
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    best["family"],
    best["mean_std_rmse"],
    yerr=best["fold_rmse_sd"],
    capsize=4,
)

ax.set_ylabel(
    "Mean standardised RMSE"
)

ax.set_xlabel("Baseline family")

ax.grid(
    axis="y", alpha=.2
)

fig.tight_layout()

fig.savefig(
    OUTPUT / "baseline_accuracy.pdf"
)

plt.close(fig)


# --------------------------------------------------
# 6. Target-specific performance
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

x = np.arange(len(best))
width = .19

for j, target in enumerate(TARGETS):

    ax.bar(
        x + (j - 1.5) * width,
        best[f"std_rmse_{target}"],
        width=width,
        label=target,
    )

ax.set_xticks(
    x, best["family"]
)

ax.set_ylabel("Standardised RMSE")
ax.legend()
ax.grid(axis="y", alpha=.2)

fig.tight_layout()

fig.savefig(
    OUTPUT / "baseline_target_errors.pdf"
)

plt.close(fig)


# --------------------------------------------------
# 7. Joint retrieval success
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    best["family"],
    best["joint_success_pct"],
)

ax.set_ylabel(
    "Joint retrieval success (%)"
)

ax.grid(axis="y", alpha=.2)

fig.tight_layout()

fig.savefig(
    OUTPUT / "baseline_joint_success.pdf"
)

plt.close(fig)


# --------------------------------------------------
# 8. Spectral representation comparison
# --------------------------------------------------

spectral = best_by_view[
    best_by_view["family"] != "mean"
]

table = spectral.pivot(
    index="family",
    columns="spectral_view",
    values="mean_std_rmse",
)

table.to_csv(
    OUTPUT / "baseline_spectral_comparison.csv"
)

print("\nSPECTRAL COMPARISON")
print(table.to_string())

ax = table.plot.bar(
    figsize=(9, 5),
    rot=0,
)

ax.set_ylabel(
    "Mean standardised RMSE"
)

ax.grid(axis="y", alpha=.2)

ax.figure.tight_layout()

ax.figure.savefig(
    OUTPUT / "baseline_spectral_comparison.pdf"
)

plt.close(ax.figure)

print("\nAnalysis saved to:", OUTPUT)
