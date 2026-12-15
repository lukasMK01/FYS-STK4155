# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Implemented paired comparisons and fold-to-fold, seed-to-seed and measurement-noise variability summaries.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================


import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ffnn_run import config_id


RESULTS = Path("ffnn_results_v2")
BASELINES = Path("baseline_results_v2")
OUTPUT = RESULTS / "analysis" / "confirmation"
OUTPUT.mkdir(parents=True, exist_ok=True)

BLUE = "#004488"
RED = "#BB5566"
GREEN = "#228833"
GREY = "#777777"

METRICS = [
    "mean_std_rmse",
    "joint_success_pct",
    "std_rmse_reff_liq",
    "std_rmse_reff_ice",
    "std_rmse_tau_total",
    "std_rmse_f_ice",
]

TARGET_METRICS = METRICS[2:]

TARGET_LABELS = [
    "Liquid radius",
    "Ice radius",
    "Total optical depth",
    "Ice fraction",
]


# -------------------------------------------------
# 1. Read the frozen experimental design
# -------------------------------------------------

design = json.loads(
    (RESULTS / "finalist_design.json").read_text()
)

finalists = design["finalists"]
seeds = design["seeds"]
n_folds = design["n_folds"]

id_to_label = {
    config_id(cfg): label
    for label, cfg in finalists.items()
}

labels = list(finalists)
reference = labels[0]


# -------------------------------------------------
# 2. Load individual finalist results
# -------------------------------------------------

rows = []

for path in (RESULTS / "jobs").glob("*.json"):

    record = json.loads(path.read_text())

    if record.get("family") != "ffnn_v2":
        continue

    if record.get("kind") != "cv":
        continue

    cid = config_id(record["cfg"])

    if cid not in id_to_label:
        continue

    seed = int(record["cfg"]["seed"])

    if seed not in seeds:
        continue

    row = {
        "finalist": id_to_label[cid],
        "config_id": cid,
        "seed": seed,
        "fold": int(record["fold"]),
        **record["scores"],
        **record["info"],
    }

    rows.append(row)

df = pd.DataFrame(rows)

expected = len(labels) * len(seeds) * n_folds

assert len(df) == expected, (
    f"Expected {expected} fits, found {len(df)}"
)

assert not df.duplicated(
    ["finalist", "seed", "fold"]
).any()

expected_pairs = {
    (seed, fold)
    for seed in seeds
    for fold in range(n_folds)
}

for label in labels:

    part = df[df["finalist"] == label]

    actual_pairs = set(
        zip(part["seed"], part["fold"])
    )

    assert actual_pairs == expected_pairs

df.to_csv(
    OUTPUT / "confirmation_individual_fits.csv",
    index=False,
)

print("COMPLETE CONFIRMATION FITS:", len(df))


# -------------------------------------------------
# 3. Separate fold and seed variability
# -------------------------------------------------

summary = []

for label in labels:

    part = df[df["finalist"] == label]

    matrix = part.pivot(
        index="fold",
        columns="seed",
        values="mean_std_rmse",
    )

    fold_means = matrix.mean(axis=1)
    seed_means = matrix.mean(axis=0)

    within_fold_seed_sd = np.sqrt(
        np.mean(
            matrix.var(axis=1, ddof=1)
        )
    )

    row = {
        "finalist": label,
        "n_fits": len(part),

        "fold_mean_sd": fold_means.std(ddof=1),

        "seed_mean_sd": seed_means.std(ddof=1),

        "within_fold_seed_sd": within_fold_seed_sd,

        "new_seeds_rmse": part.loc[
            part["seed"] != 42,
            "mean_std_rmse"
        ].mean(),

        "mean_train_time_s":
            part["train_time_s"].mean(),

        "n_params": part["n_params"].iloc[0],

        "mean_best_epoch":
            part["best_epoch"].mean(),
    }

    if "noise_rmse_sd" in part.columns:
        row["mean_noise_rmse_sd"] = (
            part["noise_rmse_sd"].mean()
        )

    for metric in METRICS:
        row[metric] = part[metric].mean()

    summary.append(row)

summary = pd.DataFrame(summary)

summary.to_csv(
    OUTPUT / "confirmation_summary.csv",
    index=False,
)

print("\nCONFIRMATION SUMMARY")
print(summary.to_string(index=False))


# -------------------------------------------------
# 4. Paired finalist comparisons
# -------------------------------------------------

paired_rows = []

for metric in METRICS:

    matrix = df.pivot(
        index=["fold", "seed"],
        columns="finalist",
        values=metric,
    )

    for label in labels[1:]:

        difference = (
            matrix[label] - matrix[reference]
        )

        fold_difference = difference.groupby(
            level="fold"
        ).mean()

        seed_difference = difference.groupby(
            level="seed"
        ).mean()

        new_seed_difference = difference[
            difference.index.get_level_values(
                "seed"
            ) != 42
        ]

        paired_rows.append({
            "metric": metric,
            "reference": reference,
            "comparison": label,

            "mean_difference": difference.mean(),

            "paired_fit_sd":
                difference.std(ddof=1),

            "paired_fold_sd":
                fold_difference.std(ddof=1),

            "paired_seed_mean_sd":
                seed_difference.std(ddof=1),

            "new_seeds_mean_difference":
                new_seed_difference.mean(),

            "positive_fit_differences":
                int((difference > 0).sum()),

            "positive_fold_differences":
                int((fold_difference > 0).sum()),

            "positive_seed_differences":
                int((seed_difference > 0).sum()),
        })

paired = pd.DataFrame(paired_rows)

paired.to_csv(
    OUTPUT / "confirmation_paired.csv",
    index=False,
)

print("\nPAIRED AGGREGATE RMSE DIFFERENCES")
print(
    paired[
        paired["metric"] == "mean_std_rmse"
    ].to_string(index=False)
)


# -------------------------------------------------
# 5. Compare finalist A against leading ridge
# -------------------------------------------------

ridge_rows = []

for path in (BASELINES / "jobs").glob("*.json"):

    record = json.loads(path.read_text())

    if record.get("family") != "ridge":
        continue

    if record.get("kind") != "cv":
        continue

    cfg = record["cfg"]

    if not (
        np.isclose(cfg["alpha"], 0.01)
        and cfg["lo"] == 0
        and cfg["hi"] == 10000
        and cfg["bin"] == 1
        and cfg["seed"] == 42
    ):
        continue

    ridge_rows.append({
        "fold": int(record["fold"]),
        **record["scores"],
    })

ridge = pd.DataFrame(ridge_rows)

if len(ridge) == n_folds:

    assert ridge["fold"].is_unique

    ridge = ridge.set_index("fold")

    assert set(ridge.index) == set(range(n_folds))

    a = df[df["finalist"] == reference]

    a_fold = a.groupby("fold")[METRICS].mean()

    comparison = pd.DataFrame({
        "ffnn_rmse": a_fold["mean_std_rmse"],
        "ridge_rmse": ridge["mean_std_rmse"],
    })

    comparison["ridge_minus_ffnn"] = (
        comparison["ridge_rmse"]
        - comparison["ffnn_rmse"]
    )

    comparison.to_csv(
        OUTPUT / "ffnn_vs_ridge_folds.csv"
    )

    print("\nFFNN VS RIDGE BY FOLD")
    print(comparison.to_string())

    print(
        "\nMean paired improvement:",
        comparison["ridge_minus_ffnn"].mean()
    )

    print(
        "Paired fold SD:",
        comparison["ridge_minus_ffnn"].std(ddof=1)
    )

    print(
        "Folds favouring FFNN:",
        int(
            (comparison["ridge_minus_ffnn"] > 0).sum()
        ),
        "/",
        n_folds,
    )

else:
    print(
        "\nRidge comparison skipped:",
        f"found {len(ridge)} matching records."
    )


# -------------------------------------------------
# 6. Figure: performance across seeds
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 4.5))

for label, colour in zip(
    labels, [GREEN, BLUE, RED, GREY]
):

    part = df[df["finalist"] == label]

    means = part.groupby("seed")[
        "mean_std_rmse"
    ].mean()

    ax.plot(
        means.index,
        means.values,
        marker="o",
        linewidth=1.8,
        color=colour,
        label=label,
    )

ax.set_xlabel("Training seed")
ax.set_ylabel("Mean standardised RMSE")
ax.set_xticks(seeds)
ax.legend(fontsize=8)
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(OUTPUT / "confirmation_by_seed.pdf")
plt.close(fig)


# -------------------------------------------------
# 7. Figure: separate sources of variability
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 4.5))

x = np.arange(len(labels))
width = 0.25

for i, (metric, label, colour) in enumerate([
    ("fold_mean_sd", "Between fold means", BLUE),
    ("within_fold_seed_sd", "Within-fold seeds", RED),
    ("seed_mean_sd", "Between seed means", GREY),
]):

    ax.bar(
        x + (i - 1) * width,
        summary[metric],
        width,
        label=label,
        color=colour,
    )

ax.set_xticks(x, ["A", "B", "C", "D"])
ax.set_ylabel("Standard deviation of RMSE")
ax.set_xlabel("Finalist")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
fig.savefig(OUTPUT / "confirmation_variability.pdf")
plt.close(fig)


# -------------------------------------------------
# 8. Figure: target-specific performance
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 4.5))

x = np.arange(len(TARGET_METRICS))
width = 0.19

for i, colour in enumerate(
    [GREEN, BLUE, RED, GREY]
):

    values = summary.iloc[i][
        TARGET_METRICS
    ].to_numpy(dtype=float)

    ax.bar(
        x + (i - 1.5) * width,
        values,
        width,
        color=colour,
        label=labels[i],
    )

ax.set_xticks(x, TARGET_LABELS)
ax.set_ylabel("Standardised RMSE")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
fig.savefig(OUTPUT / "confirmation_target_errors.pdf")
plt.close(fig)


# -------------------------------------------------
# 9. Figure: paired fold differences
# -------------------------------------------------

matrix = df.pivot(
    index=["fold", "seed"],
    columns="finalist",
    values="mean_std_rmse",
)

fig, ax = plt.subplots(figsize=(7, 4.5))

for label, colour in zip(
    labels[1:], [BLUE, RED, GREY]
):

    differences = (
        matrix[label] - matrix[reference]
    ).groupby(level="fold").mean()

    ax.plot(
        differences.index + 1,
        differences.values,
        marker="o",
        color=colour,
        label=label,
    )

ax.axhline(0, color="black", linestyle="--")
ax.set_xlabel("Grouped CV fold")
ax.set_ylabel("RMSE difference relative to A")
ax.set_xticks(range(1, n_folds + 1))
ax.legend(fontsize=8)
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(OUTPUT / "confirmation_paired_folds.pdf")
plt.close(fig)

print("\nAnalysis saved to:", OUTPUT)

