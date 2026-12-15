# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Developed group-bootstrap uncertainty analysis, paired comparisons and optical thickness group error attribution.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import ffnn_data as D
import ffnn_splits as S

ROOT = Path("final_results_v2")
OUT = ROOT / "analysis" / "uncertainty"
OUT.mkdir(parents=True, exist_ok=True)

N_BOOT = 5000
BOOT_SEED = 2026

TARGETS = [
    "reff_liq", "reff_ice",
    "tau_total", "f_ice"
]

ds = D.prepare(verbose=False)
splits = S.make_splits(ds, protocol="grouped")

design = json.loads(
    (ROOT / "frozen_design.json").read_text()
)

assert ds["id"] == design["dataset_id"]

held = splits["classic"]["held"]
groups = splits["groups"][held]
unique_groups = np.unique(groups)

assert len(held) == 316
assert len(unique_groups) == 13

# -------------------------------------------------
# 1. Load predictions and original scoring scales
# -------------------------------------------------

models = {}
reference = None

for path in sorted((ROOT / "jobs").glob("*.json")):

    record = json.loads(path.read_text())

    if record.get("stage") != "final_holdout":
        continue

    filename = (
        f"{record['name']}__"
        f"{record['kind']}{record['fold']}.npz"
    )

    with np.load(
        ROOT / "predictions" / filename
    ) as data:

        assert np.array_equal(
            data["indices"], held
        )

        y = data["Y_true"].copy()
        mask = data["M"].astype(bool)
        pred = data["Y_pred"].copy()

        scaling = {
            "mean": data["score_mean"].copy(),
            "std": data["score_std"].copy(),
        }

        assert pred.shape == (5, 316, 4)
        assert np.isfinite(pred).all()

        if reference is None:

            reference = (
                y.copy(), mask.copy(), scaling
            )

        else:

            assert np.allclose(
                y, reference[0], equal_nan=True
            )

            assert np.array_equal(
                mask, reference[1]
            )

            for key in ["mean", "std"]:

                assert np.allclose(
                    scaling[key],
                    reference[2][key]
                )

        models.setdefault(
            record["family"], []
        ).append((
            record["cfg"]["seed"],
            pred,
        ))

y, mask, scaling = reference

for family in models:

    models[family].sort(
        key=lambda item: item[0]
    )

    seeds = [
        item[0] for item in models[family]
    ]

    expected = (
        design["ffnn_seeds"]
        if family == "ffnn_v2"
        else [42]
    )

    assert seeds == expected

    models[family] = np.stack([
        item[1] for item in models[family]
    ])

# -------------------------------------------------
# 2. Calculate squared standardised residuals
# -------------------------------------------------

squared_errors = {}

for family, pred in models.items():

    truth = y.copy()
    estimate = pred.copy()

    # The optical-depth score is calculated
    # in logarithmic target space.

    assert np.all(estimate[..., 2] > 0)

    truth[:, 2] = np.log(truth[:, 2])
    estimate[..., 2] = np.log(
        estimate[..., 2]
    )

    errors = (
        estimate - truth[None, None, :, :]
    ) / scaling["std"]

    squared_errors[family] = np.where(
        mask[None, None, :, :],
        errors**2,
        0.0,
    )

# -------------------------------------------------
# 3. Store sufficient statistics by physical group
# -------------------------------------------------

counts = np.stack([
    mask[groups == g].sum(axis=0)
    for g in unique_groups
])

group_sse = {}

for family, errors in squared_errors.items():

    group_sse[family] = np.stack([
        errors[:, :, groups == g, :].sum(axis=2)
        for g in unique_groups
    ], axis=2)

# Dimensions:
# seeds x noise draws x groups x targets

def score_weights(family, weights):

    denominator = weights @ counts

    if np.any(denominator == 0):
        return np.nan

    numerator = np.einsum(
        "srgt,g->srt",
        group_sse[family],
        weights,
    )

    target_rmse = np.sqrt(
        numerator / denominator
    )

    # Average RMSE over targets, seeds and
    # noise draws, matching the final evaluator.

    return float(target_rmse.mean())

# -------------------------------------------------
# 4. Verify reproduction of original holdout scores
# -------------------------------------------------

original = pd.read_csv(
    ROOT / "holdout_summary.csv"
).set_index("family")

ones = np.ones(len(unique_groups))

print("\nREPRODUCTION OF HOLDOUT SCORES")

for family in models:

    calculated = score_weights(family, ones)

    expected = original.loc[
        family, "mean_std_rmse"
    ]

    print(
        family,
        f"calculated={calculated:.8f}",
        f"saved={expected:.8f}",
    )

    assert np.isclose(
        calculated, expected,
        rtol=1e-5, atol=1e-6
    ), "Scoring mismatch"

# -------------------------------------------------
# 5. Group-level ice-radius error attribution
# -------------------------------------------------

rows = []

for family, pred in models.items():

    errors = (
        pred[..., 1] - y[None, None, :, 1]
    )

    valid = mask[:, 1]

    total_sse = np.sum(
        errors[:, :, valid]**2
    )

    for g in unique_groups:

        selected = (
            (groups == g) & valid
        )

        if not selected.any():
            continue

        e = errors[:, :, selected]

        rows.append({
            "family": family,
            "group": int(g),
            "n_clouds": int(selected.sum()),
            "tau_total": y[selected, 2][0],
            "f_ice": y[selected, 3][0],
            "mae": np.abs(e).mean(),
            "bias": e.mean(),
            "rmse": np.sqrt(
                np.mean(e**2, axis=2)
            ).mean(),
            "ice_sse_share_pct":
                100 * np.sum(e**2) / total_sse,
        })

attribution = pd.DataFrame(rows)

attribution.to_csv(
    OUT / "ice_radius_group_attribution.csv",
    index=False,
)

print("\nFFNN ICE-RADIUS ERROR BY GROUP")

print(
    attribution[
        attribution["family"] == "ffnn_v2"
    ].sort_values(
        "ice_sse_share_pct",
        ascending=False
    ).to_string(index=False)
)

print("\nGROUP 62 ACROSS MODELS")

print(
    attribution[
        attribution["group"] == 62
    ].to_string(index=False)
)

# -------------------------------------------------
# 6. Leave-one-group-out sensitivity
# -------------------------------------------------

rows = []

for i, g in enumerate(unique_groups):

    weights = ones.copy()
    weights[i] = 0

    for family in models:

        full = score_weights(family, ones)
        reduced = score_weights(
            family, weights
        )

        rows.append({
            "excluded_group": int(g),
            "family": family,
            "full_rmse": full,
            "remaining_rmse": reduced,
            "change": reduced - full,
        })

loo = pd.DataFrame(rows)

loo.to_csv(
    OUT / "leave_one_group_out.csv",
    index=False,
)

print("\nSENSITIVITY TO EXCLUDING GROUP 62")

print(
    loo[
        loo["excluded_group"] == 62
    ].to_string(index=False)
)

# -------------------------------------------------
# 7. Paired cluster bootstrap
# -------------------------------------------------

rng = np.random.default_rng(BOOT_SEED)

bootstrap_weights = rng.multinomial(
    len(unique_groups),
    np.full(
        len(unique_groups),
        1 / len(unique_groups)
    ),
    size=N_BOOT,
)

# Exclude any replicate without defined
# observations for one of the four targets.

valid_boot = np.all(
    bootstrap_weights @ counts > 0,
    axis=1,
)

bootstrap_weights = bootstrap_weights[
    valid_boot
]

boot = {}

for family in models:

    numerator = np.einsum(
        "srgt,bg->bsrt",
        group_sse[family],
        bootstrap_weights,
    )

    denominator = (
        bootstrap_weights @ counts
    )

    rmse = np.sqrt(
        numerator /
        denominator[:, None, None, :]
    )

    boot[family] = rmse.mean(
        axis=(1, 2, 3)
    )

pd.DataFrame(boot).to_csv(
    OUT / "bootstrap_replicates.csv",
    index=False,
)

rows = []

for family, values in boot.items():

    lo, hi = np.quantile(
        values, [0.025, 0.975]
    )

    rows.append({
        "family": family,
        "holdout_rmse":
            score_weights(family, ones),
        "bootstrap_mean": values.mean(),
        "bootstrap_sd": values.std(ddof=1),
        "lower_95": lo,
        "upper_95": hi,
    })

summary = pd.DataFrame(rows).sort_values(
    "holdout_rmse"
)

summary.to_csv(
    OUT / "bootstrap_summary.csv",
    index=False,
)

print("\nBOOTSTRAP INTERVALS")

print(summary.to_string(index=False))

# -------------------------------------------------
# 8. Paired model differences
# -------------------------------------------------

rows = []

for family in models:

    if family == "ffnn_v2":
        continue

    difference = (
        boot[family] - boot["ffnn_v2"]
    )

    lo, hi = np.quantile(
        difference, [0.025, 0.975]
    )

    rows.append({
        "comparison": family,
        "observed_difference":
            score_weights(family, ones)
            - score_weights("ffnn_v2", ones),
        "bootstrap_mean_difference":
            difference.mean(),
        "lower_95": lo,
        "upper_95": hi,
        "bootstrap_favouring_ffnn_pct":
            100 * np.mean(difference > 0),
    })

paired = pd.DataFrame(rows)

paired.to_csv(
    OUT / "bootstrap_paired.csv",
    index=False,
)

print("\nPAIRED BOOTSTRAP DIFFERENCES")

print(paired.to_string(index=False))

# -------------------------------------------------
# 9. Figures
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 4.5))

x = np.arange(len(summary))

ax.vlines(
    x,
    summary["lower_95"],
    summary["upper_95"],
    color="#004488",
    linewidth=2,
)

ax.scatter(
    x,
    summary["holdout_rmse"],
    color="#004488",
    zorder=3,
)

ax.set_xticks(
    x, summary["family"],
    rotation=25, ha="right"
)

ax.set_ylabel("Mean standardised RMSE")
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUT / "holdout_bootstrap_intervals.pdf"
)

plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.5))

x = np.arange(len(paired))

ax.vlines(
    x,
    paired["lower_95"],
    paired["upper_95"],
    color="#004488",
    linewidth=2,
)

ax.scatter(
    x,
    paired["observed_difference"],
    color="#004488",
    zorder=3,
)

ax.axhline(
    0, color="black", linestyle="--"
)

ax.set_xticks(
    x, paired["comparison"],
    rotation=25, ha="right"
)

ax.set_ylabel("Baseline RMSE minus FFNN RMSE")
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUT / "paired_bootstrap_intervals.pdf"
)

plt.close(fig)

part = attribution[
    attribution["family"] == "ffnn_v2"
].sort_values(
    "ice_sse_share_pct",
    ascending=False
)

fig, ax = plt.subplots(figsize=(7, 4.5))

ax.bar(
    part["group"].astype(str),
    part["ice_sse_share_pct"],
    color=[
        "#BB5566" if g == 62
        else "#004488"
        for g in part["group"]
    ],
)

ax.set_xlabel("Optical-depth group")
ax.set_ylabel("Share of ice-radius squared error (%)")
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUT / "ice_radius_error_attribution.pdf"
)

plt.close(fig)

print("\nValid bootstrap replicates:",
      len(bootstrap_weights))

print("Results saved to:", OUT)
