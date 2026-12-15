# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Implemented conditional retrieval errors and predicted-versus-true plots.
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
OUT = ROOT / "analysis" / "physics"
OUT.mkdir(parents=True, exist_ok=True)

TARGETS = [
    "reff_liq",
    "reff_ice",
    "tau_total",
    "f_ice",
]

LABELS = [
    "Liquid radius (um)",
    "Ice radius (um)",
    "Total optical depth",
    "Ice fraction",
]

FAMILIES = [
    "ffnn_v2",
    "ridge",
    "gbm",
    "rf",
    "knn",
    "pca_ridge",
    "mean",
]

COLOURS = {
    "ffnn_v2": "#228833",
    "ridge": "#004488",
    "gbm": "#BB5566",
    "rf": "#7792AC",
    "knn": "#AA9944",
    "pca_ridge": "#AA4499",
    "mean": "#777777",
}

design = json.loads(
    (ROOT / "frozen_design.json").read_text()
)

ds = D.prepare(verbose=False)

assert ds["id"] == design["dataset_id"]

splits = S.make_splits(
    ds, protocol="grouped"
)

held = splits["classic"]["held"]

# -------------------------------------------------
# 1. Load saved predictions
# -------------------------------------------------

models = {}
reference = None

for path in (ROOT / "jobs").glob("*.json"):

    record = json.loads(path.read_text())

    if record.get("stage") != "final_holdout":
        continue

    family = record["family"]

    filename = (
        f"{record['name']}__"
        f"{record['kind']}{record['fold']}.npz"
    )

    with np.load(
        ROOT / "predictions" / filename
    ) as data:

        indices = data["indices"]
        y = data["Y_true"]
        mask = data["M"].astype(bool)
        cls = data["cls"]
        pred = data["Y_pred"]

        assert np.array_equal(indices, held)

        assert pred.shape == (
            design["n_noise"],
            len(held),
            4,
        )

        assert np.isfinite(pred).all()

        if reference is None:

            reference = (
                indices.copy(),
                y.copy(),
                mask.copy(),
                cls.copy(),
            )

        else:

            assert np.array_equal(
                indices, reference[0]
            )

            assert np.allclose(
                y, reference[1], equal_nan=True
            )

            assert np.array_equal(
                mask, reference[2]
            )

            assert np.array_equal(
                cls, reference[3]
            )

        models.setdefault(
            family, []
        ).append(
            (record["cfg"]["seed"], pred.copy())
        )

indices, y, mask, cls = reference

assert set(models) == set(FAMILIES)

for family in models:

    models[family].sort(key=lambda item: item[0])

    actual_seeds = [
        item[0] for item in models[family]
    ]

    expected_seeds = (
        design["ffnn_seeds"]
        if family == "ffnn_v2"
        else [42]
    )

    assert actual_seeds == expected_seeds

    models[family] = np.stack([
        item[1] for item in models[family]
    ])

    print(
        family,
        "prediction shape:",
        models[family].shape,
    )

# Shape:
# (training seeds, noise draws, clouds, targets)

groups = splits["groups"][indices]

fice = y[:, 3]
tau = y[:, 2]

# -------------------------------------------------
# 2. Define physical subsets
# -------------------------------------------------

subsets = []

ice_edges = [
    0, 0.01, 0.05, 0.1,
    0.25, 0.5, 0.75, 1.0,
]

for lo, hi in zip(
    ice_edges[:-1], ice_edges[1:]
):

    # Mixed clouds only.
    # Pure clouds are analysed separately.

    selected = (
        (cls == 2)
        & (fice >= lo)
        & (fice < hi)
    )

    subsets.append((
        "ice_fraction",
        f"{lo:g}-{hi:g}",
        selected,
    ))

tau_edges = [
    0, 1, 5, 10, 20, 40, np.inf
]

for lo, hi in zip(
    tau_edges[:-1], tau_edges[1:]
):

    selected = (
        (cls == 2)
        & (tau >= lo)
        & (tau < hi)
    )

    subsets.append((
        "optical_depth",
        f"{lo:g}-{hi:g}",
        selected,
    ))

for value, label in [
    (0, "Pure liquid"),
    (1, "Pure ice"),
    (2, "Mixed"),
]:

    subsets.append((
        "phase",
        label,
        cls == value,
    ))

subsets.append((
    "overall",
    "All clouds",
    np.ones(len(y), dtype=bool),
))

# -------------------------------------------------
# 3. Conditional physical-unit errors
# -------------------------------------------------

rows = []

for family, pred in models.items():

    for category, label, selected in subsets:

        for j, target in enumerate(TARGETS):

            valid = selected & mask[:, j]

            n = int(valid.sum())

            if n == 0:
                continue

            errors = (
                pred[:, :, valid, j]
                - y[valid, j][None, None, :]
            )

            # Compute scores for each seed/noise draw,
            # then average the resulting scores.

            mae = np.mean(
                np.abs(errors), axis=2
            )

            rmse = np.sqrt(
                np.mean(errors**2, axis=2)
            )

            rows.append({
                "family": family,
                "category": category,
                "subset": label,
                "target": target,
                "n_clouds": n,
                "n_groups": len(
                    np.unique(groups[valid])
                ),
                "median_ice_fraction":
                    np.median(fice[valid]),
                "median_tau":
                    np.median(tau[valid]),
                "mae": mae.mean(),
                "rmse": rmse.mean(),
                "bias": errors.mean(),
                "p90_abs_error":
                    np.quantile(
                        np.abs(errors), 0.90
                    ),
            })

conditional = pd.DataFrame(rows)

conditional.to_csv(
    OUT / "conditional_errors.csv",
    index=False,
)

print("\nICE RADIUS VS ICE FRACTION")

print(
    conditional.loc[
        (conditional["category"] == "ice_fraction")
        & (conditional["target"] == "reff_ice")
        & conditional["family"].isin([
            "ffnn_v2", "ridge", "mean"
        ]),
        [
            "family",
            "subset",
            "n_clouds",
            "n_groups",
            "median_ice_fraction",
            "mae",
            "rmse",
            "bias",
        ],
    ].to_string(index=False)
)

print("\nLIQUID RADIUS VS ICE FRACTION")

print(
    conditional.loc[
        (conditional["category"] == "ice_fraction")
        & (conditional["target"] == "reff_liq")
        & conditional["family"].isin([
            "ffnn_v2", "mean"
        ]),
        [
            "family",
            "subset",
            "n_clouds",
            "n_groups",
            "mae",
            "rmse",
        ],
    ].to_string(index=False)
)

print("\nFFNN PERFORMANCE BY CLOUD PHASE")

print(
    conditional.loc[
        (conditional["category"] == "phase")
        & (conditional["family"] == "ffnn_v2"),
        [
            "subset",
            "target",
            "n_clouds",
            "n_groups",
            "mae",
            "rmse",
        ],
    ].to_string(index=False)
)

# -------------------------------------------------
# 4. Prediction range and outlier diagnostics
# -------------------------------------------------

diagnostics = []

for family, pred in models.items():

    for j, target in enumerate(TARGETS):

        valid = mask[:, j]

        values = pred[:, :, valid, j]

        truth = y[valid, j]

        errors = (
            values - truth[None, None, :]
        )

        # Use the full physical LUT range
        # as a diagnostic, not a clipping rule.

        defined = ds["M"][:, j]

        lower = np.min(ds["Y"][defined, j])
        upper = np.max(ds["Y"][defined, j])

        diagnostics.append({
            "family": family,
            "target": target,
            "physical_min": lower,
            "physical_max": upper,
            "prediction_min": values.min(),
            "prediction_max": values.max(),
            "below_range_pct":
                100 * np.mean(values < lower),
            "above_range_pct":
                100 * np.mean(values > upper),
            "median_abs_error":
                np.median(np.abs(errors)),
            "p95_abs_error":
                np.quantile(np.abs(errors), 0.95),
            "max_abs_error":
                np.max(np.abs(errors)),
        })

diagnostics = pd.DataFrame(diagnostics)

diagnostics.to_csv(
    OUT / "prediction_diagnostics.csv",
    index=False,
)

print("\nRADIUS PREDICTION DIAGNOSTICS")

print(
    diagnostics[
        diagnostics["target"].isin([
            "reff_liq", "reff_ice"
        ])
    ].to_string(index=False)
)

# -------------------------------------------------
# 5. Identify difficult individual cloud cases
# -------------------------------------------------

case_rows = []

for family, pred in models.items():

    for j, target in enumerate(TARGETS):

        valid = mask[:, j]

        errors = (
            pred[:, :, valid, j]
            - y[valid, j][None, None, :]
        )

        case_mae = np.abs(errors).mean(
            axis=(0, 1)
        )

        case_rmse = np.sqrt(
            (errors**2).mean(axis=(0, 1))
        )

        valid_indices = np.flatnonzero(valid)

        for k, i in enumerate(valid_indices):

            case_rows.append({
                "family": family,
                "target": target,
                "dataset_index": indices[i],
                "optical_depth_group": groups[i],
                "cloud_phase": cls[i],
                "reff_liq": y[i, 0],
                "reff_ice": y[i, 1],
                "tau_total": tau[i],
                "f_ice": fice[i],
                "true_value": y[i, j],
                "mean_prediction":
                    pred[:, :, i, j].mean(),
                "case_mae": case_mae[k],
                "case_rmse": case_rmse[k],
            })

cases = pd.DataFrame(case_rows)

cases.to_csv(
    OUT / "individual_cloud_errors.csv",
    index=False,
)

print("\nTEN MOST DIFFICULT FFNN ICE-RADIUS CASES")

print(
    cases[
        (cases["family"] == "ffnn_v2")
        & (cases["target"] == "reff_ice")
    ].nlargest(
        10, "case_rmse"
    ).to_string(index=False)
)

# -------------------------------------------------
# 6. Figures: conditional radius errors
# -------------------------------------------------

for target, filename, ylabel in [
    (
        "reff_ice",
        "ice_radius_vs_ice_fraction.pdf",
        "Ice-radius MAE (um)",
    ),
    (
        "reff_liq",
        "liquid_radius_vs_ice_fraction.pdf",
        "Liquid-radius MAE (um)",
    ),
]:

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for family in [
        "ffnn_v2", "ridge", "gbm", "mean"
    ]:

        part = conditional[
            (conditional["category"] == "ice_fraction")
            & (conditional["target"] == target)
            & (conditional["family"] == family)
        ].sort_values("median_ice_fraction")

        ax.plot(
            part["median_ice_fraction"],
            part["mae"],
            marker="o",
            color=COLOURS[family],
            label=family,
        )

    ax.set_xscale("log")
    ax.set_xlabel("Median ice fraction within bin")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(OUT / filename)
    plt.close(fig)

# -------------------------------------------------
# 7. Figures: predicted versus true
# -------------------------------------------------

for family in ["ffnn_v2", "ridge", "gbm"]:

    pred = models[family]

    # Average over noise draws for the first
    # predetermined training seed.
    # This is a visual diagnostic only.

    displayed = pred[0].mean(axis=0)

    for j, target in enumerate(TARGETS):

        valid = mask[:, j]

        truth = y[valid, j]
        estimate = displayed[valid, j]

        fig, ax = plt.subplots(
            figsize=(5, 4.5)
        )

        points = ax.scatter(
            truth,
            estimate,
            c=fice[valid],
            cmap="viridis",
            vmin=0,
            vmax=1,
            alpha=0.65,
            s=18,
        )

        lower = min(
            truth.min(), estimate.min()
        )

        upper = max(
            truth.max(), estimate.max()
        )

        ax.plot(
            [lower, upper],
            [lower, upper],
            "--",
            color="black",
            linewidth=1,
        )

        ax.set_xlabel("True " + LABELS[j])
        ax.set_ylabel("Predicted " + LABELS[j])

        ax.set_title(
            family + " - seed 42"
        )

        fig.colorbar(
            points, ax=ax,
            label="True ice fraction",
        )

        fig.tight_layout()

        fig.savefig(
            OUT / f"{family}_{target}_scatter.pdf"
        )

        plt.close(fig)

print("\nPhysical analysis saved to:", OUT)
