# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Developed noise-weighted spectral sensitivity calculations and physical parameter comparisons.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

"""
Physical spectral sensitivity of the cloud LUT.

No neural network training.

Uses matched adjacent physical configurations
and the exact covariance of the implemented
additive + shared gain noise model.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import ffnn_data as D
import ffnn_splits as S


OUTPUT = Path("ffnn_results_v2/analysis/physics")
OUTPUT.mkdir(parents=True, exist_ok=True)

PARAMETERS = [
    "reff_liq",
    "reff_ice",
    "tau_liq",
    "tau_ice",
]

LABELS = {
    "reff_liq": "Liquid effective radius",
    "reff_ice": "Ice effective radius",
    "tau_liq": "Liquid optical depth",
    "tau_ice": "Ice optical depth",
}

RANGES = {
    "Full spectrum": (0, 10000),
    "Below 970": (0, 970),
    "Above 970": (970, 10000),
    "Below 1700": (0, 1700),
    "970-1700": (970, 1700),
    "Above 1500": (1500, 10000),
}


# --------------------------------------------------
# 1. Noise-normalised spectral distance
# --------------------------------------------------

def noise_distance(a, b, sigma, gain):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    sigma = np.asarray(sigma, dtype=float)

    delta = b - a

    # Average covariance:
    #
    # C = diagonal + U @ U.T
    #
    # U contains two columns because we average
    # the covariance matrices of two spectra.

    diagonal = (1.0 + gain**2) * sigma**2

    # Numerical safeguard for zero noise values.
    diagonal = np.maximum(diagonal, 1e-20)

    U = gain / np.sqrt(2.0) * np.column_stack(
        [a, b]
    )

    inverse_diagonal = 1.0 / diagonal

    # Woodbury matrix identity.

    middle = (
        np.eye(2)
        + U.T @ (inverse_diagonal[:, None] * U)
    )

    v = U.T @ (inverse_diagonal * delta)

    distance_squared = (
        np.sum(delta**2 * inverse_diagonal)
        - v @ np.linalg.solve(middle, v)
    )

    return np.sqrt(max(distance_squared, 0.0))


# --------------------------------------------------
# 2. Prepare development data
# --------------------------------------------------

ds = D.prepare()

splits = S.make_splits(
    ds, protocol="grouped"
)

physical = S.physical_parameters(ds)

pool = splits["pool"]

mixed = pool[
    ds["cls"][pool] == 2
]

frame = pd.DataFrame({
    name: physical[name][mixed]
    for name in PARAMETERS
})

frame["index"] = mixed

T = ds["T"]
wl = ds["wl"]
sigma = ds["sigma"]
gain = D.GAIN

assert T.shape[1] == len(wl) == len(sigma)
assert np.all(np.isfinite(sigma))
assert np.all(sigma >= 0)

print("\nPHYSICAL SENSITIVITY ANALYSIS")
print("Development samples:", len(pool))
print("Mixed-phase samples:", len(mixed))
print("Gain noise:", gain)
print("Spectral channels:", len(wl))
print("Reserved holdout excluded.")

views = {
    name: (wl >= lo) & (wl < hi)
    for name, (lo, hi) in RANGES.items()
}

rows = []

# Store spectral derivatives for radius comparisons.

derivatives = {
    "reff_liq": [],
    "reff_ice": [],
}


# --------------------------------------------------
# 3. Construct matched physical pairs
# --------------------------------------------------

for parameter in PARAMETERS:

    fixed = [
        name for name in PARAMETERS
        if name != parameter
    ]

    # Adjacent values in the original parameter grid.

    grid = np.unique(
        physical[parameter][
            np.isfinite(physical[parameter])
        ]
    )

    adjacent = set(
        zip(grid[:-1], grid[1:])
    )

    parameter_range = grid.max() - grid.min()

    n_pairs = 0

    for _, group in frame.groupby(fixed):

        group = group.sort_values(parameter)

        records = group.to_dict("records")

        for left, right in zip(
            records[:-1], records[1:]
        ):

            x1 = left[parameter]
            x2 = right[parameter]

            if (x1, x2) not in adjacent:
                continue

            step = x2 - x1

            if step <= 0:
                continue

            i = int(left["index"])
            j = int(right["index"])

            a = T[i].astype(float)
            b = T[j].astype(float)

            delta = b - a

            # Physical midpoint of the pair.

            midpoint = {
                name: (
                    left[name] + right[name]
                ) / 2.0
                for name in PARAMETERS
            }

            total_tau = (
                midpoint["tau_liq"]
                + midpoint["tau_ice"]
            )

            ice_fraction = (
                midpoint["tau_ice"] / total_tau
            )

            # Fraction of the full parameter range.

            relative_step = step / parameter_range

            if parameter in derivatives:

                derivatives[parameter].append(
                    np.abs(delta / step)
                )

            for view, mask in views.items():

                distance = noise_distance(
                    a[mask],
                    b[mask],
                    sigma[mask],
                    gain,
                )

                rows.append(dict(
                    parameter=parameter,
                    view=view,
                    index_a=i,
                    index_b=j,
                    value_a=x1,
                    value_b=x2,
                    step=step,
                    relative_step=relative_step,
                    tau_total=total_tau,
                    f_ice=ice_fraction,
                    distance=distance,
                    distance_per_relative_step=(
                        distance / relative_step
                    ),
                    rms_spectral_change=np.sqrt(
                        np.mean(delta[mask]**2)
                    ),
                    n_channels=int(mask.sum()),
                ))

            n_pairs += 1

    print(
        f"{parameter}: "
        f"{n_pairs} matched adjacent pairs"
    )


raw = pd.DataFrame(rows)

raw.to_csv(
    OUTPUT / "physical_pairs.csv",
    index=False,
)


# --------------------------------------------------
# 4. Summarise physical sensitivity
# --------------------------------------------------

summary = raw.groupby(
    ["parameter", "view"]
).agg(
    n_pairs=("distance", "size"),
    median_distance=("distance", "median"),
    q25_distance=(
        "distance",
        lambda x: x.quantile(0.25)
    ),
    q75_distance=(
        "distance",
        lambda x: x.quantile(0.75)
    ),
    median_normalised_sensitivity=(
        "distance_per_relative_step",
        "median"
    ),
).reset_index()

summary.to_csv(
    OUTPUT / "physical_summary.csv",
    index=False,
)

print("\nFULL-SPECTRUM SENSITIVITY")

print(
    summary[
        summary["view"] == "Full spectrum"
    ].to_string(index=False)
)


# --------------------------------------------------
# 5. Sensitivity by physical parameter
# --------------------------------------------------

full = raw[
    raw["view"] == "Full spectrum"
]

fig, ax = plt.subplots(figsize=(8, 5))

values = [
    np.maximum(
        full.loc[
            full["parameter"] == name,
            "distance_per_relative_step"
        ].to_numpy(),
        1e-12
    )
    for name in PARAMETERS
]

ax.boxplot(
    values,
    showfliers=False,
)

ax.set_xticks(
    range(1, 5),
    ["Liquid radius", "Ice radius",
     "Liquid OD", "Ice OD"],
)

ax.set_yscale("log")

ax.set_ylabel(
    "Noise-normalised sensitivity\n"
    "per unit fractional parameter change"
)

ax.grid(alpha=0.2, axis="y")

fig.tight_layout()

fig.savefig(
    OUTPUT / "parameter_sensitivity.pdf"
)

plt.close(fig)


# --------------------------------------------------
# 6. Ice-radius sensitivity versus ice fraction
# --------------------------------------------------

ice = full[
    full["parameter"] == "reff_ice"
].copy()

ice["fraction_bin"] = pd.cut(
    ice["f_ice"],
    bins=[0, 0.01, 0.05, 0.1, 0.25,
          0.5, 0.75, 1.0],
    include_lowest=True,
)

fraction_summary = ice.groupby(
    "fraction_bin",
    observed=True,
).agg(
    n_pairs=("distance", "size"),
    median_fraction=("f_ice", "median"),
    median_distance=("distance", "median"),
    q25_distance=(
        "distance",
        lambda x: x.quantile(0.25)
    ),
    q75_distance=(
        "distance",
        lambda x: x.quantile(0.75)
    ),
).reset_index()

fraction_summary.to_csv(
    OUTPUT / "ice_fraction_sensitivity.csv",
    index=False,
)

print("\nICE-RADIUS SENSITIVITY BY ICE FRACTION")

print(fraction_summary.to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 5))

ax.scatter(
    ice["f_ice"],
    np.maximum(ice["distance"], 1e-12),
    s=8,
    alpha=0.15,
    label="Matched pairs",
)

x = fraction_summary["median_fraction"]
y = fraction_summary["median_distance"]

ax.plot(
    x,
    np.maximum(y, 1e-12),
    marker="o",
    linewidth=2,
    label="Bin median",
)

ax.fill_between(
    x,
    np.maximum(
        fraction_summary["q25_distance"],
        1e-12
    ),
    np.maximum(
        fraction_summary["q75_distance"],
        1e-12
    ),
    alpha=0.2,
    label="Interquartile range",
)

ax.set_xscale("log")
ax.set_yscale("log")

ax.set_xlabel("Ice optical-depth fraction")
ax.set_ylabel("Noise-normalised spectral distance")

ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUTPUT / "ice_fraction_sensitivity.pdf"
)

plt.close(fig)


# --------------------------------------------------
# 7. Wavelength-dependent radius derivatives
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

for parameter, values in derivatives.items():

    values = np.asarray(values)

    if len(values) == 0:
        continue

    median = np.median(values, axis=0)

    ax.plot(
        wl,
        median,
        label=LABELS[parameter],
    )

ax.axvspan(
    970, 1700,
    alpha=0.12,
    label="Selected spectral region",
)

ax.set_xlabel("Wavelength (nm)")

ax.set_ylabel(
    "Median absolute transmittance\n"
    "derivative per micrometre"
)

ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUTPUT / "radius_spectral_derivatives.pdf"
)

plt.close(fig)


# --------------------------------------------------
# 8. Compare wavelength regions
# --------------------------------------------------

table = summary.pivot(
    index="parameter",
    columns="view",
    values="median_normalised_sensitivity",
).reindex(
    index=PARAMETERS,
    columns=list(RANGES),
)

# Express each region relative to the full spectrum.

relative = table.div(
    table["Full spectrum"],
    axis=0,
)

relative.to_csv(
    OUTPUT / "relative_spectral_sensitivity.csv"
)

print("\nSENSITIVITY RELATIVE TO FULL SPECTRUM")

print(relative.to_string())

fig, ax = plt.subplots(figsize=(9, 4.5))

im = ax.imshow(
    relative.to_numpy(),
    aspect="auto",
    cmap="viridis",
)

ax.set_xticks(
    range(len(RANGES)),
    list(RANGES),
    rotation=30,
    ha="right",
)

ax.set_yticks(
    range(len(PARAMETERS)),
    [LABELS[p] for p in PARAMETERS],
)

for i in range(len(PARAMETERS)):
    for j in range(len(RANGES)):

        value = relative.iloc[i, j]

        ax.text(
            j, i,
            f"{value:.2f}",
            ha="center",
            va="center",
            color=(
                "white" if value < 0.5
                else "black"
            ),
        )

fig.colorbar(
    im, ax=ax,
    label="Relative spectral sensitivity",
)

fig.tight_layout()

fig.savefig(
    OUTPUT / "spectral_sensitivity_heatmap.pdf"
)

plt.close(fig)

print("\nAnalysis saved to:", OUTPUT)
