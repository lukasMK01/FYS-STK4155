# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Developed finite-difference Jacobians, noise whitening, singular value decomposition and identifiability analysis.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

"""
Local joint identifiability of cloud parameters.

Noise-weighted finite-difference Jacobians.
Development subset only.
No neural network training.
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

RANGES = {
    "Full spectrum": (0, 10000),
    "Below 970": (0, 970),
    "970-1700": (970, 1700),
    "Above 1500": (1500, 10000),
}

ds = D.prepare()
splits = S.make_splits(ds, protocol="grouped")

physical = S.physical_parameters(ds)

pool = splits["pool"]
mixed = pool[ds["cls"][pool] == 2]

T = ds["T"].astype(float)
wl = ds["wl"]
sigma = ds["sigma"].astype(float)
gain = D.GAIN

P = np.column_stack([
    physical[name] for name in PARAMETERS
])

# Rounded keys avoid floating-point lookup errors.

def key(values):
    return tuple(np.round(values, 8))

lookup = {
    key(P[i]): int(i)
    for i in mixed
}

grids = [
    np.unique(
        np.round(
            P[np.isfinite(P[:, j]), j],
            8
        )
    )
    for j in range(4)
]

scales = np.array([
    grid.max() - grid.min()
    for grid in grids
])


# --------------------------------------------------
# 1. Local finite differences
# --------------------------------------------------

def local_derivative(index, j):

    p = np.round(P[index], 8)
    grid = grids[j]

    position = np.flatnonzero(
        grid == p[j]
    )[0]

    lower = None
    upper = None

    if position > 0:

        candidate = p.copy()
        candidate[j] = grid[position - 1]

        lower = lookup.get(key(candidate))

    if position < len(grid) - 1:

        candidate = p.copy()
        candidate[j] = grid[position + 1]

        upper = lookup.get(key(candidate))

    if lower is not None and upper is not None:

        h1 = p[j] - P[lower, j]
        h2 = P[upper, j] - p[j]

        # Three-point derivative for unequal spacing.

        derivative = (
            -h2 / (h1 * (h1 + h2)) * T[lower]
            + (h2 - h1) / (h1 * h2) * T[index]
            + h1 / (h2 * (h1 + h2)) * T[upper]
        )

        return derivative, "central"

    if lower is not None:

        derivative = (
            T[index] - T[lower]
        ) / (p[j] - P[lower, j])

        return derivative, "one_sided"

    if upper is not None:

        derivative = (
            T[upper] - T[index]
        ) / (P[upper, j] - p[j])

        return derivative, "one_sided"

    return None, "missing"


# --------------------------------------------------
# 2. Noise-weighted Jacobian
# --------------------------------------------------

def whiten_jacobian(J, spectrum, noise):

    diagonal = np.maximum(
        (1 + gain**2) * noise**2,
        1e-20
    )

    root = np.sqrt(diagonal)

    B = J / root[:, None]

    u = gain * spectrum / root

    norm_squared = u @ u

    if norm_squared == 0:
        return B

    # Stable rank-one inverse square root.

    r = np.sqrt(1 + norm_squared)

    coefficient = -1.0 / (r * (r + 1))

    return B + coefficient * np.outer(
        u, u @ B
    )


# --------------------------------------------------
# 3. Analyse local parameter responses
# --------------------------------------------------

rows = []
skipped = 0
complete = 0

for index in mixed:

    derivatives = []
    methods = []

    for j in range(4):

        derivative, method = local_derivative(
            index, j
        )

        derivatives.append(derivative)
        methods.append(method)

    if any(d is None for d in derivatives):

        skipped += 1
        continue

    complete += 1

    J = np.column_stack(derivatives)

    # Convert to fractional-range coordinates.

    J = J * scales[None, :]

    tau_total = P[index, 2] + P[index, 3]
    f_ice = P[index, 3] / tau_total

    for view, (lo, hi) in RANGES.items():

        mask = (wl >= lo) & (wl < hi)

        Jw = whiten_jacobian(
            J[mask],
            T[index, mask],
            sigma[mask],
        )

        _, singular, Vt = np.linalg.svd(
            Jw,
            full_matrices=False,
        )

        smallest = singular[-1]

        condition = (
            singular[0] / smallest
            if smallest > 0
            else np.inf
        )

        # Least distinguishable parameter direction.

        weak_direction = Vt[-1]

        # Squared components sum to one.

        weak_components = weak_direction**2

        # Spectral-response similarity.

        norms = np.linalg.norm(Jw, axis=0)

        denominator = np.outer(norms, norms)

        cosine = np.divide(
            Jw.T @ Jw,
            denominator,
            out=np.full((4, 4), np.nan),
            where=denominator > 0,
        )

        row = dict(
            index=int(index),
            view=view,
            tau_total=tau_total,
            f_ice=f_ice,
            central_derivatives=methods.count(
                "central"
            ),
            s1=singular[0],
            s2=singular[1],
            s3=singular[2],
            s4=singular[3],
            condition=condition,
        )

        for j, name in enumerate(PARAMETERS):

            row[f"weak_{name}"] = (
                weak_components[j]
            )

            row[f"sensitivity_{name}"] = (
                norms[j]
            )

        for j in range(4):

            for k in range(j + 1, 4):

                row[
                    f"cos_{PARAMETERS[j]}"
                    f"__{PARAMETERS[k]}"
                ] = cosine[j, k]

        rows.append(row)


print("\nJOINT PHYSICAL IDENTIFIABILITY")
print("Mixed development samples:", len(mixed))
print("Complete Jacobians:", complete)
print("Skipped configurations:", skipped)

if not rows:
    raise SystemExit("No complete Jacobians.")

raw = pd.DataFrame(rows)

raw.to_csv(
    OUTPUT / "jacobian_individual.csv",
    index=False,
)

summary = raw.groupby("view").agg(
    n=("index", "size"),
    median_s1=("s1", "median"),
    median_s4=("s4", "median"),
    median_condition=("condition", "median"),
    q25_condition=(
        "condition", lambda x: x.quantile(.25)
    ),
    q75_condition=(
        "condition", lambda x: x.quantile(.75)
    ),
).reset_index()

summary.to_csv(
    OUTPUT / "jacobian_summary.csv",
    index=False,
)

print("\nJACOBIAN CONDITIONING BY SPECTRAL REGION")
print(summary.to_string(index=False))

weak_columns = [
    f"weak_{name}" for name in PARAMETERS
]

weak = raw.groupby("view")[
    weak_columns
].mean()

weak.to_csv(
    OUTPUT / "weakest_direction.csv"
)

print("\nMEAN SQUARED COMPONENTS OF WEAKEST DIRECTION")
print(weak.to_string())


# --------------------------------------------------
# 4. Conditioning against ice fraction
# --------------------------------------------------

full = raw[
    raw["view"] == "Full spectrum"
].copy()

full["fraction_bin"] = pd.cut(
    full["f_ice"],
    bins=[0, .01, .05, .1, .25, .5, .75, 1],
    include_lowest=True,
)

fraction = full.groupby(
    "fraction_bin",
    observed=True,
).agg(
    n=("index", "size"),
    median_fraction=("f_ice", "median"),
    median_s4=("s4", "median"),
    median_condition=("condition", "median"),
    mean_weak_ice=("weak_reff_ice", "mean"),
).reset_index()

fraction.to_csv(
    OUTPUT / "jacobian_by_ice_fraction.csv",
    index=False,
)

print("\nCONDITIONING BY ICE FRACTION")
print(fraction.to_string(index=False))

for metric, ylabel, filename in [
    (
        "s4",
        "Smallest singular value",
        "smallest_singular_value.pdf",
    ),
    (
        "condition",
        "Jacobian condition number",
        "jacobian_condition.pdf",
    ),
]:

    fig, ax = plt.subplots(figsize=(7, 5))

    for view, group in raw.groupby("view"):

        group = group.copy()

        group["fraction_bin"] = pd.cut(
            group["f_ice"],
            bins=[0, .01, .05, .1, .25,
                  .5, .75, 1],
            include_lowest=True,
        )

        medians = group.groupby(
            "fraction_bin",
            observed=True,
        )[["f_ice", metric]].median()

        medians = medians[
            np.isfinite(medians[metric])
            & (medians[metric] > 0)
        ]

        ax.plot(
            medians["f_ice"],
            medians[metric],
            marker="o",
            label=view,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xlabel("Ice optical-depth fraction")
    ax.set_ylabel(ylabel)

    ax.legend()
    ax.grid(alpha=.2)

    fig.tight_layout()
    fig.savefig(OUTPUT / filename)
    plt.close(fig)


# --------------------------------------------------
# 5. Weakest parameter direction
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))

bottom = np.zeros(len(weak))

for name in PARAMETERS:

    values = weak[f"weak_{name}"].to_numpy()

    ax.bar(
        weak.index,
        values,
        bottom=bottom,
        label=name,
    )

    bottom += values

ax.set_ylabel(
    "Mean squared component of weakest direction"
)

ax.set_ylim(0, 1)
ax.tick_params(axis="x", rotation=20)
ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT / "weakest_parameter_direction.pdf"
)

plt.close(fig)


# --------------------------------------------------
# 6. Parameter response correlations
# --------------------------------------------------

cosine_columns = [
    name for name in raw.columns
    if name.startswith("cos_")
]

correlations = raw.groupby("view")[
    cosine_columns
].agg(
    lambda x: x.abs().median()
)

correlations.to_csv(
    OUTPUT / "jacobian_response_similarity.csv"
)

print("\nMEDIAN ABSOLUTE RESPONSE COSINES")
print(correlations.T.to_string())

print("\nAnalysis saved to:", OUTPUT)
