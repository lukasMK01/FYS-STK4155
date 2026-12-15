# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Implemented grouped holdout and cross-validation partitions and checks for independence between optical thickness groups.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

"""
Alternative evaluation protocols for Project 3.

Preserves the original random splitting method and adds
grouped evaluation and extrapolation stress tests.
"""

import numpy as np

from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
)

import ffnn_data as D


# ---------------------------------------------------------
# 1. RECOVER THE ORIGINAL PHYSICAL PARAMETERS
# ---------------------------------------------------------

def physical_parameters(ds):

    tau_total = ds["Y"][:, 2]
    f_ice = ds["Y"][:, 3]

    tau_liq = tau_total * (1.0 - f_ice)
    tau_ice = tau_total * f_ice

    return {
        "tau_liq": np.round(tau_liq, 8),
        "tau_ice": np.round(tau_ice, 8),
        "reff_liq": ds["Y"][:, 0],
        "reff_ice": ds["Y"][:, 1],
    }


# ---------------------------------------------------------
# 2. CONSTRUCT OPTICAL-DEPTH GROUPS
# ---------------------------------------------------------

def optical_depth_groups(ds):

    p = physical_parameters(ds)

    keys = np.column_stack([
        p["tau_liq"],
        p["tau_ice"],
    ])

    unique_keys, groups = np.unique(
        keys,
        axis=0,
        return_inverse=True,
    )

    return groups.ravel(), unique_keys


# ---------------------------------------------------------
# 3. GROUPED HOLDOUT
# ---------------------------------------------------------

def grouped_holdout(
    indices,
    groups,
    cls,
    fraction,
    seed,
    n_candidates=500,
):

    splitter = GroupShuffleSplit(
        n_splits=n_candidates,
        test_size=fraction,
        random_state=seed,
    )

    overall = np.bincount(
        cls[indices], minlength=3
    ) / len(indices)

    best_score = np.inf
    best_split = None

    for a, b in splitter.split(
        indices,
        cls[indices],
        groups[indices],
    ):

        train = indices[a]
        held = indices[b]

        train_counts = np.bincount(
            cls[train], minlength=3
        )

        held_counts = np.bincount(
            cls[held], minlength=3
        )

        # Require all cloud types in both partitions.
        if np.any(train_counts == 0):
            continue

        if np.any(held_counts == 0):
            continue

        size_error = abs(
            len(held) / len(indices) - fraction
        )

        phase_error = np.abs(
            held_counts / len(held) - overall
        ).sum()

        score = size_error + phase_error

        if score < best_score:

            best_score = score
            best_split = (
                np.sort(train),
                np.sort(held),
            )

    if best_split is None:
        raise ValueError(
            "Could not find a suitable grouped split."
        )

    return best_split


# ---------------------------------------------------------
# 4. VERIFY THAT PARTITIONS DO NOT OVERLAP
# ---------------------------------------------------------

def check_partition(part, groups):

    names = ["train", "val", "held"]

    for i, first in enumerate(names):

        for second in names[i + 1:]:

            a = part[first]
            b = part[second]

            assert len(
                np.intersect1d(a, b)
            ) == 0, "Sample overlap"

            assert len(
                np.intersect1d(
                    groups[a], groups[b]
                )
            ) == 0, "Group overlap"


# ---------------------------------------------------------
# 5. GROUPED CROSS-VALIDATION
# ---------------------------------------------------------

def make_grouped_splits(
    ds,
    n_folds=D.N_FOLDS,
    test_fraction=D.TEST_FRACTION,
    val_fraction=D.VAL_FRACTION,
    seed=D.SPLIT_SEED,
):

    idx = np.arange(ds["n"])
    cls = ds["cls"]

    groups, keys = optical_depth_groups(ds)

    pool, test = grouped_holdout(
        idx, groups, cls,
        test_fraction, seed,
    )

    def with_val(train, held, fold_seed):

        tr, va = grouped_holdout(
            train, groups, cls,
            val_fraction, fold_seed,
        )

        part = dict(
            train=tr,
            val=va,
            held=np.sort(held),
        )

        check_partition(part, groups)

        return part

    splitter = StratifiedGroupKFold(
        n_splits=n_folds,
        shuffle=True,
        random_state=seed,
    )

    cv = []

    for k, (a, b) in enumerate(
        splitter.split(
            pool,
            cls[pool],
            groups[pool],
        )
    ):

        part = with_val(
            pool[a],
            pool[b],
            seed + k + 1,
        )

        cv.append(part)

    classic = with_val(
        pool, test, seed + 100,
    )

    assert len(
        np.intersect1d(
            groups[pool], groups[test]
        )
    ) == 0

    # Every development sample must appear in
    # exactly one held-out CV fold.
    held_all = np.concatenate([
        fold["held"] for fold in cv
    ])

    assert np.array_equal(
        np.sort(held_all),
        np.sort(pool),
    )

    return dict(
        test=test,
        pool=pool,
        cv=cv,
        classic=classic,
        groups=groups,
        group_keys=keys,
        protocol="grouped",
        score_scaling=D.fit_target_scaling(
            ds["Y"][pool],
            ds["M"][pool],
        ),
    )


# ---------------------------------------------------------
# 6. EXTRAPOLATION STRESS TEST
# ---------------------------------------------------------

def make_extrapolation_split(
    ds,
    parameter="tau_liq",
    side="high",
    seed=D.SPLIT_SEED,
):

    p = physical_parameters(ds)

    if parameter not in p:
        raise ValueError("Unknown physical parameter")

    values = p[parameter]

    if side == "high":
        boundary = np.nanmax(values)

    elif side == "low":
        boundary = np.nanmin(values)

    else:
        raise ValueError("side must be high or low")

    held_mask = values == boundary

    test = np.flatnonzero(held_mask)
    pool = np.flatnonzero(~held_mask)

    groups, keys = optical_depth_groups(ds)

    tr, va = grouped_holdout(
        pool,
        groups,
        ds["cls"],
        D.VAL_FRACTION,
        seed,
    )

    return dict(
        test=test,
        pool=pool,
        classic=dict(
            train=tr,
            val=va,
            held=test,
        ),
        protocol="extrapolation",
        parameter=parameter,
        boundary=float(boundary),
        side=side,
        score_scaling=D.fit_target_scaling(
            ds["Y"][pool],
            ds["M"][pool],
        ),
    )


# ---------------------------------------------------------
# 7. COMMON INTERFACE
# ---------------------------------------------------------

def make_splits(ds, protocol="random", **kwargs):

    if protocol == "random":
        return D.make_splits(ds, **kwargs)

    if protocol == "grouped":
        return make_grouped_splits(ds, **kwargs)

    if protocol == "extrapolation":
        return make_extrapolation_split(
            ds, **kwargs
        )

    raise ValueError("Unknown splitting protocol")


# ---------------------------------------------------------
# 8. DIAGNOSTIC OUTPUT
# ---------------------------------------------------------

def describe_part(ds, name, indices, groups):

    counts = np.bincount(
        ds["cls"][indices],
        minlength=3,
    )

    print(
        f"{name:12s} "
        f"n={len(indices):4d}  "
        f"groups={len(np.unique(groups[indices])):2d}  "
        f"liquid={counts[0]:3d}  "
        f"ice={counts[1]:3d}  "
        f"mixed={counts[2]:4d}"
    )


if __name__ == "__main__":

    ds = D.prepare()

    groups, keys = optical_depth_groups(ds)

    print("\nNumber of groups:", len(keys))

    assert len(keys) == 63

    splits = make_grouped_splits(ds)

    print("\nGROUPED HOLDOUT")

    describe_part(
        ds, "Pool", splits["pool"], groups
    )

    describe_part(
        ds, "Test", splits["test"], groups
    )

    for k, fold in enumerate(splits["cv"]):

        print(f"\nCV FOLD {k + 1}")

        for name in ["train", "val", "held"]:

            describe_part(
                ds, name, fold[name], groups
            )

    print("\nEXTRAPOLATION TESTS")

    for parameter in [
        "tau_liq",
        "tau_ice",
        "reff_liq",
        "reff_ice",
    ]:

        s = make_extrapolation_split(
            ds, parameter=parameter
        )

        print(
            f"{parameter}: "
            f"held-out value={s['boundary']:g}, "
            f"test samples={len(s['test'])}"
        )

    print("\nAll split checks passed.")
    print("No model training was performed.")
