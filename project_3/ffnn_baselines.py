# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Adapted classical baselines to grouped evaluation, including ridge regression, PCA and consistent target masking.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

"""
Grouped classical baseline comparison.

Uses the same grouped CV partitions and evaluation
noise as the FFNN v2 experiments.

No final holdout evaluation during model selection.
"""

import argparse
import itertools
import json
import time

from pathlib import Path

import numpy as np

from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

import ffnn_data as D
import ffnn_splits as S
import ffnn_evaluate as E
import ffnn_baseline_helpers as B


RESULTS = Path("baseline_results_v2")

N_REPLICAS = 5
N_NOISE = 5
SEED = 42

VIEWS = [
    (0, 10000),
    (970, 1700),
]

ALPHAS = [0.01, 1.0, 100.0]

OPTIONS = {
    "mean": [{}],

    "knn": B.OPTIONS["knn"],

    "ridge": [
        dict(alpha=a)
        for a in ALPHAS
    ],

    "pca_ridge": [
        dict(n_pca=n, alpha=a)
        for n, a in itertools.product(
            [10, 20, 40],
            ALPHAS,
        )
    ],

    "rf": B.OPTIONS["rf"],

    "gbm": B.OPTIONS["gbm"],
}


# --------------------------------------------------
# 1. Training-mean baseline
# --------------------------------------------------

def train_mean(
    T_tr, Y_tr, M_tr,
    T_va, Y_va, M_va,
    sigma, cfg,
):

    start = time.time()

    scaling = D.fit_target_scaling(
        Y_tr, M_tr
    )

    def predict(T):

        Z = np.zeros(
            (len(T), len(D.TARGETS))
        )

        return D.to_physical(Z, scaling)

    return predict, dict(
        n_params=0,
        epochs_trained=0,
        best_epoch=0,
        best_val_loss=0.0,
        train_time_s=time.time() - start,
    )


# --------------------------------------------------
# 2. Ridge and PCA + ridge
# --------------------------------------------------

def make_ridge_train_fn(family, opt):

    def train_fn(
        T_tr, Y_tr, M_tr,
        T_va, Y_va, M_va,
        sigma, cfg,
    ):

        start = time.time()
        seed = int(cfg["seed"])

        # Training-only target preprocessing.

        scaling = D.fit_target_scaling(
            Y_tr, M_tr
        )

        Z = D.standardize(
            Y_tr, M_tr, scaling
        )

        # Same global input scaling as the
        # original classical baseline code.

        X_clean = D.log_input(T_tr).astype(np.float64)

        mu = float(X_clean.mean())
        sd = max(
            float(X_clean.std()), 1e-12
        )

        def scale(X):
            return (np.asarray(X, dtype=np.float64) - mu) / sd

        # Five noisy replicas of training data.

        X_fit = scale(
            np.vstack([
                D.log_input(
                    D.noisy(
                        T_tr,
                        sigma,
                        1000 + r,
                    )
                )
                for r in range(N_REPLICAS)
            ])
        )

        Z_fit = np.tile(
            Z, (N_REPLICAS, 1)
        )

        M_fit = np.tile(
            M_tr, (N_REPLICAS, 1)
        )

        # Optional dimensionality reduction.

        pca = None

        if family == "pca_ridge":

            pca = PCA(
                n_components=opt["n_pca"],
                random_state=seed,
            )

            X_fit = pca.fit_transform(X_fit)

        # Separate regression for each target.

        models = []

        for j in range(len(D.TARGETS)):

            sel = M_fit[:, j]

            model = Ridge(
                alpha=opt["alpha"], solver="svd"
            )

            model.fit(
                X_fit[sel],
                Z_fit[sel, j],
            )

            models.append(model)

        def predict(T):

            X = scale(D.log_input(T))

            if pca is not None:
                X = pca.transform(X)

            Z_pred = np.column_stack([
                model.predict(X)
                for model in models
            ])

            return D.to_physical(
                Z_pred, scaling
            )

        return predict, dict(
            n_params=0,
            epochs_trained=0,
            best_epoch=0,
            best_val_loss=0.0,
            train_time_s=time.time() - start,
        )

    return train_fn


# --------------------------------------------------
# 3. Select the training function
# --------------------------------------------------

def get_train_fn(family, opt):

    if family == "mean":
        return train_mean

    if family in ["ridge", "pca_ridge"]:

        return make_ridge_train_fn(
            family, opt
        )

    # Reuse existing kNN and ensemble models.

    return B.make_train_fn(family, opt)


# --------------------------------------------------
# 4. Construct experiment configurations
# --------------------------------------------------

def make_configs(families):

    configurations = []

    for family in families:

        views = (
            VIEWS[:1]
            if family == "mean"
            else VIEWS
        )

        for lo, hi in views:

            for opt in OPTIONS[family]:

                cfg = dict(
                    opt,
                    lo=lo,
                    hi=hi,
                    bin=1,
                    seed=SEED,
                    n_noise=N_NOISE,
                    n_replicas=N_REPLICAS,
                )

                configurations.append(
                    (family, opt, cfg)
                )

    return configurations


# --------------------------------------------------
# 5. Run one grouped CV fit
# --------------------------------------------------

def run_fit(
    family, opt, cfg, fold,
    ds, splits, results_dir,
):

    part = splits["cv"][fold]

    name = E.experiment_name(
        family,
        cfg,
        "grouped",
        part,
        ds,
    )

    job = Path(
        D.job_path(
            str(results_dir),
            name,
            "cv",
            fold,
        )
    )

    if job.exists():
        return False

    train_fn = get_train_fn(
        family, opt
    )

    info, scores, view, details = E.evaluate(
        cfg=cfg,
        kind="cv",
        fold=fold,
        ds=ds,
        splits=splits,
        train_fn=train_fn,
        model_seed=cfg["seed"],
        n_noise=cfg["n_noise"],
    )

    record = dict(
        family=family,
        name=name,
        stage="baseline_search",
        kind="cv",
        fold=fold,
        cfg=cfg,
        info=info,
        scores=scores,
        view=view,
        dataset_id=ds["id"],
        protocol="grouped",
    )

    E.save_evaluation(
        str(results_dir),
        record,
        details,
    )

    print(
        f"{family:10s} "
        f"{cfg['lo']:4g}-{cfg['hi']:5g} "
        f"{str(opt):35s} "
        f"fold={fold + 1} "
        f"RMSE={scores['mean_std_rmse']:.5f} "
        f"joint={scores['joint_success_pct']:.2f}% "
        f"time={info['train_time_s']:.2f}s",
        flush=True,
    )

    return True


# --------------------------------------------------
# 6. Main experiment
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "families",
        nargs="*",
    )

    parser.add_argument(
        "--quick",
        action="store_true",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    parser.add_argument(
        "--minutes",
        type=float,
        default=45,
    )

    args = parser.parse_args()

    families = (
        args.families
        or list(OPTIONS)
    )

    unknown = [
        f for f in families
        if f not in OPTIONS
    ]

    if unknown:
        raise ValueError(
            f"Unknown families: {unknown}"
        )

    configs = make_configs(families)

    results_dir = RESULTS
    n_folds = 5

    if args.quick:

        results_dir = Path(
            "baseline_results_v2_quick"
        )

        # One configuration per family,
        # using only the first CV fold.

        configs = [
            next(
                c for c in configs
                if c[0] == family
            )
            for family in families
        ]

        n_folds = 1

    print("\nGROUPED BASELINE EXPERIMENT")
    print("Configurations:", len(configs))
    print("CV folds:", n_folds)
    print("Total fits:", len(configs) * n_folds)
    print("Results:", results_dir)
    print("Final holdout excluded.")

    if args.dry_run:

        for family, opt, cfg in configs:

            print(
                family,
                opt,
                cfg["lo"],
                cfg["hi"],
            )

        return

    results_dir.mkdir(
        parents=True, exist_ok=True
    )

    ds = D.prepare()

    splits = S.make_splits(
        ds, protocol="grouped"
    )

    start = time.time()
    completed = 0

    for family, opt, cfg in configs:

        for fold in range(n_folds):

            elapsed = (
                time.time() - start
            ) / 60

            if elapsed >= args.minutes:

                print(
                    "\nTime budget reached."
                    "\nCompleted results saved."
                    "\nRepeat command to resume."
                )

                return

            completed += int(
                run_fit(
                    family, opt, cfg,
                    fold, ds, splits,
                    results_dir,
                )
            )

    elapsed = (
        time.time() - start
    ) / 60

    print(
        f"\nCompleted {completed} new fits "
        f"in {elapsed:.2f} min"
    )


if __name__ == "__main__":
    main()
