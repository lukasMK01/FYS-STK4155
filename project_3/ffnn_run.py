# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Implemented joint hyperparameter search, experiment configurations and resumable cross-validation jobs.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

"""
Budget-constrained FFNN hyperparameter optimisation.

Examples:

    python3 ffnn_run.py search --quick

    python3 ffnn_run.py search \
        --configs 30 --minutes 75

    python3 ffnn_run.py summary

    python3 ffnn_run.py refine \
        --minutes 50

    python3 ffnn_run.py confirm \
        --minutes 25

Final evaluation requires an explicitly selected
configuration and is not performed during searching.
"""

import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import ffnn_data as D
import ffnn_splits as S
import ffnn_evaluate as E
import ffnn_model as F


# --------------------------------------------------
# 1. Experimental constants
# --------------------------------------------------

BASE = dict(
    hidden_layers=2,
    units=128,
    architecture="uniform",
    activation="tanh",

    lr=3e-4,
    lr_schedule="constant",
    lr_patience=30,
    lr_factor=0.5,
    min_lr=1e-6,

    dropout=0.0,
    l2=1e-5,
    batch=64,

    epochs=1000,
    patience=150,

    seed=42,
    grad_clip=5.0,

    input_scaling="global",
    ice_weight=1.0,

    lo=D.OPEN_LO,
    hi=D.OPEN_HI,
    bin=1,

    n_noise=5,
)


SPACE = dict(
    hidden_layers=[2, 3, 4, 5, 6],
    units=[128, 256, 512],
    architecture=["uniform", "tapered"],
    activation=["relu", "leaky_relu", "tanh", "silu"],

    lr=[1e-4, 3e-4, 1e-3, 3e-3],
    l2=[0.0, 1e-6, 1e-5, 1e-4, 1e-3],
    dropout=[0.0, 0.05, 0.1, 0.2],
    batch=[32, 64, 128],

    lr_schedule=["constant", "adaptive"],
    input_scaling=["global", "channel"],
    ice_weight=[1.0, 2.0, 4.0],
)


# --------------------------------------------------
# 2. Configuration identification
# --------------------------------------------------

def config_id(cfg):

    # Training seed identifies a repetition,
    # not a different hyperparameter configuration.

    clean = {
        k: v for k, v in cfg.items()
        if k != "seed"
    }

    encoded = json.dumps(
        D.normalise_cfg(clean),
        sort_keys=True,
    ).encode()

    return hashlib.sha256(
        encoded
    ).hexdigest()[:12]


def unique_configs(configs):

    seen = set()
    output = []

    for cfg in configs:

        key = config_id(cfg)

        if key not in seen:

            seen.add(key)
            output.append(cfg)

    return output


# --------------------------------------------------
# 3. Joint search configurations
# --------------------------------------------------

def search_configs(n_configs):

    rng = np.random.default_rng(2026)

    # Explicit reference configurations.

    references = [

        {},

        dict(
            hidden_layers=2,
            units=256,
            activation="relu",
            lr=1e-3,
        ),

        dict(
            hidden_layers=3,
            units=256,
            activation="tanh",
        ),

        dict(
            hidden_layers=4,
            units=512,
            architecture="tapered",
            activation="silu",
            lr_schedule="adaptive",
        ),

        dict(
            hidden_layers=5,
            units=256,
            activation="relu",
            lr_schedule="adaptive",
        ),

        dict(
            hidden_layers=4,
            units=512,
            activation="silu",
            lr_schedule="adaptive",
        ),

        dict(
            lr_schedule="adaptive",
        ),

        dict(
            ice_weight=2.0,
        ),

        dict(
            ice_weight=4.0,
        ),
    ]

    configs = [
        dict(BASE, **options)
        for options in references
    ]

    while len(unique_configs(configs)) < n_configs:

        options = {}

        for key, values in SPACE.items():

            index = int(
                rng.integers(len(values))
            )

            options[key] = values[index]

        configs.append(
            dict(BASE, **options)
        )

    return unique_configs(configs)[:n_configs]


# --------------------------------------------------
# 4. Load completed experiments
# --------------------------------------------------

def load_records(results_dir):

    records = []

    job_dir = results_dir / "jobs"

    for path in sorted(job_dir.glob("*.json")):

        with open(path) as f:

            record = json.load(f)

        if record.get("family") != "ffnn_v2":

            continue

        records.append(record)

    return records


def summarise(results_dir, n_folds=5):

    records = load_records(results_dir)

    grouped = {}

    for record in records:

        if record["kind"] != "cv":

            continue

        cfg = record["cfg"]

        key = config_id(cfg)

        grouped.setdefault(key, []).append(record)

    rows = []

    for key, jobs in grouped.items():

        by_seed = {}

        for job in jobs:

            seed = int(job["cfg"]["seed"])

            by_seed.setdefault(seed, {})[
                int(job["fold"])
            ] = job

        # Only complete five-fold repetitions
        # contribute to model rankings.

        complete = {
            seed: folds
            for seed, folds in by_seed.items()
            if set(folds) == set(range(n_folds))
        }

        if not complete:

            continue

        seed_means = []
        fold_scores = []
        joint_scores = []
        training_times = []
        best_epochs = []
        cap_hits = []

        for seed, folds in complete.items():

            values = []

            for k in range(n_folds):

                job = folds[k]

                score = job["scores"][
                    "mean_std_rmse"
                ]

                values.append(score)
                fold_scores.append(score)

                joint_scores.append(
                    job["scores"]["joint_success_pct"]
                )

                training_times.append(
                    job["info"]["train_time_s"]
                )

                best_epochs.append(
                    job["info"]["best_epoch"]
                )

                cap_hits.append(
                    job["info"]["epochs_trained"]
                    >= job["cfg"]["epochs"]
                )

            seed_means.append(np.mean(values))

        cfg = jobs[0]["cfg"]

        row = dict(
            config_id=key,
            n_seeds=len(complete),
            n_fits=len(fold_scores),

            mean_std_rmse=float(
                np.mean(seed_means)
            ),

            fold_rmse_sd=float(
                np.std(
                    fold_scores,
                    ddof=1,
                )
            ) if len(fold_scores) > 1 else 0.0,

            seed_mean_sd=float(
                np.std(
                    seed_means,
                    ddof=1,
                )
            ) if len(seed_means) > 1 else np.nan,

            joint_success_pct=float(
                np.mean(joint_scores)
            ),

            mean_train_time_s=float(
                np.mean(training_times)
            ),

            mean_best_epoch=float(
                np.mean(best_epochs)
            ),

            epoch_cap_hits=int(
                np.sum(cap_hits)
            ),

            n_params=jobs[0]["info"]["n_params"],

            cfg=cfg,
        )

        rows.append(row)

    return sorted(
        rows,
        key=lambda row: row["mean_std_rmse"],
    )


def print_summary(results_dir, n_folds=5):

    rows = summarise(results_dir, n_folds)

    if not rows:

        print("No complete CV configurations yet.")
        return rows

    table = pd.DataFrame(rows)

    table.to_csv(
        results_dir / "summary.csv",
        index=False,
    )

    columns = [
        "config_id",
        "n_seeds",
        "mean_std_rmse",
        "fold_rmse_sd",
        "seed_mean_sd",
        "joint_success_pct",
        "n_params",
        "mean_best_epoch",
        "epoch_cap_hits",
        "mean_train_time_s",
    ]

    print("\nCOMPLETE CV CONFIGURATIONS")

    print(
        table[columns].head(20).to_string(
            index=False
        )
    )

    print("\nLeading configuration:")

    print(
        json.dumps(
            rows[0]["cfg"],
            indent=2,
        )
    )

    return rows


# --------------------------------------------------
# 5. Local factorial refinement
# --------------------------------------------------

def refinement_configs(best):

    # Simultaneously investigate learning rate,
    # L2 regularisation and dropout.

    lr = float(best["lr"])
    l2 = float(best["l2"])
    dropout = float(best["dropout"])

    lr_values = [
        lr / 3,
        lr,
        lr * 3,
    ]

    if l2 == 0:

        l2_values = [0, 1e-6, 1e-5]

    else:

        l2_values = [
            l2 / 10,
            l2,
            l2 * 10,
        ]

    if dropout == 0:

        dropout_values = [0, 0.05, 0.1]

    elif dropout >= 0.2:

        dropout_values = [0.1, 0.2, 0.3]

    else:

        dropout_values = [
            max(0, dropout - 0.05),
            dropout,
            dropout + 0.05,
        ]

    configs = []

    for a, b, c in itertools.product(
        lr_values,
        l2_values,
        dropout_values,
    ):

        configs.append(
            dict(
                best,
                lr=a,
                l2=b,
                dropout=c,
                seed=42,
            )
        )

    # Evaluate the central reference first.

    return unique_configs(
        [dict(best, seed=42)] + configs
    )


# --------------------------------------------------
# 6. Train one configuration on one fold
# --------------------------------------------------

def run_fit(
    cfg,
    fold,
    ds,
    splits,
    results_dir,
    stage,
):

    part = splits["cv"][fold]

    name = E.experiment_name(
        "ffnn_v2",
        cfg,
        "grouped",
        part,
        ds,
    )

    path = Path(
        D.job_path(
            str(results_dir),
            name,
            "cv",
            fold,
        )
    )

    if path.exists():

        return False

    t0 = time.perf_counter()

    info, scores, view, details = E.evaluate(
        cfg=cfg,
        kind="cv",
        fold=fold,
        ds=ds,
        splits=splits,
        train_fn=F.train_ffnn,
        model_seed=int(cfg["seed"]),
        n_noise=int(cfg["n_noise"]),
    )

    record = dict(
        family="ffnn_v2",
        name=name,
        stage=stage,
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

    elapsed = time.perf_counter() - t0

    print(
        f"{config_id(cfg)} "
        f"seed={cfg['seed']} "
        f"fold={fold + 1} "
        f"RMSE={scores['mean_std_rmse']:.5f} "
        f"joint={scores['joint_success_pct']:.2f}% "
        f"epochs={info['epochs_trained']} "
        f"best={info['best_epoch']} "
        f"time={elapsed:.1f}s",
        flush=True,
    )

    return True


# --------------------------------------------------
# 7. Budget-constrained experiment execution
# --------------------------------------------------

def execute(
    configs,
    seeds,
    ds,
    splits,
    results_dir,
    stage,
    minutes,
    n_folds,
):

    start = time.perf_counter()
    budget = minutes * 60

    completed = 0

    for i, base in enumerate(configs):

        print(
            f"\nConfiguration {i + 1}/{len(configs)}",
            flush=True,
        )

        print(
            json.dumps(base, sort_keys=True),
            flush=True,
        )

        for seed in seeds:

            cfg = dict(base, seed=seed)

            for fold in range(n_folds):

                elapsed = (
                    time.perf_counter() - start
                )

                if elapsed >= budget:

                    print(
                        "\nTime budget reached. "
                        "Completed jobs are saved."
                    )

                    print_summary(
                        results_dir,
                        n_folds,
                    )

                    return

                ran = run_fit(
                    cfg,
                    fold,
                    ds,
                    splits,
                    results_dir,
                    stage,
                )

                completed += int(ran)

        elapsed = time.perf_counter() - start

        print(
            f"Elapsed: {elapsed / 60:.2f} min; "
            f"remaining: "
            f"{max(0, budget - elapsed) / 60:.2f} min",
            flush=True,
        )

    print(
        f"\nCompleted {completed} new fits "
        f"in {(time.perf_counter() - start) / 60:.2f} min"
    )

    print_summary(results_dir, n_folds)


# --------------------------------------------------
# 8. Main command-line interface
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "stage",
        choices=[
            "search",
            "refine",
            "confirm",
            "summary",
        ],
    )

    parser.add_argument(
        "--configs",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--minutes",
        type=float,
        default=75,
    )

    parser.add_argument(
        "--quick",
        action="store_true",
    )

    args = parser.parse_args()

    results_dir = Path(
        "ffnn_results_v2_quick"
        if args.quick
        else "ffnn_results_v2"
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    n_folds = 2 if args.quick else 5

    if args.stage == "summary":

        print_summary(results_dir, n_folds)
        return

    ds = D.prepare()

    splits = S.make_splits(
        ds,
        protocol="grouped",
    )

    if args.stage == "search":

        configs = search_configs(
            args.configs
        )

        seeds = [42]

    elif args.stage == "refine":

        # Freeze the refinement centre so resuming
        # does not change the experiment.

        centre_path = (
            results_dir / "refinement_centre.json"
        )

        if centre_path.exists():

            with open(centre_path) as f:

                best = json.load(f)

        else:

            rows = summarise(
                results_dir,
                n_folds,
            )

            if not rows:

                raise SystemExit(
                    "Complete the search first."
                )

            best = rows[0]["cfg"]

            with open(centre_path, "w") as f:

                json.dump(best, f, indent=2)

        configs = refinement_configs(best)

        seeds = [42]

    else:

        # Freeze the confirmation shortlist.

        shortlist_path = (
            results_dir / "confirmation_shortlist.json"
        )

        if shortlist_path.exists():

            with open(shortlist_path) as f:

                configs = json.load(f)

        else:

            rows = summarise(
                results_dir,
                n_folds,
            )

            if len(rows) < 3:

                raise SystemExit(
                    "Need at least three complete "
                    "configurations."
                )

            configs = [
                row["cfg"]
                for row in rows[:3]
            ]

            with open(shortlist_path, "w") as f:

                json.dump(
                    configs,
                    f,
                    indent=2,
                )

        seeds = [43, 44, 45]

    if args.quick:

        configs = [
            dict(
                cfg,
                epochs=3,
                patience=3,
            )
            for cfg in configs[:2]
        ]

        seeds = seeds[:1]

    execute(
        configs=configs,
        seeds=seeds,
        ds=ds,
        splits=splits,
        results_dir=results_dir,
        stage=args.stage,
        minutes=args.minutes,
        n_folds=n_folds,
    )


if __name__ == "__main__":

    main()
