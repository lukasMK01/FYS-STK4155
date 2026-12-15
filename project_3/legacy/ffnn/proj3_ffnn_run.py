# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Assisted with development, adaptation and debugging of preliminary FFNN experiments.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# Status  : Historical script; not part of the final pipeline.
# ===========================================================================


"""
newproj3_ffnn_run.py
=================
Staged FFNN hyperparameter search using the same evaluation framework
as the CNN in proj3_run.py.

Stages:
    A       architecture: depth x width x activation
    B       dropout x L2 x learning rate
    C       wavelength ranges and spectral binning
    final   three-seed evaluation of the selected model

Usage:
    python proj3_ffnn_run.py A
    python proj3_ffnn_analyse.py A

    python proj3_ffnn_run.py B
    python proj3_ffnn_analyse.py B

    python proj3_ffnn_run.py C
    python proj3_ffnn_analyse.py C

    python proj3_ffnn_run.py final

Supports:
    --quick
    --list
    --part 1/4
"""

import argparse
import itertools
import csv
import json
import os
import time

import proj3_data as D
import proj3_run as R
from proj3_ffnn import train_ffnn


# ------------------------------------------------------------
# 1. BASE CONFIGURATION
# ------------------------------------------------------------

BASE = dict(
    hidden_layers=3,
    units=256,
    activation="relu",

    dropout=0.0,
    l2=1e-5,

    lr=1e-3,
    batch=64,

    epochs=1000,
    patience=60,

    seed=42,
    grad_clip=5.0,

    lo=D.OPEN_LO,
    hi=D.OPEN_HI,
    bin=1,
)


# ------------------------------------------------------------
# 2. SEARCH STAGES
# ------------------------------------------------------------

STAGES = dict(

    # Stage A: network architecture.
    A=dict(
        hidden_layers=[2, 3, 4, 5],
        units=[128, 256, 512],
        activation=["relu", "tanh"],
    ),

    # Stage B: training and regularisation.
    B=dict(
        dropout=[0.0, 0.2, 0.4],
        l2=[0.0, 1e-5, 1e-4],
        lr=[3e-4, 1e-3, 3e-3],
    ),
)


WINNERS = {
    "B": ["A"],
    "C": ["A", "B"],
    "final": ["A", "B", "C"],
}

REQUIRED = {
    "B": ["A"],
    "C": ["A", "B"],
    "final": ["A", "B", "C"],
}


# ------------------------------------------------------------
# 3. SPECTRAL SEARCH OPTIONS
# ------------------------------------------------------------

LOWER = [
    D.OPEN_LO,
    700,
    970,
    1500
]

UPPER = [
    970,
    1300,
    1700,
    2000,
    D.OPEN_HI
]

MIN_WIDTH_NM = 150

RANGE_SETS = [
    (D.OPEN_LO, D.OPEN_HI),
    (D.OPEN_LO, 1700),
    (D.OPEN_LO, 970),
    (970, D.OPEN_HI),
]

BINS = [1, 2, 4, 8, 16]

FINAL_SEEDS = 3


# ------------------------------------------------------------
# 4. PATHS AND PREVIOUS WINNERS
# ------------------------------------------------------------

def best_path(results_dir, stage):

    return os.path.join(
        results_dir,
        f"best_{stage}.json"
    )


def get_base(stage, quick=False):

    results_dir = D.results_dir(quick)

    base = dict(BASE)

    for previous in WINNERS.get(stage, []):

        path = best_path(results_dir, previous)

        if os.path.exists(path):

            with open(path) as f:
                base.update(json.load(f))

        elif previous in REQUIRED.get(stage, []) and not quick:

            raise SystemExit(
                f"\nMissing {path}.\n"
                f"Run and analyse the earlier stage first."
            )

        else:

            print(
                f"Note: {path} not found; "
                f"using default settings for now."
            )

    if quick:
        base.update(epochs=3, patience=3)

    return D.normalise_cfg(base)


# ------------------------------------------------------------
# 5. CREATE CONFIGURATIONS
# ------------------------------------------------------------

def stage_configs(stage, base):

    if stage in STAGES:

        options = STAGES[stage]

        combinations = [
            dict(zip(options, values))
            for values in itertools.product(*options.values())
        ]

    elif stage == "C":

        ranges = {
            (lo, hi, 1)
            for lo in LOWER
            for hi in UPPER
            if hi - lo >= MIN_WIDTH_NM
        }

        ranges |= {
            (lo, hi, b)
            for lo, hi in RANGE_SETS
            for b in BINS
        }

        combinations = [
            dict(lo=lo, hi=hi, bin=b)
            for lo, hi, b in sorted(ranges)
        ]

    elif stage == "final":

        combinations = [{}]

    else:
        raise ValueError(f"Unknown stage: {stage}")

    return [
        D.normalise_cfg({**base, **combination})
        for combination in combinations
    ]


# ------------------------------------------------------------
# 6. CREATE JOB LIST
# ------------------------------------------------------------

def make_jobs(stage, base, quick):

    configs = stage_configs(stage, base)

    if quick:
        configs = configs[::max(1, len(configs) // 3)][:3]

    jobs = []

    if stage == "final":

        for cfg in configs:

            jobs += [
                (cfg, "classic", seed)
                for seed in range(FINAL_SEEDS)
            ]

    else:

        n_cv = 2 if quick else D.N_FOLDS

        for cfg in configs:

            jobs += [
                (cfg, "cv", fold)
                for fold in range(n_cv)
            ]

    return jobs


# ------------------------------------------------------------
# 7. SAVE ADDITIONAL CSV RESULTS
# ------------------------------------------------------------

def append_csv(results_dir, stage, record):

    path = os.path.join(
        results_dir,
        f"stage_{stage}_results.csv"
    )

    exists = os.path.exists(path)

    with open(path, "a", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(record.keys())
        )

        if not exists:
            writer.writeheader()

        writer.writerow(record)


# ------------------------------------------------------------
# 8. MAIN
# ------------------------------------------------------------

def main(argv=None):

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "stage",
        choices=["A", "B", "C", "final"]
    )

    parser.add_argument(
        "--quick",
        action="store_true"
    )

    parser.add_argument(
        "--list",
        action="store_true"
    )

    parser.add_argument(
        "--part",
        default="1/1"
    )

    args = parser.parse_args(argv)

    results_dir = D.results_dir(args.quick)

    os.makedirs(
        os.path.join(results_dir, "jobs"),
        exist_ok=True
    )

    base = get_base(args.stage, args.quick)

    i_part, n_part = (
        int(x) for x in args.part.split("/")
    )

    if n_part < 1 or not 1 <= i_part <= n_part:
        raise SystemExit("--part must look like 1/4, 2/4, etc.")

    jobs = make_jobs(
        args.stage,
        base,
        args.quick
    )

    jobs = jobs[i_part - 1::n_part]

    def done(job):

        cfg, kind, k = job

        name = D.config_name("ffnn", cfg)

        return os.path.exists(
            D.job_path(results_dir, name, kind, k)
        )

    todo = [
        job for job in jobs
        if not done(job)
    ]

    print("\n" + "=" * 70)
    print("PROJECT 3 — FFNN EXPERIMENT RUNNER")
    print("=" * 70)

    print("Stage:", args.stage)
    print("Results directory:", results_dir)
    print("Jobs in this part:", len(jobs))
    print("Already completed:", len(jobs) - len(todo))
    print("Remaining:", len(todo))

    if args.stage != "final":
        print("Maximum epochs:", base["epochs"])
        print("Early stopping patience:", base["patience"])

    if args.list or not todo:
        return

    # Prepare the same dataset and splits used by the CNN.
    ds = D.prepare()
    splits = D.make_splits(ds)

    start_time = time.time()

    for n, (cfg, kind, k) in enumerate(todo, start=1):

        name = D.config_name("ffnn", cfg)

        t0 = time.time()

        # Reuse the partner's exact evaluation function.
        info, scores, view = R.run_job(
            cfg,
            kind,
            k,
            ds,
            splits,
            train_ffnn
        )

        record = dict(
            family="ffnn",
            name=name,
            kind=kind,
            fold=k,
            cfg=cfg,
            info=info,
            scores=scores,
            view=view,
            dataset_id=ds["id"]
        )

        # Save in the same job format as the CNN.
        D.save_job(results_dir, record)

        # Also save a flat CSV for easy analysis.
        csv_record = dict(
            stage=args.stage,
            name=name,
            kind=kind,
            fold=k,
        )

        csv_record.update(cfg)
        csv_record.update(scores)
        csv_record.update(info)
        csv_record.update(view)

        append_csv(
            results_dir,
            args.stage,
            csv_record
        )

        elapsed = time.time() - t0

        eta = (
            (time.time() - start_time)
            / n
            * (len(todo) - n)
            / 3600
        )

        print(
            f"[{n}/{len(todo)}] "
            f"{name} {kind}{k}: "
            f"RMSE={scores['mean_std_rmse']:.4f}, "
            f"epochs={info['epochs_trained']}, "
            f"parameters={info['n_params']:,}, "
            f"time={elapsed:.1f}s, "
            f"ETA={eta:.2f}h",
            flush=True
        )

    print("\nStage finished.")
    print(
        "Total time:",
        round((time.time() - start_time) / 60, 2),
        "minutes"
    )


if __name__ == "__main__":
    main()
