# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Implemented frozen final configurations, held-out evaluation and reproducibility checks.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

"""
Final grouped holdout evaluation.

Frozen FFNN and classical baseline configurations.
No hyperparameter optimisation.
"""

import argparse
import json
import time
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

import ffnn_data as D
import ffnn_splits as S
import ffnn_evaluate as E

import ffnn_model as F
import ffnn_baselines as B


RESULTS = Path("final_results_v2")
DESIGN_PATH = RESULTS / "frozen_design.json"

FFNN_DESIGN = Path(
    "ffnn_results_v2/finalist_design.json"
)

BASELINE_DESIGN = Path(
    "baseline_results_v2/analysis/"
    "candidate_baselines.json"
)

SEEDS = [42, 43, 44, 45, 46]

EXPECTED_BASELINES = {
    "ridge": "736ffc67158c",
    "gbm": "917d7369df7c",
    "rf": "8bc4c59e046c",
    "pca_ridge": "d11909b7647c",
    "knn": "a94059a72889",
    "mean": "758c62d191a4",
}


# -------------------------------------------------
# 1. Freeze the selected configurations
# -------------------------------------------------

def freeze_design(ds, splits):

    ffnn_design = json.loads(
        FFNN_DESIGN.read_text()
    )

    ffnn_cfg = ffnn_design["finalists"][
        "A_reduced_equal"
    ]

    from ffnn_run import config_id

    assert config_id(ffnn_cfg) == "943cf652aad4"

    baselines = json.loads(
        BASELINE_DESIGN.read_text()
    )

    assert len(baselines) == 6

    actual = {
        item["family"]: item["config_id"]
        for item in baselines
    }

    assert actual == EXPECTED_BASELINES

    part = splits["classic"]

    assert len(splits["test"]) == 316
    assert len(splits["pool"]) == 1231

    assert np.array_equal(
        np.sort(part["held"]),
        np.sort(splits["test"]),
    )

    S.check_partition(
        part, splits["groups"]
    )

    noise_hash = hashlib.sha256(
        Path(D.NOISE_CSV).read_bytes()
    ).hexdigest()

    design = {
        "dataset_id": ds["id"],
        "noise_sha256": noise_hash,
        "protocol": "grouped",
        "split_id": E.split_id(part),
        "ffnn_config_id": "943cf652aad4",
        "ffnn_cfg": ffnn_cfg,
        "ffnn_seeds": SEEDS,
        "baselines": baselines,
        "n_noise": 5,
        "n_train": len(part["train"]),
        "n_val": len(part["val"]),
        "n_held": len(part["held"]),
    }

    RESULTS.mkdir(
        parents=True, exist_ok=True
    )

    if DESIGN_PATH.exists():

        previous = json.loads(
            DESIGN_PATH.read_text()
        )

        if previous != design:

            raise RuntimeError(
                "Frozen design has changed. "
                "Do not overwrite final settings."
            )

    else:

        DESIGN_PATH.write_text(
            json.dumps(design, indent=2)
        )

    return design


# -------------------------------------------------
# 2. Construct the final jobs
# -------------------------------------------------

def make_jobs(design):

    jobs = []

    for seed in design["ffnn_seeds"]:

        cfg = dict(
            design["ffnn_cfg"],
            seed=seed,
            n_noise=design["n_noise"],
        )

        jobs.append(
            ("ffnn_v2", cfg, F.train_ffnn)
        )

    for item in design["baselines"]:

        family = item["family"]

        cfg = dict(
            item["cfg"],
            seed=42,
            n_noise=design["n_noise"],
        )

        train_fn = B.get_train_fn(
            family, cfg
        )

        jobs.append(
            (family, cfg, train_fn)
        )

    return jobs


# -------------------------------------------------
# 3. Evaluate one frozen configuration
# -------------------------------------------------

def run_job(
    family, cfg, train_fn, ds, splits
):

    part = splits["classic"]

    name = E.experiment_name(
        family,
        cfg,
        "grouped",
        part,
        ds,
    )

    job_path = Path(
        D.job_path(
            str(RESULTS),
            name,
            "classic",
            0,
        )
    )

    if job_path.exists():

        print(
            f"Already completed: "
            f"{family}, seed={cfg['seed']}"
        )

        return

    info, scores, view, details = E.evaluate(
        cfg=cfg,
        kind="classic",
        fold=0,
        ds=ds,
        splits=splits,
        train_fn=train_fn,
        model_seed=cfg["seed"],
        n_noise=cfg["n_noise"],
    )

    record = dict(
        family=family,
        name=name,
        stage="final_holdout",
        kind="classic",
        fold=0,
        cfg=cfg,
        info=info,
        scores=scores,
        view=view,
        dataset_id=ds["id"],
        protocol="grouped",
    )

    E.save_evaluation(
        str(RESULTS),
        record,
        details,
    )

    print(
        f"{family:12s} "
        f"seed={cfg['seed']} "
        f"RMSE={scores['mean_std_rmse']:.6f} "
        f"joint={scores['joint_success_pct']:.2f}% "
        f"time={info['train_time_s']:.2f}s",
        flush=True,
    )


# -------------------------------------------------
# 4. Summarise final holdout performance
# -------------------------------------------------

def summarise(jobs, ds, splits):

    rows = []

    for family, cfg, _ in jobs:

        name = E.experiment_name(
            family,
            cfg,
            "grouped",
            splits["classic"],
            ds,
        )

        path = Path(
            D.job_path(
                str(RESULTS),
                name,
                "classic",
                0,
            )
        )

        if not path.exists():
            raise RuntimeError(
                f"Missing final result: {name}"
            )

        record = json.loads(
            path.read_text()
        )

        rows.append(dict(
            family=family,
            seed=cfg["seed"],
            train_time_s=record["info"][
                "train_time_s"
            ],
            **record["scores"],
        ))

    df = pd.DataFrame(rows)

    df.to_csv(
        RESULTS / "individual_holdout_fits.csv",
        index=False,
    )

    metrics = [
        "mean_std_rmse",
        "joint_success_pct",
        "std_rmse_reff_liq",
        "std_rmse_reff_ice",
        "std_rmse_tau_total",
        "std_rmse_f_ice",
        "train_time_s",
    ]

    summary = df.groupby("family")[
        metrics
    ].mean()

    summary["n_seeds"] = (
        df.groupby("family").size()
    )

    summary["seed_rmse_sd"] = (
        df.groupby("family")[
            "mean_std_rmse"
        ].std(ddof=1)
    )

    summary = summary.sort_values(
        "mean_std_rmse"
    )

    summary.to_csv(
        RESULTS / "holdout_summary.csv"
    )

    print("\nINDIVIDUAL HOLDOUT FITS")
    print(df.to_string(index=False))

    print("\nFINAL GROUPED HOLDOUT SUMMARY")
    print(summary.to_string())

    print("\nResults saved to:", RESULTS)


# -------------------------------------------------
# 5. Main
# -------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    ds = D.prepare()

    splits = S.make_splits(
        ds, protocol="grouped"
    )

    design = freeze_design(ds, splits)
    jobs = make_jobs(design)

    print("\nFINAL GROUPED HOLDOUT DESIGN")

    print("Dataset:", design["dataset_id"])
    print("Split:", design["split_id"])
    print("Training:", design["n_train"])
    print("Validation:", design["n_val"])
    print("Holdout:", design["n_held"])
    print("Number of fits:", len(jobs))
    print("Noise realisations:", design["n_noise"])

    print("\nFROZEN JOBS")

    for family, cfg, _ in jobs:

        print(
            family,
            "seed =", cfg["seed"],
            "view =", (cfg["lo"], cfg["hi"]),
        )

    if args.dry_run:

        print(
            "\nDesign frozen. "
            "No models trained or scored."
        )

        return

    start = time.time()

    for family, cfg, train_fn in jobs:

        run_job(
            family, cfg, train_fn,
            ds, splits,
        )

    summarise(jobs, ds, splits)

    print(
        f"\nElapsed time: "
        f"{(time.time() - start) / 60:.2f} min"
    )


if __name__ == "__main__":
    main()
