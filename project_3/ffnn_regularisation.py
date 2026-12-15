# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Implemented factorial dropout and L2 regularisation experiments.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

"""
Controlled L2 and dropout factorial experiment.

4 L2 values x 4 dropout values x 5 grouped CV folds.

Uses the extended leading FFNN configuration.
No final test data are evaluated.
"""

import argparse
import itertools
import json
from pathlib import Path

import ffnn_data as D
import ffnn_splits as S

from ffnn_run import (
    config_id,
    summarise,
    execute,
    unique_configs,
)


RESULTS = Path("ffnn_results_v2")

REFERENCE_ID = "bd9b3b9e113d"

L2_VALUES = [
    0.0,
    1e-4,
    1e-3,
    1e-2,
]

DROPOUT_VALUES = [
    0.0,
    0.05,
    0.10,
    0.20,
]


# --------------------------------------------------
# 1. Recover the extended leading configuration
# --------------------------------------------------

def load_reference():

    rows = summarise(
        RESULTS,
        n_folds=5,
    )

    for row in rows:

        if row["config_id"] == REFERENCE_ID:

            return dict(row["cfg"])

    raise RuntimeError(
        "Extended reference configuration not found."
    )


# --------------------------------------------------
# 2. Construct the factorial grid
# --------------------------------------------------

def make_configs(reference):

    configs = [dict(reference)]

    for l2, dropout in itertools.product(
        L2_VALUES,
        DROPOUT_VALUES,
    ):

        cfg = dict(
            reference,
            l2=l2,
            dropout=dropout,
            seed=42,
        )

        configs.append(cfg)

    return unique_configs(configs)


# --------------------------------------------------
# 3. Main experiment
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--minutes",
        type=float,
        default=35,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    reference = load_reference()

    configs = make_configs(reference)

    assert len(configs) == 16

    print("\nREGULARISATION FACTORIAL EXPERIMENT")

    print("Reference:", REFERENCE_ID)
    print("Configurations:", len(configs))
    print("Total CV fits:", len(configs) * 5)

    for i, cfg in enumerate(configs):

        print(
            f"{i + 1:2d}. "
            f"{config_id(cfg)} "
            f"L2={cfg['l2']:.6g} "
            f"dropout={cfg['dropout']:.2f}"
        )

    if args.dry_run:

        print("\nDry run complete.")
        return

    # Save the exact experimental design.

    with open(
        RESULTS / "regularisation_design.json",
        "w",
    ) as f:

        json.dump(
            configs,
            f,
            indent=2,
        )

    ds = D.prepare()

    splits = S.make_splits(
        ds,
        protocol="grouped",
    )

    execute(
        configs=configs,
        seeds=[42],
        ds=ds,
        splits=splits,
        results_dir=RESULTS,
        stage="regularisation_factorial",
        minutes=args.minutes,
        n_folds=5,
    )


if __name__ == "__main__":

    main()
