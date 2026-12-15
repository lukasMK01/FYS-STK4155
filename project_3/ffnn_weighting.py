# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Implemented experiments varying the ice-radius loss weight.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

"""
Controlled ice-radius loss-weighting experiment.

Four loss weights, five grouped CV folds.
All other hyperparameters are fixed.
"""

import argparse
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

WEIGHTS = [1.0, 2.0, 3.0, 4.0]


def load_reference(reference_id):

    rows = summarise(RESULTS, n_folds=5)

    for row in rows:
        if row["config_id"] == reference_id:
            return dict(row["cfg"])

    raise RuntimeError(
        f"Reference {reference_id} not found."
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--reference",
        required=True,
    )

    parser.add_argument(
        "--minutes",
        type=float,
        default=20,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    reference = load_reference(args.reference)

    configs = unique_configs([
        dict(
            reference,
            ice_weight=w,
            seed=42,
        )
        for w in WEIGHTS
    ])

    assert len(configs) == 4

    print("\nICE-LOSS WEIGHTING EXPERIMENT")
    print("Reference:", args.reference)
    print("Configurations:", len(configs))
    print("Total CV fits:", len(configs) * 5)

    for cfg in configs:

        print(
            f"{config_id(cfg)} "
            f"ice_weight={cfg['ice_weight']} "
            f"lo={cfg['lo']} "
            f"hi={cfg['hi']} "
            f"bin={cfg['bin']}"
        )

    if args.dry_run:
        return

    with open(
        RESULTS / "weighting_design.json", "w"
    ) as f:

        json.dump(configs, f, indent=2)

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
        stage="ice_loss_weighting",
        minutes=args.minutes,
        n_folds=5,
    )


if __name__ == "__main__":
    main()
