# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Implemented extended convergence and learning-rate experiments.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

"""
Targeted optimisation following the joint FFNN search.

Stages:
    convergence
    regularisation

All experiments use grouped five-fold CV.
No final held-out test data are evaluated.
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

REFERENCE_IDS = [
    "d6f1ca1f5962",
    "aa222a7d1ad7",
]

LEARNING_RATES = [
    5e-5,
    1e-4,
    2e-4,
]

MAX_EPOCHS = 2000
PATIENCE = 200


# --------------------------------------------------
# 1. Recover the two original leading configurations
# --------------------------------------------------

def load_references():

    rows = summarise(RESULTS, n_folds=5)

    lookup = {
        row["config_id"]: row["cfg"]
        for row in rows
    }

    references = []

    for cid in REFERENCE_IDS:

        if cid not in lookup:
            raise RuntimeError(
                f"Missing reference configuration: {cid}"
            )

        references.append(dict(lookup[cid]))

    return references


# --------------------------------------------------
# 2. Extended convergence experiment
# --------------------------------------------------

def convergence_configs(references):

    configs = []

    for reference in references:

        for lr in LEARNING_RATES:

            cfg = dict(
                reference,
                lr=lr,
                epochs=MAX_EPOCHS,
                patience=PATIENCE,
                seed=42,
            )

            configs.append(cfg)

    return unique_configs(configs)


# --------------------------------------------------
# 3. Select the best extended configuration
#    within each reference architecture
# --------------------------------------------------

def select_extended_centres(references):

    rows = summarise(RESULTS, n_folds=5)

    lookup = {
        row["config_id"]: row
        for row in rows
    }

    centres = []

    for reference in references:

        candidates = convergence_configs(
            [reference]
        )

        available = []

        for cfg in candidates:

            cid = config_id(cfg)

            if cid not in lookup:
                raise RuntimeError(
                    "Complete all convergence "
                    "configurations before refinement."
                )

            available.append(lookup[cid])

        best = min(
            available,
            key=lambda row: row["mean_std_rmse"],
        )

        centres.append(dict(best["cfg"]))

        print(
            "\nSelected extended centre:",
            best["config_id"],
        )

        print(
            "Mean RMSE:",
            best["mean_std_rmse"],
        )

        print(
            json.dumps(best["cfg"], indent=2)
        )

    return centres


# --------------------------------------------------
# 4. Controlled regularisation experiment
# --------------------------------------------------

def regularisation_configs(centres):

    configs = []

    for centre in centres:

        l2 = float(centre["l2"])
        dropout = float(centre["dropout"])

        if l2 == 0:

            l2_values = [
                0.0,
                1e-6,
                1e-5,
            ]

        else:

            l2_values = [
                l2 / 10,
                l2,
                l2 * 10,
            ]

        if dropout == 0:

            dropout_values = [
                0.0,
                0.05,
                0.1,
            ]

        else:

            dropout_values = [
                max(0.0, dropout - 0.05),
                dropout,
                min(0.5, dropout + 0.05),
            ]

        # Preserve the central reference exactly.

        configs.append(dict(centre))

        for a, b in itertools.product(
            l2_values,
            dropout_values,
        ):

            configs.append(
                dict(
                    centre,
                    l2=a,
                    dropout=b,
                    seed=42,
                )
            )

    return unique_configs(configs)


# --------------------------------------------------
# 5. Main experiment
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "stage",
        choices=[
            "convergence",
            "regularisation",
        ],
    )

    parser.add_argument(
        "--minutes",
        type=float,
        default=45,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    references = load_references()

    if args.stage == "convergence":

        configs = convergence_configs(
            references
        )

    else:

        centre_path = (
            RESULTS / "extended_centres.json"
        )

        if centre_path.exists():

            with open(centre_path) as f:

                centres = json.load(f)

        else:

            centres = select_extended_centres(
                references
            )

            if not args.dry_run:

                with open(centre_path, "w") as f:

                    json.dump(
                        centres,
                        f,
                        indent=2,
                    )

        configs = regularisation_configs(
            centres
        )

    print("\nEXPERIMENT:", args.stage)

    print("Configurations:", len(configs))

    print(
        "Maximum model fits:",
        len(configs) * 5,
    )

    print("Epoch cap:", MAX_EPOCHS)
    print("Patience:", PATIENCE)

    for i, cfg in enumerate(configs):

        print(
            f"\nConfiguration {i + 1}: "
            f"{config_id(cfg)}"
        )

        print(
            json.dumps(cfg, indent=2)
        )

    if args.dry_run:

        print(
            "\nDry run complete. "
            "No models trained."
        )

        return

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
        stage=args.stage,
        minutes=args.minutes,
        n_folds=5,
    )


if __name__ == "__main__":

    main()
