# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Implemented repeated evaluation of finalist configurations across five folds and five random seeds.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

"""
Final repeated-seed confirmation.

Four frozen finalist configurations.
Five grouped CV folds.
Five training seeds.

No final holdout evaluation.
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
)

RESULTS = Path("ffnn_results_v2")

FINALISTS = {
    "A_reduced_equal": "943cf652aad4",
    "B_reduced_weighted": "734ee0b0be83",
    "C_full_spectrum": "877c4cc67796",
    "D_large_network": "7f83f97dbb72",
}

SEEDS = [42, 43, 44, 45, 46]


def load_finalists():

    rows = summarise(RESULTS, n_folds=5)

    lookup = {
        row["config_id"]: row["cfg"]
        for row in rows
    }

    finalists = {}

    for label, cid in FINALISTS.items():

        if cid not in lookup:
            raise RuntimeError(
                f"Missing finalist: {cid}"
            )

        cfg = dict(lookup[cid], seed=42)

        assert config_id(cfg) == cid

        finalists[label] = cfg

    return finalists


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--minutes",
        type=float,
        default=65,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    finalists = load_finalists()

    print("\nFINALIST CONFIRMATION")
    print("Finalists:", len(finalists))
    print("Seeds:", SEEDS)
    print("CV folds: 5")
    print("Total required fits:", 100)
    print("Expected new fits:", 80)

    for label, cfg in finalists.items():

        print("\n", label)
        print("Config ID:", config_id(cfg))
        print(json.dumps(cfg, indent=2))

    if args.dry_run:
        return

    design = {
        "finalists": finalists,
        "seeds": SEEDS,
        "n_folds": 5,
    }

    design_path = RESULTS / "finalist_design.json"

    if design_path.exists():

        with open(design_path) as f:
            previous = json.load(f)

        if previous != design:
            raise RuntimeError(
                "Existing finalist design differs."
            )

    else:

        with open(design_path, "w") as f:
            json.dump(design, f, indent=2)

    ds = D.prepare()

    splits = S.make_splits(
        ds, protocol="grouped"
    )

    execute(
        configs=list(finalists.values()),
        seeds=SEEDS,
        ds=ds,
        splits=splits,
        results_dir=RESULTS,
        stage="finalist_confirmation",
        minutes=args.minutes,
        n_folds=5,
    )


if __name__ == "__main__":
    main()
