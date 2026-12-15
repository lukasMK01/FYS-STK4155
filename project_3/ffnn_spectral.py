# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Implemented spectral range and binning experiments.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

"""
Controlled wavelength and spectral binning experiment.

Six spectral ranges x four binning factors.
Grouped five-fold CV only.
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
REFERENCE_ID = "347288baed90"

RANGES = [
    (0, 10000),
    (0, 970),
    (970, 10000),
    (0, 1700),
    (970, 1700),
    (1500, 10000),
]

BINS = [1, 2, 4, 8]


def load_reference():

    rows = summarise(RESULTS, n_folds=5)

    for row in rows:
        if row["config_id"] == REFERENCE_ID:
            return dict(row["cfg"])

    raise RuntimeError("Reference not found.")


def make_configs(reference):

    configs = []

    for (lo, hi), b in itertools.product(
        RANGES, BINS
    ):

        cfg = dict(
            reference,
            lo=lo,
            hi=hi,
            bin=b,
            epochs=3000,
            patience=200,
            seed=42,
        )

        configs.append(cfg)

    return unique_configs(configs)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--minutes", type=float, default=40
    )

    parser.add_argument(
        "--dry-run", action="store_true"
    )

    args = parser.parse_args()

    configs = make_configs(load_reference())

    assert len(configs) == 24

    print("\nSPECTRAL EXPERIMENT")
    print("Configurations:", len(configs))
    print("Total CV fits:", len(configs) * 5)

    for i, cfg in enumerate(configs):

        print(
            f"{i+1:2d}. {config_id(cfg)} "
            f"lo={cfg['lo']} "
            f"hi={cfg['hi']} "
            f"bin={cfg['bin']}"
        )

    if args.dry_run:
        return

    with open(
        RESULTS / "spectral_design.json", "w"
    ) as f:

        json.dump(configs, f, indent=2)

    ds = D.prepare()

    splits = S.make_splits(
        ds, protocol="grouped"
    )

    execute(
        configs=configs,
        seeds=[42],
        ds=ds,
        splits=splits,
        results_dir=RESULTS,
        stage="spectral_factorial",
        minutes=args.minutes,
        n_folds=5,
    )


if __name__ == "__main__":
    main()
