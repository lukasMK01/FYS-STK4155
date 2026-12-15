# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Implemented runtime benchmarking of candidate FFNN configurations.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

"""
Runtime benchmark and end-to-end verification
of the improved feedforward neural network.
"""

import time
import csv
import numpy as np

import ffnn_data as D
import ffnn_splits as S
import ffnn_evaluate as E
import ffnn_model as F


# --------------------------------------------------
# 1. Benchmark settings
# --------------------------------------------------

BENCHMARK_EPOCHS = 30

BASE = dict(
    hidden_layers=2,
    units=128,
    architecture="uniform",
    activation="tanh",

    lr=3e-4,
    lr_schedule="adaptive",
    lr_patience=30,
    lr_factor=0.5,
    min_lr=1e-6,

    dropout=0.0,
    l2=1e-5,
    batch=64,

    epochs=BENCHMARK_EPOCHS,
    patience=BENCHMARK_EPOCHS,

    seed=42,
    grad_clip=5.0,

    input_scaling="global",
    ice_weight=1.0,

    lo=D.OPEN_LO,
    hi=D.OPEN_HI,
    bin=1,
)


# --------------------------------------------------
# 2. Representative architectures
# --------------------------------------------------

CONFIGS = [

    (
        "A_previous_best",
        dict(
            hidden_layers=2,
            units=128,
            activation="tanh",
        ),
    ),

    (
        "B_wider",
        dict(
            hidden_layers=2,
            units=256,
            activation="relu",
        ),
    ),

    (
        "C_medium_depth",
        dict(
            hidden_layers=3,
            units=256,
            activation="tanh",
        ),
    ),

    (
        "D_tapered",
        dict(
            hidden_layers=4,
            units=512,
            architecture="tapered",
            activation="silu",
        ),
    ),

    (
        "E_deep",
        dict(
            hidden_layers=5,
            units=256,
            activation="relu",
        ),
    ),

    (
        "F_large",
        dict(
            hidden_layers=4,
            units=512,
            activation="silu",
        ),
    ),
]


# --------------------------------------------------
# 3. Prepare the data
# --------------------------------------------------

ds = D.prepare()

splits = S.make_splits(
    ds,
    protocol="grouped",
)

results = []

start = time.perf_counter()


# --------------------------------------------------
# 4. Run the benchmarks
# --------------------------------------------------

for name, options in CONFIGS:

    cfg = dict(BASE)
    cfg.update(options)

    print(
        f"\nBenchmarking {name}",
        flush=True,
    )

    t0 = time.perf_counter()

    info, scores, view, details = E.evaluate(
        cfg=cfg,
        kind="cv",
        fold=0,
        ds=ds,
        splits=splits,
        train_fn=F.train_ffnn,
        model_seed=42,
        n_noise=5,
    )

    elapsed = time.perf_counter() - t0

    epochs = info["epochs_trained"]

    seconds_per_epoch = elapsed / epochs

    assert np.isfinite(
        details["Y_pred"]
    ).all()

    assert np.isfinite(
        scores["mean_std_rmse"]
    )

    row = dict(
        name=name,
        n_params=info["n_params"],
        epochs=epochs,
        best_epoch=info["best_epoch"],
        elapsed_s=elapsed,
        seconds_per_epoch=seconds_per_epoch,

        estimated_150_epochs_s=(
            seconds_per_epoch * 150
        ),

        estimated_400_epochs_s=(
            seconds_per_epoch * 400
        ),

        estimated_1000_epochs_s=(
            seconds_per_epoch * 1000
        ),

        estimated_2000_epochs_s=(
            seconds_per_epoch * 2000
        ),

        mean_std_rmse=(
            scores["mean_std_rmse"]
        ),

        joint_success_pct=(
            scores["joint_success_pct"]
        ),
    )

    results.append(row)

    print(
        f"Parameters: {row['n_params']:,}"
    )

    print(
        f"Epochs completed: {epochs}"
    )

    print(
        f"Elapsed: {elapsed:.2f} seconds"
    )

    print(
        f"Seconds per epoch: "
        f"{seconds_per_epoch:.4f}"
    )

    print(
        f"Estimated 1000 epochs: "
        f"{row['estimated_1000_epochs_s']:.1f} s"
    )

    print(
        f"Preliminary RMSE: "
        f"{row['mean_std_rmse']:.5f}",
        flush=True,
    )

    # Save after every benchmark.

    with open(
        "ffnn_runtime_benchmark.csv",
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(row),
        )

        writer.writeheader()
        writer.writerows(results)


# --------------------------------------------------
# 5. Summarise computational cost
# --------------------------------------------------

print("\n" + "=" * 75)
print("RUNTIME BENCHMARK SUMMARY")
print("=" * 75)

for row in results:

    print(
        f"{row['name']:20s} "
        f"{row['n_params']:10,d} params  "
        f"{row['seconds_per_epoch']:.4f} s/epoch  "
        f"{row['estimated_1000_epochs_s']:7.1f} s "
        f"per 1000 epochs"
    )

times = np.array([
    r["seconds_per_epoch"]
    for r in results
])

print(
    f"\nMedian seconds per epoch: "
    f"{np.median(times):.4f}"
)

print(
    f"Total benchmark time: "
    f"{time.perf_counter() - start:.2f} seconds"
)

print("\nSaved ffnn_runtime_benchmark.csv")
print("All end-to-end benchmark runs passed.")
