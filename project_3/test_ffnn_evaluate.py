# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Implemented consistency checks for grouped model evaluation.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

import numpy as np

import ffnn_data as D
import ffnn_splits as S
import ffnn_evaluate as E


def train_mean(
    T_tr, Y_tr, M_tr,
    T_va, Y_va, M_va,
    sigma, cfg,
):

    scaling = D.fit_target_scaling(
        Y_tr, M_tr
    )

    def predict(T):

        Z = np.zeros(
            (len(T), len(D.TARGETS))
        )

        return D.to_physical(Z, scaling)

    return predict, dict(
        n_params=4,
        epochs_trained=0,
        best_epoch=0,
        train_time_s=0.0,
    )


ds = D.prepare()

splits = S.make_splits(
    ds, protocol="grouped"
)

cfg = dict(
    lo=D.OPEN_LO,
    hi=D.OPEN_HI,
    bin=1,
    seed=42,
    n_noise=5,
)

info, scores, view, details = E.evaluate(
    cfg=cfg,
    kind="cv",
    fold=0,
    ds=ds,
    splits=splits,
    train_fn=train_mean,
    model_seed=42,
    n_noise=5,
)

print("\nTRAINING-MEAN BASELINE")

for key, value in scores.items():

    print(f"{key}: {value:.6f}")

print("\nPREDICTION SHAPE")
print(details["Y_pred"].shape)

print("\nTRAINING INFORMATION")
print(info)

name = E.experiment_name(
    "mean",
    cfg,
    "grouped",
    splits["cv"][0],
    ds,
)

record = dict(
    family="mean",
    name=name,
    kind="cv",
    fold=0,
    cfg=cfg,
    info=info,
    scores=scores,
    view=view,
    dataset_id=ds["id"],
)

E.save_evaluation(
    "ffnn_results_v2_quick",
    record,
    details,
)

print("\nEvaluation test complete.")
