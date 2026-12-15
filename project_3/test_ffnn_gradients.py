# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Implemented numerical finite-difference gradient checks for the manual FFNN backpropagation.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

import numpy as np
import ffnn_model as F

rng = np.random.default_rng(2026)

X = rng.normal(size=(8, 5))
Z = rng.normal(size=(8, 4))

M = np.ones((8, 4))
M[0, 0] = 0
M[1, 1] = 0
M[2, 1] = 0

Z[M == 0] = 0

h = 1e-5

for activation in [
    "relu",
    "leaky_relu",
    "tanh",
    "silu",
]:

    for ice_weight in [1.0, 2.0, 4.0]:

        cfg = dict(
            activation=activation,
            dropout=0.0,
            l2=1e-4,
            grad_clip=0.0,
            ice_weight=ice_weight,
        )

        layers = F._initialise(
            [5, 6, 5, 4],
            rng,
            activation,
        )

        layers = [
            (W.astype(np.float64),
             b.astype(np.float64))
            for W, b in layers
        ]

        _, gradients = F._loss_and_gradients(
            X, Z, M, layers, cfg, rng
        )

        analytical = []
        numerical = []

        for layer_id, (W, b) in enumerate(layers):

            for param_id, parameter in enumerate((W, b)):

                gradient = gradients[layer_id][param_id]

                for index in np.ndindex(parameter.shape):

                    original = parameter[index]

                    parameter[index] = original + h

                    loss_plus, _ = F._loss_and_gradients(
                        X, Z, M, layers, cfg, rng
                    )

                    parameter[index] = original - h

                    loss_minus, _ = F._loss_and_gradients(
                        X, Z, M, layers, cfg, rng
                    )

                    parameter[index] = original

                    analytical.append(gradient[index])

                    numerical.append(
                        (loss_plus - loss_minus) / (2 * h)
                    )

        a = np.asarray(analytical)
        n = np.asarray(numerical)

        relative_error = (
            np.linalg.norm(a - n)
            / max(
                np.linalg.norm(a) + np.linalg.norm(n),
                1e-12,
            )
        )

        print(
            f"{activation:12s} "
            f"ice_weight={ice_weight:g} "
            f"relative_error={relative_error:.3e}"
        )

        assert relative_error < 1e-4, (
            "Gradient verification failed"
        )

print("\nAll gradient checks passed.")
