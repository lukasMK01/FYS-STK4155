# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : Claude (Anthropic); migration assisted by ChatGPT (OpenAI)
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Original baseline implementation developed with Claude by Lukas; retained as a dependency of the FFNN baseline framework.
# Author  : Original implementation: Lukas Monrad-Krohn. Preserved and integrated by Esme Hookham.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

"""
ffnn_baseline_helpers.py
========================
Original baseline training functions developed by Lukas Monrad-Krohn,
retained for reproducibility of the FFNN baseline experiments.

Provides OPTIONS, regressor construction and make_train_fn().
The grouped experiment runner is ffnn_baselines.py.
The obsolete standalone CNN-based runner has been removed.
"""
import argparse
import os
import time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor

import ffnn_data as D

N_REPLICAS = 5          # noisy copies of the training spectra
N_JOBS = int(os.environ.get('CNN_N_THREADS', '8'))

# the options of every baseline (each one is run and scored like a CNN configuration)
OPTIONS = dict(
    knn=[dict(k=1), dict(k=5), dict(k=15)],                       # number of neighbours
    pca_ridge=[dict(n_pca=10), dict(n_pca=20), dict(n_pca=40)],   # number of principal components
    rf=[dict(n_pca=20, leaf=1), dict(n_pca=20, leaf=5)],          # minimum samples per leaf
    gbm=[dict(n_pca=20, depth=3), dict(n_pca=20, depth=6)],       # maximum tree depth
)


def regressor(family, opt, seed):
    """One regressor per target (fitted on one column)."""
    if family == 'knn':
        return KNeighborsRegressor(n_neighbors=opt['k'])
    if family == 'pca_ridge':
        return RidgeCV(alphas=np.logspace(-3, 3, 13))
    if family == 'rf':
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=opt['leaf'], n_jobs=N_JOBS, random_state=seed)
    return HistGradientBoostingRegressor(max_depth=opt['depth'], max_iter=300, learning_rate=0.05, random_state=seed)


def make_train_fn(family, opt):
    """Same interface as proj3_cnn.train_cnn: returns predict(T) and an info dict (the validation set is not needed)."""
    def train_fn(T_tr, Y_tr, M_tr, T_va, Y_va, M_va, sigma, cfg):
        t0, seed = time.time(), int(cfg['seed'])
        scaling = D.fit_target_scaling(Y_tr, M_tr)
        Z = D.standardize(Y_tr, M_tr, scaling)
        X_clean = D.log_input(T_tr)
        mu, sd = X_clean.mean(), X_clean.std()               # one global mean/std (a per-channel one would blow up dark bands)

        def scale(X):
            return (X - mu) / sd

        if family == 'knn':
            X_fit, Z_fit, M_fit, pca = scale(X_clean), Z, M_tr, None
        else:
            X_noisy = scale(np.vstack([D.log_input(D.noisy(T_tr, sigma, 1000 + r)) for r in range(N_REPLICAS)]))
            pca = PCA(opt['n_pca'], random_state=seed).fit(X_noisy)
            X_fit = pca.transform(X_noisy)
            Z_fit, M_fit = np.tile(Z, (N_REPLICAS, 1)), np.tile(M_tr, (N_REPLICAS, 1))
        models = []
        for j in range(len(D.TARGETS)):
            sel = M_fit[:, j]
            models.append(regressor(family, opt, seed).fit(X_fit[sel], Z_fit[sel, j]))

        def predict(T):
            X = scale(D.log_input(T))
            X = X if pca is None else pca.transform(X)
            return D.to_physical(np.column_stack([m.predict(X) for m in models]), scaling)

        return predict, dict(n_params=0, epochs_trained=0, best_epoch=0, best_val_loss=0.0,
                             train_time_s=round(time.time() - t0, 1))
    return train_fn
