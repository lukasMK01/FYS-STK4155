"""
proj3_rf.py
===========
Random forest on the full spectrum (no PCA) for the four cloud parameters, with the same data, folds, noise and score
as the CNN (proj3_run.py) and the baselines (proj3_baselines.py).

  python proj3_rf.py                 grid search, final model, importance figure
  python proj3_rf.py --replot        only redraw the importance figure from the saved table
  python proj3_rf.py --quick         fast test of the chain (own results folder)

What it does
  1. Every option of the grid (max_features x min_samples_leaf) is scored with the 5-fold CV on mean_std_rmse.
     Finished jobs are skipped, so the script can be started again after an interruption.
  2. The option with the lowest mean CV score is trained once on the classic split (the same training clouds as the
     CNN of proj3_scatter.py) and scored on the test clouds. The result is stored as a "classic" job, so that
     proj3_analyse.py compare shows it next to the CNN, if 'rf_full' is in its BASELINES list.
  3. That model is saved for the retrieval, and its feature importance is plotted against wavelength.

Model: one RandomForestRegressor per target (200 trees), fitted on ln T of all channels. The training spectra are
N_REPLICAS noisy copies of the training clouds (every copy with its own noise draw), as for the baselines. A target of
the absent phase (r_eff of liquid in a pure ice cloud) is only fitted on the clouds where it is defined.
Trees need no scaling of the spectra. The out-of-bag score is not used for the selection: the noisy copies of one
spectrum sit in different bags, so the out-of-bag clouds would not be new to the forest.

Writes to RESULTS_DIR/final/:  rf_miniLUT.joblib              the four forests (proj3_retrieve_miniLUT.py can use it)
                               rf_miniLUT_importance.csv      importance of every channel for every target
and the figure ./figures/proj3_rf_importance.png

Use in the retrieval: load_rf(path) has the same interface as proj3_cnn.load_cnn(path), see below.
"""
import argparse
import os
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

import proj3_data as D
import proj3_run as R

FAMILY = 'rf_full'
N_REPLICAS = 5          # noisy copies of the training spectra
N_TREES = 200
N_JOBS = int(os.environ.get('CNN_N_THREADS', '8'))
LEAVES = [1, 5, 25]     # minimum number of training samples in a leaf (one spectrum = N_REPLICAS samples)
SEED = 42

FONT_LABEL, FONT_TITLE, FONT_TICK = 14, 16, 13
FIG_WIDTH = 12
FIG_DIR = './figures'
C_LIQ, C_ICE = '#1baf7a', '#6250d6'         # liquid, ice
# panel title, line colour (in the order of D.TARGETS)
PANELS = [('Liquid effective radius', C_LIQ), ('Ice effective radius', C_ICE),
          ('Total optical thickness', 'k'), ('Ice fraction', 'k')]


def final_dir(quick=False):
    return os.path.join(D.results_dir(quick), 'final')


def make_options(n_channels):
    """Channels tried at every split: sqrt(p), 10 % of p and p/3 (the textbook value for regression), times LEAVES."""
    n_features = [int(np.sqrt(n_channels)), round(0.1 * n_channels), round(n_channels / 3)]
    return [dict(mf=mf, leaf=leaf) for mf in n_features for leaf in LEAVES]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def make_predict(models, scaling):
    """predict(T): (noisy) transmittance (n, n_channels) -> (n, 4) physical values, like proj3_cnn.make_predict."""
    def predict(T):
        X = D.log_input(T)
        return D.to_physical(np.column_stack([m.predict(X) for m in models]), scaling)
    predict.models, predict.scaling = models, scaling
    return predict


def make_train_fn(opt):
    """Same interface as proj3_cnn.train_cnn: returns predict(T) and an info dict (the validation set is not needed)."""
    def train_fn(T_tr, Y_tr, M_tr, T_va, Y_va, M_va, sigma, cfg):
        t0 = time.time()
        scaling = D.fit_target_scaling(Y_tr, M_tr)
        copies = int(cfg['copies'])
        Z = np.tile(D.standardize(Y_tr, M_tr, scaling), (copies, 1))
        M = np.tile(M_tr, (copies, 1))
        X = np.vstack([D.log_input(D.noisy(T_tr, sigma, 1000 + r)) for r in range(copies)])
        models = []
        for j in range(len(D.TARGETS)):
            forest = RandomForestRegressor(n_estimators=int(cfg['trees']), max_features=opt['mf'], min_samples_leaf=opt['leaf'],
                                           n_jobs=N_JOBS, random_state=int(cfg['seed']))
            models.append(forest.fit(X[M[:, j]], Z[M[:, j], j]))
        info = dict(n_params=0, epochs_trained=0, best_epoch=0, best_val_loss=0.0,
                    train_time_s=round(time.time() - t0, 1))
        return make_predict(models, scaling), info
    return train_fn


def save_rf(predict, path, wl, extra=None):
    """path.joblib holds the forests, the scaling of the targets and the wavelengths of the channels."""
    joblib.dump(dict(models=predict.models, scaling=predict.scaling, wavelength=np.asarray(wl, float),
                     extra=extra or {}), path + '.joblib', compress=3)


def load_rf(path):
    """Counterpart of proj3_cnn.load_cnn: returns predict(T) with predict.meta['wavelength'] (path without .joblib)."""
    saved = joblib.load(path + '.joblib')
    predict = make_predict(saved['models'], saved['scaling'])
    predict.meta = dict(saved['extra'], wavelength=[float(w) for w in saved['wavelength']])
    return predict


# ---------------------------------------------------------------------------
# Grid search and final model
# ---------------------------------------------------------------------------
def cfg_of(opt, n_trees):
    """All settings of a job; the name of its result file contains a hash of them, so a changed setting is rerun."""
    return D.normalise_cfg(dict(opt, trees=n_trees, copies=N_REPLICAS, lo=D.OPEN_LO, hi=D.OPEN_HI, bin=1, seed=SEED))


def name_of(opt, n_trees):
    return D.config_name(FAMILY, cfg_of(opt, n_trees), keys=list(opt) + ['lo', 'hi', 'bin'])


def cv_summary(results_dir, options, n_trees):
    """CV score of every option: mean and standard error over the folds."""
    df = D.load_jobs(results_dir)
    df = df[(df['family'] == FAMILY) & (df['kind'] == 'cv')]
    rows = []
    for opt in options:
        mine = df['name'] == name_of(opt, n_trees)
        v = df.loc[mine, 'score_mean_std_rmse']
        if len(v):
            rows.append(dict(opt, folds=len(v), cv_mean=v.mean(), cv_se=v.std(ddof=1) / np.sqrt(len(v)),
                             time_s=df.loc[mine, 'train_time_s'].mean()))
    return pd.DataFrame(rows)


def final_model(opt, ds, splits, results_dir, n_trees):
    """The option trained on the classic split and scored on the test clouds; stored as the classic job of the option."""
    cfg, sp = cfg_of(opt, n_trees), splits['classic']
    T_v, wl_v, sig_v = D.spectral_view(ds['T'], ds['wl'], ds['sigma'], cfg['lo'], cfg['hi'], cfg['bin'])
    tr, va, held = sp['train'], sp['val'], sp['held']
    predict, info = make_train_fn(opt)(T_v[tr], ds['Y'][tr], ds['M'][tr], T_v[va], ds['Y'][va], ds['M'][va],
                                                sig_v, cfg)
    Y_pred = predict(D.noisy(T_v[held], sig_v, D.EVAL_SEED + 100))        # the noise of the classic jobs
    sc = D.scores(ds['Y'][held], ds['M'][held], Y_pred, splits['score_scaling'])
    view = dict(n_channels=int(T_v.shape[1]), wl_min=float(wl_v.min()), wl_max=float(wl_v.max()))
    D.save_job(results_dir, dict(family=FAMILY, name=name_of(opt, n_trees), kind='classic', fold=0, cfg=cfg, info=info,
                                 scores=sc, view=view, dataset_id=ds['id']))
    return predict, info, sc, wl_v


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def plot_importance(table, path):
    """One panel per target: importance of every channel (the importances of one target add up to 1)."""
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(FIG_WIDTH, 0.8 * FIG_WIDTH), layout='constrained')
    for k, (ax, name, (title, color)) in enumerate(zip(axes, D.TARGETS, PANELS)):
        ax.plot(table['wavelength'], table[name], color=color, lw=1)
        ax.set_ylim(bottom=0)
        ax.set_ylabel('Importance', fontsize=FONT_LABEL)
        ax.set_title(f'{"abcd"[k]}) {title}', loc='left', fontsize=FONT_TITLE)
        ax.tick_params(labelsize=FONT_TICK)
    axes[-1].set_xlabel('Wavelength (nm)', fontsize=FONT_LABEL)
    # fig.suptitle('Random forest: importance of the channels', fontsize=FONT_TITLE)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig.savefig(path, dpi=500, bbox_inches='tight')
    plt.close(fig)
    print(f'figure: {path}')


# ---------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--replot', action='store_true', help='only redraw the figure from the saved importance table')
    p.add_argument('--quick', action='store_true', help='one option, 2 folds, 20 trees (a test of the chain)')
    args = p.parse_args(argv)

    out_dir = final_dir(args.quick)
    table_path = os.path.join(out_dir, 'rf_miniLUT_importance.csv')
    fig_path = os.path.join(FIG_DIR, 'proj3_rf_importance.png')
    if args.replot:
        plot_importance(pd.read_csv(table_path), fig_path)
        return

    results_dir = D.results_dir(args.quick)
    n_trees, n_cv = (20, 2) if args.quick else (N_TREES, D.N_FOLDS)
    ds = D.prepare()
    splits = D.make_splits(ds)
    options = make_options(ds['T'].shape[1])[:1 if args.quick else None]
    print(f'{len(options)} options: max_features {sorted({o["mf"] for o in options})} x '
          f'min_samples_leaf {sorted({o["leaf"] for o in options})}, {n_trees} trees, {N_REPLICAS} noisy copies')

    # 1. cross-validation of every option
    t_start = time.time()
    for opt in options:
        cfg, name = cfg_of(opt, n_trees), name_of(opt, n_trees)
        for k in range(n_cv):
            if os.path.exists(D.job_path(results_dir, name, 'cv', k)):
                continue
            info, sc, view = R.run_job(cfg, 'cv', k, ds, splits, make_train_fn(opt))
            D.save_job(results_dir, dict(family=FAMILY, name=name, kind='cv', fold=k, cfg=cfg, info=info, scores=sc,
                                         view=view, dataset_id=ds['id']))
            print(f'{name} cv{k}: mean_std_rmse {sc["mean_std_rmse"]:.4f}, {info["train_time_s"]:.0f} s', flush=True)
    summary = cv_summary(results_dir, options, n_trees)
    best = summary['cv_mean'].idxmin()
    summary['best'] = np.where(summary.index == best, '*', '')
    print(f'\ncross-validation ({(time.time() - t_start) / 60:.1f} min), lowest mean mean_std_rmse marked *:')
    print(summary.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    # 2. the best option on the classic split
    opt = {k: int(summary.loc[best, k]) for k in ('mf', 'leaf')}
    print(f'\nbest option: max_features {opt["mf"]}, min_samples_leaf {opt["leaf"]}')
    predict, info, sc, wl = final_model(opt, ds, splits, results_dir, n_trees)
    print(f'classic split, {info["train_time_s"]:.0f} s; test set of {sc["n"]} clouds: mean_std_rmse '
          f'{sc["mean_std_rmse"]:.4f}, joint success {sc["joint_success_pct"]:.0f} %')

    # 3. save for the retrieval, importance of the channels
    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, 'rf_miniLUT')
    save_rf(predict, model_path, wl, extra=dict(opt=opt, dataset_id=ds['id'], n_trees=n_trees))
    print(f'model: {model_path}.joblib ({os.path.getsize(model_path + ".joblib") / 1e6:.0f} MB)')
    table = pd.DataFrame({'wavelength': wl})
    for name, forest in zip(D.TARGETS, predict.models):
        table[name] = forest.feature_importances_
    table.to_csv(table_path, index=False)
    plot_importance(table, fig_path)


if __name__ == '__main__':
    main()