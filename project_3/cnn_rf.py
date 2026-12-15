# ===========================================================================
#    _   ___
#   /_\ |_ _|   >80 % AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Most code written by AI, directed and checked by the author.
# ---------------------------------------------------------------------------
# Tool    : Claude (Anthropic), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : pulled it all together 
# Author  : inspiration from exercise notebooks
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================
"""
cnn_rf.py
===========
Random forest on the full spectrum (no PCA) for the four cloud parameters, with the same data, folds, noise and score
as the CNN (cnn_run.py) and the baselines (cnn_baselines.py).

  python cnn_rf.py                 grid search, final model, three figures
  python cnn_rf.py --replot        only redraw the figures (from the saved jobs and tables)
  python cnn_rf.py --quick         fast test of the chain (own results folder)

What it does
  1. Every option of the grid (max_features x min_samples_leaf) is scored with the 5-fold CV on mean_std_rmse and
     with the classic split (train -> test clouds), like a CNN configuration. Finished jobs are skipped, so the
     script can be started again after an interruption.
  2. The option with the lowest mean CV score is the final model (the test clouds are not used for the selection).
     cnn_analyse.py compare shows it next to the CNN, if 'rf_full' is in its BASELINES list.
  3. The final model is saved for the retrieval, and three figures are made.

Model: one RandomForestRegressor per target (200 trees), fitted on ln T of all channels. The training spectra are
N_REPLICAS noisy copies of the training clouds (every copy with its own noise draw), as for the baselines. A target of
the absent phase (r_eff of liquid in a pure ice cloud) is only fitted on the clouds where it is defined.
Trees need no scaling of the spectra. The out-of-bag score is not used for the selection: the noisy copies of one
spectrum sit in different bags, so the out-of-bag clouds would not be new to the forest.

Writes to RESULTS_DIR/final/:  rf_miniLUT.joblib                  the four forests (cnn_retrieve_miniLUT.py can use it)
                               rf_miniLUT_importance.csv          importance of every channel for every target
                               rf_miniLUT_test_predictions.csv    true and predicted values of the test clouds
                               rf_miniLUT_test_scores.json
Figures in ./figures/:  cnn_rf_selection.png   mean standardized RMSE of every option, a) CV and b) classic split
                                                 (red frame = lowest value, bold = within 1 SE of the best CV score)
                        cnn_rf_scatter.png     predicted against true values of the test clouds (as cnn_scatter.py)
                        cnn_rf_importance.png  importance of the channels for every target

Use in the retrieval: load_rf(path) has the same interface as cnn_cnn.load_cnn(path), see below.
"""
import argparse
import json
import os
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from sklearn.ensemble import RandomForestRegressor

import cnn_analyse as A       # the heat maps and the CV table of the CNN, and the fontsizes
import cnn_data as D
import cnn_run as R
import cnn_scatter as S       # the scatter plot of the CNN

FAMILY = 'rf_full'
N_REPLICAS = 5          # noisy copies of the training spectra
N_TREES = 200
N_JOBS = int(os.environ.get('CNN_N_THREADS', '8'))
LEAVES = [1, 5, 25]     # minimum number of training samples in a leaf (one spectrum = N_REPLICAS samples)
SEED = 42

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
    """predict(T): (noisy) transmittance (n, n_channels) -> (n, 4) physical values, like cnn_cnn.make_predict."""
    def predict(T):
        X = D.log_input(T)
        return D.to_physical(np.column_stack([m.predict(X) for m in models]), scaling)
    predict.models, predict.scaling = models, scaling
    return predict


def make_train_fn(opt):
    """Same interface as cnn_cnn.train_cnn: returns predict(T) and an info dict (the validation set is not needed)."""
    def train_fn(T_tr, Y_tr, M_tr, T_va, Y_va, M_va, sigma, cfg):
        t0 = time.time()
        scaling = D.fit_target_scaling(Y_tr, M_tr)
        copies = int(cfg['copies'])
        Z = np.tile(D.standardize(Y_tr, M_tr, scaling), (copies, 1))
        M = np.tile(M_tr, (copies, 1))
        X = np.vstack([D.log_input(D.noisy(T_tr, sigma, 1000 + r)) for r in range(copies)])
        models = []
        for j in range(len(D.TARGETS)):
            forest = RandomForestRegressor(n_estimators=int(cfg['trees']), max_features=opt['mf'],
                                           min_samples_leaf=opt['leaf'], n_jobs=N_JOBS, random_state=int(cfg['seed']))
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
    """Counterpart of cnn_cnn.load_cnn: returns predict(T) with predict.meta['wavelength'] (path without .joblib)."""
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


def cv_summary(df, options, n_trees):
    """Score of every option: CV mean and standard error over the folds, classic split (test clouds)."""
    df = df[df['family'] == FAMILY]
    rows = []
    for opt in options:
        mine = df['name'] == name_of(opt, n_trees)
        cv, classic = df[mine & (df['kind'] == 'cv')], df[mine & (df['kind'] == 'classic')]
        if len(cv):
            v = cv['score_mean_std_rmse']
            rows.append(dict(opt, folds=len(v), cv_mean=v.mean(), cv_se=v.std(ddof=1) / np.sqrt(len(v)),
                             test=classic['score_mean_std_rmse'].mean(), time_s=cv['train_time_s'].mean()))
    return pd.DataFrame(rows)


def classic_job(opt, ds, splits, results_dir, n_trees):
    """The option trained on the classic split and scored on the test clouds; stored as the classic job of the option."""
    cfg, sp = cfg_of(opt, n_trees), splits['classic']
    T_v, wl_v, sig_v = D.spectral_view(ds['T'], ds['wl'], ds['sigma'], cfg['lo'], cfg['hi'], cfg['bin'])
    tr, va, held = sp['train'], sp['val'], sp['held']
    predict, info = make_train_fn(opt)(T_v[tr], ds['Y'][tr], ds['M'][tr], T_v[va], ds['Y'][va], ds['M'][va],
                                       sig_v, cfg)
    Y_pred = predict(D.noisy(T_v[held], sig_v, D.EVAL_SEED + 100))        # the noise of the classic jobs
    sc = D.scores(ds['Y'][held], ds['M'][held], Y_pred, splits['score_scaling'])
    view = dict(n_channels=int(T_v.shape[1]), wl_min=float(wl_v.min()), wl_max=float(wl_v.max()))
    D.save_job(results_dir, dict(family=FAMILY, name=name_of(opt, n_trees), kind='classic', fold=0, cfg=cfg,
                                 info=info, scores=sc, view=view, dataset_id=ds['id']))
    return predict, info, sc, wl_v, Y_pred


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_selection(df, n_trees):
    """a) CV and b) classic split (test clouds) of every option, like the heat maps of cnn_analyse.py."""
    df = df[(df['family'] == FAMILY) & (df['cfg_trees'] == n_trees)]
    tab, _, _ = A.cv_table(df[df['kind'] == 'cv'])
    test = df[df['kind'] == 'classic'].set_index('name')[A.SCORE]
    rows, cols = sorted(tab['cfg_mf'].unique()), sorted(tab['cfg_leaf'].unique())
    grids = dict(cv=np.full((len(rows), len(cols)), np.nan), test=np.full((len(rows), len(cols)), np.nan))
    within = np.zeros((len(rows), len(cols)), bool)
    for name, r in tab.iterrows():
        i, j = rows.index(r['cfg_mf']), cols.index(r['cfg_leaf'])
        grids['cv'][i, j], grids['test'][i, j], within[i, j] = r['mean'], test.get(name, np.nan), r['within']
    values = np.concatenate([g[np.isfinite(g)] for g in grids.values()])
    norm = Normalize(values.min(), values.max())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    for ax, key, title, bold in ((axes[0], 'cv', 'a) 5-fold CV', within), (axes[1], 'test', 'b) classic split, test set', None)):
        g = grids[key]
        lowest = np.unravel_index(np.nanargmin(g), g.shape) if np.isfinite(g).any() else None
        im = A.heatmap(ax, g, [A.fmt(v) for v in rows], [A.fmt(v) for v in cols], title,
                       'channels tried per split', 'minimum samples per leaf', norm, best=lowest, bold=bold)
    A.add_colorbar(fig, im, axes)
    A.save_fig(fig, 'rf_selection')
    plt.close(fig)


def plot_importance(table):
    """One panel per target: importance of every channel (the importances of one target add up to 1)."""
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(12, 9.6), layout='constrained')
    for k, (ax, name, (title, color)) in enumerate(zip(axes, D.TARGETS, PANELS)):
        ax.plot(table['wavelength'], table[name], color=color, lw=1)
        ax.set_ylim(bottom=0)
        ax.set_ylabel('Importance', fontsize=A.label_fontsize)
        ax.set_title(f'{"abcd"[k]}) {title}', loc='left', fontsize=A.title_fontsize)
        ax.tick_params(labelsize=A.tick_fontsize)
    axes[-1].set_xlabel('Wavelength (nm)', fontsize=A.label_fontsize)
    # fig.suptitle('Random forest: importance of the channels', fontsize=A.title_fontsize)
    A.save_fig(fig, 'rf_importance')
    plt.close(fig)


def plot_all(df, n_trees, out_dir):
    plot_selection(df, n_trees)
    plot_importance(pd.read_csv(os.path.join(out_dir, 'rf_miniLUT_importance.csv')))
    Y_true, M, Y_pred = S.load_predictions(os.path.join(out_dir, 'rf_miniLUT_test_predictions.csv'))
    with open(os.path.join(out_dir, 'rf_miniLUT_test_scores.json')) as f:
        sc = json.load(f)
    S.plot_scatter(Y_true, M, Y_pred, sc, os.path.join(A.FIG_DIR, 'cnn_rf_scatter.png'), title='Random forest')


# ---------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--replot', action='store_true', help='only redraw the figures')
    p.add_argument('--quick', action='store_true', help='one option, 2 folds, 20 trees (a test of the chain)')
    args = p.parse_args(argv)

    results_dir, out_dir = D.results_dir(args.quick), final_dir(args.quick)
    n_trees, n_cv = (20, 2) if args.quick else (N_TREES, D.N_FOLDS)
    if args.replot:
        plot_all(D.load_jobs(results_dir), n_trees, out_dir)
        return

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
    summary = cv_summary(D.load_jobs(results_dir), options, n_trees)
    best = summary['cv_mean'].idxmin()
    best_opt = {k: int(summary.loc[best, k]) for k in ('mf', 'leaf')}

    # 2. classic split of every option; the model of the best option is kept
    for opt in options:
        name = name_of(opt, n_trees)
        if opt != best_opt and os.path.exists(D.job_path(results_dir, name, 'classic', 0)):
            continue
        predict, info, sc, wl, Y_pred = classic_job(opt, ds, splits, results_dir, n_trees)
        print(f'{name} classic: mean_std_rmse {sc["mean_std_rmse"]:.4f}, {info["train_time_s"]:.0f} s', flush=True)
        if opt == best_opt:
            final = (predict, sc, wl, Y_pred)
    predict, sc, wl, Y_pred = final

    summary = cv_summary(D.load_jobs(results_dir), options, n_trees)
    summary['best'] = np.where(summary.index == best, '*', '')
    print(f'\n{(time.time() - t_start) / 60:.1f} min; mean_std_rmse of every option, lowest CV mean marked * '
          f'(the test column is not used for the selection):')
    print(summary.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print(f'\nbest option: max_features {best_opt["mf"]}, min_samples_leaf {best_opt["leaf"]}; test set of '
          f'{sc["n"]} clouds: mean_std_rmse {sc["mean_std_rmse"]:.4f}, joint success {sc["joint_success_pct"]:.0f} %')

    # 3. save for the retrieval, predictions of the test clouds, importance of the channels
    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, 'rf_miniLUT')
    save_rf(predict, model_path, wl, extra=dict(opt=best_opt, dataset_id=ds['id'], n_trees=n_trees))
    print(f'model: {model_path}.joblib ({os.path.getsize(model_path + ".joblib") / 1e6:.0f} MB)')
    held = splits['classic']['held']
    S.save_predictions(os.path.join(out_dir, 'rf_miniLUT_test_predictions.csv'), ds['Y'][held], Y_pred, ds['cls'][held])
    with open(os.path.join(out_dir, 'rf_miniLUT_test_scores.json'), 'w') as f:
        json.dump(sc, f, indent=1)
    table = pd.DataFrame({'wavelength': wl})
    for name, forest in zip(D.TARGETS, predict.models):
        table[name] = forest.feature_importances_
    table.to_csv(os.path.join(out_dir, 'rf_miniLUT_importance.csv'), index=False)
    plot_all(D.load_jobs(results_dir), n_trees, out_dir)


if __name__ == '__main__':
    main()