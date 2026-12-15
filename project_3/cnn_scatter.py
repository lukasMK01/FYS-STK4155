# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (skeleton)
#  / _ \ | |    Level 3 of 4
# /_/ \_\___|   the author provided the base and AI finished it up
# ---------------------------------------------------------------------------
# Tool    : Claude (Anthropic), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : put it into the CNN framework
# Author  : plotting code
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================
"""
cnn_scatter.py
================
One CNN with the architecture chosen in the cross-validation, trained on the classic split of a LUT, and a figure
of predicted against true values for the held-out test clouds, coloured by the true ice fraction.

  python cnn_scatter.py miniLUT          the LUT of the cross-validation
  python cnn_scatter.py case260213       the larger 364-channel LUT (needs cnn_make_cache.py first)
  python cnn_scatter.py case260213 --replot    only redraw the figure from the saved predictions

The architecture is BASE of cnn_run.py with the winners best_A/B/C.json (edit them to choose yourself); the spectral
range is the full spectrum, no binning. The training and test clouds are the classic split of cnn_data.make_splits(),
the test spectra get the same fixed noise as in the spectral stage, so the scores are those of a "classic" job there.

Writes to RESULTS_DIR/final/:  <data>.keras + <data>.json     the network (cnn_retrieve.py uses it)
                               <data>_test_predictions.csv    true and predicted values of the test clouds
                               <data>_test_scores.json
and the figure ./figures/cnn_scatter_<data>.png
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cnn_cnn
import cnn_data as D
import cnn_run as R

try:
    from cmcrameri import cm as cmc
    CMAP = cmc.batlow
except ImportError:                      # cmcrameri not installed
    CMAP = plt.get_cmap('viridis')

FONT_LABEL, FONT_TITLE, FONT_TICK, FONT_LEGEND = 14, 16, 13, 11
FIG_WIDTH = 12
FIG_DIR = './figures'
TAU_LOG = False        # True: logarithmic axes for the optical thickness, False: linear axes

# target index, panel title, axis label, unit, logarithmic axes
PANELS = [(0, 'Liquid effective radius', r'$r_\mathrm{eff,liq}$', r'$\mu$m', False),
          (1, 'Ice effective radius', r'$r_\mathrm{eff,ice}$', r'$\mu$m', False),
          (2, 'Total optical thickness', r'$\tau_\mathrm{total}$', '', TAU_LOG),
          (3, 'Ice fraction', r'$f_\mathrm{ice}$', '', False)]


def final_dir(quick=False):
    return os.path.join(D.results_dir(quick), 'final')


# ---------------------------------------------------------------------------
# Training and prediction
# ---------------------------------------------------------------------------
def train_and_predict(ds, splits, cfg):
    """One model on the classic split; predictions for the test clouds (with the fixed noise of the evaluation)."""
    sp = splits['classic']
    T_v, wl_v, sig_v = D.spectral_view(ds['T'], ds['wl'], ds['sigma'], cfg['lo'], cfg['hi'], cfg['bin'])
    tr, va, held = sp['train'], sp['val'], sp['held']
    predict, info = cnn_cnn.train_cnn(T_v[tr], ds['Y'][tr], ds['M'][tr], T_v[va], ds['Y'][va], ds['M'][va],
                                        sig_v, cfg, verbose=2)
    Y_pred = predict(D.noisy(T_v[held], sig_v, D.EVAL_SEED + 100))
    return predict, info, held, Y_pred, wl_v


def save_predictions(path, Y_true, Y_pred, cls):
    table = {'cls': cls}
    for j, name in enumerate(D.TARGETS):
        table[f'true_{name}'] = Y_true[:, j]
        table[f'pred_{name}'] = Y_pred[:, j]
    pd.DataFrame(table).to_csv(path, index=False)


def load_predictions(path):
    t = pd.read_csv(path)
    Y_true = t[[f'true_{n}' for n in D.TARGETS]].to_numpy()
    Y_pred = t[[f'pred_{n}' for n in D.TARGETS]].to_numpy()
    return Y_true, np.isfinite(Y_true), Y_pred       # reff of an absent phase is NaN (empty) in the table


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def axis_limits(values, log):
    lo, hi = np.nanmin(values), np.nanmax(values)
    if log:
        return lo / 1.3, hi * 1.3
    pad = 0.05 * (hi - lo)
    return lo - pad, hi + pad


def plot_scatter(Y_true, M, Y_pred, sc, path, title=None):
    """2 x 2 panels: predicted against true, one point per test cloud, colour = true ice fraction."""
    f_true = Y_true[:, 3]
    order = np.random.default_rng(0).permutation(len(f_true))        # no phase hides the others
    fig, axes = plt.subplots(2, 2, figsize=(FIG_WIDTH, 0.88 * FIG_WIDTH), layout='constrained')
    for ax, (j, name, label, unit, log), letter in zip(axes.ravel(), PANELS, 'abcd'):
        u = f' {unit}' if unit else ''                               # unit after a number / in brackets;
        unit_label = f' ({unit})' if unit else ''                    # nothing for dimensionless parameters
        use = order[M[order, j]]                                     # only clouds where the parameter is defined
        t, p = Y_true[use, j], Y_pred[use, j]
        points = ax.scatter(t, p, c=f_true[use], cmap=CMAP, vmin=0, vmax=1, s=14, alpha=0.75, linewidths=0)

        lo, hi = axis_limits(np.concatenate([t, p]), log)
        x = np.geomspace(lo, hi, 50) if log else np.linspace(lo, hi, 50)
        ax.plot(x, x, color='k', lw=1)                               # 1:1
        target = D.TARGETS[j]
        if target in D.TOL_REL:                                    # the tolerance of the success rate
            ax.plot(x, x * (1 + D.TOL_REL[target]), 'k--', lw=0.8)
            ax.plot(x, x * (1 - D.TOL_REL[target]), 'k--', lw=0.8)
            tol_text = f'within $\\pm${100 * D.TOL_REL[target]:.0f} %'
        else:
            ax.plot(x, x + D.TOL_ABS[target], 'k--', lw=0.8)
            ax.plot(x, x - D.TOL_ABS[target], 'k--', lw=0.8)
            tol_text = f'within $\\pm${D.TOL_ABS[target]:g}{u}'
        if log:
            ax.set_xscale('log')
            ax.set_yscale('log')
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect('equal', adjustable='box')

        mae_unit = '' if target == 'tau_total' else u
        text = (f'n = {int(M[:, j].sum())}\nRMSE/$\\sigma$ = {sc[f"std_rmse_{target}"]:.2f}\n'
                f'MAE = {sc[f"mae_{target}"]:.3g}{mae_unit}\n{tol_text}: {sc[f"within_tol_pct_{target}"]:.0f} %')
        ax.text(0.04, 0.96, text, transform=ax.transAxes, va='top', fontsize=FONT_LEGEND,
                bbox=dict(facecolor='white', alpha=0.85, edgecolor='none'))
        ax.set_xlabel(f'True {label}{unit_label}', fontsize=FONT_LABEL)
        ax.set_ylabel(f'Predicted {label}{unit_label}', fontsize=FONT_LABEL)
        ax.set_title(f'{letter}) {name}', loc='left', fontsize=FONT_TITLE)
        ax.tick_params(labelsize=FONT_TICK)
    cb = fig.colorbar(points, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label('True ice fraction', fontsize=FONT_LABEL)
    cb.ax.tick_params(labelsize=FONT_TICK)
    # if title: fig.suptitle(title, fontsize=FONT_TITLE)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig.savefig(path, dpi=500, bbox_inches='tight')
    plt.close(fig)
    print(f'figure: {path}')


# ---------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('data', choices=list(D.DATASETS), help='which LUT: miniLUT or case260213')
    p.add_argument('--quick', action='store_true', help='3 epochs, own results folder (a test of the chain)')
    p.add_argument('--replot', action='store_true', help='only redraw the figure from the saved predictions')
    args = p.parse_args(argv)

    out_dir = final_dir(args.quick)
    pred_path = os.path.join(out_dir, f'{args.data}_test_predictions.csv')
    score_path = os.path.join(out_dir, f'{args.data}_test_scores.json')
    fig_path = os.path.join(FIG_DIR, f'cnn_scatter_{args.data}.png')

    if not args.replot:
        cfg = R.get_base('spectral', args.quick)
        keys = ('n_blocks', 'filters', 'kernel', 'n_dense', 'units', 'dropout', 'l2', 'lr')
        print('architecture:', {k: cfg[k] for k in keys})
        ds = D.prepare(D.DATASETS[args.data]['cache'], D.DATASETS[args.data]['noise'])
        splits = D.make_splits(ds)
        predict, info, held, Y_pred, wl_v = train_and_predict(ds, splits, cfg)
        Y_true, M = ds['Y'][held], ds['M'][held]
        sc = D.scores(Y_true, M, Y_pred, splits['score_scaling'])
        print(f'{info["n_params"]} parameters, {info["epochs_trained"]} epochs (best {info["best_epoch"]}), '
              f'{info["train_time_s"]:.0f} s; test set of {sc["n"]} clouds: mean_std_rmse {sc["mean_std_rmse"]:.4f}, '
              f'joint success {sc["joint_success_pct"]:.0f} %')
        os.makedirs(out_dir, exist_ok=True)
        cnn_cnn.save_cnn(predict, os.path.join(out_dir, args.data), wl_v,
                           extra=dict(cfg=cfg, data=args.data, dataset_id=ds['id'], info=info))
        save_predictions(pred_path, Y_true, Y_pred, ds['cls'][held])
        with open(score_path, 'w') as f:
            json.dump(sc, f, indent=1)
    else:
        Y_true, M, Y_pred = load_predictions(pred_path)
        with open(score_path) as f:
            sc = json.load(f)

    plot_scatter(Y_true, M, Y_pred, sc, fig_path, title=args.data)


if __name__ == '__main__':
    main()