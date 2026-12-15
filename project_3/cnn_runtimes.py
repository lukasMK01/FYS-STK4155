# ===========================================================================
#    _   ___
#   /_\ |_ _|   >90 % AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Most code written by AI, directed and checked by the author.
# ---------------------------------------------------------------------------
# Tool    : Claude (Anthropic), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : the entire script 
# Author  : design, settings, edits, tests
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================
"""
cnn_runtimes.py
=================
Training diagnostics of the finished jobs (job files and final/<data>.json), printed in the terminal.

  python cnn_runtimes.py            results of cnn_run.py, cnn_baselines.py, cnn_rf.py, cnn_scatter.py
  python cnn_runtimes.py --quick    the same for the "--quick" results

Shown: 1. for every CNN stage (A, B, C, spectral) the training time, the number of epochs, the best epoch, the best
          validation loss and the number of parameters, grouped by the settings of the stage in the same layout as the
          heat maps of cnn_analyse.py (rows x columns, one panel per value of the third setting)
       2. a summary: the final CNN (the configuration chosen by stages A, B, C), how long it takes to train once,
          and the time of all jobs per CNN stage and per baseline
A cell of a grid is the mean over the jobs of that configuration (5 CV folds; in the spectral stage also the classic
split, with its seeds, in a separate panel). "-" = no finished job. A grid with the same value in every cell is
printed as one line.
The time of a job is the fit of the model only (model.fit / forest.fit), not the noise generation, the prediction
or the scoring. The totals are sums over jobs: if jobs ran at the same time (--part) or the server was busy, the
elapsed time was shorter than the total and the single times are longer than on an idle machine.
"""
import argparse
import json
import os
import textwrap

import numpy as np
import pandas as pd

import cnn_analyse as A       # the settings and labels of the heat maps
import cnn_data as D
import cnn_run as R

STAGES = ['A', 'B', 'C', 'spectral']
ARCH_KEYS = ('n_blocks', 'filters', 'kernel', 'n_dense', 'units', 'dropout', 'l2', 'lr')

# the diagnostics stored in every job file: (column, text, number format)
DIAGNOSTICS = [('train_time_s', 'training time per job (s)', '.0f'),
               ('epochs_trained', 'epochs trained', '.0f'),
               ('best_epoch', 'best epoch (lowest validation loss)', '.0f'),
               ('best_val_loss', 'best validation loss', '.4f'),
               ('n_params', 'parameters', ',.0f')]

# stage C is a single panel: (setting, label) of the rows and of the columns (as in the heat map)
AXES = dict(A.AXES, C=(('dropout', 'dropout'), ('l2', 'L2 weight')))


def seconds(s):
    return f'{s:.0f} s ({s / 60:.1f} min)' if s < 7200 else f'{s:.0f} s ({s / 3600:.1f} h)'


def stage_of_name(quick):
    """Name of every CNN configuration -> the first stage whose grid contains it."""
    out = {}
    for stage in STAGES:
        try:
            base = R.get_base(stage, quick)
        except SystemExit:                  # best_A.json etc. missing: the stage cannot be recognised
            continue
        for cfg in R.stage_configs(stage, base):
            out.setdefault(D.config_name('cnn', cfg), stage)
    return out


# ---------------------------------------------------------------------------
# 1. Diagnostics per stage, grouped like the heat maps
# ---------------------------------------------------------------------------
def grids(frame, row, col, panel=None):
    """One grid per diagnostic: rows x (panels, columns); the arguments are column names of frame."""
    columns = [panel, col] if panel else [col]
    frame = frame.copy()
    for c in [row] + columns:               # numbers as in the heat maps (0.0003, 1e-05), in numerical order
        if pd.api.types.is_numeric_dtype(frame[c]):
            frame[c] = ordered(frame[c].map(A.fmt), [A.fmt(v) for v in sorted(frame[c].unique())])
    for key, text, number in DIAGNOSTICS:
        G = frame.pivot_table(index=row, columns=columns, values=key, aggfunc='mean', observed=True)
        values = G.to_numpy()[np.isfinite(G.to_numpy())]
        if values.size == 0:
            continue
        print(f'\n  {text}')
        if values.max() == values.min():
            print(f'    {format(values[0], number)} in every cell')
        else:
            table = G.to_string(na_rep='-', float_format=lambda v: format(v, number))
            print(textwrap.indent(table, '    '))


def ordered(values, categories):
    """Labels in the order of `categories` (a pivot table sorts a categorical column in this order)."""
    return pd.Categorical(values, categories=categories, ordered=True)


def stage_grids(stage, df, quick):
    """Stages A, B, C: the CV jobs of the stage, in the layout of its heat map."""
    try:
        base = R.get_base(stage, quick)
    except SystemExit as e:
        print(f'Stage {stage}: {e}')
        return
    axes = AXES[stage]
    frame = A.select(df, base, A.STAGE_KEYS[stage], 'cv').rename(columns={f'cfg_{k}': label for k, label in axes})
    labels = [label for _, label in axes]
    layout = f'rows = {labels[0]}, columns = {labels[1]}' + (f', panels = {labels[2]}' if len(labels) > 2 else '')
    print(f'Stage {stage} ({frame["name"].nunique()} configurations, 5-fold CV): {layout}')
    grids(frame, *labels)


def spectral_grids(df, quick):
    """Spectral stage: lower x upper limit and range x binning, a) 5-fold CV and b) classic split."""
    base = R.get_base('spectral', quick)
    frame = pd.concat([A.select(df, base, ['lo', 'hi', 'bin'], kind) for kind in ('cv', 'classic')])
    split_names = {'cv': '5-fold CV', 'classic': 'classic split'}
    frame = frame.assign(split=ordered(frame['kind'].map(split_names), list(split_names.values())))
    label = lambda v: A.RANGE_LABEL.get(v, A.fmt(v))
    print(f'Spectral stage ({frame["name"].nunique()} configurations): wavelength range and binning')

    print('\n Lower x upper limit at the native resolution: rows = lower limit (nm), columns = upper limit (nm)')
    native = frame[frame['cfg_bin'] == 1]
    native = native.assign(lower=ordered(native['cfg_lo'].map(label), [label(v) for v in R.LOWER]),
                           upper=ordered(native['cfg_hi'].map(label), [label(v) for v in R.UPPER]))
    grids(native.rename(columns={'lower': 'lower limit (nm)', 'upper': 'upper limit (nm)'}),
          'lower limit (nm)', 'upper limit (nm)', 'split')

    print('\n Range x binning factor: rows = wavelength range (nm), columns = binning factor')
    sets = dict(zip(R.RANGE_SETS, A.SET_LABELS))
    binned = frame.assign(rng=[sets.get((lo, hi)) for lo, hi in zip(frame['cfg_lo'], frame['cfg_hi'])])
    binned = binned[binned['rng'].notna()]
    binned = binned.assign(rng=ordered(binned['rng'], A.SET_LABELS)).rename(
        columns={'rng': 'wavelength range (nm)', 'cfg_bin': 'binning factor'})
    grids(binned, 'wavelength range (nm)', 'binning factor', 'split')


def diagnostics_per_stage(df, quick):
    print('Training diagnostics per stage (a cell is the mean over the jobs of a configuration; - = no finished job)')
    for stage in STAGES:
        print('\n' + '=' * 110)
        if stage == 'spectral':
            try:
                spectral_grids(df, quick)
            except SystemExit as e:
                print(f'Spectral stage: {e}')
        else:
            stage_grids(stage, df, quick)


# ---------------------------------------------------------------------------
# 2. Summary: the final CNN and the time of all jobs
# ---------------------------------------------------------------------------
def span(t):
    return f'{len(t)} jobs, mean {seconds(t.mean())}, range {t.min():.0f}-{t.max():.0f} s'


def final_cnn(df, quick):
    """Time to train the chosen CNN: its CV folds and classic-split seeds, and the retraining of cnn_scatter.py."""
    print('1. Final CNN (configuration chosen by stages A, B, C; full spectrum)')
    try:
        cfg = R.get_base('spectral', quick)
    except SystemExit as e:
        print(f'   {e}')
        return
    print('   ' + ', '.join(f'{k} {cfg[k]:g}' for k in ARCH_KEYS))
    mine = df[(df['family'] == 'cnn') & (df['name'] == D.config_name('cnn', cfg))]
    for kind, text in (('cv', '5-fold CV'), ('classic', 'classic split')):
        t = mine.loc[mine['kind'] == kind, 'train_time_s']
        print(f'   {text:14s}: ' + (span(t) if len(t) else 'no jobs yet'))
    if len(mine):
        print(f'   epochs trained: mean {mine["epochs_trained"].mean():.0f}, '
              f'{mine["train_time_s"].sum() / mine["epochs_trained"].sum():.2f} s per epoch, '
              f'{int(mine["n_params"].iloc[0]):,} parameters')
    for data in D.DATASETS:                 # the networks of cnn_scatter.py, used for the retrieval
        path = os.path.join(D.results_dir(quick), 'final', f'{data}.json')
        if os.path.exists(path):
            with open(path) as f:
                info = json.load(f).get('info', {})
            if 'train_time_s' in info:
                print(f'   final network {data:10s}: trained once in {seconds(info["train_time_s"])}, '
                      f'{info["epochs_trained"]} epochs (best {info["best_epoch"]})')
            else:
                print(f'   final network {data:10s}: no training time stored in {path}')
        else:
            print(f'   final network {data:10s}: not trained yet (python cnn_scatter.py {data})')


def all_jobs(df, quick):
    print('\n2. All jobs (sum of the training times)')
    stage = df['name'].map(stage_of_name(quick))
    df = df.assign(group=np.where(df['family'] == 'cnn', 'CNN stage ' + stage.fillna('other'), df['family']))
    rows = []
    for group, g in df.groupby('group'):
        t, epochs = g['train_time_s'], g['epochs_trained'].sum()
        rows.append(dict(group=group, jobs=len(g), total_h=t.sum() / 3600, mean_s=t.mean(), max_s=t.max(),
                         s_per_epoch=t.sum() / epochs if epochs > 0 else np.nan))
    table = pd.DataFrame(rows)
    table['order'] = table['group'].map(lambda x: (0, STAGES.index(x[10:])) if x[10:] in STAGES else (1, 0))
    table = table.sort_values(['order', 'group']).drop(columns='order')
    table.loc[len(table)] = dict(group='all', jobs=len(df), total_h=df['train_time_s'].sum() / 3600,
                                 mean_s=df['train_time_s'].mean(), max_s=df['train_time_s'].max(), s_per_epoch=np.nan)
    print(table.to_string(index=False, na_rep='-', float_format=lambda x: f'{x:.1f}'))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--quick', action='store_true', help='the results of the --quick runs')
    args = p.parse_args(argv)
    results_dir = D.results_dir(args.quick)
    df = D.load_jobs(results_dir)
    print(f'results: {results_dir}  ({len(df)} finished jobs)\n')
    if df.empty:
        raise SystemExit('no jobs found')
    diagnostics_per_stage(df, args.quick)
    print('\n' + '=' * 110 + '\nSummary\n' + '=' * 110)
    final_cnn(df, args.quick)
    all_jobs(df, args.quick)


if __name__ == '__main__':
    main()