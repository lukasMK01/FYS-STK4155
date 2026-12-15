# ===========================================================================
#    _   ___
#   /_\ |_ _|   >80 % AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Most code written by AI, directed and checked by the author.
# ---------------------------------------------------------------------------
# Tool    : Claude (Anthropic), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : set up structure and wrote the first version of the script
# Author  : design, settings, paths, edits, tests
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

"""
cnn_compare_fenix.py
======================
Quick comparison of the simulated spectra of the case LUT with the measured AisaFENIX spectra: are they in the same
ranges, or are there differences large enough to give wrong results when the CNN is applied to the FENIX data?

  python cnn_compare_fenix.py

1. Reads the cache of the case LUT (cnn_make_cache.py) and the FENIX file and converts the radiance to
   transmittance in exactly the same way as cnn_retrieve.py (same solar irradiance, SZA and RAD_FACTOR: the
   settings are taken from there, change them below to test other values).
2. Prints
   - the data and the effect of the solar zenith angle on T
   - the mean T in spectral windows, LUT range against FENIX
   - the share of FENIX values outside the LUT range (more than NOISE_MARGIN sigma beyond the lowest / highest LUT value)
   - the distance to the closest LUT spectrum (the misfit of cnn_retrieve.py) against the distance between LUT
     spectra and against what the noise alone would give, and the offset of FENIX relative to the closest LUT spectrum
3. Plots (figures/cnn_fenix_vs_lut.png)
   a) T: LUT range and FENIX     b) the same on a log axis (the CNN works with ln T)
   c) share of FENIX spectra outside the LUT range per channel
   d) ln(T FENIX / T closest LUT spectrum) per channel, with the 1 sigma noise
   and panel a) alone (figures/cnn_fenix_vs_lut_transmittance.png), the T the CNN sees, with the unit sr-1
Needs xarray and netcdf4 for the FENIX file.
"""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cnn_analyse as A
import cnn_data as D
import cnn_retrieve as RT

try:
    from cmcrameri import cm as cmc
    CM = cmc.batlow
except ImportError:                      # cmcrameri not installed
    CM = plt.get_cmap('viridis')

### fontsizes and figure settings (the figure is 12 inches wide)
label_fontsize = 14
title_fontsize = 16
tick_fontsize = 13
legend_fontsize = 11

# ---------------------------------------------------------------------------
# Settings (the first four are those of cnn_retrieve.py)
# ---------------------------------------------------------------------------
DATA = RT.DATA
FENIX_PATH = RT.FENIX_PATH
RAD_FACTOR = RT.RAD_FACTOR
SZA_FROM_TIME = RT.SZA_FROM_TIME

NOISE_MARGIN = 3        # a FENIX value is "outside" if it is more than this many sigma beyond the LUT range
OUTSIDE_FLAG = 20       # channels where more than this share (%) of the FENIX spectra is outside the LUT range are listed
OFFSET_FLAG = 10        # channels where the median difference to the closest LUT spectrum is larger (%) are listed
EXCESS_FLAG = 2         # misfit more than this many times what the noise alone gives = a real difference
# spectral windows (nm) with little gas absorption: the mean T of every spectrum in the window is compared
WINDOWS = [(380, 500), (500, 700), (700, 900), (1200, 1300), (1500, 1750), (2000, 2300)]


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def read_fenix(path):
    """Like cnn_retrieve.read_fenix, plus the wavelength coordinate of the file (None if it has none)."""
    import xarray as xr
    with xr.open_dataset(path) as f:
        time = f[RT.TIME_DIM].values
        L = f[RT.RAD_VAR].transpose(RT.TIME_DIM, RT.WL_DIM).values.astype(float)
        wl_file = f[RT.WL_DIM].values.astype(float) if RT.WL_DIM in f.coords else None
    return time, L, wl_file


def pct(x, q):
    """Percentiles over the spectra (first axis), ignoring NaN; NaN for a channel without any value."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanpercentile(x, q, axis=0)


def median(x):
    """Median ignoring NaN (NaN without a warning if there is no value)."""
    return float(pct(np.asarray(x, dtype=float).ravel()[:, None], 50)[0])


def window_mean(T, wl, lo, hi):
    """Mean T of every spectrum between lo and hi nm (NaN if the spectrum has no value there)."""
    X = T[:, (wl >= lo) & (wl < hi)]
    n = np.isfinite(X).sum(axis=1)
    return np.where(n > 0, np.where(np.isfinite(X), X, 0).sum(axis=1) / np.maximum(n, 1), np.nan)


def log_floor(T):
    return np.log(np.maximum(T, D.T_FLOOR))


# ---------------------------------------------------------------------------
# Analysis (prints, and returns what the figure needs)
# ---------------------------------------------------------------------------
def print_inputs(wl, time, wl_file, cos_lut, cos_used, T):
    sza_lut = np.rad2deg(np.arccos(cos_lut))
    t = pd.DatetimeIndex(time)
    print(f'FENIX: {len(time)} spectra, {t[0]:%Y-%m-%d %H:%M:%S} to {t[-1]:%H:%M:%S}, {wl.size} channels, '
          f'RAD_FACTOR {RAD_FACTOR}')
    if wl_file is None or wl_file.min() < 300:
        print('       the wavelength coordinate of the file holds indices, not nm: the channels are assumed to be '
              'those of the LUT (only their number is checked)')
    else:
        diff = np.abs(wl_file - wl).max()
        print(f'       wavelengths of the file against the LUT: largest difference {diff:.2f} nm'
              + ('   <-- the channels differ, resample the FENIX spectra first' if diff > 1 else ''))
    finite = np.isfinite(T)
    print(f'       finite values {100 * finite.mean():.1f} %, T <= 0 in {100 * (T[finite] <= 0).mean():.1f} % of them '
          f'(the CNN floors T at {D.T_FLOOR:g})')
    measured = finite.any(axis=0)
    if not measured.all():
        print(f'       no value in any spectrum: {(~measured).sum()} channels ({RT.wl_ranges(wl, ~measured)})')

    # T = pi L / (F0 cos SZA): the SZA used for the conversion scales T directly
    sza_t = RT.solar_zenith(time)
    cos_alt = cos_lut if SZA_FROM_TIME else np.cos(np.deg2rad(sza_t))
    factor = cos_used / cos_alt
    print(f'SZA:   LUT {sza_lut:.2f} deg, time stamps {sza_t.min():.2f}-{sza_t.max():.2f} deg. T was converted with '
          f'{"the time stamps" if SZA_FROM_TIME else "the SZA of the LUT"}; with the other choice it would be '
          f'{"x" + format(factor.min(), ".3f") + " to x" + format(factor.max(), ".3f")}')


def window_table(T_lut, T, wl):
    """Mean T in spectral windows: the range of the LUT clouds against the FENIX spectra."""
    rows = []
    for lo, hi in WINDOWS:
        a, b = window_mean(T_lut, wl, lo, hi), window_mean(T, wl, lo, hi)
        b = b[np.isfinite(b)]
        if b.size == 0:
            rows.append({'window (nm)': f'{lo}-{hi}'})
            continue
        rows.append({'window (nm)': f'{lo}-{hi}', 'LUT min': a.min(), 'LUT median': np.median(a), 'LUT max': a.max(),
                     'FENIX 5 %': np.percentile(b, 5), 'FENIX median': np.median(b), 'FENIX 95 %': np.percentile(b, 95),
                     'below LUT min (%)': 100 * np.mean(b < a.min()), 'above LUT max (%)': 100 * np.mean(b > a.max())})
    table = pd.DataFrame(rows)
    print('\nMean T in spectral windows (every spectrum averaged over the window first):')
    if len(table.columns) > 1:
        number = lambda v, f: '-' if np.isnan(v) else format(v, f)
        formatters = {c: (lambda v: number(v, '.0f')) if '%)' in c else (lambda v: number(v, '.3f'))
                      for c in table.columns if c != 'window (nm)'}
        print(table.to_string(index=False, formatters=formatters))
    return table


def range_check(T_lut, T, wl, sigma):
    """Share of the FENIX spectra below / above the range of the LUT, per channel."""
    lo, hi = T_lut.min(axis=0), T_lut.max(axis=0)
    finite = np.isfinite(T)
    n = np.maximum(finite.sum(axis=0), 1)
    below = ((T < lo - NOISE_MARGIN * sigma) & finite).sum(axis=0)
    above = ((T > hi + NOISE_MARGIN * sigma) & finite).sum(axis=0)
    p_below, p_above = 100 * below / n, 100 * above / n
    p_below[~finite.any(axis=0)] = p_above[~finite.any(axis=0)] = np.nan
    print(f'\nFENIX values outside the LUT range (more than {NOISE_MARGIN} sigma beyond the lowest / highest LUT value):')
    print(f'  below {100 * below.sum() / finite.sum():.1f} %, above {100 * above.sum() / finite.sum():.1f} % of all values')
    print(f'  channels where more than {OUTSIDE_FLAG} % of the spectra are below: {RT.wl_ranges(wl, p_below > OUTSIDE_FLAG) or "none"}')
    print(f'  channels where more than {OUTSIDE_FLAG} % of the spectra are above: {RT.wl_ranges(wl, p_above > OUTSIDE_FLAG) or "none"}')
    return lo, hi, p_below, p_above


def nearest_lut(T_lut, T, wl, sigma):
    """Closest LUT spectrum of every FENIX spectrum (as in cnn_retrieve.retrieve) and the difference to it."""
    measured = np.isfinite(T).any(axis=0)
    good = np.isfinite(T[:, measured]).mean(axis=1) >= RT.MIN_VALID
    if not good.any():
        raise ValueError(f'No FENIX spectrum has {RT.MIN_VALID:.0%} finite values: check the file and RAD_FACTOR')
    T_in = RT.fill_from_lut(T[good], T_lut)                       # what the CNN would get
    use = measured & (np.median(T_lut, axis=0) > 0.01)            # not the saturated absorption bands
    lnA, lnB = log_floor(T_lut[:, use]), log_floor(T_in[:, use])
    d = RT.sq_dist(lnB, lnA)
    nearest = d.argmin(axis=1)
    misfit = 100 * np.sqrt(d.min(axis=1) / use.sum())
    spacing = RT.sq_dist(lnA, lnA)
    spacing[spacing < 1e-6] = np.inf
    spacing = 100 * np.sqrt(np.median(spacing.min(axis=1)) / use.sum())

    T_near = T_lut[nearest]
    # difference per channel (%) of the measured spectrum (without the filled channels) to the closest LUT spectrum
    resid = 100 * (log_floor(T[good]) - log_floor(T_near))
    resid[:, ~use] = np.nan
    # what noise alone gives: ln(T + sigma z1) (1 + gain z2) has the standard deviation sqrt((sigma / T)^2 + gain^2)
    noise = 100 * np.sqrt((sigma / np.maximum(T_near, D.T_FLOOR)) ** 2 + D.GAIN ** 2)
    noise_misfit = np.sqrt((noise[:, use] ** 2).mean(axis=1))
    excess = misfit / noise_misfit

    print(f'\nClosest LUT spectrum (rms of ln T over {use.sum()} channels without saturated absorption), '
          f'{good.sum()} of {len(T)} spectra:')
    print(f'  misfit                                 median {np.median(misfit):.1f} %, 95 % of the spectra below {np.percentile(misfit, 95):.1f} %')
    print(f'  noise alone would give                 median {np.median(noise_misfit):.1f} % (depends on how dark the spectrum is)')
    print(f'  misfit / noise                         median {np.median(excess):.1f}, 95 % below {np.percentile(excess, 95):.1f}; '
          f'more than {EXCESS_FLAG} times the noise: {100 * np.mean(excess > EXCESS_FLAG):.0f} % of the spectra')
    print(f'  typical distance between LUT spectra  {spacing:.1f} % (the LUT grid itself limits the misfit to about this)')
    med = pct(resid, 50)
    print(f'  median offset of FENIX against the closest LUT spectrum: all channels {median(med):+.1f} %, '
          f'VNIR {median(med[wl < D.DETECTOR_NM]):+.1f} %, SWIR {median(med[wl >= D.DETECTOR_NM]):+.1f} %')
    print(f'  channels where FENIX is more than {OFFSET_FLAG} % higher: {RT.wl_ranges(wl, med > OFFSET_FLAG) or "none"}')
    print(f'  channels where FENIX is more than {OFFSET_FLAG} % lower:  {RT.wl_ranges(wl, med < -OFFSET_FLAG) or "none"}')
    return dict(resid=resid, noise=noise, misfit=misfit, excess=excess, spacing=spacing, use=use, offset=med)


def print_summary(table, rng, near):
    lo, hi, p_below, p_above = rng
    flags = []
    out = table.dropna(subset=['LUT min']) if 'LUT min' in table else table.iloc[:0]
    for _, r in out.iterrows():
        if r['FENIX median'] < r['LUT min'] or r['FENIX median'] > r['LUT max']:
            flags.append(f'median of FENIX outside the LUT range in the window {r["window (nm)"]} nm')
    if np.median(near['excess']) > EXCESS_FLAG:
        flags.append(f'the typical FENIX spectrum is more than {EXCESS_FLAG} times further from the closest LUT spectrum '
                     'than noise explains: it is outside what the CNN was trained on (the CNN extrapolates)')
    if np.isfinite(near['offset']).any() and np.nanmax(np.abs(near['offset'])) > OFFSET_FLAG:
        flags.append(f'systematic difference of more than {OFFSET_FLAG} % in some channels (see panel d)')
    print('\nSummary:' + (' no large differences found (still check the figure).' if not flags else ''))
    for f in flags:
        print('  - ' + f)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def legend(ax, ncol):
    """Legend above the panel, on the right (the title is on the left)."""
    ax.legend(fontsize=legend_fontsize, ncol=ncol, loc='lower right', bbox_to_anchor=(1, 1), frameon=False)


def draw_spectra(ax, wl, T_lut, T, floor=lambda x: x):
    """LUT range and FENIX spectra on one axis (floor: the CNN floor for log axes)."""
    lut0, lut5, lut50, lut95, lut100 = np.percentile(T_lut, [0, 5, 50, 95, 100], axis=0)
    f5, f50, f95 = pct(T, [5, 50, 95])
    ax.fill_between(wl, floor(lut0), floor(lut100), color='0.55', alpha=0.25, lw=0, label='LUT range (min-max)')
    ax.fill_between(wl, floor(lut5), floor(lut95), color='0.55', alpha=0.45, lw=0, label='LUT 5-95 %')
    ax.plot(wl, floor(lut50), color='0.25', lw=1.2, label='LUT median')
    ax.fill_between(wl, floor(f5), floor(f95), color=CM(0.25), alpha=0.35, lw=0, label='FENIX 5-95 %')
    ax.plot(wl, floor(f50), color=CM(0.25), lw=1.6, label='FENIX median')


def plot_transmittance(wl, T_lut, T):
    """Panel a) alone: the T the CNN sees (pi L / (F0 cos SZA)), with the unit sr-1 on the axis."""
    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    draw_spectra(ax, wl, T_lut, T)
    ax.axvline(D.DETECTOR_NM, color='0.4', lw=0.8, ls='-.')                     # VNIR / SWIR detector boundary
    # ax.set_title('Transmittance of the LUT and the FENIX spectra', fontsize=title_fontsize)
    ax.set_xlabel('wavelength (nm)', fontsize=label_fontsize)
    ax.set_ylabel(r'Transmittance (sr$^{-1}$)', fontsize=label_fontsize)
    ax.set_xlim(wl.min(), wl.max())
    ax.tick_params(axis='both', labelsize=tick_fontsize)
    legend(ax, 5)
    A.save_fig(fig, 'fenix_vs_lut_transmittance')


def plot(wl, T_lut, T, sigma, rng, near):
    p_below, p_above = rng[2:]
    c_fenix, c_below, c_above = CM(0.25), CM(0.0), CM(0.8)
    fig, axes = plt.subplots(4, 1, figsize=(12, 13), sharex=True, constrained_layout=True)
    titles = ['a) Transmittance', 'b) Transmittance, log axis', 'c) FENIX spectra outside the LUT range',
              'd) FENIX relative to the closest LUT spectrum']

    for k, (ax, log) in enumerate(zip(axes[:2], (False, True))):
        floor = (lambda x: np.maximum(x, D.T_FLOOR)) if log else (lambda x: x)      # the CNN floors T before the log
        draw_spectra(ax, wl, T_lut, T, floor=floor)
        if log:
            ax.set_yscale('log')
            ax.plot(wl, sigma, color='0.2', lw=1, ls=':', label=r'noise $\sigma$')
            ax.set_ylim(D.T_FLOOR, 1.5)
        ax.set_ylabel('T', fontsize=label_fontsize)
        legend(ax, 5 if not log else 6)

    ax = axes[2]
    ax.fill_between(wl, 0, p_below, color=c_below, alpha=0.7, lw=0, label='below the LUT range')
    ax.fill_between(wl, 0, p_above, color=c_above, alpha=0.7, lw=0, label='above the LUT range')
    ax.set_ylim(0, 100)
    ax.set_ylabel(f'% of FENIX spectra\n(beyond {NOISE_MARGIN} sigma)', fontsize=label_fontsize)
    legend(ax, 2)

    ax = axes[3]
    r16, r50, r84 = pct(near['resid'], [16, 50, 84])
    band = np.median(near['noise'], axis=0)
    band[~near['use']] = np.nan
    ax.fill_between(wl, r16, r84, color=c_fenix, alpha=0.35, lw=0, label='16-84 %')
    ax.plot(wl, r50, color=c_fenix, lw=1.6, label='median')
    ax.plot(wl, band, color='0.2', lw=1, ls='--', label=r'$\pm 1\sigma$ noise (dark noise + gain)')
    ax.plot(wl, -band, color='0.2', lw=1, ls='--')
    ax.fill_between(wl, 0, 1, where=~near['use'], transform=ax.get_xaxis_transform(), color='0.9', zorder=0,
                    label='not evaluated')
    ax.axhline(0, color='0.4', lw=0.8)
    lim = np.nanpercentile(np.abs(np.r_[r16, r84]), 98) * 1.3 if np.isfinite(r16).any() else 10
    ax.set_ylim(-max(lim, 10), max(lim, 10))
    ax.set_ylabel(r'ln(T$_{FENIX}$ / T$_{LUT}$) (%)', fontsize=label_fontsize)
    ax.set_xlabel('wavelength (nm)', fontsize=label_fontsize)
    legend(ax, 4)

    for ax, title in zip(axes, titles):
        ax.axvline(D.DETECTOR_NM, color='0.4', lw=0.8, ls='-.')                 # VNIR / SWIR detector boundary
        ax.set_title(title, fontsize=title_fontsize, loc='left', pad=28)       # the legend is between title and panel
        ax.tick_params(axis='both', labelsize=tick_fontsize)
        ax.set_xlim(wl.min(), wl.max())
    A.save_fig(fig, 'fenix_vs_lut')


# ---------------------------------------------------------------------------
def main():
    paths = D.DATASETS[DATA]
    with np.load(paths['cache']) as c:
        if 'solar_irradiance' not in c.files:
            raise KeyError('The cache has no solar_irradiance: build it with cnn_make_cache.py')
        wl, F0, cos_lut = c['wavelength'].astype(float), c['solar_irradiance'], float(c['cos_sza'])
    ds = D.prepare(paths['cache'], paths['noise'], verbose=False)          # cloudy LUT spectra and the noise sigma
    T_lut, sigma = ds['T'].astype(float), ds['sigma']
    print(f'LUT:   {DATA}, {len(T_lut)} cloudy spectra, {wl.size} channels, {wl.min():.0f}-{wl.max():.0f} nm, '
          f'T between {T_lut.min():.4f} and {T_lut.max():.3f}')

    time, L, wl_file = read_fenix(FENIX_PATH)
    if L.shape[1] != wl.size:
        raise ValueError(f'The FENIX spectra have {L.shape[1]} channels, the LUT {wl.size}')
    cos_used = np.cos(np.deg2rad(RT.solar_zenith(time))) if SZA_FROM_TIME else cos_lut
    T = D.radiance_to_transmittance(L * RAD_FACTOR, F0, cos_used)

    print_inputs(wl, time, wl_file, cos_lut, cos_used, T)
    table = window_table(T_lut, T, wl)
    rng = range_check(T_lut, T, wl, sigma)
    near = nearest_lut(T_lut, T, wl, sigma)
    print_summary(table, rng, near)
    plot(wl, T_lut, T, sigma, rng, near)
    plot_transmittance(wl, T_lut, T)


if __name__ == '__main__':
    main()