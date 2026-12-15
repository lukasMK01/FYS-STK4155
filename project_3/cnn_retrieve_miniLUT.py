# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (skeleton)
#  / _ \ | |    Level 3 of 4
# /_/ \_\___|   mixed development of structure and content, based on cnn_retrieve.py
# ---------------------------------------------------------------------------
# Tool    : Claude (Anthropic), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : set up structure and wrote the first version of the script
# Author  : code snippets and functions (e.g. read_solar, plotting) used in research work
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================
"""
cnn_retrieve_miniLUT.py
=========================
A test: the CNN trained on the miniLUT (cnn_scatter.py miniLUT) retrieves the four cloud parameters from the
AisaFENIX spectra of fenix_subset2 and plots them against time. There is no reference data; the last panel (distance
to the closest LUT spectrum) shows where the spectra are outside the LUT and the CNN extrapolates.

  python cnn_retrieve_miniLUT.py

How it works (the retrieval itself is retrieve() of cnn_retrieve.py)
  - the FENIX radiance (already on the LUT channels) is multiplied by RAD_FACTOR and converted to transmittance with
    the solar irradiance file of the miniLUT: T = pi L / (F0 cos SZA), as for the training spectra
  - spectra with fewer than MIN_VALID finite channels are skipped, missing channels are filled from the closest
    LUT spectrum, and the CNN retrieves reff_liq, reff_ice, tau_total, f_ice
Writes the retrieval to OUT_PATH (netCDF) and the figure ./figures/cnn_fenix_subset2_miniLUT_timeseries.png.
Needs xarray and netcdf4 for the files, tensorflow for the network.
"""
import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cnn_cnn
import cnn_data as D
import cnn_retrieve as RT

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
FENIX_PATH = f'./data/fenix_subset2.nc'            # radiance (time, wavelength) on the LUT channels
SOLAR_PATH = './data/NewGuey2003_convolved.nc'                           # solar irradiance (mW m-2 nm-1) on the 452 channels
MODEL_PATH = os.path.join(D.results_dir(), 'final', 'miniLUT')      # written by cnn_scatter.py (without .keras)
OUT_PATH = f'{D.SIMS}/fenix_retrievals/fenix_subset2_miniLUT_retrieval.nc'

RAD_FACTOR = 1.0            # FENIX radiance * RAD_FACTOR must be in the LUT's units (mW m-2 nm-1 sr-1); 1.0 = it is
SZA_FROM_TIME = False       # False: the SZA of the LUT (60 deg) for every spectrum; True: the SZA at every time stamp
PHASE_MIN = 0.05            # the r_eff of a phase is shown where the phase has at least this fraction of tau
TAU_LOG = False             # True: logarithmic axis for the optical thickness, False: linear axis

FONT_LABEL, FONT_TITLE, FONT_TICK, FONT_LEGEND = 14, 16, 13, 11
FIG_WIDTH = 12
FIG_DIR = './figures'
DPI = 500
C_LIQ, C_ICE = '#1baf7a', '#6250d6'         # liquid, ice


# ---------------------------------------------------------------------------
# Solar irradiance
# ---------------------------------------------------------------------------
def read_solar(path, wl):
    """Solar irradiance of the file on the channels of the cache (same reading as in cnn_make_cache.py)."""
    import xarray as xr
    with xr.open_dataset(path) as solar:
        var = solar['irradiance'] if 'irradiance' in solar else solar[list(solar.data_vars)[0]]
        F0 = np.asarray(var.values, dtype=float).squeeze()
        if F0.shape != wl.shape:
            raise ValueError(f'The solar irradiance has shape {F0.shape}, the cache has {wl.size} channels')
        if 'wavelength' in solar.coords:
            d = float(np.abs(solar['wavelength'].values - wl).max())
            print(f'solar file: largest wavelength difference to the cache {d:.2f} nm' + ('   <-- CHECK' if d > 1 else ''))
    return F0


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def break_gaps(time, *arrays, factor=5):
    """Put a NaN where the time step is more than `factor` times the median step, so that no line crosses a gap."""
    if len(time) < 3:
        return (time,) + arrays
    dt = np.diff(time) / np.timedelta64(1, 's')
    cut = np.flatnonzero(dt > factor * np.median(dt)) + 1
    return (np.insert(time, cut, time[cut - 1]),) + tuple(np.insert(a, cut, np.nan) for a in arrays)


def plot_timeseries(time, res, lut_spacing, path):
    f_ice = res['f_ice']
    reff_liq = np.where(f_ice <= 1 - PHASE_MIN, res['reff_liq'], np.nan)      # the r_eff of an absent phase is untrained
    reff_ice = np.where(f_ice >= PHASE_MIN, res['reff_ice'], np.nan)
    t, tau, f, r_liq, r_ice, misfit = break_gaps(time, res['tau_total'], f_ice, reff_liq, reff_ice, res['lut_misfit'])

    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(FIG_WIDTH, 0.85 * FIG_WIDTH), layout='constrained')
    axes[0].plot(t, tau, '-o', color='k', ms=2.5, lw=0.8)
    if TAU_LOG:
        axes[0].set_yscale('log')
    else:
        axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel(r'$\tau_\mathrm{total}$', fontsize=FONT_LABEL)
    axes[0].set_title('a) Total optical thickness', loc='left', fontsize=FONT_TITLE)

    axes[1].plot(t, f, '-o', color='k', ms=2.5, lw=0.8)
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].set_ylabel(r'$f_\mathrm{ice}$', fontsize=FONT_LABEL)
    axes[1].set_title('b) Ice fraction', loc='left', fontsize=FONT_TITLE)

    axes[2].plot(t, r_liq, '-o', color=C_LIQ, ms=2.5, lw=0.8, label='liquid')
    axes[2].plot(t, r_ice, '-o', color=C_ICE, ms=2.5, lw=0.8, label='ice')
    axes[2].set_ylabel(r'$r_\mathrm{eff}$ ($\mu$m)', fontsize=FONT_LABEL)
    axes[2].set_title(f'c) Effective radii (where the phase has $\\geq${100 * PHASE_MIN:.0f} % of $\\tau$)',
                      loc='left', fontsize=FONT_TITLE)
    axes[2].legend(loc='upper right', ncol=2, fontsize=FONT_LEGEND)

    axes[3].plot(t, misfit, '-o', color='k', ms=2.5, lw=0.8)
    axes[3].axhline(lut_spacing, color='0.4', ls='--', lw=1, label='typical distance between LUT spectra')
    axes[3].set_ylim(bottom=0)
    axes[3].set_ylabel('LUT misfit (%)', fontsize=FONT_LABEL)
    axes[3].set_title('d) Distance to the closest LUT spectrum (rms of ln T)', loc='left', fontsize=FONT_TITLE)
    axes[3].legend(loc='upper right', fontsize=FONT_LEGEND)

    for ax in axes:
        ax.tick_params(labelsize=FONT_TICK)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    axes[-1].set_xlabel(f'Time on {pd.Timestamp(time[0]):%Y-%m-%d}', fontsize=FONT_LABEL)
    # fig.suptitle('CNN (miniLUT) retrieval, fenix_subset2', fontsize=FONT_TITLE)

    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'figure: {path}')


# ---------------------------------------------------------------------------
def main():
    with np.load(D.DATASETS['miniLUT']['cache']) as c:
        wl, T_lut = c['wavelength'].astype(float), c['transmittance'].astype(float)
        cos_sza_lut = float(c['cos_sza'])
        cloudy = (c['tau_liq'] + c['tau_ice'] > 0) & np.isfinite(T_lut).all(axis=1)

    predict = cnn_cnn.load_cnn(MODEL_PATH)
    if len(predict.meta['wavelength']) != wl.size or not np.allclose(predict.meta['wavelength'], wl):
        raise ValueError('The network was trained on other channels than the miniLUT cache has')

    F0 = read_solar(SOLAR_PATH, wl)
    time, L = RT.read_fenix(FENIX_PATH)
    if L.shape[1] != wl.size:
        raise ValueError(f'The FENIX spectra have {L.shape[1]} channels, the LUT {wl.size}')
    print(f'FENIX: {len(time)} spectra, {pd.Timestamp(time[0]):%Y-%m-%d %H:%M:%S} to {pd.Timestamp(time[-1]):%H:%M:%S}')

    cos_sza = cos_sza_lut
    sza_text = f'SZA of the LUT, {np.rad2deg(np.arccos(cos_sza_lut)):.1f} deg'
    if SZA_FROM_TIME:
        sza = RT.solar_zenith(time)
        cos_sza = np.cos(np.deg2rad(sza))
        sza_text = f'SZA from the time stamps, {sza.min():.1f}-{sza.max():.1f} deg'
    print(f'transmittance with {sza_text}, RAD_FACTOR = {RAD_FACTOR}')

    results, info = RT.retrieve(L * RAD_FACTOR, wl, F0, cos_sza, T_lut[cloudy], predict)
    for name in D.TARGETS:
        lo, med, hi = np.nanpercentile(results[name], [16, 50, 84])
        print(f'  {name:10s} median {med:8.3f}   16-84 %: {lo:.3f} - {hi:.3f}')
    print(f'  lut_misfit median {np.nanmedian(results["lut_misfit"]):.1f} %  '
          f'(typical distance between LUT spectra: {info["lut_spacing"]:.1f} %)')

    RT.write_retrieval(OUT_PATH, time, results,
                       attrs=dict(fenix_file=FENIX_PATH, model=MODEL_PATH, sza_info=sza_text, rad_factor=RAD_FACTOR,
                                  lut_spacing=info['lut_spacing'],
                                  notes='lut_misfit: rms ln T difference to the closest LUT spectrum (%); lut_spacing: '
                                        'median of that distance between LUT spectra; valid: 1 = spectrum retrieved.'))
    print(f'saved: {OUT_PATH}')
    plot_timeseries(time, results, info['lut_spacing'], os.path.join(FIG_DIR, 'cnn_fenix_subset2_miniLUT_timeseries.png'))


if __name__ == '__main__':
    main()