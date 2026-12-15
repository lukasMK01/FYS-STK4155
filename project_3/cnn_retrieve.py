# ===========================================================================
#    _   ___
#   /_\ |_ _|   >80 % AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Most code written by AI, directed and checked by the author.
# ---------------------------------------------------------------------------
# Tool    : Claude (Anthropic), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : pulled together code snippets, wrote functions, added docstrings, comments, and main()
# Author  : design, settings, paths, edits, tests and some functions (e.g. read_fenix)
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================
"""
cnn_retrieve.py
=================
Retrieval of the four cloud parameters from measured AisaFENIX spectra with the CNN that cnn_scatter.py trained on
the case LUT.

  python cnn_retrieve.py

Steps
  1. radiance -> transmittance, T = pi L / (F0 cos SZA): the same function and the same solar irradiance as for the
     LUT (cnn_data.radiance_to_transmittance). The wavelengths come from the LUT; the FENIX file only has indices.
  2. spectra with fewer than MIN_VALID finite channels are skipped; missing channels are filled from the closest
     LUT spectrum (the network needs a value in every channel)
  3. the CNN retrieves reff_liq, reff_ice, tau_total, f_ice (no noise is added: the measurement has its own)
  4. lut_misfit: rms difference of ln T (in %) between the measured spectrum and the closest LUT spectrum. Far above
     lut_spacing (the typical distance between LUT spectra) = the spectrum is outside the LUT and the CNN extrapolates.
  5. everything is saved as netCDF (one value per time step); cnn_timeseries.py plots it
Needs xarray and netcdf4 for the files; tensorflow for the network.
"""
import os

import numpy as np
import pandas as pd

import cnn_cnn
import cnn_data as D

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
DATA = 'case260213'
FENIX_PATH = f'{D.SIMS}/fenix/fenix_subset_20260213_1400-1430_small.nc'
MODEL_PATH = os.path.join(D.results_dir(), 'final', DATA)          # written by cnn_scatter.py (without .keras)
OUT_PATH = f'{D.SIMS}/fenix_retrievals/fenix_20260213_1400-1430_{DATA}_retrieval.nc'

RAD_VAR, TIME_DIM, WL_DIM = 'radiance', 'time', 'wavelength'      # names in the FENIX file
# FENIX radiance * RAD_FACTOR must be in the units of the LUT (mW m-2 nm-1 sr-1). 1.0 = it already is.
# Use it for a calibration or unit factor, e.g. 0.975 if the solar irradiance of the LUT is for 1 AU and the
# measurement is from mid-February (Earth-Sun distance 0.987 AU: the real irradiance, and so the measured radiance,
# is 2.6 % higher than for 1 AU).
RAD_FACTOR = 1.0
SZA_FROM_TIME = True       # False: the SZA of the LUT for every spectrum; True: the SZA at every time stamp
LAT, LON = 47.07, 7.87      # Eriswil, for SZA_FROM_TIME
MIN_VALID = 0.9             # skip spectra with fewer finite values (counted in the channels that have data)


# ---------------------------------------------------------------------------
# Helper functions (numpy only)
# ---------------------------------------------------------------------------
def solar_zenith(time, lat=LAT, lon=LON):
    """Solar zenith angle (deg) for UTC time stamps: low-precision formulas of the Astronomical Almanac (about 0.02 deg, no refraction)."""
    t = pd.DatetimeIndex(time)
    n = np.asarray((t - pd.Timestamp('2000-01-01 12:00')) / pd.Timedelta(days=1), dtype=float)    # days since J2000
    ecl_lon = np.deg2rad(280.460 + 0.9856474 * n + 1.915 * np.sin(np.deg2rad(357.528 + 0.9856003 * n))
                         + 0.020 * np.sin(np.deg2rad(2 * (357.528 + 0.9856003 * n))))              # ecliptic longitude of the sun
    obliquity = np.deg2rad(23.439 - 0.0000004 * n)
    right_asc = np.arctan2(np.cos(obliquity) * np.sin(ecl_lon), np.cos(ecl_lon))
    decl = np.arcsin(np.sin(obliquity) * np.sin(ecl_lon))
    hour_angle = np.deg2rad(15 * (18.697374558 + 24.06570982441908 * n) + lon) - right_asc          # Greenwich sidereal time + lon - RA
    lat = np.deg2rad(lat)
    cos_z = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(hour_angle)
    return np.rad2deg(np.arccos(np.clip(cos_z, -1, 1)))


def fill_from_lut(T, T_lut):
    """NaN channels get the values of the LUT spectrum closest to the measurement in its valid channels."""
    T = T.copy()
    ln_lut = np.log(np.maximum(T_lut, D.T_FLOOR))
    for row in T:
        bad = ~np.isfinite(row)
        if bad.any():
            d = ((ln_lut[:, ~bad] - np.log(np.maximum(row[~bad], D.T_FLOOR))) ** 2).sum(axis=1)
            row[bad] = T_lut[np.argmin(d), bad]
    return T


def sq_dist(X, Y):
    """Squared euclidean distance between all rows of X and all rows of Y."""
    return np.maximum((X ** 2).sum(1)[:, None] + (Y ** 2).sum(1)[None, :] - 2 * X @ Y.T, 0)


def wl_ranges(wl, mask):
    """'1340-1450 nm, 1800-1960 nm' for the channels in mask."""
    idx = np.flatnonzero(mask)
    groups = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    return ', '.join(f'{wl[g[0]]:.0f}-{wl[g[-1]]:.0f} nm' for g in groups if g.size)


def retrieve(L, wl, F0, cos_sza, T_lut, predict, min_valid=MIN_VALID):
    """
    L: measured radiance (n_time, n_channels) in the units of the LUT; T_lut: the cloudy LUT spectra.
    Returns a dict with one value per time step (NaN where the spectrum is skipped) and a dict of numbers.
    """
    n_time = len(L)
    T = D.radiance_to_transmittance(L, F0, cos_sza)

    # spectra to retrieve; channels without data in any spectrum do not count against a spectrum
    measured = np.isfinite(T).any(axis=0)
    frac_valid = np.isfinite(T[:, measured]).mean(axis=1) if measured.any() else np.zeros(n_time)
    good = frac_valid >= min_valid
    print(f'{n_time} spectra, {good.sum()} with at least {min_valid:.0%} finite values are retrieved')
    if not measured.all():
        print(f'  {(~measured).sum()} channels have no value in any spectrum ({wl_ranges(wl, ~measured)}); '
              f'the CNN gets the values of the closest LUT spectrum there')
    if not good.any():
        raise ValueError(f'No spectrum has {min_valid:.0%} finite values (median {np.median(frac_valid):.0%}). '
                         f'Check the radiance in the FENIX file or lower MIN_VALID.')
    T_in = fill_from_lut(T[good], T_lut)

    # unit check: the measured transmittance should overlap the range of the cloudy LUT spectra
    i870 = int(np.argmin(np.abs(wl - 870)))
    print(f'  T at {wl[i870]:.0f} nm: measured {np.percentile(T_in[:, i870], 5):.3f}-'
          f'{np.percentile(T_in[:, i870], 95):.3f} (5-95 %), cloudy LUT {T_lut[:, i870].min():.3f}-'
          f'{T_lut[:, i870].max():.3f}. If these do not overlap, check RAD_FACTOR and the units.')

    Y = predict(T_in)

    # distance to the closest LUT spectrum, in ln T over the measured channels outside the saturated absorption bands
    use = measured & (np.median(T_lut, axis=0) > 0.01)
    A = np.log(np.maximum(T_lut[:, use], D.T_FLOOR))
    B = np.log(np.maximum(T_in[:, use], D.T_FLOOR))
    misfit = 100 * np.sqrt(sq_dist(B, A).min(axis=1) / use.sum())
    spacing = sq_dist(A, A)
    spacing[spacing < 1e-6] = np.inf                       # the spectrum itself and identical copies
    lut_spacing = 100 * np.sqrt(np.median(spacing.min(axis=1)) / use.sum())

    def full(values):
        out = np.full(n_time, np.nan)
        out[good] = values
        return out

    results = {name: full(Y[:, j]) for j, name in enumerate(D.TARGETS)}
    results['lut_misfit'] = full(misfit)
    results['valid'] = good.astype('int8')
    return results, dict(lut_spacing=float(lut_spacing), n_retrieved=int(good.sum()))


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
def read_fenix(path):
    import xarray as xr
    with xr.open_dataset(path) as f:
        time = f[TIME_DIM].values
        L = f[RAD_VAR].transpose(TIME_DIM, WL_DIM).values.astype(float)
    return time, L


def write_retrieval(path, time, results, attrs):
    import xarray as xr
    out = xr.Dataset({k: (TIME_DIM, v) for k, v in results.items()}, coords={TIME_DIM: time}, attrs=attrs)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    out.to_netcdf(path)


def main():
    with np.load(D.DATASETS[DATA]['cache']) as c:
        if 'solar_irradiance' not in c.files:
            raise KeyError('The cache has no solar_irradiance: build it with cnn_make_cache.py')
        wl, F0, cos_sza_lut = c['wavelength'].astype(float), c['solar_irradiance'], float(c['cos_sza'])
        T_lut = c['transmittance'].astype(float)
        cloudy = (c['tau_liq'] + c['tau_ice'] > 0) & np.isfinite(T_lut).all(axis=1)
    T_lut = T_lut[cloudy]

    predict = cnn_cnn.load_cnn(MODEL_PATH)
    if len(predict.meta['wavelength']) != wl.size or not np.allclose(predict.meta['wavelength'], wl):
        raise ValueError('The network was trained on other channels than the LUT cache has '
                         '(another wavelength range or binning?)')

    time, L = read_fenix(FENIX_PATH)
    if L.shape[1] != wl.size:
        raise ValueError(f'The FENIX spectra have {L.shape[1]} channels, the LUT {wl.size}')
    print(f'FENIX: {len(time)} spectra, {pd.Timestamp(time[0]):%Y-%m-%d %H:%M:%S} to {pd.Timestamp(time[-1]):%H:%M:%S}')

    sza_text = f'SZA of the LUT, {np.rad2deg(np.arccos(cos_sza_lut)):.4f} deg'
    cos_sza = cos_sza_lut
    if SZA_FROM_TIME:
        sza = solar_zenith(time)
        cos_sza = np.cos(np.deg2rad(sza))
        sza_text = f'SZA from the time stamps, {sza.min():.1f}-{sza.max():.1f} deg'
    print(f'transmittance with {sza_text}, RAD_FACTOR = {RAD_FACTOR}')

    results, info = retrieve(L * RAD_FACTOR, wl, F0, cos_sza, T_lut, predict)
    for name in D.TARGETS:
        lo, med, hi = np.nanpercentile(results[name], [16, 50, 84])
        print(f'  {name:10s} median {med:8.3f}   16-84 %: {lo:.3f} - {hi:.3f}')
    print(f'  lut_misfit median {np.nanmedian(results["lut_misfit"]):.1f} %  '
          f'(typical distance between LUT spectra: {info["lut_spacing"]:.1f} %)')

    write_retrieval(OUT_PATH, time, results,
                    attrs=dict(fenix_file=FENIX_PATH, model=MODEL_PATH, data=DATA, sza_info=sza_text,
                               rad_factor=RAD_FACTOR, lut_spacing=info['lut_spacing'],
                               notes='lut_misfit: rms ln T difference to the closest LUT spectrum (%); lut_spacing: '
                                     'median of that distance between LUT spectra; valid: 1 = spectrum retrieved.'))
    print(f'saved: {OUT_PATH}')


if __name__ == '__main__':
    main()