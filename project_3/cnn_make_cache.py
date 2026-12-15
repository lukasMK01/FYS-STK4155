# ===========================================================================
#    _   ___
#   /_\ |_ _|   >80 % AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Most code written by AI, directed and checked by the author.
# ---------------------------------------------------------------------------
# Tool    : Claude (Anthropic), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : first version of the script
# Author  : design, settings, paths, edits, tests
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================
"""
cnn_make_cache.py
===================
Builds the npz cache of the case LUT (combined_case260213.nc, 364 channels) that cnn_data.prepare() reads.
The cache has the same keys as the one of the miniLUT, plus the solar irradiance (cnn_retrieve.py needs it to turn
the measured radiance into transmittance in the same way).

  python cnn_make_cache.py

What it does
  1. zenith pixel of the LUT: first azimuth, cos_zenith closest to -1   (as for the miniLUT)
  2. transmittance T = pi L / (F0 cos SZA) with the solar irradiance F0 on the same 364 channels
  3. writes the cache to DATASETS['case260213']['cache'] in cnn_data.py
Needs xarray and netcdf4; the rest of the project does not.
"""
import os

import numpy as np

import cnn_data as D

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
LUT_PATH = f'{D.SIMS}/combined_case260213_vnir8b_solid-column_1520.nc'
SOLAR_PATH = './data/NewGuey2003_convolved_8binned.nc'      # solar irradiance (mW m-2 nm-1) on the 364 channels
SZA_DEG = 69.6465                                      # solar zenith angle of the LUT; the measurements use the same
OUT_PATH = D.DATASETS['case260213']['cache']


def build(lut_path=LUT_PATH, solar_path=SOLAR_PATH, sza_deg=SZA_DEG, out_path=OUT_PATH):
    import xarray as xr

    lut = xr.open_dataset(lut_path)
    solar = xr.open_dataset(solar_path)
    print(f'LUT file: sizes {dict(lut.sizes)}')
    print(f'          attributes {dict(lut.attrs)}   <- check that the solar zenith angle in here is {sza_deg} deg')

    wl = lut['wavelength'].values.astype(float)
    cos_zenith = lut['cos_zenith'].values
    i_zenith = int(np.argmin(np.abs(cos_zenith + 1)))
    L = (lut['radiance'].isel(azimuth=0, cos_zenith=i_zenith).transpose('run', 'wavelength', ...).values)
    if L.ndim != 2:
        raise ValueError(f'Expected radiance (run, wavelength) after selecting the zenith pixel, got {L.shape}: '
                         f'the LUT has more dimensions (several SZA?). Select one in the line above.')

    # solar irradiance: the variable 'irradiance' (as in the earlier solar file), otherwise the first variable
    var = solar['irradiance'] if 'irradiance' in solar else solar[list(solar.data_vars)[0]]
    F0 = np.asarray(var.values, dtype=float).squeeze()
    if F0.shape != wl.shape:
        raise ValueError(f'The solar irradiance has shape {F0.shape}, the LUT has {wl.size} wavelengths: '
                         f'they must be on the same channels.')
    if 'wavelength' in solar.coords:
        d = float(np.abs(solar['wavelength'].values - wl).max())
        print(f'solar file: largest wavelength difference to the LUT {d:.2f} nm' + ('   <-- CHECK' if d > 1 else ''))

    cos_sza = float(np.cos(np.deg2rad(sza_deg)))
    T = D.radiance_to_transmittance(L, F0, cos_sza)

    data = dict(
        wavelength=wl,
        transmittance=T.astype('float32'),
        tau_liq=lut['tau_liq'].values.astype(float),
        reff_liq=lut['reff_liq'].values.astype(float),
        tau_ice=lut['tau_ice'].values.astype(float),
        reff_ice=lut['reff_ice'].values.astype(float),
        solar_irradiance=F0,
        cos_sza=np.float64(cos_sza),
        view_azimuth=np.float64(lut['azimuth'].values[0]),
        view_cos_zenith=np.float64(cos_zenith[i_zenith]),
    )
    lut.close()
    solar.close()

    # sanity check of the units: a cloud transmits between 0 and 1 (clear sky is close to 0 in the zenith)
    cloudy = (data['tau_liq'] + data['tau_ice']) > 0
    i870 = int(np.argmin(np.abs(wl - 870)))
    print(f'{T.shape[0]} runs x {T.shape[1]} channels ({wl.min():.0f}-{wl.max():.0f} nm), cos(SZA) = {cos_sza:.4f}')
    print(f'T of the cloudy runs at {wl[i870]:.0f} nm: {T[cloudy, i870].min():.3f} - {T[cloudy, i870].max():.3f}')
    if np.nanmax(T[cloudy]) > 1.5:
        print('WARNING: transmittance above 1.5: check the units of the solar irradiance and the SZA')

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez_compressed(out_path, **data)
    print(f'cache written to {out_path}')


if __name__ == '__main__':
    build()