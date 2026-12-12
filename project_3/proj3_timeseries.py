"""
proj3_timeseries.py
===================
Time series of the CNN retrieval (proj3_retrieve.py) together with the cloud radar, the Cloudnet products and the
CL61 ceilometer, on one shared time axis (decimal hours UTC, like the Cloudnet quicklook).

  python proj3_timeseries.py

  a) retrieved total optical thickness     b) retrieved ice fraction     c) retrieved effective radii
  d) radar reflectivity Z                  e) Doppler velocity v         f) Cloudnet target classification
  g) ice effective radius (IER)            h) liquid effective radius (DER)
  i) CL61 attenuated backscatter

A file that is missing is skipped (the panel says so).
Needs xarray and netcdf4. The heights are metres above sea level (Cloudnet), shown in km.
"""
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm, Normalize

try:
    from cmcrameri import cm as cmc
    CM_SEQ, CM_SEQ_R, CM_DIV = cmc.batlow, cmc.batlow_r, cmc.vik
except ImportError:                      # cmcrameri not installed
    CM_SEQ, CM_SEQ_R, CM_DIV = plt.get_cmap('viridis'), plt.get_cmap('viridis_r'), plt.get_cmap('RdBu_r')

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
DAY = '2026-02-13'
T_START, T_END = 14.0, 14.5                  # decimal hours UTC (14:00 - 14:30)
MAX_HEIGHT_KM = 6.0

SIMS = '/scratch/lukasmk/data/sims'
RETRIEVAL_PATH = f'{SIMS}/fenix_retrievals/fenix_20260213_1400-1430_case260213_retrieval.nc'   # proj3_retrieve.py
CLOUDNET_DIR = './data/cloudnet/'
CATEGORIZE_PATH = f'{CLOUDNET_DIR}/RPGFMCW_20260213_categorize.nc'           # Z (dBZ) and v (m s-1)
CLASSIFICATION_PATH = f'{CLOUDNET_DIR}/RPGFMCW_20260213_classification.nc'   # target_classification
DER_PATH = f'{CLOUDNET_DIR}/RPGFMCW_20260213_der.nc'                         # der
IER_PATH = f'{CLOUDNET_DIR}/RPGFMCW_20260213_ier.nc'                         # ier
CL61_FILES = sorted(glob.glob('./data/cl61/*20260213*.nc'))      # the hourly files that cover the window
RP_HEIGHT = 920        # m a.s.l. of the CL61: its range (above the instrument) is shifted by this to height a.s.l.

PHASE_MIN = 0.05        # a retrieved r_eff is shown where its phase has at least this fraction of the optical thickness
Z_RANGE = (-60, 10)                          # dBZ
V_RANGE = (-3, 3)                            # m s-1, negative = downward
DER_RANGE_UM, IER_RANGE_UM = (0, 25), (0, 80)
BETA_RANGE = (1e-7, 1e-3)                    # CL61 beta_att, logarithmic colour scale

FONT_LABEL, FONT_TITLE, FONT_TICK, FONT_LEGEND = 14, 16, 13, 11
FIG_WIDTH = 12
FIG_DIR = './figures'
DPI = 500
C_LIQ, C_ICE = '#1baf7a', '#6250d6'         # liquid, ice

# Cloudnet target classification categories 0..10 (as in the quicklook)
CLASSES = [
    ("Clear sky", "#ffffff"),
    ("Cloud droplets only", "#9ecae1"),
    ("Drizzle or rain", "#3182bd"),
    ("Drizzle/rain & droplets", "#31a354"),
    ("Ice", "#fdd835"),
    ("Ice & supercooled droplets", "#f57c00"),
    ("Melting ice", "#e377c2"),
    ("Melting ice & droplets", "#9467bd"),
    ("Aerosol", "#bdbdbd"),
    ("Insects", "#636363"),
    ("Aerosol & insects", "#252525"),
]


# ---------------------------------------------------------------------------
# Reading (xarray). Every reader returns the time in decimal hours UTC, the height in km and the data (time, height)
# ---------------------------------------------------------------------------
def hhmm(hours):
    """Decimal hours -> '14:05'."""
    minutes = int(round(60 * hours))
    return f'{minutes // 60:02d}:{minutes % 60:02d}'


def hours_utc(time):
    """datetime64 -> decimal hours since 00:00 UTC of DAY."""
    return (np.asarray(time, dtype='datetime64[ns]') - np.datetime64(DAY)) / np.timedelta64(1, 'h')


def read_field(path, name, to=None):
    """One (time, height) variable of a Cloudnet file. to='um' converts a radius from m to micrometres."""
    import xarray as xr
    if not os.path.exists(path):
        print(f'not found: {path}')
        return None
    with xr.open_dataset(path) as ds:
        t = hours_utc(ds['time'].values)
        h = ds['height'].values / 1000.0
        var = ds[name]
        data = var.transpose('time', 'height').values.astype(float)
        units = var.attrs.get('units', '')
    if to == 'um':
        if units == 'm':
            data = data * 1e6
        elif units not in ('um', '\u00b5m'):
            print(f'{name}: unexpected units {units!r}, not converted to um')
    return t, h, data


def read_cl61(files, rp_height):
    """Attenuated backscatter of the CL61 files: (time, height a.s.l. in km, beta_att (time, range), units)."""
    import xarray as xr
    if not files:
        print('no CL61 files found (CL61_FILES)')
        return None
    parts = []
    for f in files:
        with xr.open_dataset(f) as ds:
            parts.append(ds[['beta_att']].load())
    beta = xr.concat(parts, dim='time')['beta_att']
    t = hours_utc(beta['time'].values)
    h = (beta['range'].values + rp_height) / 1000.0
    return t, h, beta.transpose('time', 'range').values.astype(float), beta.attrs.get('units', '')


def read_retrieval(path):
    """The retrieved parameters of proj3_retrieve.py: (time, {name: values})."""
    import xarray as xr
    if not os.path.exists(path):
        print(f'not found: {path}')
        return None
    with xr.open_dataset(path) as ds:
        t = hours_utc(ds['time'].values)
        values = {k: ds[k].values.astype(float) for k in ('reff_liq', 'reff_ice', 'tau_total', 'f_ice')}
    return t, values


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def crop(t, h, data):
    """Keep the time window (plus a little) and the heights up to MAX_HEIGHT_KM."""
    keep_t = (t >= T_START - 0.03) & (t <= T_END + 0.03)
    keep_h = h <= MAX_HEIGHT_KM + 0.1
    return t[keep_t], h[keep_h], data[np.ix_(keep_t, keep_h)]


def missing(ax, cax, what):
    ax.text(0.5, 0.5, f'{what}: not available', transform=ax.transAxes, ha='center', va='center', color='0.4',
            fontsize=FONT_LEGEND)
    cax.axis('off')


def draw_field(ax, cax, field, cmap, norm, label):
    """pcolormesh of a (time, height) field with its colour bar in cax."""
    t, h, data = crop(*field[:3])
    im = ax.pcolormesh(t, h, np.ma.masked_invalid(data).T, cmap=cmap, norm=norm, shading='nearest')
    cb = ax.get_figure().colorbar(im, cax=cax)
    cb.set_label(label, fontsize=FONT_LABEL)
    cb.ax.tick_params(labelsize=FONT_TICK)
    return cb


def make_figure(d, path):
    """d: dict with 'retrieval' = (t, {name: values}); 'Z', 'v', 'cls', 'ier', 'der' = (t, h, data) or None;
    'cl61' = (t, h, data, units) or None."""
    ratios = [1, 1, 1] + [1.6] * 6
    fig = plt.figure(figsize=(FIG_WIDTH, 1.4 * sum(ratios)))
    gs = fig.add_gridspec(len(ratios), 2, height_ratios=ratios, width_ratios=[1, 0.02], hspace=0.5, wspace=0.03,
                          left=0.08, right=0.79, top=0.98, bottom=0.04)
    axes = []
    for i in range(len(ratios)):
        axes.append(fig.add_subplot(gs[i, 0], sharex=axes[0] if axes else None))
    caxes = [fig.add_subplot(gs[i, 1]) for i in range(len(ratios))]

    # a) b) c) the retrieval (no colour bar: the space on the right stays empty so that the time axes line up)
    for k in range(3):
        caxes[k].axis('off')
    if d['retrieval'] is None:
        for k in range(3):
            missing(axes[k], caxes[k], 'retrieval')
    else:
        t, v = d['retrieval']
        axes[0].semilogy(t, v['tau_total'], '-o', color='k', ms=3, lw=0.8)
        axes[0].set_ylabel(r'$\tau_\mathrm{total}$', fontsize=FONT_LABEL)
        axes[0].set_title('a) Retrieved total optical thickness', loc='left', fontsize=FONT_TITLE)
        axes[1].plot(t, v['f_ice'], '-o', color='k', ms=3, lw=0.8)
        axes[1].set_ylim(-0.05, 1.05)
        axes[1].set_ylabel(r'$f_\mathrm{ice}$', fontsize=FONT_LABEL)
        axes[1].set_title('b) Retrieved ice fraction', loc='left', fontsize=FONT_TITLE)
        # the radius of a phase only where that phase has at least PHASE_MIN of the optical thickness
        reff_liq = np.where(v['f_ice'] <= 1 - PHASE_MIN, v['reff_liq'], np.nan)
        reff_ice = np.where(v['f_ice'] >= PHASE_MIN, v['reff_ice'], np.nan)
        axes[2].plot(t, reff_liq, '-o', color=C_LIQ, ms=3, lw=0.8, label='liquid')
        axes[2].plot(t, reff_ice, '-o', color=C_ICE, ms=3, lw=0.8, label='ice')
        axes[2].set_ylabel(r'$r_\mathrm{eff}$ ($\mu$m)', fontsize=FONT_LABEL)
        axes[2].set_title(f'c) Retrieved effective radii (where the phase has $\\geq${100 * PHASE_MIN:.0f} % of $\\tau$)',
                          loc='left', fontsize=FONT_TITLE)
        axes[2].legend(loc='upper right', ncol=2, fontsize=FONT_LEGEND)

    # d) .. i) height-resolved fields
    heights = [f[1] for f in (d['Z'], d['v'], d['cls'], d['ier'], d['der']) if f is not None]
    ymin = np.floor(10 * min(h.min() for h in heights)) / 10 if heights else 0.0

    def panel(k, title, key, label, cmap=None, norm=None, ticks=None):
        ax, cax = axes[k], caxes[k]
        ax.set_title(title, loc='left', fontsize=FONT_TITLE)
        if d[key] is None:
            missing(ax, cax, key)
            return
        cb = draw_field(ax, cax, d[key], cmap, norm, label)
        if ticks is not None:
            cb.set_ticks(range(len(ticks)))
            cb.ax.set_yticklabels(ticks, fontsize=9)

    panel(3, 'd) Radar reflectivity', 'Z', 'Z (dBZ)', CM_SEQ, Normalize(*Z_RANGE))
    panel(4, 'e) Doppler velocity', 'v', r'v (m s$^{-1}$)', CM_DIV, Normalize(*V_RANGE))
    cls_cmap = ListedColormap([c for _, c in CLASSES])
    panel(5, 'f) Cloudnet target classification', 'cls', '', cls_cmap,
          BoundaryNorm(np.arange(-0.5, len(CLASSES)), cls_cmap.N), ticks=[n for n, _ in CLASSES])
    panel(6, 'g) Ice effective radius (Cloudnet)', 'ier', r'IER ($\mu$m)', CM_SEQ, Normalize(*IER_RANGE_UM))
    panel(7, 'h) Liquid effective radius (Cloudnet)', 'der', r'DER ($\mu$m)', CM_SEQ, Normalize(*DER_RANGE_UM))
    units = d['cl61'][3] if d['cl61'] is not None else ''
    panel(8, 'i) CL61 attenuated backscatter', 'cl61', rf'$\beta_\mathrm{{att}}$ ({units})', CM_SEQ_R, LogNorm(*BETA_RANGE))
    for k in range(3, 9):
        axes[k].set_ylim(ymin, MAX_HEIGHT_KM)
        axes[k].set_ylabel('Height (km a.s.l.)', fontsize=FONT_LABEL)

    ticks = np.arange(T_START, T_END + 1e-9, 5 / 60)                  # every 5 minutes
    for k, ax in enumerate(axes):
        ax.set_xlim(T_START, T_END)
        ax.set_xticks(ticks)
        ax.tick_params(labelsize=FONT_TICK, labelbottom=(k == len(axes) - 1))
    axes[-1].set_xticklabels([hhmm(h) for h in ticks])
    axes[-1].set_xlabel(f'Time (UTC) on {DAY}', fontsize=FONT_LABEL)

    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'figure: {path}')


def main():
    if RP_HEIGHT is None:
        raise SystemExit('Set RP_HEIGHT (height of the CL61 above sea level in m) in the settings')
    d = dict(retrieval=read_retrieval(RETRIEVAL_PATH),
             Z=read_field(CATEGORIZE_PATH, 'Z'),
             v=read_field(CATEGORIZE_PATH, 'v'),
             cls=read_field(CLASSIFICATION_PATH, 'target_classification'),
             ier=read_field(IER_PATH, 'ier', to='um'),
             der=read_field(DER_PATH, 'der', to='um'),
             cl61=read_cl61(CL61_FILES, RP_HEIGHT))
    name = f'proj3_timeseries_{DAY.replace("-", "")}_{hhmm(T_START).replace(":", "")}-{hhmm(T_END).replace(":", "")}.png'
    make_figure(d, os.path.join(FIG_DIR, name))


if __name__ == '__main__':
    main()